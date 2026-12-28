"""Learned per-head gate on MLA's content (no-RoPE) logits, initialised at 0
(llm/mla.py mla_nope_gate, docs/advanced/mla-nope-gate.md)."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.mla import kv_cache_numbers_per_token  # noqa: E402
from llm.model import GPT, apply_rope  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def mla_model(vocab=64, **kw):
    torch.manual_seed(0)
    kw.setdefault("mla_kv_rank", 8)
    kw.setdefault("mla_rope_dim", 4)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def random_gates(m):
    with torch.no_grad():
        for b in m.blocks:
            b.attn.nope_gate.uniform_(-1.5, 1.5)
    return m


def test_defaults_unchanged():
    assert ModelConfig().mla_nope_gate is False
    m = mla_model()
    assert m.blocks[0].attn.nope_gate is None
    assert not any("nope_gate" in k for k in m.state_dict())
    q = torch.randn(1, 4, 3, 8)
    assert m.blocks[0].attn.gate_nope(q) is q


def test_gate_zero_init_same_trunk_and_cache():
    base, gated = mla_model(), mla_model(mla_nope_gate=True)
    a = gated.blocks[0].attn
    assert a.nope_gate.shape == (4,) and (a.nope_gate == 0).all()
    assert kv_cache_numbers_per_token(gated.cfg) == kv_cache_numbers_per_token(base.cfg)   # nothing new cached
    sb = base.state_dict()
    for k, v in gated.state_dict().items():                    # same initial weights apart from the gates
        if "nope_gate" not in k:
            torch.testing.assert_close(v, sb[k])
    # GQA: the flag is a no-op (no parameter, same weights)
    torch.manual_seed(0)
    g = GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, mla_nope_gate=True))
    assert not any("nope_gate" in k for k in g.state_dict())


def test_zero_gate_is_rotary_only_attention():
    """At g = 0 the scores ignore the content key entirely: changing W_uk does not move them."""
    m = mla_model(mla_nope_gate=True).eval()
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    cos, sin = m.rope_cos[:10], m.rope_sin[:10]
    logits = a.dense_logits(x, cos, sin)
    q = a.wq(x).view(2, 10, 4, 12).transpose(1, 2)
    _, k_rope = a.latent(x)
    rot = apply_rope(q[..., 8:], cos, sin) @ apply_rope(k_rope.unsqueeze(1), cos, sin).transpose(-1, -2)
    torch.testing.assert_close(logits, rot * a.scale, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        a.w_ukv.weight.view(4, 16, 8)[:, :8].normal_()           # the W_uk half
    torch.testing.assert_close(a.dense_logits(x, cos, sin), logits)


def test_gate_scales_content_logits_per_head():
    m = random_gates(mla_model(mla_nope_gate=True)).eval()
    a = m.blocks[0].attn
    x = torch.randn(1, 7, 32)
    cos, sin = m.rope_cos[:7], m.rope_sin[:7]
    gated = a.dense_logits(x, cos, sin)
    g = a.nope_gate.detach().clone()
    with torch.no_grad():
        a.nope_gate.fill_(0.0)
        rot = a.dense_logits(x, cos, sin)
        a.nope_gate.fill_(1.0)
        full = a.dense_logits(x, cos, sin)                      # = plain MLA
    expect = rot + g.view(1, 4, 1, 1) * (full - rot)
    torch.testing.assert_close(gated, expect, atol=1e-5, rtol=1e-4)


def test_gate_naive_absorbed_merged_cached_agree():
    for kw in ({}, {"mla_q_rank": 8}, {"mla_split_kv": True}, {"dsa_topk": 4}):
        m = random_gates(mla_model(mla_nope_gate=True, **kw)).eval()
        attn = m.blocks[0].attn
        x = torch.randn(2, 12, 32)
        cos, sin = m.rope_cos[:12], m.rope_sin[:12]
        naive = attn(x, cos, sin, absorb=False)
        torch.testing.assert_close(attn(x, cos, sin, absorb=True), naive, atol=1e-5, rtol=1e-4)
        ids = torch.randint(0, 64, (1, 20))
        full, _ = m(ids, all_logits=True)
        m.merge_mla_weights()
        torch.testing.assert_close(attn(x, cos, sin, absorb=True), naive, atol=1e-5, rtol=1e-4)
        cache = m.new_cache()
        m(ids[:, :7], cache=cache)
        steps = torch.cat([m(ids[:, i:i + 1], cache=cache)[0] for i in range(7, 20)], 1)
        torch.testing.assert_close(steps, full[:, 7:20], atol=1e-4, rtol=1e-4)
        assert len(list(stream(m, ids[:, :3], max_new_tokens=8))) == 8


def test_gate_gets_gradient_and_model_trains(tmp_path):
    m = mla_model(mla_nope_gate=True)
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    a(x, m.rope_cos[:10], m.rope_sin[:10]).pow(2).sum().backward()
    assert a.nope_gate.grad is not None and a.nope_gate.grad.abs().sum() > 0
    w_uk_grad = a.w_ukv.weight.grad.view(4, 16, 8)[:, :8]
    assert (w_uk_grad == 0).all()                               # g = 0: no signal to W_uk yet
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    m = mla_model(vocab=ds.vocab_size, mla_nope_gate=True)
    tc = TrainConfig(max_steps=30, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=3,
                     out_dir=str(tmp_path))
    losses, val = [], ds.batch("val", 16, "cpu")
    train(m, ds, tc, device="cpu", log=lambda *_: None,
          on_step=lambda s, mod: losses.append(mod(*val)[1].item()) if s % 29 == 0 else None)
    assert losses[-1] < losses[0]
    assert m.blocks[0].attn.nope_gate.abs().sum() > 0           # the gate moved off 0


def test_variant_modifier_and_train_flag():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    over = mod.parse_variant("mla32r32-nopegate")
    assert over["mla_nope_gate"] is True and over["mla_kv_rank"] == 32 and over["mla_rope_dim"] == 32
    over = mod.parse_variant("mla32r32-split-nopegate-dsa16")
    assert over["mla_nope_gate"] and over["mla_split_kv"] and over["dsa_topk"] == 16
    assert "mla_nope_gate" not in mod.parse_variant("mla32r32")
    try:
        mod.parse_variant("mla32-nopegate-nopegate")
    except Exception:
        pass
    else:
        raise AssertionError("repeated modifier should be rejected")
    assert "--mla-nope-gate" in (ROOT / "scripts" / "train.py").read_text()
