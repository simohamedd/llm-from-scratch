"""Separate K / V latents and the up-projection init for Multi-head Latent Attention
(llm/mla.py mla_split_kv / mla_up_std, docs/advanced/mla-split-kv.md)."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.mla import kv_cache_numbers_per_token  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def mla_model(vocab=64, **kw):
    torch.manual_seed(0)
    kw.setdefault("mla_kv_rank", 8)
    kw.setdefault("mla_rope_dim", 4)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def script():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults_unchanged():
    cfg = ModelConfig()
    assert cfg.mla_split_kv is False and cfg.mla_up_std == 0.0
    m = mla_model()
    a = m.blocks[0].attn
    assert a.v_norm is None and not hasattr(a, "ukv_mask") and a.dc == 8
    assert a._ukv_weight() is a.w_ukv.weight
    assert not any(".v_norm." in k for k in m.state_dict())
    assert kv_cache_numbers_per_token(m.cfg) == 8 + 4


def test_split_shapes_cache_and_mask():
    m = mla_model(mla_split_kv=True)
    a = m.blocks[0].attn
    assert a.dc == 16 and a.w_dkv.out_features == 16 + 4 and a.w_ukv.in_features == 16
    assert kv_cache_numbers_per_token(m.cfg) == 2 * 8 + 4
    w = a._ukv_weight().view(4, 2 * 8, 16)                    # (H, [k_nope ; v], [c_k ; c_v])
    assert (w[:, :8, 8:] == 0).all() and (w[:, 8:, :8] == 0).all()
    assert (w[:, :8, :8] != 0).all() and (w[:, 8:, 8:] != 0).all()
    assert "ukv_mask" not in m.state_dict()                   # a constant, rebuilt from the config
    cache = m.new_cache()
    m.eval()(torch.randint(0, 64, (1, 5)), cache=cache)
    assert cache.k[0].shape[-1] == 16                         # [c_k ; c_v] per token


def test_split_keys_ignore_value_latent_and_values_ignore_key_latent():
    """The scores depend only on c_k, the output only on c_v (through the values)."""
    m = mla_model(mla_split_kv=True).eval()
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    cos, sin = m.rope_cos[:10], m.rope_sin[:10]
    logits = a.dense_logits(x, cos, sin)
    with torch.no_grad():
        a.w_dkv.weight[8:16].normal_()                        # rows producing c_v
        a.v_norm.weight.mul_(3.0)
    torch.testing.assert_close(a.dense_logits(x, cos, sin), logits)
    # the masked cross blocks get no gradient
    a.train()
    a(x, cos, sin).sum().backward()
    g = a.w_ukv.weight.grad.view(4, 16, 16)
    assert (g[:, :8, 8:] == 0).all() and (g[:, 8:, :8] == 0).all() and g[:, 8:, 8:].abs().sum() > 0


def test_split_equals_hand_written_two_latent_attention():
    m = mla_model(mla_split_kv=True).eval()
    a = m.blocks[0].attn
    x = torch.randn(1, 6, 32)
    cos, sin = m.rope_cos[:6], m.rope_sin[:6]
    H, hd, dr = 4, 8, 4
    d = a.w_dkv(x)
    c_k, c_v, k_r = a.kv_norm(d[..., :8]), a.v_norm(d[..., 8:16]), d[..., 16:]
    w = a.w_ukv.weight.view(H, 2 * hd, 16)
    k_nope = torch.einsum("hdc,btc->bhtd", w[:, :hd, :8], c_k)
    v = torch.einsum("hdc,btc->bhtd", w[:, hd:, 8:], c_v)
    q = a.wq(x).view(1, 6, H, hd + dr).transpose(1, 2)
    from llm.model import apply_rope
    q = torch.cat([q[..., :hd], apply_rope(q[..., hd:], cos, sin)], -1)
    k = torch.cat([k_nope, apply_rope(k_r.unsqueeze(1), cos, sin).expand(-1, H, -1, -1)], -1)
    att = (q @ k.transpose(-1, -2) / (hd + dr) ** 0.5).masked_fill(~torch.ones(6, 6).tril().bool(), float("-inf"))
    y = a.wo((att.softmax(-1) @ v).transpose(1, 2).reshape(1, 6, -1))
    torch.testing.assert_close(a(x, cos, sin, absorb=False), y, atol=1e-5, rtol=1e-4)


def test_split_absorbed_merged_and_cached_generation_agree():
    for kw in ({}, {"mla_q_rank": 8}, {"dsa_topk": 4}):
        m = mla_model(mla_split_kv=True, **kw).eval()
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


def test_up_std_reinitialises_only_w_ukv():
    base, up = mla_model(), mla_model(mla_up_std=0.5)
    for (n, p), (_, q) in zip(base.named_parameters(), up.named_parameters()):
        if n.endswith("w_ukv.weight"):
            assert abs(q.std().item() - 0.5) < 0.05 and abs(p.std().item() - 0.02) < 0.005
        else:
            torch.testing.assert_close(p, q)
    gqa = []
    for std in (0.0, 0.5):                                    # no-op without MLA
        torch.manual_seed(0)
        gqa.append(GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, mla_up_std=std)))
    for p, q in zip(gqa[0].parameters(), gqa[1].parameters()):
        torch.testing.assert_close(p, q)


def test_split_model_trains(tmp_path):
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    m = mla_model(vocab=ds.vocab_size, mla_split_kv=True, mla_up_std=8 ** -0.5)
    tc = TrainConfig(max_steps=30, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=3,
                     out_dir=str(tmp_path))
    losses, val = [], ds.batch("val", 16, "cpu")
    train(m, ds, tc, device="cpu", log=lambda *_: None,
          on_step=lambda s, mod: losses.append(mod(*val)[1].item()) if s % 29 == 0 else None)
    assert losses[-1] < losses[0]


def test_variant_modifiers():
    parse = script().parse_variant
    assert parse("mla32r32-split") == {"deltanet_ratio": 0, "deltanet_gate": "head", "_warm": 0,
                                       "mla_kv_rank": 32, "mla_rope_dim": 32, "mla_split_kv": True}
    over = parse("mla16-split-upinit-dsa8-explore4")
    assert over["mla_up_std"] == 16 ** -0.5 and over["mla_split_kv"] and over["dsa_topk"] == 8 \
        and over["dsa_explore"] == 4 and over["mla_rope_dim"] == 16
    assert "mla_split_kv" not in parse("mla32") and "mla_up_std" not in parse("mla32-dsa16")
    for bad in ("mla32-split-split", "mla32-splitx"):
        try:
            parse(bad)
        except Exception:
            continue
        raise AssertionError(f"{bad} should be rejected")
