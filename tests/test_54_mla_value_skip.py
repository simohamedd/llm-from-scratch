"""Annealed value skip for MLA: values + alpha · W_vx x, alpha 1 -> 0 during training
(llm/mla.py mla_v_skip, v_skip_at, set_v_skip; docs/advanced/mla-value-skip.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.mla import kv_cache_numbers_per_token, set_v_skip, v_skip_at  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def mla_model(vocab=64, **kw):
    torch.manual_seed(0)
    kw.setdefault("mla_kv_rank", 8)
    kw.setdefault("mla_rope_dim", 4)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def test_defaults_unchanged():
    assert ModelConfig().mla_v_skip is False
    assert TrainConfig().mla_v_skip_hold == 0 and TrainConfig().mla_v_skip_decay == 0
    m = mla_model()
    assert m.blocks[0].attn.w_vx is None and not m.blocks[0].attn.v_skip_on
    assert not any("w_vx" in k or "v_skip" in k for k in m.state_dict())
    # GQA: the flag is a no-op (no parameter, same weights)
    torch.manual_seed(0)
    g = GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, mla_v_skip=True))
    assert not any("w_vx" in k or "v_skip" in k for k in g.state_dict())
    assert set_v_skip(g, 0.0) == 0


def test_same_trunk_same_cache_and_alpha_zero_is_plain_mla():
    base, skip = mla_model(), mla_model(mla_v_skip=True)
    a = skip.blocks[0].attn
    assert a.w_vx.weight.shape == (4 * 8, 32) and float(a.v_skip) == 1.0 and a.v_skip_on
    assert kv_cache_numbers_per_token(skip.cfg) == kv_cache_numbers_per_token(base.cfg)   # nothing new cached
    sb = base.state_dict()
    extra = [k for k in skip.state_dict() if k not in sb]
    assert sorted(extra) == sorted(f"blocks.{i}.attn.{n}" for i in range(2) for n in ("v_skip", "w_vx.weight"))
    for k, v in sb.items():                                     # every other weight starts identical
        torch.testing.assert_close(skip.state_dict()[k], v)
    ids = torch.randint(0, 64, (2, 12))
    assert not torch.allclose(skip(ids)[0], base(ids)[0])      # alpha = 1: the skip changes the output
    assert set_v_skip(skip, 0.0) == 2 and not a.v_skip_on
    torch.testing.assert_close(skip(ids)[0], base(ids)[0], atol=0, rtol=0)   # alpha = 0: exactly plain MLA


def test_skip_is_added_to_the_values():
    """One layer by hand: v_h = W_uv[h] c + alpha · W_vx[h] x, then causal attention, then W_o."""
    m = mla_model(mla_v_skip=True).eval()
    a = m.blocks[0].attn
    x = torch.randn(2, 9, 32)
    cos, sin = m.rope_cos[:9], m.rope_sin[:9]
    outs = {}
    for alpha in (0.0, 0.5, 1.0):
        set_v_skip(m, alpha)
        outs[alpha] = a(x, cos, sin)
    torch.testing.assert_close(outs[0.5], (outs[0.0] + outs[1.0]) / 2, atol=1e-6, rtol=1e-5)   # linear in alpha
    # by hand at alpha = 1: the extra term is softmax(q·k) · W_vx x, through W_o
    att = F.softmax(a.dense_logits(x, cos, sin).masked_fill(~torch.ones(9, 9).tril().bool(), float("-inf")), -1)
    vx = a.w_vx(x).view(2, 9, 4, 8).transpose(1, 2)
    extra = a.wo((att @ vx).transpose(1, 2).reshape(2, 9, 32))
    torch.testing.assert_close(outs[1.0] - outs[0.0], extra, atol=1e-5, rtol=1e-4)


def test_cached_paths_refuse_skip_and_work_after_anneal():
    for kw in ({}, {"mla_q_rank": 8}, {"mla_split_kv": True}, {"dsa_topk": 4}):
        m = mla_model(mla_v_skip=True, **kw).eval()
        ids = torch.randint(0, 64, (1, 20))
        m(ids)                                                  # a full forward is fine with the skip on
        with pytest.raises(RuntimeError, match="value skip"):
            m(ids[:, :5], cache=m.new_cache())
        with pytest.raises(RuntimeError, match="value skip"):
            m.merge_mla_weights()
        set_v_skip(m, 0.0)                                      # annealed: plain MLA, every path works
        full, _ = m(ids, all_logits=True)
        cache = m.new_cache()
        m(ids[:, :7], cache=cache)
        steps = torch.cat([m(ids[:, i:i + 1], cache=cache)[0] for i in range(7, 20)], 1)
        torch.testing.assert_close(steps, full[:, 7:20], atol=1e-4, rtol=1e-4)
        m.merge_mla_weights()
        assert len(list(stream(m, ids[:, :3], max_new_tokens=6))) == 6


def test_schedule_and_gradients():
    assert [v_skip_at(s, 3, 4) for s in range(9)] == [1, 1, 1, 1, .75, .5, .25, 0, 0]
    assert v_skip_at(0, 0, 0) == 0.0 and v_skip_at(5, 10, 0) == 1.0 and v_skip_at(10, 10, 0) == 0.0
    m = mla_model(mla_v_skip=True)
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    a(x, m.rope_cos[:10], m.rope_sin[:10]).pow(2).sum().backward()
    assert a.w_vx.weight.grad is not None and a.w_vx.weight.grad.abs().sum() > 0
    assert a.w_ukv.weight.grad.abs().sum() > 0                  # the latent path trains alongside
    m.zero_grad(set_to_none=True)
    set_v_skip(m, 0.0)
    a(x, m.rope_cos[:10], m.rope_sin[:10]).pow(2).sum().backward()
    assert a.w_vx.weight.grad is None                           # alpha = 0: W_vx is not even used


def test_trainer_anneals_alpha_and_model_trains(tmp_path):
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    m = mla_model(vocab=ds.vocab_size, mla_v_skip=True)
    tc = TrainConfig(max_steps=30, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=3,
                     out_dir=str(tmp_path), mla_v_skip_hold=10, mla_v_skip_decay=10)
    alphas, losses, val = [], [], ds.batch("val", 16, "cpu")

    def on_step(s, mod):
        alphas.append(float(mod.blocks[1].attn.v_skip))
        if s % 29 == 0:
            losses.append(mod(*val)[1].item())
    train(m, ds, tc, device="cpu", log=lambda *_: None, on_step=on_step)
    assert alphas[:11] == [1.0] * 11 and alphas[15] == pytest.approx(0.5) and alphas[20:] == [0.0] * 11
    assert losses[-1] < losses[0] and not m.blocks[0].attn.v_skip_on
    sd = torch.load(Path(tmp_path) / "last.pt")["model"]        # alpha is saved with the checkpoint
    assert float(sd["blocks.0.attn.v_skip"]) == 0.0
    with pytest.raises(ValueError, match="mla_v_skip"):
        train(mla_model(vocab=ds.vocab_size), ds, tc, device="cpu", log=lambda *_: None)


def test_variant_modifier_and_train_flag():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    over = mod.parse_variant("mla32r32-vskip1000d500")
    assert over["mla_v_skip"] is True and over["_vskip"] == (1000, 500) and over["mla_kv_rank"] == 32
    over = mod.parse_variant("mla32r32-split-vskip10d5-dsa16")
    assert over["mla_v_skip"] and over["mla_split_kv"] and over["dsa_topk"] == 16 and over["_vskip"] == (10, 5)
    assert "_vskip" not in mod.parse_variant("mla32r32")
    with pytest.raises(Exception):
        mod.parse_variant("mla32-vskip10d5-vskip1d1")
    assert "--mla-v-skip" in (ROOT / "scripts" / "train.py").read_text()
