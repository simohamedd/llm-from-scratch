"""Value-path diagnostics: how much of the values comes from MLA's latent vs the value skip, and the gradient on
the value weights at init (llm/value_probe.py, scripts/value_path_probe.py; docs/advanced/mla-value-paths.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.mla import MLAttention, set_v_skip  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset, ProbeLogger  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402
from llm.value_probe import (attention_layers, mean_value_grad_norms, value_grad_norms,  # noqa: E402
                             value_parts, value_path_norms)

TASK = dict(n_keys=8, n_values=8, n_noise=4)
VOCAB = 4 + 8 + 8


def model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def mla(**kw):
    return model(mla_kv_rank=8, mla_rope_dim=4, **kw)


def test_value_parts_are_the_values_attention_uses():
    """main + skip reproduces the layer output when fed through causal attention and W_o by hand."""
    m = mla(mla_v_skip=True).eval()
    set_v_skip(m, 0.7)
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    cos, sin = m.rope_cos[:10], m.rope_sin[:10]
    main, skip = value_parts(a, x)
    assert main.shape == skip.shape == (2, 4, 10, 8)
    # skip is exactly alpha · W_vx x, main the W_uv rows of the latent up-projection
    torch.testing.assert_close(skip, (0.7 * a.w_vx(x)).view(2, 10, 4, 8).transpose(1, 2))
    c, _ = a.latent(x)
    kv = a.w_ukv(c.squeeze(1)).view(2, 10, 4, 16).transpose(1, 2)
    torch.testing.assert_close(main, kv[..., 8:])
    # by hand: the same attention weights over main + skip give the layer's output
    from llm.model import apply_rope
    q = a.q_proj(a.query_input(x)).view(2, 10, 4, 12).transpose(1, 2)
    q_nope, q_rope = q.split([8, 4], dim=-1)
    _, k_rope = a.latent(x)
    k = torch.cat([kv[..., :8], apply_rope(k_rope.unsqueeze(1), cos, sin).expand(-1, 4, -1, -1)], dim=-1)
    y = F.scaled_dot_product_attention(torch.cat([q_nope, apply_rope(q_rope, cos, sin)], -1), k, main + skip,
                                       is_causal=True)
    torch.testing.assert_close(a.wo(y.transpose(1, 2).reshape(2, 10, -1)), a(x, cos, sin))
    # alpha = 0 / no skip -> skip is None; GQA -> W_v x
    set_v_skip(m, 0.0)
    assert value_parts(a, x)[1] is None and value_parts(mla().blocks[0].attn, x)[1] is None
    g = model().blocks[0].attn
    main, skip = value_parts(g, x)
    assert skip is None and main.shape == (2, 2, 10, 8)
    torch.testing.assert_close(main, g.wv(x).view(2, 10, 2, 8).transpose(1, 2))


def test_value_path_norms_share():
    for plain in (model(), mla()):                      # no skip anywhere: share 0
        out = value_path_norms(plain, 32, 4, batch_size=4, **TASK)
        assert out["skip_share"] == [0.0, 0.0] and out["skip_rms"] == [0.0, 0.0] and min(out["main_rms"]) > 0
    m = mla(mla_v_skip=True)
    share = value_path_norms(m, 32, 4, batch_size=4, **TASK)["skip_share"]
    assert all(0 < s < 1 for s in share)
    lower = value_path_norms(m, 32, 4, batch_size=4, **TASK) if set_v_skip(m, 0.5) else None
    assert all(b < a for a, b in zip(share, lower["skip_share"]))   # smaller alpha -> smaller share
    with torch.no_grad():                                           # no latent values -> all skip
        for a in attention_layers(m):
            a.w_ukv.weight[...] = 0
    assert value_path_norms(m, 32, 4, batch_size=4, **TASK)["skip_share"] == pytest.approx([1.0, 1.0])
    # leaves the mode and the global RNG alone
    m.train()
    state = torch.random.get_rng_state()
    value_path_norms(m, 32, 4, batch_size=4, **TASK)
    assert m.training and torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("kw", [{}, {"mla_kv_rank": 8, "mla_rope_dim": 4, "mla_v_skip": True},
                                {"mla_kv_rank": 4, "mla_rope_dim": 4, "mla_split_kv": True}])
def test_value_grad_norms_match_backward(kw):
    m = model(**kw)
    ds = MQARDataset(32, 4, seed=0, **TASK)
    x, y = ds.batch("train", 4)
    out = value_grad_norms(m, x, y)
    assert all(p.grad is None for p in m.parameters())              # nothing accumulated into .grad
    m(x, y)[1].backward()
    for i, a in enumerate(attention_layers(m)):
        if isinstance(a, MLAttention):
            g, w = a.w_ukv.weight.grad, a.w_ukv.weight
            if a.split:
                g, w = g * a.ukv_mask, w * a.ukv_mask
            g, w = g.view(a.H, 2 * a.hd, a.dc)[:, a.hd:], w.view(a.H, 2 * a.hd, a.dc)[:, a.hd:]
        else:
            g, w = a.wv.weight.grad, a.wv.weight
        assert out["v_grad"][i] == pytest.approx(float(g.norm()), rel=1e-5)
        assert out["v_rel"][i] == pytest.approx(float(g.norm() / w.detach().norm()), rel=1e-5)
        if kw.get("mla_v_skip"):
            assert out["skip_grad"][i] == pytest.approx(float(a.w_vx.weight.grad.norm()), rel=1e-5)
    assert ("skip_grad" in out) == bool(kw.get("mla_v_skip"))
    # the mean over batches leaves the dataset's streams alone and is reproducible
    state = ds.gens["train"].get_state()
    mean = mean_value_grad_norms(m, ds, n_batches=2, batch_size=4)
    assert torch.equal(state, ds.gens["train"].get_state()) and len(mean["v_grad"]) == 2
    assert mean == mean_value_grad_norms(m, ds, n_batches=2, batch_size=4)


def test_probe_logger_value_norms(tmp_path):
    ds = MQARDataset(32, 4, seed=0, **TASK)
    tc = TrainConfig(max_steps=6, batch_size=2, eval_every=10**9, eval_iters=1, warmup_steps=1, out_dir=str(tmp_path),
                     mla_v_skip_hold=2, mla_v_skip_decay=2)
    logger = ProbeLogger(32, 4, every=2, batch_size=4, value_norms=True, **TASK)
    m = mla(mla_v_skip=True)
    train(m, ds, tc, device="cpu", log=lambda *_: None, on_step=logger)
    shares = [r["skip_share"] for r in logger.history]
    assert [r["step"] for r in logger.history] == [0, 2, 4, 6]
    assert all(0 < s < 1 for s in shares[0]) and shares[-1] == [0.0, 0.0]     # alpha 0 from step 4 on
    plain = mla(mla_v_skip=True)                                    # the probe does not change training
    train(plain, MQARDataset(32, 4, seed=0, **TASK), tc, device="cpu", log=lambda *_: None)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), plain.state_dict().values()))


def test_probe_script(capsys):
    spec = importlib.util.spec_from_file_location("value_path_probe", ROOT / "scripts" / "value_path_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    naive = MLAttention._naive
    rows = mod.main(["--variants", "attention", "mla32r32@nonope+vx", "mla32r32-nopegate-vskip10d10",
                     "--batches", "1", "--batch-size", "4", "--per-seed"])
    assert MLAttention._naive is naive                               # the ablation patch is undone
    assert set(rows) == {"attention", "mla32r32@nonope+vx", "mla32r32-nopegate-vskip10d10"}
    assert rows["attention"]["share"] == [0.0] * 4 and "skip_rel" not in rows["attention"]
    assert all(0 < s < 1 for s in rows["mla32r32-nopegate-vskip10d10"]["share"])
    assert all(v > 0 for v in rows["mla32r32@nonope+vx"]["v_rel"])
    assert "seed 0" in capsys.readouterr().out
