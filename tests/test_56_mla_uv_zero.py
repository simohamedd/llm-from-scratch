"""Where the latent values start in the MLA value-skip scaffold: W_uv zero-initialised, or the latent
values ramped in as (1 - alpha) · W_uv c (llm/mla.py mla_uv_init / mla_uv_ramp; docs/advanced/mla-uv-zero.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.mla import set_v_skip  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402
from llm.value_probe import value_parts, value_path_norms  # noqa: E402


def mla_model(vocab=64, **kw):
    torch.manual_seed(0)
    kw.setdefault("mla_kv_rank", 8)
    kw.setdefault("mla_rope_dim", 4)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def w_uv(attn):
    return attn.w_ukv.weight.view(attn.H, 2 * attn.hd, attn.dc)[:, attn.hd:]


def test_defaults_unchanged_and_validation():
    cfg = ModelConfig()
    assert cfg.mla_uv_init == "" and cfg.mla_uv_ramp is False
    assert mla_model(mla_v_skip=True).blocks[0].attn.latent_v_scale() is None
    with pytest.raises(ValueError, match="mla_v_skip"):
        mla_model(mla_uv_ramp=True)
    with pytest.raises(ValueError, match="mla_uv_init"):
        mla_model(mla_uv_init="ones")
    torch.manual_seed(0)    # GQA: both flags are no-ops
    g = GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, mla_uv_init="zero"))
    torch.manual_seed(0)
    g0 = GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2))
    for k, v in g0.state_dict().items():
        torch.testing.assert_close(g.state_dict()[k], v, atol=0, rtol=0)


def test_zero_init_touches_only_the_value_rows():
    for kw in ({}, {"mla_split_kv": True}, {"mla_v_skip": True, "mla_nope_gate": True}):
        base, zero = mla_model(**kw), mla_model(mla_uv_init="zero", **kw)
        for k, v in base.state_dict().items():
            if k.endswith("attn.w_ukv.weight"):
                a = zero.blocks[int(k.split(".")[1])].attn
                assert w_uv(a).abs().sum() == 0                                  # values start without W_uv c
                torch.testing.assert_close(a.w_ukv.weight.view(a.H, 2 * a.hd, a.dc)[:, :a.hd],
                                           v.view(a.H, 2 * a.hd, a.dc)[:, :a.hd])  # keys untouched
            else:                                                                # every other weight identical
                torch.testing.assert_close(zero.state_dict()[k], v, atol=0, rtol=0)
    # with the skip on, the values are pure skip at init; W_uv still gets a gradient
    m = mla_model(mla_uv_init="zero", mla_v_skip=True)
    a = m.blocks[0].attn
    x = torch.randn(2, 10, 32)
    main, skip = value_parts(a, x)
    assert main.abs().sum() == 0 and skip.abs().sum() > 0
    a(x, m.rope_cos[:10], m.rope_sin[:10]).pow(2).sum().backward()
    assert a.w_ukv.weight.grad.view(a.H, 2 * a.hd, a.dc)[:, a.hd:].abs().sum() > 0
    shares = value_path_norms(m, 16, 2, n_keys=8, n_values=8, n_noise=2)
    assert shares["skip_share"] == pytest.approx([1.0, 1.0])


def test_ramp_hands_the_latent_values_in_as_alpha_falls():
    ramp, skip, plain = mla_model(mla_v_skip=True, mla_uv_ramp=True), mla_model(mla_v_skip=True), mla_model()
    for m in (ramp, skip, plain):
        m.eval()
    a, a_skip = ramp.blocks[0].attn, skip.blocks[0].attn
    x = torch.randn(2, 9, 32)
    cos, sin = ramp.rope_cos[:9], ramp.rope_sin[:9]
    main, extra = value_parts(a, x)
    assert main.abs().sum() == 0 and extra.abs().sum() > 0                       # alpha = 1: pure skip
    for alpha in (0.25, 0.5):
        set_v_skip(ramp, alpha)
        set_v_skip(skip, alpha)
        main, extra = value_parts(a, x)
        main_s, extra_s = value_parts(a_skip, x)
        torch.testing.assert_close(main, (1 - alpha) * main_s)                   # latent part scaled by 1 - alpha
        torch.testing.assert_close(extra, extra_s)
    # the layer output is linear in the values: out(alpha) = (1-alpha)·out_latent + alpha·out_skip
    outs = {}
    for alpha in (0.0, 0.5, 1.0):
        set_v_skip(ramp, alpha)
        outs[alpha] = a(x, cos, sin)
    torch.testing.assert_close(outs[0.5], (outs[0.0] + outs[1.0]) / 2, atol=1e-6, rtol=1e-5)
    set_v_skip(ramp, 0.0)
    ids = torch.randint(0, 64, (2, 12))                                          # alpha = 0: exactly plain MLA
    torch.testing.assert_close(ramp(ids)[0], plain(ids)[0], atol=0, rtol=0)
    cache = ramp.new_cache()                                                     # and every inference path works
    ramp(ids[:1, :5], cache=cache)
    ramp.merge_mla_weights()
    assert len(list(stream(ramp, ids[:1, :3], max_new_tokens=4))) == 4


def test_trainer_runs_both_and_checkpoint_has_nothing_new(tmp_path):
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    for kw in ({"mla_uv_init": "zero"}, {"mla_uv_ramp": True}):
        m = mla_model(vocab=ds.vocab_size, mla_v_skip=True, **kw)
        keys = set(mla_model(vocab=ds.vocab_size, mla_v_skip=True).state_dict())
        assert set(m.state_dict()) == keys                                       # no new parameter or buffer
        tc = TrainConfig(max_steps=20, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=2,
                         out_dir=str(tmp_path), mla_v_skip_hold=5, mla_v_skip_decay=10)
        val = ds.batch("val", 16, "cpu")
        before = m(*val)[1].item()
        train(m, ds, tc, device="cpu", log=lambda *_: None)
        assert m(*val)[1].item() < before and not m.blocks[0].attn.v_skip_on
        assert w_uv(m.blocks[0].attn).abs().sum() > 0                            # the latent values grew


def test_variant_modifiers_and_train_flags():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    over = mod.parse_variant("mla32r32-nopegate-vskip1000d1000-uvzero")
    assert over["mla_uv_init"] == "zero" and over["mla_v_skip"] and "mla_uv_ramp" not in over
    over = mod.parse_variant("mla32r32-nopegate-vskip1000d1000-uvramp")
    assert over["mla_uv_ramp"] is True and "mla_uv_init" not in over
    assert mod.parse_variant("mla32-uvzero")["mla_uv_init"] == "zero"             # zero init works without a skip
    with pytest.raises(Exception, match="vskip"):
        mod.parse_variant("mla32-uvramp")
    with pytest.raises(Exception):
        mod.parse_variant("mla32-uvzero-uvzero")
    text = (ROOT / "scripts" / "train.py").read_text()
    assert "--mla-uv-zero" in text and "--mla-uv-ramp" in text
