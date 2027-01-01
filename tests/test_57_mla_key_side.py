"""The key side of the MLA value-skip scaffold: a content gate frozen at 0, and starting the scaffold from the
exact initial weights of the `nonope+vx` ablation (llm/mla.py mla_nope_gate_frozen, scripts/mla_recall_ablation.py
ablation_init / load_ablation_init; docs/advanced/mla-key-side.md)."""
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from llm import mla  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

import mla_recall_ablation as ablation  # noqa: E402

SCAFFOLD = dict(mla_nope_gate=True, mla_v_skip=True, mla_uv_ramp=True)


def cfg(vocab=64, **kw):
    kw.setdefault("mla_kv_rank", 8)
    kw.setdefault("mla_rope_dim", 4)
    return ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, context_length=32, **kw)


def build(c, seed=0):
    torch.manual_seed(seed)
    return GPT(c)


def logits(m, ids):
    out = m(ids)
    return out[0] if isinstance(out, tuple) else out


def test_frozen_gate_defaults_and_validation():
    assert ModelConfig().mla_nope_gate_frozen is False
    with pytest.raises(ValueError, match="mla_nope_gate=True"):
        build(cfg(mla_nope_gate_frozen=True))
    free, frozen = build(cfg(mla_nope_gate=True)), build(cfg(mla_nope_gate=True, mla_nope_gate_frozen=True))
    assert set(free.state_dict()) == set(frozen.state_dict())                     # same key, now a buffer
    for k, v in free.state_dict().items():                                       # and the same init
        torch.testing.assert_close(frozen.state_dict()[k], v, atol=0, rtol=0)
    names = {n for n, _ in frozen.named_parameters()}
    assert not any(n.endswith("nope_gate") for n in names)
    assert any(n.endswith("nope_gate") for n, _ in free.named_parameters())
    # GQA: the flags are no-ops
    g = build(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                          mla_nope_gate=True, mla_nope_gate_frozen=True))
    assert set(g.state_dict()) == set(build(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                                                        n_kv_heads=2)).state_dict())


def test_frozen_gate_stays_at_zero_and_inference_works(tmp_path):
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    runs = {}
    for frozen in (False, True):
        m = build(cfg(ds.vocab_size, mla_nope_gate=True, mla_nope_gate_frozen=frozen))
        tc = TrainConfig(max_steps=15, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=2,
                         out_dir=str(tmp_path))
        train(m, ds, tc, device="cpu", log=lambda *_: None)
        runs[frozen] = m
    assert runs[False].blocks[0].attn.nope_gate.abs().sum() > 0                  # the free gate opens
    frozen = runs[True]
    assert all(b.attn.nope_gate.abs().sum() == 0 for b in frozen.blocks)         # the frozen one never does
    frozen.eval()
    ids = torch.randint(0, ds.vocab_size, (1, 10))
    naive = logits(frozen, ids)
    frozen.merge_mla_weights()                                                   # g = 0 folded into W_qlat
    cache = frozen.new_cache()
    out = frozen(ids, cache=cache)
    torch.testing.assert_close(out[0] if isinstance(out, tuple) else out, naive, atol=1e-5, rtol=1e-4)
    assert len(list(stream(frozen, ids[:, :3], max_new_tokens=4))) == 4


def test_ablation_init_reproduces_the_ablation_exactly():
    c = cfg(**SCAFFOLD)
    rng = torch.get_rng_state()
    state = ablation.ablation_init(c, seed=3)
    assert torch.equal(torch.get_rng_state(), rng)                               # global RNG left alone
    assert mla.MLAttention._naive.__qualname__ == "MLAttention._naive"           # patch undone
    assert any(k.endswith("wv_x.weight") for k in state)
    ids = torch.randint(0, 64, (2, 16))
    restore = ablation.patch(ablation.parse("nonope+vx"))
    try:
        ref = build(replace(c, **ablation.SCAFFOLD_FIELDS), seed=3)
        ref.train()
        want = logits(ref, ids)
    finally:
        restore()
    for frozen in (False, True):       # at init the gate is 0 either way: identical to the ablation
        m = build(replace(c, mla_nope_gate_frozen=frozen), seed=3)
        before = logits(m, ids)
        n = ablation.load_ablation_init(m, state)
        assert n == len(state)
        m.train()
        torch.testing.assert_close(logits(m, ids), want, atol=0, rtol=0)
        assert not torch.equal(before, want)                                     # the scaffold's own init differs
    own = build(c, seed=3)                                                       # only the value matrices / the rest
    vx, trunk = build(c, seed=3), build(c, seed=3)
    assert ablation.load_ablation_init(vx, state, "vx") == 2                      # one per layer
    assert ablation.load_ablation_init(trunk, state, "trunk") == len(state) - 2
    for k, v in own.state_dict().items():
        src = state.get(k.replace(".w_vx.weight", ".wv_x.weight"))
        if k.endswith("w_vx.weight"):
            assert torch.equal(vx.state_dict()[k], src) and torch.equal(trunk.state_dict()[k], v)
        elif src is not None:
            assert torch.equal(vx.state_dict()[k], v) and torch.equal(trunk.state_dict()[k], src)
    with pytest.raises(ValueError, match="part"):
        ablation.load_ablation_init(own, state, "keys")
    with pytest.raises(ValueError, match="vskip"):                               # no W_vx to copy wv_x into
        ablation.load_ablation_init(build(cfg(mla_nope_gate=True)), state)


def test_frozen_gate_with_ablation_init_trains_like_the_ablation(tmp_path):
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)
    c = cfg(ds.vocab_size, mla_nope_gate_frozen=True, **SCAFFOLD)
    val = ds.batch("val", 16, "cpu")

    def run(model, hold):
        tc = TrainConfig(max_steps=12, batch_size=8, lr=3e-3, eval_every=10**9, eval_iters=1, warmup_steps=2,
                         out_dir=str(tmp_path), mla_v_skip_hold=hold, mla_v_skip_decay=0)
        train(model, ds, tc, device="cpu", log=lambda *_: None)
        model.train()
        return logits(model, val[0])

    scaffold = build(c)
    ablation.load_ablation_init(scaffold, ablation.ablation_init(c, seed=0))
    got = run(scaffold, 10**6)                                                 # alpha = 1 throughout
    ds = MQARDataset(32, 4, n_keys=16, n_values=16, n_noise=4, seed=0)          # same batch order
    restore = ablation.patch(ablation.parse("nonope+vx"))
    try:
        want = run(build(replace(c, **ablation.SCAFFOLD_FIELDS)), 0)
    finally:
        restore()
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_variant_modifiers_and_train_flag():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    over = mod.parse_variant("mla32r32-nopegate-gatefreeze-vskip10000d0-uvramp-abinit")
    assert over["mla_nope_gate_frozen"] is True and over["_abinit"] == "all" and over["mla_uv_ramp"]
    assert mod.parse_variant("mla32r32-nopegate-vskip10000d0-abinitvx")["_abinit"] == "vx"
    assert mod.parse_variant("mla32r32-nopegate-vskip10000d0-abinittrunk")["_abinit"] == "trunk"
    with pytest.raises(Exception, match="at most one"):
        mod.parse_variant("mla32-nopegate-vskip5d5-abinitvx-abinittrunk")
    assert "_abinit" not in mod.parse_variant("mla32r32-nopegate-gatefreeze")
    with pytest.raises(Exception, match="nopegate"):
        mod.parse_variant("mla32-gatefreeze")
    with pytest.raises(Exception, match="vskip"):
        mod.parse_variant("mla32-nopegate-abinit")
    over = mod.parse_variant("mla8r4-nopegate-vskip5d5-abinit")
    over.pop("_warm", None), over.pop("_vskip")
    over.pop("_abinit")
    c = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, context_length=32, **over)
    m = mod.build_model(c, 1, abinit="all")
    want = ablation.ablation_init(c, 1)
    torch.testing.assert_close(m.state_dict()["blocks.0.attn.w_vx.weight"], want["blocks.0.attn.wv_x.weight"])
    assert "--mla-nope-gate-frozen" in (ROOT / "scripts" / "train.py").read_text()
