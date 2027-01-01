"""MLA vs GQA over seeds: Fisher exact test, per-parameter lr multipliers, the '-latentlr<M>' MLA modifier
(llm/recall.py fisher_exact, llm/model.py configure_optimizer(lr_mults=...), llm/trainer.py TrainConfig.lr_mults,
scripts/recall_experiment.py; docs/advanced/mla-vs-gqa-seeds.md)."""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset, fisher_exact, seed_reliability  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def script():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def brute_fisher(k1, n1, k2, n2):
    """Enumerate every table with the observed margins, sum those no more likely than the observed one."""
    K, N = k1 + k2, n1 + n2

    def prob(x):
        return math.comb(K, x) * math.comb(N - K, n1 - x) / math.comb(N, n1)
    obs = prob(k1)
    return sum(prob(x) for x in range(0, n1 + 1) if 0 <= K - x <= n2 and prob(x) <= obs + 1e-12)


def test_fisher_exact_known_values_and_symmetry():
    assert abs(fisher_exact(10, 10, 0, 10) - 1.0825e-05) < 1e-8     # scipy.stats.fisher_exact
    assert abs(fisher_exact(10, 10, 6, 10) - 0.08669) < 1e-4
    assert abs(fisher_exact(5, 5, 2, 5) - 1 / 6) < 1e-9
    assert abs(fisher_exact(2, 5, 0, 5) - 0.4444) < 1e-4             # part 2a's GQA 2/5 vs MLA 0/5
    assert fisher_exact(3, 3, 3, 3) == 1.0 and fisher_exact(0, 4, 0, 7) == 1.0
    for k1, n1, k2, n2 in [(7, 10, 2, 10), (1, 6, 5, 9), (0, 10, 4, 10), (9, 10, 9, 10), (3, 8, 8, 8)]:
        p = fisher_exact(k1, n1, k2, n2)
        assert 0 < p <= 1 and abs(p - brute_fisher(k1, n1, k2, n2)) < 1e-12
        assert abs(p - fisher_exact(k2, n2, k1, n1)) < 1e-12          # swapping the variants
        assert abs(p - fisher_exact(n1 - k1, n1, n2 - k2, n2)) < 1e-12  # swapping learned / failed
    # with 10 seeds each and GQA at 10 / 10, MLA needs 5 or fewer successes for p < .05
    assert fisher_exact(10, 10, 5, 10) < 0.05 < fisher_exact(10, 10, 6, 10)
    with pytest.raises(ValueError):
        fisher_exact(6, 5, 0, 5)


def mla_cfg(**kw):
    return ModelConfig(vocab_size=40, d_model=32, n_layers=2, n_heads=1, n_kv_heads=1, context_length=16,
                       mla_kv_rank=16, mla_rope_dim=16, **kw)


def test_configure_optimizer_default_groups_unchanged():
    torch.manual_seed(0)
    model = GPT(mla_cfg())
    for opt in (model.configure_optimizer(1e-3, 0.1), model.configure_optimizer(1e-3, 0.1, lr_mults={})):
        assert len(opt.param_groups) == 2 and all("lr_mult" not in g for g in opt.param_groups)
        assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]


def test_lr_mults_groups_cover_every_parameter_once():
    torch.manual_seed(0)
    model = GPT(mla_cfg())
    opt = model.configure_optimizer(1e-3, 0.1, lr_mults={"w_dkv": 3.0, "w_ukv": 3.0})
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in model.parameters()) and len(set(seen)) == len(seen)
    latent = {id(p) for n, p in model.named_parameters() if "w_dkv" in n or "w_ukv" in n}
    assert len(latent) == 4                                           # 2 layers × (w_dkv, w_ukv)
    for g in opt.param_groups:
        ids = {id(p) for p in g["params"]}
        assert (g["lr_mult"] == 3.0) == bool(ids & latent) and (ids <= latent or not ids & latent)
        assert g["weight_decay"] == (0.1 if all(p.dim() >= 2 for p in g["params"]) else 0.0)
    with pytest.raises(ValueError, match="match no parameter"):
        model.configure_optimizer(1e-3, lr_mults={"w_nope": 2.0})
    with pytest.raises(ValueError, match="adamw"):
        model.configure_optimizer(1e-3, optimizer="muon", lr_mults={"w_dkv": 2.0})


def run(lr_mults, steps=3, lr=1e-3):
    ds = MQARDataset(16, 2, n_keys=8, n_values=8, n_noise=4, seed=0)
    cfg = mla_cfg()
    cfg.vocab_size = ds.vocab_size
    torch.manual_seed(0)
    model = GPT(cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tc = TrainConfig(max_steps=steps, batch_size=4, lr=lr, warmup_steps=0, weight_decay=0.0, eval_every=10**9,
                     eval_iters=1, out_dir=str(ROOT / "checkpoints" / "test_52"), lr_mults=lr_mults)
    train(model, ds, tc, device="cpu", log=lambda *_: None)
    return before, dict(model.named_parameters())


def test_trainer_applies_lr_mult():
    # one Adam step moves each weight by ~lr (bias-corrected, sign-like), so a 4x multiplier moves the
    # latent projections ~4x further on the first step, and the other weights exactly as without it
    b0, plain = run(None, steps=1)
    b1, fast = run({"w_dkv": 4.0, "w_ukv": 4.0}, steps=1)
    for n in plain:
        d0, d1 = (plain[n] - b0[n]).abs().mean(), (fast[n] - b1[n]).abs().mean()
        if "w_dkv" in n or "w_ukv" in n:
            assert 3.5 < (d1 / d0).item() < 4.5, n
        else:
            assert torch.equal(plain[n], fast[n]), n
    # lr_mults=None and {name: 1.0} train identically
    _, same = run({"w_dkv": 1.0}, steps=3)
    _, ref = run(None, steps=3)
    assert all(torch.equal(same[n], ref[n]) for n in ref)


def test_latentlr_variant_and_reliability_summary(capsys):
    mod = script()
    over = mod.parse_variant("mla32r32-latentlr3")
    assert over["_lr_mults"] == {"w_dkv": 3.0, "w_ukv": 3.0} and over["mla_kv_rank"] == 32
    over = mod.parse_variant("mla32-split-latentlr2.5-dsa16")
    assert over["mla_split_kv"] and over["_lr_mults"]["w_ukv"] == 2.5 and over["dsa_topk"] == 16
    assert "_lr_mults" not in mod.parse_variant("mla32r32") and "_lr_mults" not in mod.parse_variant("attention")
    with pytest.raises(argparse.ArgumentTypeError):
        mod.parse_variant("mla32-latentlr3-latentlr2")
    rows = [{"variant": "attention", "seed": s, "len_x1": 1.0} for s in range(10)] + \
           [{"variant": "mla32r32", "seed": s, "len_x1": 0.2} for s in range(10)]
    mod.print_reliability(rows)
    out = capsys.readouterr().out
    assert "learns 10/10" in out and "learns 0/10" in out and "Fisher p vs attention 1.1e-05" in out
    assert out.count("Fisher") == 1                                  # not printed for the first variant
    assert seed_reliability(rows)["mla32r32"]["learned"] == 0


def test_latentlr_mqar_run_end_to_end(tmp_path):
    mod = script()
    a = argparse.Namespace(seeds=[0], variants=["mla32r32-latentlr3"], steps=4, batch_size=4, lr=1e-3, warmup=None,
                           weight_decay=0.0, seq_len=16, pairs=2, d_model=32, n_keys=8, n_values=8, n_noise=4,
                           data_seed=None, init_seed=None, more_pairs=[], distance_edges=[], probe=False,
                           probe_every=0, prev_token=False, lengths=[1])
    rows = mod.run_mqar(a)
    assert len(rows) == 1 and 0.0 <= rows[0]["len_x1"] <= 1.0
