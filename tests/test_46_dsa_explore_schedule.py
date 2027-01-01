"""DSA exploration schedule + the stored-pair probe (docs/advanced/dsa-explore-schedule.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import llm.sparse_attention as sa  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset, answer_positions, mqar_batch, query_distances, stored_pair_probe  # noqa: E402
from llm.sparse_attention import explore_at, indexer_masks, indexers, selection_recall, set_explore  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

TASK = dict(n_keys=16, n_values=16, n_noise=4)


def dsa_model(vocab=64, ctx=32, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=ctx, **kw))


def test_explore_at_decays_linearly_to_zero():
    assert [explore_at(s, 32, 500) for s in (0, 125, 250, 499, 500, 2000)] == [32, 24, 16, 0, 0, 0]
    assert explore_at(1000, 16, 0) == 16                                  # no anneal = constant
    assert explore_at(0, 0, 100) == 0
    m = set_explore(dsa_model(dsa_topk=4, dsa_explore=6), 2)
    assert [ix.explore for ix in indexers(m)] == [2, 2]
    assert m.cfg.dsa_explore == 6                                          # the config keeps the start value


def test_trainer_anneals_exploration_and_refuses_without_it(tmp_path, monkeypatch):
    ds = MQARDataset(32, 4, seed=0, **TASK)
    m = dsa_model(vocab=ds.vocab_size, dsa_topk=4, dsa_explore=8)
    seen = []
    real = sa.set_explore
    monkeypatch.setattr(sa, "set_explore", lambda model, n: (seen.append(n), real(model, n))[1])
    tc = TrainConfig(max_steps=6, batch_size=2, eval_every=10**9, eval_iters=1, warmup_steps=1,
                     out_dir=str(tmp_path), dsa_explore_anneal=4)
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    assert seen == [8, 6, 4, 2, 0, 0, 0]                                   # steps 0..6
    assert all(ix.explore == 0 for ix in indexers(m))
    for kw in ({"dsa_topk": 4}, {}):                                       # nothing to anneal
        with pytest.raises(ValueError):
            train(dsa_model(vocab=ds.vocab_size, **kw), ds, tc, device="cpu", log=lambda *_: None)


def test_answer_positions_point_at_the_stored_value():
    g = torch.Generator().manual_seed(0)
    x, y = mqar_batch(4, 48, 4, generator=g, **TASK)
    ans = answer_positions(x, y)
    q = y != -100
    assert ans.any(-1).equal(q)                                            # every query has an answer, nothing else
    b, t, p = ans.nonzero(as_tuple=True)
    assert (p < t).all() and x[b, p].equal(y[b, t])                       # earlier, and holds the right value
    assert x[b, p - 1].equal(x[b, t])                                      # right after a copy of the query key
    d = query_distances(x, y, 4)
    bq, tq = q.nonzero(as_tuple=True)
    assert ans[bq, tq, tq - d[bq, tq] + 1].all()                           # the stored pair is always one of them


def test_indexer_masks_are_the_eval_selection():
    m = dsa_model(dsa_topk=5, dsa_explore=3).eval()
    x = torch.randint(0, 64, (2, 20))
    sels = indexer_masks(m, x)
    assert len(sels) == 2
    causal = torch.ones(20, 20, dtype=torch.bool).tril()
    for s in sels:
        assert not (s & ~causal).any()
        assert s.sum(-1).equal(torch.clamp(torch.arange(1, 21), max=5).expand(2, 20))   # no exploration in eval
    assert m.training is False


def test_stored_pair_probe_bounds_and_full_selection():
    ds = MQARDataset(32, 4, seed=0, **TASK)
    m = dsa_model(vocab=ds.vocab_size, dsa_topk=4)
    out = stored_pair_probe(m, 32, 4, n_batches=1, batch_size=4, **TASK)
    assert set(out) == {"hit", "dense_mass", "kept_mass"}
    assert all(len(v) == 2 and all(0.0 <= a <= 1.0 + 1e-6 for a in v) for v in out.values())
    x, _ = mqar_batch(4, 32, 4, generator=torch.Generator().manual_seed(123), **TASK)
    assert out["kept_mass"] == pytest.approx(selection_recall(m, x)["indexer"])
    full = dsa_model(vocab=ds.vocab_size, dsa_topk=64)                      # k >= length: every key is picked
    out = stored_pair_probe(full, 32, 4, n_batches=1, batch_size=4, **TASK)
    assert out["hit"] == [1.0, 1.0]                                        # (kept_mass is nan: no query has > k keys)
    assert m.training                                                       # probe restores the mode


def test_variant_names_with_anneal():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_variant("dsa16-explore32-anneal500") == {"dsa_topk": 16, "_warm": 0, "dsa_explore": 32,
                                                              "_anneal": 500}
    assert mod.parse_variant("dsa8-warm100-explore4-anneal50-klall") == {
        "dsa_topk": 8, "_warm": 100, "dsa_explore": 4, "_anneal": 50, "dsa_kl_target": "all"}
    assert "_anneal" not in mod.parse_variant("dsa16-explore16")
    with pytest.raises(Exception):
        mod.parse_variant("dsa16-anneal500")                                # nothing to anneal
