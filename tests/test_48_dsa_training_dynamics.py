"""DSA training dynamics: probes logged during training (docs/advanced/dsa-training-dynamics.md)."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import (MQARDataset, ProbeLogger, answer_mass, first_step, mqar_batch,  # noqa: E402
                        query_distances, selection_layout, stored_pair_probe)
from llm.sparse_attention import indexer_masks  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

TASK = dict(n_keys=16, n_values=16, n_noise=4)


def model(vocab, ctx=32, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=ctx, **kw))


def tc(tmp_path, steps=6, **kw):
    return TrainConfig(max_steps=steps, batch_size=2, eval_every=10**9, eval_iters=1, warmup_steps=1,
                       out_dir=str(tmp_path), **kw)


def test_on_step_sees_every_step_before_its_update(tmp_path):
    ds = MQARDataset(32, 4, seed=0, **TASK)
    m = model(ds.vocab_size)
    calls = []
    train(m, ds, tc(tmp_path), device="cpu", log=lambda *_: None,
          on_step=lambda step, mod: calls.append((step, mod is m, mod.tok_emb.weight.sum().item())))
    assert [c[0] for c in calls] == list(range(7)) and all(c[1] for c in calls)
    assert calls[0][2] != calls[1][2]                                    # weights changed between calls


def test_logging_does_not_change_the_training_run(tmp_path):
    """Exploration draws random keys from the global RNG: the probes must not shift it."""
    ds_kw = dict(seq_len=32, n_pairs=4, seed=0, **TASK)
    runs = []
    for use_logger in (False, True):
        ds = MQARDataset(**ds_kw)
        m = model(ds.vocab_size, dsa_topk=4, dsa_explore=4)
        logger = ProbeLogger(32, 4, every=2, batch_size=4, **TASK) if use_logger else None
        train(m, ds, tc(tmp_path, dsa_explore_anneal=4), device="cpu", log=lambda *_: None, on_step=logger)
        runs.append(m.state_dict())
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in runs[0])


def test_probe_logger_rows(tmp_path):
    ds = MQARDataset(32, 4, seed=0, **TASK)
    m = model(ds.vocab_size, dsa_topk=4, dsa_explore=8)
    lines = []
    logger = ProbeLogger(32, 4, every=2, batch_size=4, log=lines.append, **TASK)
    train(m, ds, tc(tmp_path, dsa_explore_anneal=4), device="cpu", log=lambda *_: None, on_step=logger)
    h = logger.history
    assert [r["step"] for r in h] == [0, 2, 4, 6] and len(lines) == 4
    assert [r["explore"] for r in h] == [8, 4, 0, 0]                     # follows the anneal
    for r in h:
        assert 0 <= r["accuracy"] <= 1
        for k in ("dense_mass", "hit", "kept_mass", "pairs_share", "local_share", "stored_hit"):
            assert len(r[k]) == 2 and all(0 <= v <= 1 + 1e-6 for v in r[k])
    dense = ProbeLogger(32, 4, every=3, batch_size=4, **TASK)          # a plain model: no indexer numbers
    train(model(ds.vocab_size), ds, tc(tmp_path), device="cpu", log=lambda *_: None, on_step=dense)
    assert [r["step"] for r in dense.history] == [0, 3, 6]
    assert set(dense.history[0]) == {"step", "explore", "accuracy", "dense_mass"}


def test_answer_mass_matches_the_stored_pair_probe():
    vocab = 4 + 16 + 16
    m = model(vocab, dsa_topk=4)
    kw = dict(n_batches=2, batch_size=4, **TASK)
    assert answer_mass(m, 32, 4, **kw) == stored_pair_probe(m, 32, 4, **kw)["dense_mass"]
    assert len(answer_mass(model(vocab), 32, 4, **kw)) == 2              # dense layers too


def test_selection_layout_by_hand():
    vocab, T, n = 4 + 16 + 16, 32, 4
    m = model(vocab, dsa_topk=4)
    out = selection_layout(m, T, n, n_batches=1, batch_size=4, **TASK)
    g = torch.Generator().manual_seed(123)                               # the probe's sequences
    x, y = mqar_batch(4, T, n, generator=g, **TASK)
    sel, q = indexer_masks(m, x)[0], y != -100
    b, t = q.nonzero(as_tuple=True)
    s = sel[b, t].float()                                                # (Q, T) picked keys per query
    p = torch.arange(T)
    assert abs(out["pairs_share"][0] - (s[:, :2 * n].sum(-1) / 4).mean().item()) < 1e-6
    local = ((p[None] > t[:, None] - 4) & (p[None] <= t[:, None])).float()
    assert abs(out["local_share"][0] - ((s * local).sum(-1) / 4).mean().item()) < 1e-6
    stored = t - query_distances(x, y, n)[b, t] + 1
    assert x[b, stored].equal(y[b, t])                                   # really the stored value
    assert abs(out["stored_hit"][0] - s[torch.arange(len(b)), stored].mean().item()) < 1e-6
    full = selection_layout(model(vocab, dsa_topk=T), T, n, n_batches=1, batch_size=4, **TASK)
    assert full["stored_hit"] == [1.0, 1.0] and full["local_share"] == [1.0, 1.0]   # k ≥ T: every key


def test_first_step():
    h = [{"step": 0, "accuracy": .1, "dense_mass": [.1, .2]}, {"step": 100, "accuracy": .5, "dense_mass": [.1, .6]},
         {"step": 200, "accuracy": .95, "dense_mass": [.7, .9]}]
    assert first_step(h, "accuracy", .9) == 200
    assert first_step(h, "dense_mass", .5) == 100 and first_step(h, "dense_mass", .5, layer=0) == 200
    assert first_step(h, "accuracy", .99) is None


def test_script_has_the_probe_every_flag():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "--probe-every" in Path(spec.origin).read_text() and hasattr(mod, "ProbeLogger")
