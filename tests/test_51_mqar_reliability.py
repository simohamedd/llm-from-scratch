"""Seed reliability of MQAR runs: Wilson intervals, per-variant learn counts, and pinning the data / init seed
(llm/recall.py wilson_interval / seed_reliability, scripts/recall_experiment.py; docs/advanced/mqar-reliability.md)."""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.recall import seed_reliability, wilson_interval  # noqa: E402


def script():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def close(a, b, tol=1e-3):
    return abs(a - b) < tol


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(2, 5)                 # textbook values for 2 / 5
    assert close(lo, 0.1176) and close(hi, 0.7693)
    lo, hi = wilson_interval(0, 5)
    assert lo == 0.0 and close(hi, 0.4345)
    lo, hi = wilson_interval(5, 5)
    assert close(lo, 0.5655) and hi == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # more runs -> narrower interval around the same rate
    w5, w50 = wilson_interval(2, 5), wilson_interval(20, 50)
    assert w50[1] - w50[0] < w5[1] - w5[0] and w50[0] < 0.4 < w50[1]


def test_seed_reliability_counts_and_order():
    rows = [
        {"variant": "attention", "seed": 0, "len_x1": 1.0, "solved_step": 750},
        {"variant": "mla32", "seed": 0, "len_x1": 0.2, "solved_step": None},
        {"variant": "attention", "seed": 1, "len_x1": 0.21, "solved_step": None},
        {"variant": "attention", "seed": 3, "len_x1": 0.991, "solved_step": 1250},
        {"variant": "attention", "seed": 4, "len_x1": 0.95, "solved_step": 1000},
        {"variant": "mla32", "seed": 1, "len_x1": 0.9, "solved_step": None},   # >= threshold, no log
    ]
    out = seed_reliability(rows)
    assert list(out) == ["attention", "mla32"]
    a, m = out["attention"], out["mla32"]
    assert (a["runs"], a["learned"], a["failed_seeds"]) == (4, 3, [1])
    assert a["rate"] == 0.75 and a["median_solved_step"] == 1000
    assert (a["lo"], a["hi"]) == wilson_interval(3, 4)
    assert (m["runs"], m["learned"], m["failed_seeds"], m["median_solved_step"]) == (2, 1, [0], None)
    # threshold and key are parameters
    assert seed_reliability(rows, threshold=0.99)["attention"]["learned"] == 2
    assert seed_reliability([{"variant": "x", "seed": 0, "len_x1": 0.1, "pairs_x2": 0.95}],
                            key="pairs_x2")["x"]["learned"] == 1


def test_script_defaults_unchanged():
    mod = script()
    a = argparse.Namespace(steps=2000)
    assert mod.warmup_steps(a) == 100 and mod.run_seeds(a, 3) == (3, 3)
    a = argparse.Namespace(steps=300, warmup=None, data_seed=None, init_seed=None)
    assert mod.warmup_steps(a) == 30 and mod.run_seeds(a, 3) == (3, 3)
    a = argparse.Namespace(steps=300, warmup=500, data_seed=0, init_seed=None)
    assert mod.warmup_steps(a) == 500 and mod.run_seeds(a, 3) == (0, 3)
    a.data_seed, a.init_seed = None, 7
    assert mod.run_seeds(a, 3) == (3, 7)


def tiny_args(**kw):
    a = dict(seq_len=16, pairs=2, d_model=32, n_keys=8, n_values=8, n_noise=4, steps=4, batch_size=4, lr=1e-3,
             weight_decay=0.0, warmup=None, data_seed=None, init_seed=None, variants=["attention"], seeds=[1, 2],
             lengths=[1], more_pairs=[], distance_edges=[], probe=False, probe_every=0, prev_token=False)
    a.update(kw)
    return argparse.Namespace(**a)


def test_pinning_both_seeds_makes_runs_identical(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)          # the script writes its checkpoint under ./checkpoints
    mod = script()
    rows = mod.run_mqar(tiny_args(data_seed=0, init_seed=0))
    assert [(r["seed"], r["data_seed"], r["init_seed"]) for r in rows] == [(1, 0, 0), (2, 0, 0)]
    assert rows[0]["len_x1"] == rows[1]["len_x1"]
    assert "learns" in capsys.readouterr().out          # >1 seed -> reliability summary printed
    rows = mod.run_mqar(tiny_args(seeds=[1], init_seed=0))
    assert (rows[0]["data_seed"], rows[0]["init_seed"]) == (1, 0)
    assert "learns" not in capsys.readouterr().out


def test_script_has_the_flags():
    text = (ROOT / "scripts" / "recall_experiment.py").read_text()
    for flag in ("--warmup", "--data-seed", "--init-seed"):
        assert flag in text
