"""Value-path gradients and value norms at initialisation: GQA vs MLA vs the scaffolds (docs/advanced/mla-value-paths.md).

For every variant (names of scripts/recall_experiment.py, optionally "@<ablation>" of scripts/mla_recall_ablation.py,
e.g. "mla32r32@nonope") and seed, builds the MQAR model exactly as recall_experiment.py does (same init seed), then
reports per layer, averaged over --batches training batches (the same sequences for every variant):

    v_rel     ||dL/dW_v|| / ||W_v||   on the weights producing the values (GQA wv; MLA the W_uv rows of w_ukv)
    skip_rel  the same for the value skip W_vx (scaffolded MLA only)
    share     the value skip's energy share ||alpha W_vx x||² / (||W_uv c||² + ||alpha W_vx x||²)

    python scripts/value_path_probe.py --seeds 0 1 2 3 4 5 6 7 8 9 \
        --variants attention mla32r32 mla32r32@nonope mla32r32@nonope+vx mla32r32-nopegate-vskip1000d1000

A diagnostic at step 0 only: nothing is trained.
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset  # noqa: E402
from llm.value_probe import mean_value_grad_norms, value_path_norms  # noqa: E402
import mla_recall_ablation  # noqa: E402
from recall_experiment import parse_variant  # noqa: E402


def build(kind: str, seed: int, a):
    """(model, dataset) for one variant at init, as scripts/recall_experiment.py builds them."""
    task = dict(n_keys=a.n_keys, n_values=a.n_values, n_noise=a.n_noise)
    ds = MQARDataset(a.seq_len, a.pairs, seed=seed, **task)
    over = {k: v for k, v in parse_variant(kind).items() if not k.startswith("_")}
    cfg = ModelConfig(vocab_size=ds.vocab_size, d_model=a.d_model, n_layers=4, n_heads=a.d_model // 32,
                      n_kv_heads=1, context_length=a.seq_len, **over)
    torch.manual_seed(seed)
    return GPT(cfg), ds, task


def probe(spec: str, seed: int, a) -> dict[str, list[float]]:
    kind, _, ablation = spec.partition("@")
    restore = mla_recall_ablation.patch(mla_recall_ablation.parse(ablation)) if ablation else None
    try:
        model, ds, task = build(kind, seed, a)
        out = mean_value_grad_norms(model, ds, n_batches=a.batches, batch_size=a.batch_size, seed=seed)
        out["share"] = value_path_norms(model, a.seq_len, a.pairs, batch_size=a.batch_size, **task)["skip_share"]
    finally:
        if restore is not None:
            restore()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["attention", "mla32r32", "mla32r32@nonope",
                                                       "mla32r32-nopegate-vskip1000d1000"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--per-seed", action="store_true", help="also print the layer-mean v_rel / skip_rel / share per seed")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-keys", type=int, default=32)
    ap.add_argument("--n-values", type=int, default=32)
    ap.add_argument("--n-noise", type=int, default=8)
    a = ap.parse_args(argv)
    rows = {}
    for spec in a.variants:
        runs = [probe(spec, s, a) for s in a.seeds]
        if a.per_seed:
            for s, r in zip(a.seeds, runs):
                cells = " | ".join(f"{k} {statistics.mean(r[k]):.4f}" for k in ("v_rel", "skip_rel", "share") if k in r)
                print(f"  {spec} seed {s}: {cells}", flush=True)
        rows[spec] = {k: [statistics.mean(r[k][i] for r in runs) for i in range(len(runs[0][k]))] for k in runs[0]}
        cells = " | ".join(f"{k} " + " ".join(f"{v:.4f}" for v in vals) for k, vals in rows[spec].items()
                           if k in ("v_rel", "skip_rel", "share"))
        print(f"{spec:36s} | {cells}", flush=True)
    return rows


if __name__ == "__main__":
    main()
