"""Recall + long-context evaluation: attention vs a 3:1 Gated DeltaNet hybrid vs all DeltaNet.

    # 1) multi-query associative recall (synthetic, no data needed)
    python scripts/recall_experiment.py mqar --steps 2000 --seeds 0 1

    # 2) next-token loss past the training length on Tiny Shakespeare
    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/recall_experiment.py lm --steps 400 --lengths 128 256 512

mqar: trains each variant (same seed, same batches) on MQAR at --seq-len with --pairs key-value
pairs, then reports exact-recall accuracy at 1×, 2×, 4× the training length (more noise between
pairs and queries, RoPE positions never seen) and with 2× / 4× more pairs in 2× / 4× longer
sequences (same density of pairs: memory capacity). Model: 4 layers, d_model 64, 2 heads of 32 dims (one DeltaNet state = 32 × 32).

lm: trains the nano preset on Tiny Shakespeare at context 128 and reports validation loss on
windows of every --lengths (plain RoPE, no scaling — see docs/advanced/rope-scaling.md for that).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import PRESETS, ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset, lm_loss_by_length, recall_accuracy  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

RATIOS = {"attention": 0, "hybrid": 3, "deltanet": 99, "kda-hybrid": 3, "kda": 99}
# "kda-*": the same stacks with Kimi Delta Attention's per-channel decay gate (llm/kda.py)
GATES = {"kda-hybrid": "channel", "kda": "channel"}


def fit(model, ds, a, seed, out):
    tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=seed, eval_every=10**9, eval_iters=1,
                     warmup_steps=min(100, a.steps // 10), weight_decay=a.weight_decay, out_dir=out)
    t0 = time.time()
    train(model, ds, tc, device="cpu", log=lambda *_: None)
    return time.time() - t0


def run_mqar(a):
    task = dict(n_keys=a.n_keys, n_values=a.n_values, n_noise=a.n_noise)
    rows = []
    for seed in a.seeds:
        for kind in a.variants:
            ds = MQARDataset(a.seq_len, a.pairs, seed=seed, **task)
            cfg = ModelConfig(vocab_size=ds.vocab_size, d_model=a.d_model, n_layers=4, n_heads=a.d_model // 32,
                              n_kv_heads=1, context_length=a.seq_len, deltanet_ratio=RATIOS[kind],
                              deltanet_gate=GATES.get(kind, "head"))
            torch.manual_seed(seed)
            model = GPT(cfg)
            secs = fit(model, ds, a, seed, "checkpoints/recall_experiment")
            row = {"variant": kind, "seed": seed, "params": model.num_params(), "secs": secs}
            for m in a.lengths:
                row[f"len_x{m}"] = recall_accuracy(model, a.seq_len * m, a.pairs, **task)
            for m in a.more_pairs:
                row[f"pairs_x{m}"] = recall_accuracy(model, a.seq_len * m, a.pairs * m, **task)
            rows.append(row)
            cells = " | ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith(("len_", "pairs_")))
            print(f"seed {seed} | {kind:9s} | params {row['params']:,} | {cells} | {secs:.0f}s", flush=True)
    return rows


def run_lm(a):
    tok = BPETokenizer.load(a.tokenizer)
    cfg0 = PRESETS["nano"]
    ds = TokenDataset.from_text_file(a.data, tok, cfg0.context_length)
    rows = []
    for seed in a.seeds:
        for kind in a.variants:
            cfg = ModelConfig(**{**cfg0.to_dict(), "vocab_size": tok.vocab_size, "deltanet_ratio": RATIOS[kind],
                               "deltanet_gate": GATES.get(kind, "head")})
            torch.manual_seed(seed)
            model = GPT(cfg)
            secs = fit(model, ds, a, seed, "checkpoints/recall_experiment")
            losses = lm_loss_by_length(model, ds.splits["val"], a.lengths, n_windows=a.windows)
            rows.append({"variant": kind, "seed": seed, "secs": secs, **{f"loss_{n}": v for n, v in losses.items()}})
            cells = " | ".join(f"@{n} {v:.3f}" for n, v in losses.items())
            print(f"seed {seed} | {kind:9s} | {cells} | {secs:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mqar", "lm"])
    ap.add_argument("--variants", nargs="+", default=["attention", "hybrid", "deltanet"], choices=list(RATIOS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=None, help="default: 2000 (mqar) / 400 (lm)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 (mqar: 3e-3 stalls attention before it forms an induction head) / 3e-3 (lm)")
    ap.add_argument("--weight-decay", type=float, default=None, help="default: 0 (mqar) / 0.1 (lm)")
    # mqar
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-keys", type=int, default=32)
    ap.add_argument("--n-values", type=int, default=32)
    ap.add_argument("--n-noise", type=int, default=8)
    ap.add_argument("--more-pairs", type=int, nargs="+", default=[2, 4], help="also test this many × more pairs (in a this many × longer sequence)")
    # both: mqar = multiples of --seq-len, lm = absolute lengths
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="default: 1 2 4 8 (mqar) / 128 256 512 (lm)")
    # lm
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--json", default=None, help="also write the results here")
    a = ap.parse_args()
    mqar = a.task == "mqar"
    a.steps = a.steps or (2000 if mqar else 400)
    a.lr = a.lr or (1e-3 if mqar else 3e-3)
    a.weight_decay = a.weight_decay if a.weight_decay is not None else (0.0 if mqar else 0.1)
    a.lengths = a.lengths or ([1, 2, 4, 8] if mqar else [128, 256, 512])
    rows = run_mqar(a) if mqar else run_lm(a)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
