"""Gated DeltaNet experiment: all attention vs a 3:1 hybrid (Qwen3-Next) vs all Gated DeltaNet.

    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/deltanet_experiment.py --steps 400 --seeds 0 1

Variants are names → deltanet_ratio: "attention" (0), "hybrid" (3: layers 0-2 DeltaNet, layer 3
attention in the 4-layer nano model), "deltanet" (99: every layer DeltaNet), and "attention-wide" (all attention with a wider FFN, about
as many parameters as the hybrid — opt in with --variants), and "kda-hybrid" / "kda" (the same stacks with
Kimi Delta Attention's per-channel decay gate, llm/kda.py — opt in with --variants; "kda-2l" = all KDA with the
two-level 64-token chunk kernel; "kda-sig" / "kda-lrsig" = all KDA with a full-rank / Kimi Linear low-rank
sigmoid output gate instead of SiLU; "kda-lrsig-b3" = the low-rank gate with its bias initialised at −3). For each variant and
seed it trains a fresh model with identical data order and reports: final validation loss (fixed
random windows), parameter count, wall time, and the inference memory of the cache (KV cache +
recurrent state) at the training context and at 32k tokens.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import PRESETS  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.gated_deltanet import state_bytes  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

RATIOS = {"attention": 0, "hybrid": 3, "deltanet": 99, "attention-wide": 0, "kda-hybrid": 3, "kda": 99,
          "kda-2l": 99, "kda-sig": 99, "kda-lrsig": 99,
          "kda-lrsig-b3": 99}
# a parameter-matched control: the DeltaNet layers are bigger than attention layers (+13 % params for
# the hybrid), so "attention-wide" widens the SwiGLU instead (hidden 352 → 416, ≈ the hybrid's size)
OVERRIDES = {"attention-wide": {"ffn_mult": 3.25},
             # Kimi Delta Attention: same stacks, per-channel decay gate (llm/kda.py, opt in with --variants)
             "kda-hybrid": {"deltanet_gate": "channel"}, "kda": {"deltanet_gate": "channel"},
             # the same all-KDA stack with the two-level 64-token chunk kernel (same math, different speed)
             "kda-2l": {"deltanet_gate": "channel", "kda_chunk": "two_level"},
             # KDA output gate: full-rank sigmoid, and Kimi Linear's low-rank sigmoid (llm/kda.py)
             "kda-sig": {"deltanet_gate": "channel", "kda_out_gate": "sigmoid"},
             "kda-lrsig": {"deltanet_gate": "channel", "kda_out_gate": "lowrank_sigmoid"},
             "kda-lrsig-b3": {"deltanet_gate": "channel", "kda_out_gate": "lowrank_sigmoid", "kda_out_gate_bias": -3.0}}


@torch.no_grad()
def val_loss(model, x, y, batch_size=16):
    model.eval()
    total = sum(model(x[i:i + batch_size], y[i:i + batch_size])[1].item() * len(x[i:i + batch_size])
                for i in range(0, len(x), batch_size))
    return total / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--preset", default="nano", choices=list(PRESETS))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["attention", "hybrid", "deltanet"], choices=list(RATIOS))
    ap.add_argument("--json", default=None, help="also write the results here")
    a = ap.parse_args()

    tok = BPETokenizer.load(a.tokenizer)
    cfg0 = PRESETS[a.preset]
    ds = TokenDataset.from_text_file(a.data, tok, cfg0.context_length)
    g = torch.Generator().manual_seed(1234)                  # fixed evaluation windows for every run
    val = ds.splits["val"]
    ix = torch.randint(len(val) - cfg0.context_length - 1, (128,), generator=g)
    vx = torch.stack([val[i:i + cfg0.context_length] for i in ix])
    vy = torch.stack([val[i + 1:i + 1 + cfg0.context_length] for i in ix])

    rows = []
    for seed in a.seeds:
        for kind in a.variants:
            cfg = type(cfg0)(**{**cfg0.to_dict(), "vocab_size": tok.vocab_size, "deltanet_ratio": RATIOS[kind],
                                **OVERRIDES.get(kind, {})})
            torch.manual_seed(seed)
            model = GPT(cfg)
            tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=seed, eval_every=10**9,
                             warmup_steps=min(100, a.steps // 10), out_dir="checkpoints/deltanet_experiment")
            t0 = time.time()
            train(model, ds, tc, device="cpu", log=lambda *_: None)
            secs = time.time() - t0
            loss = val_loss(model, vx, vy)
            mem_ctx = state_bytes(model, cfg.context_length)["total"]
            mem_32k = state_bytes(model, 32768)["total"]
            row = {"variant": kind, "seed": seed, "deltanet_ratio": cfg.deltanet_ratio, "params": model.num_params(),
                   "val_loss": loss, "ppl": math.exp(loss), "secs": secs,
                   "cache_bytes_ctx": mem_ctx, "cache_bytes_32k": mem_32k}
            rows.append(row)
            print(f"seed {seed} | {kind:10s} | params {row['params']:,} | val {loss:.4f} | "
                  f"cache @{cfg.context_length} {mem_ctx / 1024:.0f} KiB, @32k {mem_32k / 1024:.0f} KiB | {secs:.0f}s",
                  flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
