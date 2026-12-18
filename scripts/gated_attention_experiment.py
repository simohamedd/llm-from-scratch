"""Gated attention experiment: train the same nano model with and without the attention output gate.

    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/gated_attention_experiment.py --steps 400 --seeds 0 1

For each variant ("" = plain attention, "headwise", "elementwise") and seed it trains a fresh model
with identical data order and reports: final validation loss (fixed random windows), the
attention-sink share (mean attention weight on the first token, averaged over layers), the
largest residual-stream activation, the mean gate value, parameter count and wall time.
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
from llm.gated_attention import attention_sink_share, max_activation, mean_gate  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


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
    ap.add_argument("--variants", nargs="+", default=["", "headwise", "elementwise"])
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
            cfg = type(cfg0)(**{**cfg0.to_dict(), "vocab_size": tok.vocab_size, "attn_gate": kind})
            torch.manual_seed(seed)
            model = GPT(cfg)
            tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=seed, eval_every=10**9,
                             warmup_steps=min(100, a.steps // 10), out_dir="checkpoints/gated_experiment")
            t0 = time.time()
            train(model, ds, tc, device="cpu", log=lambda *_: None)
            secs = time.time() - t0
            loss = val_loss(model, vx, vy)
            sinks = attention_sink_share(model, vx[:16])
            row = {"variant": kind or "none", "seed": seed, "params": model.num_params(), "val_loss": loss,
                   "ppl": math.exp(loss), "sink": sum(sinks) / len(sinks), "sink_per_layer": sinks,
                   "max_act": max_activation(model, vx[:16]), "mean_gate": mean_gate(model), "secs": secs}
            rows.append(row)
            print(f"seed {seed} | {row['variant']:11s} | params {row['params']:,} | val {loss:.4f} | "
                  f"sink {row['sink']:.3f} ({' '.join(f'{s:.2f}' for s in sinks)}) | max act {row['max_act']:.1f} | "
                  f"gate {row['mean_gate']:.3f} | {secs:.0f}s", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
