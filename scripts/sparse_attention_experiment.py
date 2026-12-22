"""DeepSeek Sparse Attention experiment: dense attention vs top-k attention picked by a lightning indexer.

    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/sparse_attention_experiment.py --steps 400 --seeds 0 1

Variants (name = "dense", or "k<K>" / "k<K>-warm<N>"):
  dense          the plain model
  k32            dsa_topk=32, sparse from step 0 (indexer starts random, learns by KL as it goes)
  k32-warm100    dsa_topk=32, first 100 steps dense while the indexer learns, then sparse (DeepSeek's recipe)
  window32       control: a sliding window of the 32 most recent keys (same number of keys, no indexer)

--mla D_C runs every variant on Multi-head Latent Attention with a D_C-dim cached latent
(DeepSeek-V3.2's pairing: the indexer picks which cached latents the absorbed attention reads;
docs/advanced/dsa-mla.md). --mla-rope-dim sets the decoupled RoPE dims (default 16).

For each variant and seed it trains a fresh model with identical initial trunk weights and data order,
then reports: validation loss (fixed random windows) with the selection on, the same model's loss
with the selection switched off (dense), and for the sparse models how much of the dense attention
mass the top-k keeps — picked by the indexer, by recency (a sliding window of k) or at random.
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
from llm.model import GPT  # noqa: E402
from llm.sparse_attention import selection_recall, set_sparse  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


@torch.no_grad()
def val_loss(model, x, y, batch_size=16):
    model.eval()
    total = sum(model(x[i:i + batch_size], y[i:i + batch_size])[1].item() * len(x[i:i + batch_size])
                for i in range(0, len(x), batch_size))
    return total / len(x)


def parse(kind: str) -> tuple[int, int, int]:
    """'dense' -> (0, 0, 0); 'k32' -> (32, 0, 0); 'k32-warm100' -> (32, 100, 0); 'window32' -> (0, 0, 32)."""
    if kind == "dense":
        return 0, 0, 0
    if kind.startswith("window"):
        return 0, 0, int(kind[6:])
    parts = kind.split("-")
    k = int(parts[0][1:])
    warm = int(parts[1][4:]) if len(parts) > 1 else 0
    return k, warm, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--preset", default="nano", choices=list(PRESETS))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["dense", "k32", "k32-warm100", "k16-warm100"])
    ap.add_argument("--index-heads", type=int, default=4)
    ap.add_argument("--mla", type=int, default=0, help="MLA latent size d_c for every variant (0 = GQA attention)")
    ap.add_argument("--mla-rope-dim", type=int, default=16)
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
            k, warm, window = parse(kind)
            cfg = type(cfg0)(**{**cfg0.to_dict(), "vocab_size": tok.vocab_size, "dsa_topk": k,
                                "dsa_index_heads": a.index_heads, "sliding_window": window,
                                "mla_kv_rank": a.mla, "mla_rope_dim": a.mla_rope_dim})
            torch.manual_seed(seed)
            model = GPT(cfg)
            tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=seed, eval_every=10**9,
                             warmup_steps=min(100, a.steps // 10), out_dir="checkpoints/dsa_experiment",
                             dsa_dense_steps=warm)
            t0 = time.time()
            train(model, ds, tc, device="cpu", log=lambda *_: None)
            secs = time.time() - t0
            loss = val_loss(model, vx, vy)
            row = {"variant": kind, "seed": seed, "topk": k, "dense_steps": warm, "params": model.num_params(),
                   "val_loss": loss, "ppl": math.exp(loss), "seconds": secs}
            if k > 0:
                set_sparse(model, False)
                row["val_loss_dense_eval"] = val_loss(model, vx, vy)
                set_sparse(model, True)
                rec = selection_recall(model, vx[:16])
                row.update({f"recall_{n}": sum(v) / len(v) for n, v in rec.items()})
                row["recall_indexer_per_layer"] = rec["indexer"]
            rows.append(row)
            extra = (f" | dense-eval {row['val_loss_dense_eval']:.4f} | recall indexer {row['recall_indexer']:.3f} "
                     f"recent {row['recall_recent']:.3f} random {row['recall_random']:.3f}") if k > 0 else ""
            print(f"seed {seed} {kind:>12s} | val {loss:.4f} | {model.num_params():,} params | {secs:.0f}s{extra}",
                  flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
