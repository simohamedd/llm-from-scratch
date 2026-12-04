"""LoRA on an fp32 base vs QLoRA on int8 / int4 / NF4 (± double quantization) bases.

    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/train.py --preset nano --steps 400
    python scripts/qlora_experiment.py --ckpt checkpoints/best.pt --steps 200

Every arm starts from the same checkpoint, sees the same training batches (continued pre-training
on the train split, LoRA r=8 on all linear layers) and is scored on the same fixed validation
windows: the quantized base before training, after training, and after merging the adapters
(into fp32, and re-quantized with the same scheme).
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.data import TokenDataset  # noqa: E402
from llm.lora import apply_lora, merge_lora  # noqa: E402
from llm.qlora import ALL_LINEAR, apply_qlora, memory_report, merge_qlora  # noqa: E402
from llm.quantize import bits_per_weight  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import load_checkpoint  # noqa: E402


@torch.no_grad()
def val_loss(model, x, y, batch_size=16):
    model.eval()
    total = sum(model(x[i:i + batch_size], y[i:i + batch_size])[1].item() * len(x[i:i + batch_size])
                for i in range(0, len(x), batch_size))
    return total / len(x)


def train_adapters(model, ds, steps, batch_size, lr, seed):
    torch.manual_seed(seed)                              # identical batches for every arm
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    for _ in range(steps):
        x, y = ds.batch("train", batch_size)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (time.perf_counter() - t0) / steps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    base = load_checkpoint(a.ckpt).eval()
    n = base.cfg.context_length
    ds = TokenDataset.from_text_file(a.data, BPETokenizer.load(a.tokenizer), n)
    ids = ds.splits["val"]
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(len(ids) - n - 1, (a.windows,), generator=g)
    x = torch.stack([ids[s:s + n] for s in starts])
    y = torch.stack([ids[s + 1:s + 1 + n] for s in starts])
    print(f"fp32 base val loss: {val_loss(base, x, y):.4f}")

    bs = a.block_size
    arms = [
        ("LoRA, fp32 base", None, False),
        ("QLoRA, int8 base", "int8", False),
        (f"QLoRA, int4 Q4_0 g={bs}", "int4", False),
        (f"QLoRA, NF4 b={bs}", "nf4", False),
        (f"QLoRA, NF4 b={bs} + double quant", "nf4", True),
    ]
    print("| arm | base bits / weight | frozen MB | trainable MB | val before | val after LoRA | "
          "merged fp32 | merged + re-quantized | ms / step |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, quant, dq in arms:
        m = copy.deepcopy(base)
        if quant is None:
            apply_lora(m, targets=ALL_LINEAR, r=a.rank, alpha=2 * a.rank)
            bpw = 32.0
        else:
            apply_qlora(m, quant=quant, r=a.rank, alpha=2 * a.rank, block_size=bs, double_quant=dq)
            bpw = bits_per_weight(m)
        mem = memory_report(m)
        before = val_loss(m, x, y)
        ms = train_adapters(m, ds, a.steps, a.batch_size, a.lr, a.seed)
        after = val_loss(m, x, y)
        merged = copy.deepcopy(m)
        if quant is None:
            merge_lora(merged)
            requant = "—"
        else:
            merge_qlora(merged)
            rq = merge_qlora(copy.deepcopy(m), requantize=quant, block_size=bs, double_quant=dq)
            requant = f"{val_loss(rq, x, y):.4f}"
        print(f"| {name} | {bpw:.2f} | {mem['frozen_mb']:.3f} | {mem['trainable_mb']:.3f} | {before:.4f} | "
              f"{after:.4f} | {val_loss(merged, x, y):.4f} | {requant} | {ms:.0f} |", flush=True)


if __name__ == "__main__":
    main()
