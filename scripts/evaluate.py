"""Evaluate one or more checkpoints on the held-out tail of the corpus and print a Markdown table.

    python scripts/train.py --preset nano --steps 400
    python scripts/evaluate.py --ckpt checkpoints/best.pt
    python scripts/evaluate.py --ckpt a/best.pt b/best.pt --stride 64 --tasks 500

Columns: deterministic perplexity over the whole validation split (every token scored once),
bits per byte (tokenizer-independent), LAMBADA-style last-word exact match after greedy decoding,
and 4-way cloze multiple choice by log-likelihood (acc / acc_norm; chance = 25 %).
See docs/advanced/evaluation.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.data import TokenDataset  # noqa: E402
from llm.evaluate import cloze_tasks, exact_match, first_word, last_word_tasks, multiple_choice, perplexity  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import load_checkpoint  # noqa: E402


def evaluate_checkpoint(path, tok, val_ids, val_text, a) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    model = load_checkpoint(path).eval()
    t0 = time.time()
    ppl = perplexity(model, val_ids, stride=a.stride, tokenizer=tok)
    lw = last_word_tasks(val_text, a.tasks, a.context_chars)
    em = exact_match(model, tok, [p for p, _ in lw], [w for _, w in lw], extract=first_word, max_new_tokens=6)
    mc = multiple_choice(model, tok, cloze_tasks(val_text, a.tasks, context_chars=a.context_chars))
    return {"ckpt": str(path), "step": ckpt.get("step"), "params": model.num_params(), **ppl,
            "last_word_em": em["accuracy"], "cloze_acc": mc["acc"], "cloze_acc_norm": mc["acc_norm"],
            "n_tasks": em["n"], "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", default=["checkpoints/best.pt"])
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--stride", type=int, default=None, help="perplexity stride (default: context, no overlap)")
    ap.add_argument("--tasks", type=int, default=300, help="items per benchmark")
    ap.add_argument("--context-chars", type=int, default=200, help="passage length for last-word / cloze items")
    ap.add_argument("--json", help="also write the results to this file")
    a = ap.parse_args()

    tok = BPETokenizer.load(a.tokenizer)
    text = Path(a.data).read_text(encoding="utf-8")
    val_text = text[int(len(text) * 0.9):]          # same 90 / 10 split as TokenDataset (by characters here)
    n_ctx = load_checkpoint(a.ckpt[0]).cfg.context_length
    val_ids = TokenDataset.from_text_file(a.data, tok, n_ctx).splits["val"]

    rows = [evaluate_checkpoint(p, tok, val_ids, val_text, a) for p in a.ckpt]
    print(f"\nvalidation: {rows[0]['tokens']:,} tokens scored, stride {a.stride or n_ctx}; {rows[0]['n_tasks']} items "
          f"per benchmark\n")
    print("| checkpoint | step | val loss | ppl | bits / byte | last-word EM | cloze acc | cloze acc_norm |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['ckpt']} | {r['step']} | {r['loss']:.4f} | {r['ppl']:.2f} | {r['bits_per_byte']:.4f} "
              f"| {r['last_word_em']:.1%} | {r['cloze_acc']:.1%} | {r['cloze_acc_norm']:.1%} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
