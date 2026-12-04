"""Measure retrieval quality and retrieval-augmented loss on Tiny Shakespeare.

    python scripts/rag_experiment.py --ckpt checkpoints/best.pt [more.pt ...]

1. Retrieval (inverse cloze task, Lee et al. 2019): cut the validation text into chunks, pull one
   line out of each chunk, and use that line as the query. The right answer is the chunk it came
   from (which no longer contains it). Reports recall@1, recall@5 and MRR for random, BM25, dense
   (every hidden layer, centred or not) and hybrid (RRF) search.
2. Retrieval-augmented LM (In-Context RALM, Ram et al. 2023): for held-out text, query the
   training-split chunks with the previous 32 tokens, prepend the top chunk, and measure the loss
   on the next 48 tokens. Compared with no extra context, a random chunk, and the true preceding
   text (an upper bound).
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.rag import RAGIndex, chunk_text, words  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import load_checkpoint  # noqa: E402


def ict_queries(text, tok, chunk_tokens, n, seed=0):
    """(chunks with one line removed, queries, gold chunk id per query)."""
    rng = random.Random(seed)
    chunks = chunk_text(text, tok, chunk_tokens)
    candidates = [i for i, c in enumerate(chunks)
                  if sum(1 for l in c.splitlines() if l.strip()) >= 3]
    picked = sorted(rng.sample(candidates, min(n, len(candidates))))
    queries, gold = [], []
    for i in picked:
        lines = chunks[i].splitlines(keepends=True)
        good = [j for j, l in enumerate(lines) if len(words(l)) >= 4 and not l.rstrip().endswith(":")]
        if not good:
            continue
        j = rng.choice(good)
        queries.append(lines[j].strip())
        gold.append(i)
        chunks[i] = "".join(lines[:j] + lines[j + 1:])
    return chunks, queries, gold


def retrieval_metrics(index, queries, gold, method):
    r1 = r5 = mrr = 0.0
    for q, g in zip(queries, gold):
        order = [i for i, _ in index.ranking(q, method)]
        rank = order.index(g) + 1
        r1 += rank == 1
        r5 += rank <= 5
        mrr += 1 / rank
    n = len(queries)
    return 100 * r1 / n, 100 * r5 / n, mrr / n


@torch.no_grad()
def target_loss(model, rows, n_target):
    """Mean NLL of the last n_target tokens of each row (rows may differ in length)."""
    total, count = 0.0, 0
    for r in rows:
        x = torch.tensor([r[:-1]])
        logits, _ = model(x, all_logits=True)
        loss = F.cross_entropy(logits[0, -n_target:], torch.tensor(r[-n_target:]), reduction="sum")
        total += float(loss)
        count += n_target
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", default=["checkpoints/best.pt"])
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--chunk-tokens", type=int, default=96)
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--ralm", type=int, default=300, help="held-out positions for the RALM test (0 = skip)")
    a = ap.parse_args()

    tok = BPETokenizer.load(a.tokenizer)
    text = Path(a.data).read_text(encoding="utf-8")
    cut = int(len(text) * 0.9)
    train_text, val_text = text[:cut], text[cut:]

    # ---------------------------------------------------------------- 1. retrieval (ICT)
    chunks, queries, gold = ict_queries(val_text, tok, a.chunk_tokens, a.queries)
    print(f"\n## Retrieval: {len(queries)} queries over {len(chunks)} validation chunks "
          f"(≤ {a.chunk_tokens} tokens)\n")
    print("| retriever | R@1 % | R@5 % | MRR |\n|---|---|---|---|")
    n = len(chunks)
    print(f"| random | {100 / n:.1f} | {500 / n:.1f} | {sum(1 / r for r in range(1, n + 1)) / n:.3f} |")
    lexical = RAGIndex(None, tok)
    for c in chunks:
        lexical.add(c, chunk=False)
    t0 = time.time()
    r1, r5, mrr = retrieval_metrics(lexical, queries, gold, "bm25")
    print(f"| BM25 | {r1:.1f} | {r5:.1f} | {mrr:.3f} |  ({time.time() - t0:.1f}s)")
    best = {}
    for path in a.ckpt:
        model = load_checkpoint(path).eval()
        name = Path(path).stem
        L = model.cfg.n_layers
        best_layer, best_mrr = None, -1.0
        for layer in list(range(1, L + 1)) + [None]:
            for center in (False, True):
                if layer != None and not center and layer not in (L // 2, L):   # noqa: E711
                    continue                                                    # keep the table short
                index = RAGIndex(model, tok, layer=layer, center=center)
                for c in chunks:
                    index.add(c, chunk=False)
                index.build()
                r1, r5, mrr = retrieval_metrics(index, queries, gold, "dense")
                lname = "final+norm" if layer is None else f"block {layer}"
                print(f"| dense {name}, {lname}, {'centred' if center else 'raw'} | {r1:.1f} | {r5:.1f} | {mrr:.3f} |")
                if center and mrr > best_mrr:
                    best_layer, best_mrr = layer, mrr
        index = RAGIndex(model, tok, layer=best_layer)
        for c in chunks:
            index.add(c, chunk=False)
        r1, r5, mrr = retrieval_metrics(index, queries, gold, "hybrid")
        lname = "final+norm" if best_layer is None else f"block {best_layer}"
        print(f"| hybrid RRF (BM25 + dense {name}, {lname}) | {r1:.1f} | {r5:.1f} | {mrr:.3f} |")
        best[path] = best_layer

    # ---------------------------------------------------------------- 2. retrieval-augmented LM
    if a.ralm <= 0:
        return
    n_query, n_target, n_ctx = 32, 48, 48
    val_ids = tok.encode(val_text)
    rng = random.Random(1)
    starts = sorted(rng.sample(range(n_ctx, len(val_ids) - n_query - n_target), a.ralm))
    for path in a.ckpt:
        model = load_checkpoint(path).eval()
        assert n_ctx + n_query + n_target <= model.cfg.context_length + 1
        index = RAGIndex(model, tok, chunk_tokens=n_ctx, layer=best[path]).add(train_text).build()
        print(f"\n## Retrieval-augmented loss, {Path(path).stem}: {len(starts)} held-out positions, "
              f"{len(index.chunks)} training chunks (≤ {n_ctx} tokens)\n")
        print("| context before the 32-token prefix | loss on next 48 tokens |\n|---|---|")
        rows = {k: [] for k in ("none", "random chunk", "BM25 top-1", "dense top-1", "hybrid top-1",
                                "true preceding 48 tokens (upper bound)")}
        for s in starts:
            prefix = val_ids[s:s + n_query]
            target = val_ids[s + n_query:s + n_query + n_target]
            query = tok.decode(prefix)
            rows["none"].append(prefix + target)
            rand = index.chunks[rng.randrange(len(index.chunks))]
            rows["random chunk"].append(tok.encode(rand)[:n_ctx] + prefix + target)
            for key, method in (("BM25 top-1", "bm25"), ("dense top-1", "dense"), ("hybrid top-1", "hybrid")):
                hit = index.search(query, 1, method)[0].text
                rows[key].append(tok.encode(hit)[:n_ctx] + prefix + target)
            rows["true preceding 48 tokens (upper bound)"].append(val_ids[s - n_ctx:s] + prefix + target)
        for key, r in rows.items():
            print(f"| {key} | {target_loss(model, r, n_target):.4f} |")


if __name__ == "__main__":
    main()
