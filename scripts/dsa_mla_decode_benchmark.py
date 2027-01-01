"""Decoding cost of DeepSeek Sparse Attention on top of MLA: how many cached numbers one new token reads.

    python scripts/dsa_mla_decode_benchmark.py --contexts 512 2048 4096 --topk 64

Builds a random-weight MLA model (nano-sized trunk, absorbed weights merged), prefills a context of S
tokens, then times greedy single-token decoding with plain MLA (the absorbed attention reads all S
cached latents) and with MLA + DSA (the indexer scores all S tokens with its tiny keys, the absorbed
attention reads only the k gathered latents). Weights are random, so this measures cost, not quality.

Per layer and per new token it also reports the numbers read from the cache:
  MLA        S · (d_c + d_r)
  MLA + DSA  S · d_index   (indexer keys)   +   k · (d_c + d_r)   (selected latents)
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402


@torch.no_grad()
def ms_per_token(model, S: int, new: int, reps: int) -> float:
    torch.manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab_size, (1, S))
    best = float("inf")
    for _ in range(reps):
        cache = model.new_cache()
        logits, _ = model(prompt, cache=cache)
        tok = logits[:, -1:].argmax(-1)
        t0 = time.perf_counter()
        for _ in range(new):
            logits, _ = model(tok, cache=cache)
            tok = logits[:, -1:].argmax(-1)
        best = min(best, (time.perf_counter() - t0) / new * 1000)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 4096])
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--mla", type=int, default=64, help="latent size d_c")
    ap.add_argument("--mla-rope-dim", type=int, default=16)
    ap.add_argument("--index-heads", type=int, default=4)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    print("| context S | MLA ms/token | MLA + DSA ms/token | cache numbers read / layer: MLA | MLA + DSA |")
    print("|---|---|---|---|---|")
    for S in a.contexts:
        row = []
        for k in (0, a.topk):
            cfg = ModelConfig(vocab_size=512, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                              n_kv_heads=a.n_heads, context_length=S + a.new_tokens + 1,
                              mla_kv_rank=a.mla, mla_rope_dim=a.mla_rope_dim, dsa_topk=k,
                              dsa_index_heads=a.index_heads)
            torch.manual_seed(0)
            model = GPT(cfg).merge_mla_weights()
            row.append(ms_per_token(model, S, a.new_tokens, a.reps))
        lat = a.mla + a.mla_rope_dim
        dense_read = S * lat
        sparse_read = S * (a.d_model // a.n_heads) + min(a.topk, S) * lat
        print(f"| {S} | {row[0]:.2f} | {row[1]:.2f} | {dense_read:,} | {sparse_read:,} |", flush=True)


if __name__ == "__main__":
    main()
