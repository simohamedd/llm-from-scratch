"""Time the Kimi Delta Attention chunk kernels: flat 16-token chunks vs two-level 64-token chunks.

    python scripts/kda_kernel_benchmark.py                       # forward and forward + backward
    python scripts/kda_kernel_benchmark.py --shapes 32x128 2x2048 --heads 4 --dim 32

Both kernels compute the same numbers (tests/test_41_kda_two_level.py); this only measures speed.
Each shape is batch × sequence length; the best of --repeats runs after one warm-up is reported.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.kda import chunk_kda, chunk_kda_two_level  # noqa: E402


def best_time(fn, backward: bool, repeats: int) -> float:
    times = []
    for _ in range(repeats + 1):
        t0 = time.perf_counter()
        if backward:
            fn()[0].square().sum().backward()
        else:
            with torch.no_grad():
                fn()
        times.append(time.perf_counter() - t0)
    return min(times[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["32x128", "8x512", "2x2048"])
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    kernels = {"flat (C=16)": lambda *t: chunk_kda(*t, None, 16),
               "two-level (C=64, sub 16)": lambda *t: chunk_kda_two_level(*t, None, 64, 16)}
    print(f"{'B × T':>10} {'kernel':>26} {'fwd s':>8} {'fwd+bwd s':>10}")
    for shape in a.shapes:
        B, T = map(int, shape.split("x"))
        H, D = a.heads, a.dim
        q, k, v = (torch.randn(B, H, T, D, requires_grad=True) for _ in range(3))
        g = (-torch.rand(B, H, T, D) * 0.5).requires_grad_()
        beta = torch.rand(B, H, T)
        for name, kern in kernels.items():
            def run():
                return kern(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g, beta)
            print(f"{shape:>10} {name:>26} {best_time(run, False, a.repeats):8.4f} {best_time(run, True, a.repeats):10.4f}")


if __name__ == "__main__":
    main()
