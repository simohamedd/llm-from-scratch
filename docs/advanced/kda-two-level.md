# Advanced — Two-level chunks for Kimi Delta Attention

**Code:** [`llm/kda.py`](../../llm/kda.py) (`chunk_kda_two_level`, `_pairwise_two_level`) · **Test:** `tests/test_41_kda_two_level.py` · **Benchmark:** `scripts/kda_kernel_benchmark.py` · **Experiment:** `scripts/deltanet_experiment.py --variants kda kda-2l` · **Builds on:** [Kimi Delta Attention](kda.md), [Gated DeltaNet](gated-deltanet.md)
**Used by:** the KDA kernels in flash-linear-attention / Kimi Linear (Moonshot AI, Oct 2025), which tile 64-token chunks into 16-token sub-chunks the same way; the idea of a secondary chunking for per-channel decays comes from the GLA paper (Yang et al., *Gated Linear Attention Transformers with Hardware-Efficient Training*, 2024)

## The idea
[Kimi Delta Attention](kda.md) forgets with one decay per key channel. Inside a chunk that puts a per-channel
factor *inside* every dot product:

```
A[t, j]  = β_t Σ_c k_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j < t)
QK[t, j] =     Σ_c q_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j ≤ t)        Γ_t = Σ_{s≤t} log α_s ∈ ℝ^d_k
```

`chunk_kda` builds the `(C × C × d_k)` tensor `exp(Γ_t − Γ_j)` explicitly. That is exact and stable but costs
`C·d_k` numbers per token, so it runs with 16-token chunks — 4× as many sequential chunk steps as Gated DeltaNet's 64.
The shortcut `exp(Γ_t)·exp(−Γ_j)` would make it a plain matmul, but `exp(−Γ_j)` overflows float32 once a fast
channel has decayed by e⁻⁸⁸, which happens within a few tokens for α ≈ 0.01.

**Two-level chunks** keep 64-token chunks and split each into four 16-token sub-chunks:

```
same sub-chunk:          exp(Γ_t − Γ_j) built explicitly                       (16 × 16 × d_k per sub-chunk)
j in an earlier
sub-chunk ending at s:   exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s) · exp(Γ_s − Γ_j)      both factors ≤ 1 (j ≤ s < t)
```

The second line factors into a term that depends only on `t` and one that depends only on `j`, so that block of
`A` / `QK` is an ordinary `(16 × d_k) @ (d_k × 16)` matmul:

```
block(a, b) = (k_a ⊙ exp(Γ_a − Γ_s_b)) @ (k_b ⊙ exp(Γ_s_b − Γ_b))ᵀ          (q_a instead of k_a for QK)
```

Neither exponent is ever positive, so nothing overflows, and the result is the same numbers as the flat kernel and
the token loop. Then the usual chunk machinery runs unchanged on 64-token chunks: one 64 × 64 unit-triangular solve
per chunk and one state update per chunk, a quarter of the sequential steps.

## How it works
- `_split_chunks` pads `T` to a multiple of the chunk (pad steps have `k = 0, β = 0, log α = 0`, so `S` is untouched).
- `_pairwise_explicit` is the old in-chunk product, now a helper; `_pairwise_two_level` calls it on the diagonal
  sub-chunks and computes the `m(m−1)/2` off-diagonal blocks (6 for 64/16) with `torch.tril_indices`, then
  reassembles the `C × C` matrices.
- `_scan_chunks` is the shared tail: triangular solve for `U = U0 − W S`, intra-chunk output, state carry.
  `chunk_kda` and `chunk_kda_two_level` differ only in which pairwise function they call.
- `ModelConfig(kda_chunk="two_level")` (default `"flat"`) makes every KDA layer use `chunk_kda_two_level` with
  64-token chunks. No parameters change, so checkpoints load either way.

The tests check the off-diagonal blocks against the explicit tensor for sub-chunks of 1 / 4 / 8 / 16, the full kernel
against the token loop for chunk / sub-chunk 64/16, 16/4, 20/6, 7/3, 1/1, 128/32 (including a sequence split in two
with the state carried over), gradients of q / k / v / gate, a decay of up to e⁻⁴⁰ per token (where `exp(−Γ)` would
overflow), and that a model with the flag gives the same logits as the flat one and still decodes with a cache.

## How to run
```bash
python scripts/kda_kernel_benchmark.py                 # flat vs two-level, forward and forward + backward
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/deltanet_experiment.py --steps 400 --variants kda kda-2l
python scripts/train.py --preset nano --steps 400 --deltanet-ratio 99 --deltanet-gate channel --kda-chunk two_level
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(deltanet_ratio=3, deltanet_gate="channel", kda_chunk="two_level"))
```

## Measured result
**Kernel speed** (`scripts/kda_kernel_benchmark.py`, 4 heads × 32 dims, CPU with 2 cores, best of 5, seconds):

| batch × length | flat C=16 fwd | two-level fwd | flat fwd+bwd | two-level fwd+bwd | speed-up fwd+bwd |
|---|---|---|---|---|---|
| 32 × 128 | 0.044 | 0.047 | 0.120 | 0.126 | 0.95× |
| 8 × 512 | 0.041 | 0.049 | 0.160 | 0.145 | 1.10× |
| 2 × 2048 | 0.047 | 0.051 | 0.296 | **0.198** | **1.50×** |

**Training** (nano preset, all-KDA stack, Tiny Shakespeare vocab 512, 400 steps, batch 32, seed 0, same weights
and data order; every kernel computes the same function):

| kernel | val loss | s / 400 steps |
|---|---|---|
| flat, C = 16 (default) | 2.7406 | 408 |
| flat, C = 8 | 2.7671 | (run in parallel, not comparable) |
| two-level, C = 64, sub 16 | 2.7668 | 443 |
| two-level, C = 64, sub 32 | 2.7572 | (run in parallel, not comparable) |

What this shows, honestly:
- **At the course's context length (128) the two-level kernel is not faster on CPU** — about 5 % slower per kernel
  call and 8 % slower per training step. With only 2 chunks of 64 vs 8 of 16 there is little sequential work to save,
  and the bigger triangular solve and block bookkeeping cost about as much as they save.
- **It pays off on long sequences:** 1.10× at 512 tokens and 1.50× at 2,048 tokens for forward + backward, where
  the per-chunk loop dominates. That is the regime it exists for (Kimi Linear trains at long contexts on GPUs, where
  bigger matmuls and fewer sequential steps matter even more). The forward pass alone is not faster at any length
  here.
- **The loss table is a lesson in noise, not a result.** All four rows compute the same function up to float
  rounding, yet the final losses spread over **0.026 nats** (2.741 – 2.767): rounding differences grow during
  training and send runs down slightly different paths. That spread is *larger* than the −0.019 all-KDA vs
  all-DeltaNet gap reported in [Kimi Delta Attention](kda.md), so that gap should be read as "not distinguishable
  at this scale", not as a win. Comparing two seeds is not enough to measure a 0.02 effect on a 1M-parameter model.

## Exercises
1. **Where is the crossover?** Run the benchmark with `--shapes 16x256 4x1024 1x4096`. At what sequence length does
   the two-level kernel start to win on your machine? Does it move with `--dim 64`?
2. **Sub-chunk size.** Try sub-chunks of 8 and 32 inside 64-token chunks (`chunk_kda_two_level(..., sub_chunk=8)`).
   The explicit tensor shrinks with smaller sub-chunks, the number of off-diagonal blocks grows. Which wins?
3. **Skip the big solve.** The 64 × 64 triangular solve can also be done block-wise: invert the four 16 × 16 diagonal
   blocks, then forward-substitute between blocks (this is what the Triton kernels do). Implement it and compare.
4. **Measure the noise floor.** Train the flat kernel with chunk 4, 8, 16 and 32 for 400 steps (all the same
   function). How large is the spread of final val losses? Use it to decide how many seeds a 0.02-nat claim needs.
5. **Kimi's output gate** (the next backlog item). Replace `SiLU(wz x)` with a low-rank `sigmoid(W_up W_down x)`
   as in Kimi Linear, and judge it against the noise floor from exercise 4.
