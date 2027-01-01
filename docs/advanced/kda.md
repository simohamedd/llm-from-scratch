# Advanced — Kimi Delta Attention: a decay gate per key channel (Kimi Linear)

**Code:** [`llm/kda.py`](../../llm/kda.py), wired into [`llm/model.py`](../../llm/model.py) · **Test:** `tests/test_40_kda.py` · **Experiments:** `scripts/deltanet_experiment.py --variants kda-hybrid kda` (also accepted by `scripts/recall_experiment.py`) · **Builds on:** [Gated DeltaNet](gated-deltanet.md), [Recall & long-context evaluation](recall-eval.md)
**Used by:** Kimi Linear (Moonshot AI, Oct 2025: 48B-A3B MoE, 3 KDA layers per MLA layer, KV cache −75 %, up to 6× faster decoding at 1M tokens) · paper: Kimi Team, *Kimi Linear: An Expressive, Efficient Attention Architecture* (2025); the per-channel idea goes back to GLA (Yang et al. 2024) and Mamba-1's per-channel Δ

## The idea
[Gated DeltaNet](gated-deltanet.md) keeps a fast-weight memory `S` (d_k × d_v) per head and forgets with **one**
number per head and token, `α_t`:

```
Gated DeltaNet:        S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ           α_t ∈ (0, 1)
Kimi Delta Attention:  S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ     α_t ∈ (0, 1)^d_k
read (both):           o_t = S_tᵀ q_t
```

Row `c` of `S` holds what the head wrote along key direction `c`. With a scalar gate every row fades at the same
speed: the head has to choose between remembering long and clearing out quickly. With a vector gate, some channels
can keep information for hundreds of tokens while others act as scratch space that is wiped every few tokens — the
same head, at the same time. That is the step from Mamba-2's scalar decay back to Mamba-1 / GLA's per-channel decay,
on top of the delta rule.

When all channels get the same `α`, KDA *is* Gated DeltaNet — `test_equal_channels_reduce_to_gated_deltanet`
checks it numerically.

## How it works
**The gate.** As in Kimi Linear, a low-rank projection of `x` (d_model → head_dim → H·d_k) gives one pre-activation
per channel, squashed the Gated DeltaNet way:

```
log α[h, c] = −exp(A_log[h]) · softplus(f_up(f_down(x))[h, c] + dt_bias[h, c])     ≤ 0
β = sigmoid(w_b x)                                                                  one per head, as before
```

`dt_bias` is per channel now (initialised with the same per-head spread as Gated DeltaNet). Everything else —
short causal conv, L2-normalised q/k, gated RMSNorm output, recurrent-state cache, padded batches — is inherited from
`GatedDeltaNet`, so the comparison below isolates the gate. (Kimi Linear also swaps the SiLU output gate for a
low-rank sigmoid one; that is exercise 2.)

**The recurrent form** needs one change: `S ← Diag(α) S` instead of `S ← α S`.
`recurrent_gated_delta_rule` now accepts `g = log α` of shape `(B, H, T, d_k)` as well as `(B, H, T)`.

**The chunked form** (`chunk_kda`). In the head-wise version the in-chunk decay between positions `j ≤ t` is one
number per pair, `γ_t / γ_j`, which factors out of the dot products. Per channel it can't: with
`Γ_t = Σ_{s≤t} log α_s ∈ ℝ^d_k`, the decay sits *inside* them:

```
A[t, j]  = β_t Σ_c k_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j < t)   → (I + A) U = β V − (β k ⊙ exp Γ) S_0
QK[t, j] =     Σ_c q_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j ≤ t)   → o = (q ⊙ exp Γ) S_0 + QK U
S_C      = Diag(exp Γ_C) S_0 + Σ_j (k_j ⊙ exp(Γ_C − Γ_j)) u_jᵀ
```

`chunk_kda` builds the `(C × C × d_k)` tensor `exp(Γ_t − Γ_j)` explicitly (masked to `j ≤ t`, so every exponent is
≤ 0 and nothing overflows) and gets both `A` and `QK` from one matmul. That costs C·d_k numbers per token instead of
C, so KDA uses **16-token chunks** (the sub-chunk size of the Triton kernels in flash-linear-attention) instead of
64. The tempting shortcut `exp(Γ_t − Γ_j) = exp(Γ_t) · exp(−Γ_j)` turns this into two plain matmuls, but `exp(−Γ_j)`
overflows float32 as soon as a fast channel has decayed by e⁻⁸⁸ — which a channel with α ≈ 0.01 does in 20 tokens.
The tests check chunk sizes 1 / 4 / 7 / 64 against the token loop, including split sequences and gradients
(also the gate's).

`channel_decay_stats(model, idx)` reports, per KDA layer, the mean α, how far apart the channels of a head are
(`max α − min α`), and the memory length `1/(1 − α)` of the slowest and fastest channel.

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400 --deltanet-ratio 3 --deltanet-gate channel
python scripts/deltanet_experiment.py --steps 400 --seeds 0 1 --variants attention hybrid kda-hybrid deltanet kda
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(deltanet_ratio=3, deltanet_gate="channel"))   # Kimi Linear-style 3:1 stack
```

## Measured result
nano preset (4 layers, d_model 128, 4 heads × 32 dims, context 128), Tiny Shakespeare, BPE vocab 512, 400 steps,
batch 32, lr 3e-3, AdamW + cosine, CPU (2 cores), seeds 0 and 1. Validation loss on 128 fixed windows of 128 tokens.

| variant | gate | params | val loss seed 0 / 1 | mean | Δ vs same stack, head gate | s / 400 steps |
|---|---|---|---|---|---|---|
| attention | — | 803,968 | 2.8479 / 2.8729 | 2.860 | — | 92–94 |
| hybrid 3:1 | head | 910,072 | 2.7645 / 2.7730 | 2.769 | — | 218–219 |
| **hybrid 3:1 (KDA)** | channel | 933,484 | 2.7790 / 2.7438 | 2.761 | −0.007 (+0.015 / −0.029: mixed) | 299–301 |
| all DeltaNet | head | 945,440 | 2.7592 / 2.7648 | 2.762 | — | 271–276 |
| **all KDA** | channel | 976,656 | 2.7406 / 2.7452 | **2.743** | **−0.019 (−0.019 / −0.020)** | 383–385 |

What this shows, honestly:
- **All-KDA beats all-DeltaNet on both seeds, by 0.019 nats**, and is the best model in the table. The seed spread
  of each variant is ~0.005, but *(update, 2026-12-16)* four exactly-equivalent KDA kernels trained from the same
  seed spread over 0.026 ([Two-level KDA chunks](kda-two-level.md)), so this gap is within the noise floor. Part of it may be the extra parameters (+3.3 %): the
  parameter-matched control in [Gated DeltaNet](gated-deltanet.md) bought −0.037 with +12 %, so roughly −0.01 could
  be size alone. The gain per parameter is still better than a wider FFN.
- **In the 3:1 hybrid the per-channel gate is a wash**: one seed better, one worse, mean −0.007, smaller than the
  seed-to-seed noise. With one attention layer doing the exact lookups, there is less left for finer forgetting to
  improve in a 128-token window.
- **Cost on CPU: about 1.4× slower than the head-wise layer** (the pairwise decay tensor and 16-token chunks, in
  plain PyTorch). A single layer's forward + backward on a (32, 4, 128, 32) batch: 0.047 s head-wise (chunk 64),
  0.117 s per-channel (chunk 16), 1.10 s per-channel at chunk 64 — chunk size matters a lot here.
- **Inference memory is unchanged**: the state is still `d_k × d_v` per head, the gate only changes how it fades.
- 400 steps on a 1M-parameter model at context 128 is far from Kimi Linear's setting (long contexts, billions of
  tokens), where the paper reports KDA ahead of Gated DeltaNet on long-context and RL-reasoning benchmarks.
  The method carries over; the size of the effect may not.

## Exercises
1. **Look at the gate.** Train an all-KDA model and run `channel_decay_stats`. Do heads really split into slow and
   fast channels? Plot `1/(1 − α)` per channel for a few heads over a passage of text.
2. **Kimi's output gate.** Replace `SiLU(wz x)` with a low-rank `sigmoid(W_up W_down x)` (rank = head_dim), as in
   Kimi Linear. Does it change the loss? The parameter count?
3. **Faster chunks.** Implement the two-level scheme: inside each 16-token sub-chunk use the explicit pairwise decay,
   between sub-chunks of a 64-token chunk factor `exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s) · exp(Γ_s − Γ_j)` around the
   sub-chunk boundary `s` (both factors ≤ 1). Check it against `recurrent_gated_delta_rule`. (Solution:
   [Two-level KDA chunks](kda-two-level.md) — which also measures a 0.026-nat noise floor between runs of
   exactly-equivalent kernels, larger than the −0.019 gap in the table above.)
4. **Gate rank.** Try a full-rank gate (`d_model → H·d_k`) and a rank-4 one. How much of the gain needs the
   low-rank projection to be expressive?
5. **Recall capacity.** Run `scripts/recall_experiment.py mqar --seeds 0 1 --variants hybrid kda-hybrid deltanet kda`
   (about 25–30 min per seed on 2 CPU cores). Per-channel forgetting should matter most when the pairs approach
   d_k (the `pairs_x4` column): does KDA keep more of them than Gated DeltaNet?
6. **Kimi Linear's NoPE.** Kimi Linear's attention layers (MLA) use no RoPE at all: the KDA layers carry position.
   Disable RoPE in the attention layer of a KDA hybrid and evaluate past the training length with
   `scripts/recall_experiment.py lm`.
