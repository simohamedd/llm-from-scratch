# Advanced — Gated DeltaNet: linear attention in a hybrid 3:1 stack (Qwen3-Next, Kimi Linear)

**Code:** [`llm/gated_deltanet.py`](../../llm/gated_deltanet.py), wired into [`llm/model.py`](../../llm/model.py) · **Test:** `tests/test_38_gated_deltanet.py` · **Experiment:** `scripts/deltanet_experiment.py` · **Builds on:** [Chapter 2](../02-transformer.md), [Gated attention](gated-attention.md), [Sliding-window attention](sliding-window-attention.md)
**Used by:** Qwen3-Next-80B-A3B (Alibaba, 2025: 3 Gated DeltaNet layers per gated-attention layer) · Kimi Linear (Moonshot, 2025: 3:1 with "Kimi Delta Attention", a channel-wise-gated variant) · paper: Yang, Kautz & Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025); DeltaNet: Schlag et al. 2021, Yang et al. 2024

## The idea
Softmax attention remembers the past by keeping it: every key and value goes into the KV cache, which grows with
the sequence, and every new token reads all of it. *Linear attention* compresses the past into one fixed matrix per
head, `S` (d_k × d_v), a small "fast-weight memory". Writing a token adds `k vᵀ`; reading with a query is `Sᵀq`.
Memory and cost per token no longer depend on the sequence length.

Plain linear attention only ever *adds* to `S`, so associations pile up and blur together. Gated DeltaNet fixes that
in two ways:

```
delta rule:  S ← S + β k (v − Sᵀk)ᵀ        look up what S stores at k, write only the correction
                                           (one SGD step on ‖Sᵀk − v‖², step size β ∈ (0, 1))
gate:        S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ      α ∈ (0, 1): forget quickly when needed
read:        o_t = S_tᵀ q_t
```

With `‖k‖ = 1` and `β = 1`, one write makes `Sᵀk = v` exactly: the old value stored at that key is replaced, not
added to. The gate `α` (Mamba-2 style decay) lets a head wipe its memory, for example at a document boundary.

A **hybrid** stack keeps a few ordinary attention layers for exact long-range lookups and makes the rest linear:
Qwen3-Next and Kimi Linear both use 3 linear layers per attention layer. At 3:1, the KV cache is 4× smaller, and
the DeltaNet layers' state stays the same size however long the context gets.

## How it works: two ways to compute the same thing
- **Recurrent** (`recurrent_gated_delta_rule`): the loop above, one token at a time. Exact, but sequential. Used
  as the reference in the tests.
- **Chunkwise** (`chunk_gated_delta_rule`): used for training and prefill. Split the sequence into chunks of C = 64
  tokens. Inside a chunk, with γ_t the cumulative decay since the chunk start, the corrections
  `u_t = β_t (v_t − α_t S_{t−1}ᵀ k_t)` satisfy a small **unit lower-triangular** system

  ```
  (I + A) U = β ⊙ V − (β γ ⊙ K) S_0          A[t, j] = β_t (γ_t / γ_j) k_t·k_j   for j < t
  ```

  One `torch.linalg.solve_triangular` gives all C corrections at once (and it is differentiable). Then the
  outputs are `o_t = γ_t S_0ᵀ q_t + Σ_{j≤t} (γ_t/γ_j)(q_t·k_j) u_j`, which is masked "attention" inside the chunk plus
  a read of the incoming state, and the state moves to the next chunk as `S_C = γ_C S_0 + Σ_j (γ_C/γ_j) k_j u_jᵀ`.
  Only the chunk-to-chunk carry is sequential (T/64 steps instead of T).

The tests check that both forms agree on outputs, final state and gradients for chunk sizes 1, 4, 7 and 64, and
when a sequence is split in two with the state carried across.

## The layer (Qwen3-Next layout)
`GatedDeltaNet` has the same `forward(x, cos, sin, cache)` signature as `Attention`, so `Block` just picks one:

1. `q, k, v = wqkv(x)`, then a **short causal depthwise convolution** (kernel 4, `deltanet_conv`) and SiLU. This
   gives each token a small local window before it enters the memory. Linear-attention models depend on it.
2. `q, k` are L2-normalised (`q` also scaled by 1/√d). With `‖k‖ = 1`, `(I − βkkᵀ)` never amplifies, so the
   recurrence is stable.
3. `log α = −exp(A_log) · softplus(a + dt_bias)` and `β = sigmoid(b)`, from one small projection `wab`. `A_log` and
   `dt_bias` use a deterministic Mamba-2 style initialisation (decay rates 1…16 and time steps 1e-3…1e-1 spread
   over the heads).
4. Gated delta rule → per-head RMSNorm → multiplied by `SiLU(z)` (an output gate, as in
   [gated attention](gated-attention.md)) → `wo`.
5. **No RoPE**: the recurrence already sees tokens in order.

`ModelConfig(deltanet_ratio=N)` makes layer `i` a DeltaNet layer unless `(i + 1) % (N + 1) == 0`. With N = 3 on
the 4-layer nano model, layers 0–2 are DeltaNet and layer 3 is attention. A large N (e.g. 99) makes every layer
DeltaNet. The attention layers keep every other option (sliding window, QK-norm, `attn_gate`, sinks, MLA). MTP
blocks always stay attention.

### Inference: a fixed-size cache
`KVCache.rec[layer] = (conv buffer, S, tokens seen)`. The conv buffer holds the last 3 inputs; `S` is
`(B, H, d, d)`. Both are the same size at token 10 and at token 100,000. `state_bytes(model, T)` compares the two:

| nano, batch 1, fp32 | KV cache @128 tokens | @32k tokens |
|---|---|---|
| all attention (4 layers) | 256 KiB | 64 MiB |
| hybrid 3:1 | 126 KiB | 16.1 MiB (only the attention layer grows) |
| all DeltaNet | 82 KiB | **82 KiB** |

- **Batched, left-padded generation** works: at pad positions the input to the conv is zeroed and `α = 1, β = 0`, so
  the state ignores pads. Batched output equals one-row-at-a-time output (tested).
- **No rollback.** You can't "un-write" a token from `S`. `speculative.truncate_cache` raises instead of returning
  wrong tokens, and the prefix cache reuses a stored prompt only when it matches the *whole* entry (as with
  sliding-window rolling buffers). Production systems checkpoint the state at every draft position instead. That is
  an exercise below.
- Refused by the Hugging Face Llama/Qwen3 export (HF's `Qwen3Next` model has these layers, but with a different
  layout).

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400 --deltanet-ratio 3
python scripts/deltanet_experiment.py --steps 400 --seeds 0 1                         # attention / hybrid / deltanet
python scripts/deltanet_experiment.py --steps 400 --seeds 0 1 --variants attention-wide   # parameter-matched control
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(deltanet_ratio=3))          # Qwen3-Next / Kimi Linear 3:1 hybrid
```

## Measured result
nano preset (4 layers, d_model 128, 4 heads, context 128), Tiny Shakespeare, BPE vocab 512, 400 steps, batch 32,
lr 3e-3, AdamW + cosine, CPU (2 cores), seeds 0 and 1. Validation loss on 128 fixed windows of 128 tokens.

| variant | layers | params | val loss seed 0 / 1 | mean | Δ vs attention | s / 400 steps |
|---|---|---|---|---|---|---|
| attention | 4 × attention | 803,968 | 2.8479 / 2.8729 | 2.860 | — | 83–84 |
| attention-wide (control) | 4 × attention, FFN 352 → 416 | 902,272 | 2.8088 / 2.8372 | 2.823 | −0.037 | 87–88 |
| **hybrid 3:1** | 3 × DeltaNet + 1 × attention | 910,072 | 2.7645 / 2.7730 | **2.769** | **−0.092** | 199–201 |
| all DeltaNet | 4 × DeltaNet | 945,440 | 2.7592 / 2.7648 | **2.762** | **−0.098** | 235–243 |

What this shows, honestly:
- **At this scale DeltaNet layers help, by a lot.** Both seeds improve by about 0.09 nats, 3× the seed spread.
  The parameter-matched control, which spends the same extra parameters on a wider FFN, gains only −0.037, so at
  equal size the hybrid is still 0.054 better: most of the gain comes from the layer type and not from its size. A likely reason: with a 128-token context and a
  512-token BPE vocabulary, most of what the model needs is *local* (spelling, short phrases). The short causal conv
  and the decaying memory give a strong recency bias that attention has to learn from scratch in 400 steps.
- **All-DeltaNet ≈ hybrid here**, and is even slightly better. Do not read too much into that. The point of the
  attention layer is exact recall over *long* distances (copying a name from 5,000 tokens back), and a 128-token
  Shakespeare window never asks for it. That is tested in [Recall & long-context evaluation](recall-eval.md):
  all three solve associative recall at the training length, only attention degrades past it, and the hybrid's
  attention layer helps a little once the pairs outnumber the state's dimensions.
- **Cost on CPU: 2.4× (hybrid) and 2.9× (all DeltaNet) slower steps.** The chunkwise form here is plain PyTorch:
  a triangular solve, a few small matmuls and a Python loop over chunks, against fused SDPA for attention. Real
  implementations use Triton kernels (flash-linear-attention), and at long context the comparison flips: attention
  is O(T²), the chunkwise delta rule O(T·C).
- **Memory is the real win at inference**: the all-DeltaNet model's cache is 82 KiB whether the context is 128 or
  32k tokens. The hybrid's grows 4× slower than full attention's.

## Exercises
1. **Recall probe.** Build a multi-query associative-recall task (`k1 v1 k2 v2 … ⟂ k3 ? → v3`) and train attention,
   hybrid and all-DeltaNet models on it. Where does all-DeltaNet break as the number of pairs grows past `d_k`?
   Does one attention layer fix it?
2. **Kimi Delta Attention.** Make `α` channel-wise: `log α` of shape `(B, H, T, d_k)` instead of `(B, H, T)`. In the
   chunk form, `γ_t/γ_j` becomes a per-channel ratio, so it moves *inside* the `k·k` and `q·k` products. Does it help?
   (Built and measured in [Kimi Delta Attention](kda.md): `deltanet_gate="channel"`.)
3. **No conv / no gate / no delta.** Ablate `deltanet_conv=1`, fix `α = 1` (DeltaNet), and replace the delta rule with
   plain `S += k vᵀ` (linear attention). Which piece matters most at this scale?
4. **State checkpoints for speculative decoding.** Make `truncate_cache` work by storing `S` after every token of a
   draft block (only k + 1 copies are needed) and restoring the one at the accepted length.
5. **Interleaving.** Try `deltanet_ratio=1` (1:1) and putting the attention layer first instead of last. Qwen3-Next
   and Kimi Linear both put it last in each group of four. Can you measure why?
