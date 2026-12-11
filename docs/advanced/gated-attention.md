# Advanced — Gated attention (a sigmoid gate on the attention output)

**Code:** [`llm/gated_attention.py`](../../llm/gated_attention.py), wired into [`llm/model.py`](../../llm/model.py) · **Test:** `tests/test_36_gated_attention.py` · **Experiment:** `scripts/gated_attention_experiment.py` · **Builds on:** [Chapter 2](../02-transformer.md)
**Used by:** Qwen3-Next (every full-attention layer, elementwise gate) · paper: Qiu et al., *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* (NeurIPS 2025 best paper)

## The idea
One attention head computes `softmax(q·kᵀ/√d) · v`, then all heads go through `W_o`. Between the
value projection `W_v` and `W_o` there is nothing non-linear — per head the value path is just one
low-rank matrix `W_o,h · W_v,h`. The Qwen team tried gates at many points of the layer and the clear
winner was the simplest: multiply the attention output by a **query-dependent sigmoid gate**
computed from the same (normed) block input `x`, before `W_o`:

```
y_h = softmax(q_h·k_hᵀ / √d) · v_h            (B, H, T, D)
g_h = sigmoid(x · W_g,h)                       (B, H, T, D)  elementwise   or  (B, H, T, 1)  headwise
out = W_o · concat_h(g_h ⊙ y_h)
```

| `attn_gate` | gate shape | extra parameters per layer | note |
|---|---|---|---|
| `""` (default) | — | 0 | plain Chapter 2 attention |
| `"headwise"` | one scalar per head and token | `d_model · H` | almost free; the paper finds it nearly as good |
| `"elementwise"` | one value per head dimension | `d_model · H · D` (= the size of `W_q`) | what Qwen3-Next ships (its `q_proj` outputs query and gate together) |

## Why it helps (the paper's explanation)
1. **Non-linearity.** The gate breaks the purely linear `W_v → W_o` chain of each head.
2. **Sparsity.** Trained gates sit mostly well below 1, so each token passes only the heads it needs.
3. **No attention sink.** Softmax weights always sum to 1, so a head with nothing useful to add has to
   put its mass *somewhere* — large models learn to dump it on the first token, whose value vector is
   ~0 ("attention sink", Xiao et al. 2023). That comes with huge "massive activations" in the residual
   stream. With a gate, the head can just close it. In the paper (1.7B dense / 15B MoE on 3.5T tokens)
   the share of attention on the first token drops from ~47 % to ~5 %, the largest activations shrink
   by ~10×, training tolerates larger learning rates without loss spikes, and long-context extension
   works better. The gate depends only on the current token, so the KV cache is unchanged.

## How it is built here
- `OutputGate(d_model, n_heads, head_dim, kind)` — one `nn.Linear` plus a sigmoid; `last_gate` keeps the
  most recent gate values (detached) for inspection.
- `Attention._out(x, y)` applies the gate (if any), merges heads and applies `W_o`, for both the SDPA path and the
  hand-written soft-capped path, with or without KV cache, sliding window or padding mask.
- Not implemented for MLA (`mla_kv_rank > 0`): an elementwise gate sits between the attention output and
  `W_o`, which stops `W_o` being absorbed into `W_uv` — see the exercises. HF export refuses gated models
  (Llama / Qwen3 have no gate).
- Measuring tools: `attention_probs(model, idx)` (softmax weights of every layer, recomputed from hooked inputs),
  `attention_sink_share(model, idx)` (mean weight on token 0 for queries ≥ 8), `max_activation(model, idx)`
  (largest |value| in the residual stream), `mean_gate(model)`.

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400 --attn-gate elementwise      # or headwise
python scripts/gated_attention_experiment.py --steps 400 --seeds 0 1           # baseline vs headwise vs elementwise
python scripts/gated_attention_experiment.py --steps 400 --seeds 0 1 --lr 1e-2 # the high-learning-rate stress test
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(attn_gate="elementwise"))
```

## Measured result
nano preset (4 layers, d_model 128, 4 heads, context 128), Tiny Shakespeare, BPE vocab 512, 400 steps, batch 32,
AdamW + cosine, CPU. Validation loss on 128 fixed windows; "sink" = mean attention on the first token for
queries 8–127 averaged over layers (uniform attention would give 0.023); "max act" = largest residual value.

| lr | attn_gate | params | val loss seed 0 / 1 | mean | Δ vs plain | sink | max act seed 0 / 1 | mean gate |
|---|---|---|---|---|---|---|---|---|
| 3e-3 | plain | 803,968 | 2.8479 / 2.8729 | 2.860 | — | 0.007 / 0.010 | 4.9 / 7.0 | — |
| 3e-3 | headwise | 806,016 (+0.3 %) | 2.8234 / 2.8348 | 2.829 | **−0.031** | 0.011 / 0.011 | 4.8 / 4.2 | 0.39 |
| 3e-3 | elementwise | 869,504 (+8.2 %) | 2.7962 / 2.8270 | 2.812 | **−0.049** | 0.009 / 0.009 | 4.1 / 4.2 | 0.39 |
| 1e-2 | plain | 803,968 | 2.9511 / 2.9816 | 2.966 | — | 0.006 / 0.008 | 166.6 / 165.0 | — |
| 1e-2 | headwise | 806,016 | 2.8701 / 2.9527 | 2.911 | −0.055 | 0.006 / 0.008 | 84.1 / 108.3 | 0.34 |
| 1e-2 | elementwise | 869,504 | 2.9116 / 2.8343 | 2.873 | **−0.093** | 0.005 / 0.005 | 97.8 / 107.1 | 0.26 |

What this shows, honestly:
- Both gates lower the validation loss on both seeds at the normal learning rate. The headwise gate does it with
  +2k parameters (0.3 %), so the gain is not just extra capacity; the elementwise gate is a bit better but
  also 8 % bigger.
- **There is no attention sink to remove at this scale**: every model, gated or not, puts *less* than uniform weight
  on the first token (0.005–0.011 vs 0.023). Sinks appear in bigger models trained on far more tokens with longer
  context — so the paper's headline effect is not reproduced here, and the numbers don't claim it.
- The stability effect does show up: at a too-high learning rate (1e-2, 3.3× the default) the plain model's
  largest residual activation jumps from ~5 to ~166 and its loss gets worse; gated models stay at 84–108 and
  lose less (−0.055 / −0.093 mean). The gates also close further (mean 0.39 → 0.26–0.34). With only two seeds and
  a ±0.04 seed spread, treat the high-LR ranking between headwise and elementwise as noise.
- Cost: ~5 % slower steps on CPU here (73–75 s vs 77–79 s per 400 steps), no change to the KV cache.

## Exercises
1. Gate placement: move the gate to after `W_o`, or onto the value vectors (`v = g ⊙ v`, the paper's G2). Which
   one keeps the gain?
2. Make the gate input-independent (a learned per-head scalar, no `W_g`). How much of the gain survives? (The paper:
   most of it comes from the gate being *query-dependent*.)
3. Train for longer with a longer context (e.g. the micro preset, 2,000+ steps) and watch `attention_sink_share`
   of the plain model grow. Does the gated model stay sink-free?
4. MLA: a *headwise* gate is a scalar per head, so it commutes with `W_o` and the absorbed weights still work.
   Add headwise gating to `llm/mla.py` and check the absorbed and naive paths still agree.
5. Use the paper's "gate score" view: histogram `model.blocks[i].attn.gate.last_gate` per layer. Are gates sparse
   (mostly near 0)?
