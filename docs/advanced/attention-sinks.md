# Advanced — Learned attention sinks (one extra softmax logit per head)

**Code:** [`llm/attention_sinks.py`](../../llm/attention_sinks.py), wired into [`llm/model.py`](../../llm/model.py) and [`llm/stability.py`](../../llm/stability.py) · **Test:** `tests/test_37_attention_sinks.py` · **Experiment:** `scripts/attention_sink_experiment.py` · **Builds on:** [Chapter 2](../02-transformer.md), [Gated attention](gated-attention.md)
**Used by:** gpt-oss-20b / gpt-oss-120b (OpenAI, 2025: a learned `sinks` vector in every attention layer) · related: Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM, 2023); Evan Miller, *Attention Is Off By One* (2023)

## The idea
Every row of `softmax(q·kᵀ)` sums to 1, so a head has to read *something* even when nothing in the context is
useful for the current token. Large trained models solve this on their own: they park the spare mass on the first
token and learn to keep its value vector near zero — the **attention sink**. It works, but it ties the model to that
one token (StreamingLLM showed that evicting it from a sliding window wrecks the model) and comes with "massive
activations" in the residual stream.

gpt-oss builds the escape hatch into the softmax. Each head `h` gets one learned scalar `s_h` — a virtual key that
every query can attend to, carrying **no value**:

```
p_ij = exp(score_ij) / ( exp(s_h) + Σ_j' exp(score_ij') )
y_i  = Σ_j p_ij · v_j                       # rows of p now sum to 1 − p_sink ≤ 1
```

In code: append `s_h` as one extra column of the score matrix, softmax, drop that column. With every `s_h = 0` this
is exactly Evan Miller's "softmax + 1"; learning `s_h` lets each head decide how easily it switches off. Cost: `H`
scalars per layer, nothing in the KV cache.

### A sink is a head-wise gate with a fixed input
Let `lse_i = log Σ_j exp(score_ij)` (the plain softmax's normaliser). Dividing by `Z + e^s` instead of `Z` gives

```
y_sink_i = y_plain_i · Z / (Z + e^s) = y_plain_i · sigmoid(lse_i − s_h)
```

So a learned sink is a **head-wise output gate** (compare [gated attention](gated-attention.md)) whose input is fixed:
the head closes exactly when none of its keys match the query well (low `lse`). The Qwen gate is computed from the
hidden state and can close for any reason. `tests/test_37_attention_sinks.py` checks the identity numerically, and the
experiment below compares the two.

## How it is built here
- `SinkLogits(n_heads)` — one `nn.Parameter` of shape `(H,)`, initialised to 0; `make_sinks(cfg)` returns it when
  `cfg.attn_sinks` is on. It is 1-D, so it gets no weight decay and stays with AdamW under Muon.
- `softmax_with_sink(scores, sinks)` — the extra-column softmax above (float32; a fully masked row reads nothing
  instead of becoming NaN). `sink_gate(scores, sinks)` = `sigmoid(lse − s)`, used by the tests.
- `F.scaled_dot_product_attention` has no slot for an extra column, so `Attention.forward` routes sink models through
  the hand-written attention in `stability.py` (`softcapped_attention(..., sinks=...)`; with `attn_softcap=0` it is just
  plain attention written out). Works with KV cache, sliding window, padding masks, QK-norm, soft-cap and the output gate.
- Inspection: `sink_logits(model)` (learned `s_h` per layer), `sink_mass(model, idx)` (mean probability given to the
  sink per layer); `gated_attention.attention_probs` now includes the sink, so `attention_sink_share` (mass on token 0)
  stays correct.
- Refused with MLA and by the Hugging Face Llama/Qwen3 export (neither has sinks; HF's `GptOss` model does).

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400 --attn-sinks
python scripts/attention_sink_experiment.py --steps 400 --seeds 0 1                                   # none / sinks / headwise / sinks+headwise
python scripts/attention_sink_experiment.py --steps 400 --seeds 0 1 --lr 1e-2 --variants none sinks headwise   # stress test
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(attn_sinks=True))
```

## Measured result
nano preset (4 layers, d_model 128, 4 heads, context 128), Tiny Shakespeare, BPE vocab 512, 400 steps, batch 32,
AdamW + cosine, CPU, seeds 0 and 1. Validation loss on 128 fixed windows. "first tok" = mean attention on token 0 for
queries 8–127 (uniform would be 0.023); "sink mass" = mean probability given to the learned sink; "s̄" = mean learned
sink logit; "max act" = largest residual-stream value.

| lr | variant | params | val loss seed 0 / 1 | mean | Δ vs plain | first tok | sink mass | s̄ | max act seed 0 / 1 | s / 400 steps |
|---|---|---|---|---|---|---|---|---|---|---|
| 3e-3 | plain | 803,968 | 2.8479 / 2.8729 | 2.860 | — | 0.007 / 0.010 | — | — | 4.9 / 7.0 | 69–76 |
| 3e-3 | sinks | 803,984 (+16) | 2.8588 / 2.8658 | 2.862 | +0.002 | 0.009 / 0.010 | 0.031 / 0.039 | +0.39 / +0.35 | 4.7 / 5.3 | 80–87 |
| 3e-3 | headwise gate | 806,016 | 2.8234 / 2.8348 | 2.829 | **−0.031** | 0.011 / 0.011 | — | — | 4.8 / 4.2 | 73–76 |
| 3e-3 | sinks + headwise | 806,032 | 2.8285 / 2.8406 | 2.835 | −0.026 | 0.012 / 0.012 | 0.022 / 0.031 | +0.32 / +0.31 | 4.7 / 3.3 | 83–85 |
| 1e-2 | plain | 803,968 | 2.9511 / 2.9816 | 2.966 | — | 0.006 / 0.008 | — | — | 166.6 / 165.0 | 73–75 |
| 1e-2 | sinks | 803,984 | 2.9458 / 2.9838 | 2.965 | −0.001 | 0.005 / 0.006 | 0.031 / 0.019 | +0.65 / +0.67 | 188.9 / 283.5 | 80–91 |
| 1e-2 | headwise gate | 806,016 | 2.8701 / 2.9527 | 2.911 | **−0.055** | 0.006 / 0.008 | — | — | 84.1 / 108.3 | 80 |

What this shows, honestly:
- **Learned sinks do nothing measurable at this scale.** The loss changes by +0.002 (normal LR) and −0.001 (high LR),
  well inside the ±0.03 seed spread. The sinks are used a little (3–4 % of attention mass, logits drift from 0 to
  ~+0.4, higher in the high-LR run) but there is no first-token sink for them to replace: plain models already put
  *less* than uniform weight on token 0.
- They do **not** tame massive activations here: at lr 1e-2 the largest residual value is 189 / 284 with sinks vs
  ~166 without, while the head-wise Qwen gate halves it (84 / 108) and lowers the loss on both seeds. Adding sinks on
  top of the gate does not help either (2.835 vs 2.829).
- The gate-view explains the gap: a sink can only close a head when *all* its scores are low, while the Qwen gate
  chooses from the hidden state. At 0.8M parameters / 400 steps the extra freedom matters; sinks are designed for
  the problem big models develop (a real first-token sink, long context, sliding windows) which this run never reaches.
- Cost: ~12 % slower steps on CPU, because the hand-written attention replaces fused SDPA (on GPU, FlashAttention-3
  and FlexAttention support sinks natively).

## Exercises
1. Sliding windows: train with `--sliding-window 32` (gpt-oss alternates 128-token windows with full layers). Then train a
   plain model with full attention and evaluate it with a window — the StreamingLLM failure. Does a sink model survive it?
2. Make the sinks fixed at 0 (`requires_grad_(False)`): pure "softmax + 1". Is the learned version any different here?
3. Use `sink_gate` to plot, per head, the implicit gate `sigmoid(lse − s)` against the Qwen gate `mean_gate` on the same
   tokens. Do the two kinds of head close on the same tokens?
4. Train the micro preset for 2,000+ steps with a longer context and track `attention_sink_share` of the plain model and
   `sink_mass` of the sink model. When does the emergent first-token sink appear, and do learned sinks absorb it?
5. Add `attn_sinks` to `llm/mla.py`. The sink only touches the softmax, so the absorbed-weight decoding path should still work.
