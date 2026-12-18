# Advanced — Kimi Linear's low-rank sigmoid output gate for KDA

**Code:** [`llm/kda.py`](../../llm/kda.py) (`KimiDeltaAttention.output_gate`, `kda_out_gate`, `kda_out_gate_bias`), [`llm/gated_deltanet.py`](../../llm/gated_deltanet.py) (`GatedDeltaNet.output_gate`) · **Test:** `tests/test_42_kda_output_gate.py` · **Experiment:** `scripts/deltanet_experiment.py --variants kda kda-sig kda-lrsig kda-lrsig-b3` · **Builds on:** [Kimi Delta Attention](kda.md), [Gated DeltaNet](gated-deltanet.md), [Gated attention](gated-attention.md)
**Used by:** Kimi Linear (Moonshot AI, *Kimi Linear: An Expressive, Efficient Attention Architecture*, Oct 2025) in its KDA layers; Qwen3-Next's Gated DeltaNet layers use the full-rank SiLU gate this replaces, and its attention layers use a full-rank sigmoid gate ([gated attention](gated-attention.md))

## The idea
Every DeltaNet-family layer in this course ends the same way: normalise each head's output, multiply it by a gate
computed from the layer input, project back to `d_model`:

```
Gated DeltaNet (Qwen3-Next):   o = W_o( RMSNorm(o_head) ⊙ SiLU(W_z x) )                    W_z: d_model → H·d_v
Kimi Linear (KDA):             o = W_o( RMSNorm(o_head) ⊙ sigmoid(W_up W_down x + b) )     W_down: d_model → d_v
                                                                                          W_up:   d_v → H·d_v
```

Two changes in one:
- **sigmoid instead of SiLU.** A sigmoid is a pure valve: every channel is let through by a fraction in (0, 1).
  SiLU can also flip a channel's sign and grow without bound. The [gated attention](gated-attention.md) paper
  found sigmoid the better gate for softmax attention; Kimi Linear carries it over to the linear-attention layers.
- **low rank.** The gate goes through a `d_v`-wide bottleneck, the same trick KDA already uses for its decay gate.
  That is `2·d·d_v + H·d_v` parameters instead of `d·H·d_v`: about half at 4 heads, and much less with many heads.

## How it works
- `GatedDeltaNet.output_gate(x)` is the inherited gate, pulled out of `forward` into its own method (same numbers;
  a test checks it is exactly `SiLU(W_z x)`).
- `KimiDeltaAttention` reads `cfg.kda_out_gate`:
  - `"silu"` (default): unchanged.
  - `"sigmoid"`: same full-rank `W_z`, only the activation changes. It is there to measure the two changes apart.
  - `"lowrank_sigmoid"`: `W_z` is deleted and replaced by `g_down` (d_model → d_v, no bias) and `g_up`
    (d_v → H·d_v, with bias), as in Kimi Linear.
- `cfg.kda_out_gate_bias` sets the initial value of that bias (default 0). It only changes the bias: every other
  initial weight stays the same, which a test checks.
- The gate never touches the recurrent state, so caching, padded batches and the state size are unchanged. The tests
  check cached decoding against the full forward pass and padded batches against single rows for both sigmoid gates.
  They also check that the low-rank gate with `W_z = W_up·W_down` and a zero bias gives the same logits as the
  full-rank sigmoid gate.

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/deltanet_experiment.py --steps 400 --seeds 0 1 2 --variants kda kda-sig kda-lrsig kda-lrsig-b3
python scripts/train.py --preset nano --steps 400 --deltanet-ratio 99 --deltanet-gate channel \
    --kda-out-gate lowrank_sigmoid --kda-out-gate-bias -3
```
```python
from llm.config import ModelConfig
from llm.model import GPT
model = GPT(ModelConfig(deltanet_ratio=3, deltanet_gate="channel",
                        kda_out_gate="lowrank_sigmoid", kda_out_gate_bias=-3.0))
```

## Measured result
Nano preset, every layer KDA, Tiny Shakespeare vocab 512, 400 steps, batch 32, lr 3e-3. Each seed gives the same
data order and the same initial weights across variants, except for the gate's own weights. Validation loss on 128
fixed windows; lower is better.

| output gate | params | seed 0 | seed 1 | seed 2 | mean | vs SiLU |
|---|---|---|---|---|---|---|
| SiLU(W_z x), full rank (default) | 976,656 | 2.7425 | 2.7469 | 2.7747 | **2.7547** | — |
| sigmoid(W_z x), full rank | 976,656 | 2.8731 | 2.8877 | 2.9004 | 2.8871 | +0.132 |
| sigmoid(W_up W_down x + b), b₀ = 0 (Kimi Linear) | 944,400 | 2.9101 | 2.8778 | 2.9824 | 2.9234 | +0.169 |
| sigmoid(W_up W_down x + b), **b₀ = −3** | 944,400 | 2.7539 | 2.7385 | 2.7437 | **2.7454** | −0.009 |

The noise floor to judge these against: same-function kernels spread **0.026** at one seed
([two-level KDA](kda-two-level.md)), and the SiLU rows here spread 0.032 across three seeds.

What this shows, honestly:
- **Taken literally, the sigmoid gates lose badly at this scale.** Swapping SiLU for sigmoid costs +0.13 on every
  seed. Going low rank on top costs another +0.04 on average, though that part is mixed across seeds (+0.04, −0.01,
  +0.08). Both gaps are 4–6× the noise floor, so they are real for this setup.
- **The cause is where the gate starts, not what it can learn.** With weights at std 0.02, `SiLU(W_z x)` starts
  near 0, so each KDA layer starts almost silent and the residual stream carries the embeddings cleanly.
  `sigmoid(0) = ½` opens every channel halfway from step 0, so 4 layers of untrained output pour into the residual
  stream at once. Starting the low-rank gate's bias at −3 (gates ≈ 0.05 open) closes the whole gap: **2.7454 vs 2.7547**
  (+0.011 / −0.008 / −0.031 by seed: a tie within the noise floor), with 3.3 % fewer parameters (−8,064 per layer).
- **So "is Kimi's gate better?" has no answer here.** At this scale it matches SiLU once initialised sensibly, and it
  is cheaper. Kimi Linear reports gains from the sigmoid gate at billions of parameters and many billions of tokens.
  400 steps on a 1M-parameter model mostly measure how fast a model gets going, which is why the initialisation
  dominates. The defaults stay unchanged (`"silu"`; bias 0 when the gate is chosen, close to Kimi Linear's code, whose gate bias also starts near 0), so
  `kda_out_gate_bias=-3` is opt-in like everything else.

## Exercises
1. **Sweep the bias.** Try `kda_out_gate_bias` = −1, −2, −4, −6. Is there a sweet spot, or is "closed enough"
   all that matters? Watch the mean gate value during training (`layer.output_gate(x).mean()`).
2. **Fix the full-rank sigmoid too.** Give `W_z` a bias (or scale its init) so `sigmoid(W_z x)` also starts near 0.
   Does it then match SiLU? Does it beat the low-rank one?
3. **Longer runs.** Train SiLU vs `lowrank_sigmoid` with b₀ = −3 for 2,000 steps on 3 seeds. Does a gap open once
   start-up speed matters less?
4. **Rank.** The bottleneck is `d_v`. Make it a parameter and try `d_v / 4` and `2·d_v`. How low can it go before
   the loss moves past the noise floor?
5. **Where the gate closes.** After training, measure for each head how often its gate is below 0.1. Does the
   sigmoid gate learn to silence whole heads on some tokens, like the attention-sink probes in
   [gated attention](gated-attention.md)?
