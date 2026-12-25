# Advanced — Why plain MLA does not learn MQAR, part 2a: separate K / V latents, a bigger up-projection init, and a seed control

**Code:** [`llm/mla.py`](../../llm/mla.py) (`ModelConfig(mla_split_kv=True)`, `ModelConfig(mla_up_std=…)`, `MLAttention.latent`, `MLAttention._ukv_weight`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (variant modifiers `-split` / `-upinit`), [`scripts/train.py`](../../scripts/train.py) (`--mla-split-kv`, `--mla-up-std`) · **Test:** `tests/test_50_mla_split_kv.py` · **Builds on:** [Why plain MLA does not learn MQAR, part 1](mla-recall.md), [Multi-head Latent Attention](multi-head-latent-attention.md)
**Used by:** DeepSeek-V2 / V3 / R1 / V3.2 and Kimi K2 all use *one shared* latent for keys and values with the ordinary small init; the separate-latent variant is a diagnostic here, not something a released model ships. (Separate down-projections for K and V are what plain low-rank KV factorisations do, e.g. the "low-rank KV" baselines in the DeepSeek-V2 paper.)

## The idea
[Part 1](mla-recall.md) found that on MQAR (length 128, 8 pairs, seed 0) GQA attention reaches 1.000 while MLA stays
at guessing level, and that MLA only learns once the latent is taken out of *both* keys and values. It listed
candidate mechanisms. This part tests the two cheapest as real, opt-in model options:

1. **K and V compete for one latent.** Give them one latent each: `c_k = RMSNorm(W_dk x)`, `c_v = RMSNorm(W_dv x)`
   (twice the cache).
2. **The factorised up-projection starts too small.** `W_uk · c` / `W_uv · c` are initialised with std 0.02; start
   them at `1/sqrt(d_c)` instead, so the gradient reaching `W_dkv` through them is ~9× larger.

And it adds the control part 1 did not have: **more seeds for GQA itself**. That control changes the conclusion.

## How it works
**Separate latents** (`mla_split_kv=True`). The layer builds one latent of width 2·d_c, `[c_k ; c_v]`, each half with
its own RMSNorm (`MLAttention.latent`). The up-projection `W_ukv` keeps its shape (H·2·head_dim × 2·d_c) but its two
cross blocks are multiplied by a fixed 0/1 mask (`_ukv_weight`), so keys read only `c_k` and values only `c_v`:

    W_ukv = [ W_uk  0    ]      k_nope_h = W_uk[h] · c_k
            [ 0     W_uv ]      v_h      = W_uv[h] · c_v

Because it is still "one latent and one up-projection", nothing else changes: the KV cache stores `[c_k ; c_v]`
(`kv_cache_numbers_per_token` = 2·d_c + d_r), weight absorption, `merge_mla_weights()` and DeepSeek Sparse Attention's
gathered decoding all work as before (tested). The masked entries get zero gradient; they are wasted parameters
and FLOPs, which is fine for a diagnostic. The mask is a non-persistent buffer, rebuilt from the config.

**Up-projection init** (`mla_up_std=s`, 0 = off). After the usual init, every MLA layer's `w_ukv.weight` is redrawn
from N(0, s²). Nothing else is touched (the rest of the trunk is bit-identical to the default model with the same seed;
tested). The variant modifier `-upinit` uses s = 1/sqrt(d_c).

**Variant names.** Modifiers go right after the latent size and RoPE width: `mla32r32-split`, `mla32r32-upinit`,
`mla32r32-split-upinit`, and still combine with any attention variant (`mla32-split-dsa16-explore16`).

## How to run
```bash
# the two knobs (≈ 4 min per 2,000-step run on 2 CPU cores)
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32r32-split mla32r32-upinit mla32r32-split-upinit mla32-split-upinit

# the seed control
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 1 2 3 4 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants attention mla32r32

# does splitting the latent cost anything on real text? (Tiny Shakespeare, nano preset)
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/recall_experiment.py lm --steps 300 --lengths 128 --variants attention mla32 mla32-split

# or in a normal training run
python scripts/train.py --preset nano --mla-kv-rank 32 --mla-split-kv --mla-up-std 0.177
```

## Measured result
MQAR length 128, 8 pairs, 32 keys / 32 values / 8 noise tokens, 4 layers, d_model 64, 2 heads of 32 dims (GQA: 1 KV
head), batch 32, lr 1e-3, no weight decay, 2,000 steps; guessing ≈ .13–.2. `prev_mass` = best head's mass on the
previous token at value positions per layer (part 1's probe); "max" = highest value in any layer at any logged step
(every 250 steps). The seed-0 rows of GQA / `mla32r32` are from part 1.

**The two knobs** (seed 0):

| variant | recall | prev_mass per layer at the end | max prev_mass | induction head |
|---|---|---|---|---|
| GQA attention (part 1) | **1.000** | .58 .05 .09 .09 | .60 | step 750 |
| `mla32r32` (part 1) | .196 | .13 .15 .02 .02 | .17 | never |
| `mla32r32-split` | .200 | .14 .01 .12 .08 | .19 | never |
| `mla32r32-upinit` | .199 | .19 .02 .11 .10 | .23 | never |
| `mla32r32-split-upinit` | .210 | .16 .04 .08 .09 | .23 | never |
| `mla32-split-upinit` (d_r 16) | .213 | .17 .02 .09 .16 | .20 | never |

Neither separate latents nor a 9× larger up-projection init, nor both, gets MLA off the plateau.

**The seed control** (same setup, seeds 1–4):

| seed | GQA recall | GQA max prev_mass (layer) | `mla32r32` recall | `mla32r32` max prev_mass |
|---|---|---|---|---|
| 0 (part 1) | **1.000** | .60 (layer 0), ≥ .5 from step 750 | .196 | .17 |
| 1 | .208 | .38 (layer 2) | .221 | .18 |
| 2 | .213 | .38 (layer 2) | .210 | .19 |
| 3 | **.991** | .64 (layer 0), ≥ .5 from step 1,000; induction head step 1,250 | .214 | .17 |
| 4 | .197 | .32 (layer 1) | .213 | .17 |
| **learns** | **2 / 5** | | **0 / 5** | |

**On real text** (Tiny Shakespeare, nano preset: d_model 128, 4 layers, 4 heads, BPE vocab 512, context 128,
300 steps, lr 3e-3, seed 0; validation loss on 64 windows of 128 tokens; cache = numbers per token per layer):

| variant | cache | val loss @128 |
|---|---|---|
| GQA attention (2 KV heads) | 128 | **3.024** |
| `mla32` (shared latent) | 48 | 3.117 |
| `mla32-split` (separate K / V latents) | 80 | 3.059 |

Separate latents close about 60 % of MLA's gap to GQA after 300 steps, for 67 % more cache than the shared latent.
One seed and a short run, so treat it as a direction, not a size: early in training a smaller latent is mostly a
slower start (part 1's 2,000-step runs had GQA and MLA level at 2.88).

## What this changes
**Part 1's headline was one lucky seed.** GQA attention learns this MQAR setting in 2,000 steps on 2 of 5 seeds,
not reliably; MLA on 0 of 5. With counts that small, "GQA learns, MLA does not" is not established (a Fisher exact
test on 2/5 vs 0/5 gives p ≈ .44), and every "this knob does not help" row in part 1 and above is a single draw from
a setting where even the baseline fails more often than it succeeds.

What *is* consistent across all five seeds is the probe: every GQA run, failing or not, builds at least a partial
previous-token head (.32–.38 in the failing seeds, in layer 1 or 2 rather than layer 0, and .60–.64 in layer 0 in the
two that learn), while no MLA run — 5 seeds of `mla32r32`, 4 more variants here, 6 in part 1 — ever puts more than
.23 on the previous token. So the difference between the two is real at the level of the circuit's first half, but
the test that would show it at the level of recall needs a setting where the baseline learns every time. Separate
K / V latents and the up-projection init are not, on their own, the fix (one seed each, so a small effect could hide).

The backlog now has: first make GQA learn MQAR on every seed, then compare MLA there over several seeds
(including `-split`, `-upinit` and a higher lr for `w_dkv` / `w_ukv`), and only then rerun DSA on MLA.

## Exercises
1. Run GQA attention on 10 seeds at 2,000 and 4,000 steps. What fraction learns? Plot the step at which the
   previous-token head crosses .5 against the step accuracy crosses .9.
2. Find an MQAR setting where GQA learns on every seed (fewer pairs, length 64, more steps, lr warm-up), then rerun
   `mla32r32`, `-split` and `-upinit` there on the same seeds.
3. The failing GQA seeds build a *partial* previous-token head (.38) in layer 2, not layer 0. Is the matching head
   then missing because only layer 3 is left above it? Log `dense_mass` per layer for those runs.
4. `-split` doubles the cache. Give each latent d_c/2 instead (same cache as `mla32`) and compare LM loss.
5. Initialise `W_uk` / `W_uv` with std `1/sqrt(d_c)` *and* `W_dkv` smaller (0.02/sqrt(d_c)), so the product starts
   at GQA's scale but the down-projection learns faster with Adam. Does `prev_mass` move earlier?
