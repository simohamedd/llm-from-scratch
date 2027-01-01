# Advanced — Why plain MLA does not learn MQAR, part 2b-iii-b-2b: values that start as pure skip

**Code:** [`llm/mla.py`](../../llm/mla.py) (`mla_uv_init="zero"`, `mla_uv_ramp`, `MLAttention.latent_v_scale`), [`llm/model.py`](../../llm/model.py) (the zero init), [`llm/value_probe.py`](../../llm/value_probe.py) (`value_parts` follows the ramp), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (modifiers `-uvzero`, `-uvramp`), [`scripts/train.py`](../../scripts/train.py) (`--mla-uv-zero`, `--mla-uv-ramp`) · **Test:** `tests/test_56_mla_uv_zero.py` · **Builds on:** [part 2b-iii-b-2a: where the values come from](mla-value-paths.md), [part 2b-iii-b-1: an annealed value skip](mla-value-skip.md)
**Used by:** a diagnostic of this course. Zero-initialising the branch you want to add late is a standard trick — ReZero (Bachlechner et al., 2020), the zero-initialised last layer of each residual block in Fixup / "zero-γ" ResNets (Goyal et al., 2017), LoRA's zero `B` matrix (Hu et al., 2021) and ControlNet's zero convolutions all start a new path at exactly nothing and let gradient descent grow it.

## The idea
[Part 2b-iii-b-2a](mla-value-paths.md) found that the value-skip scaffold (`v_h = W_uv[h] c_kv + alpha · W_vx[h] x`,
with the zero-initialised content gate) never forms the previous-token head on seeds 2 and 3 **even if alpha is never
annealed**, while the `nonope+vx` ablation — rotary-only keys, values from x, the latent nowhere — learns both. Two
things differ between them. This part takes away the first: the `W_uv c` term that sits in the scaffold's values from
step 0 (at init it is a third of the value energy). If the latent values are what blur the values early on, values
that start as pure skip should let seeds 2 and 3 learn.

Two ways to start without it:

* **`mla_uv_init="zero"`** (`-uvzero`): the value rows of `w_ukv` start at 0. They still get a gradient,
  `dL/dW_uv[h] = Σ_t (dL/dv_h,t) c_tᵀ`, so the latent values grow from step 1 as fast as training wants them.
* **`mla_uv_ramp=True`** (`-uvramp`): the latent values are scaled by `1 - alpha`,
  `v_h = (1 - alpha) · W_uv[h] c_kv + alpha · W_vx[h] x`, so they are handed in exactly as the skip is annealed out.
  While alpha = 1 the values are **exactly** `W_vx x`: with a never-annealed skip (`-vskip10000d0-uvramp`) the layer's
  values are those of the `+vx` ablation for the whole run, and only the keys still read the latent.

## How it works
* Zero init happens in `GPT.__init__` right after the normal init and uses no random numbers, so every other weight
  (the key rows of `w_ukv` included) starts bit-identical to the scaffold without it (tested). With separate K / V
  latents it zeroes the value block only.
* The ramp is one factor in `MLAttention._naive` (`latent_v_scale()` returns `1 - alpha` while the skip is on, else
  `None`). At alpha = 0 it is 1 and the layer is plain MLA again, bit for bit (tested), so the cache, absorption,
  merged weights and DSA gathering are untouched; while alpha > 0 they refuse as before. `value_parts` applies the same
  factor, so `skip_share` is 1.0 throughout the hold.
* Neither option adds a parameter, buffer or cache entry; `mla_uv_ramp` without `mla_v_skip` is an error.

## How to run
```bash
# the scaffold with values that start as pure skip, failing seeds 2 / 3 and learning seed 0 (≈ 5 min per run)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 2 3 0 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --value-norms \
    --variants mla32r32-nopegate-vskip1000d1000-uvzero mla32r32-nopegate-vskip1000d1000-uvramp

# values that are W_vx x for the whole run (never annealed), only the keys read the latent
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 2 3 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --value-norms --variants mla32r32-nopegate-vskip10000d0-uvramp

# Tiny Shakespeare (python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000 first)
python scripts/recall_experiment.py lm --steps 300 --lengths 128 --seeds 0 --variants mla32r32 \
    mla32r32-nopegate-vskip100d100 mla32r32-nopegate-vskip100d100-uvzero mla32r32-nopegate-vskip100d100-uvramp

# training a real model with it
python scripts/train.py --preset nano --mla-kv-rank 32 --mla-rope-dim 32 --mla-nope-gate --mla-v-skip 100 100 --mla-uv-zero
```

## Measured result
Same yardstick as parts 2b-ii – 2b-iii-b-2a: MQAR length 64, 8 pairs, 4 layers, d_model 64, 2 heads of 32, batch 32,
lr 1e-3, warm-up 100, 3,000 steps, one CPU thread per run; learns = recall ≥ .9 (after the anneal: as plain MLA).

**1. Values that start without `W_uv c` do not rescue the failing seeds.**

| variant (all with `-nopegate`) | values at the start | seed 2 | seed 3 | seed 0 (learns with the scaffold) |
|---|---|---|---|---|
| `nonope+vx` ablation (part 2b-iii-a) | `W x`, no content logits | 1.000 | 1.000 | 1.000 |
| `vskip1000d1000` (part 2b-iii-b-1) | ⅓ latent, ⅔ skip | .218 | .197 | .999 (head at 1,000, acc ≥ .9 at 1,250) |
| `vskip10000d0` (part 2b-iii-b-2a, never annealed) | ⅓ latent, ⅔ skip | .197 | .200 | — |
| **`vskip1000d1000-uvzero`** | pure skip, `W_uv` grows | **.213** | **.181** | **1.000** (head at 750, acc ≥ .9 at 1,000) |
| **`vskip1000d1000-uvramp`** | pure skip until step 1,000 | **.218** | **.190** | **1.000** (head at 500, acc ≥ .9 at 750) |
| **`vskip10000d0-uvramp`** | pure skip for all 3,000 steps | **.231** | **.198** | — |

0 / 2 for every new variant on the failing seeds, and no previous-token head on any of those six runs (max prev mass
from step 250 on: .16–.21; the learning seed reaches .63–.67). The cleanest run is the last row: its values
are exactly `W_vx x` for the whole run — the same as the ablation's — and it still fails both seeds. **So `W_uv c` in
the values is not what stops the head forming.** What is left between this run and `nonope+vx` is on the key side:
the content logits the gate can open (`g_h · q_nope · W_uk c`), `k_rope` sharing `w_dkv` with the latent (and so its
gradient), and the random draw of the value matrix (`W_vx` is built last; the ablation's `wv_x` takes a different draw
— a confound for two seeds, see exercise 1).

**2. On the learning seed the head forms without any latent values.** With `-uvramp` the values of seed 0 are pure
skip until step 1,000, yet the head is there at step 500 (dense mass .66 in layer 1, prev mass .63 in layer 0;
accuracy .93 at step 750, .96 at 1,000) and survives the hand-over to the latent (1.000 at step 3,000). Part 2b-iii-b-2a saw the
latent value share grow in layer 1 exactly when the head formed; this run shows that growth is a consequence, not a
requirement. Both new variants form the head on seed 0 earlier than the scaffold (500 / 750 vs 1,000) — one seed,
so a hint only.

**3. The skip share with `-uvzero`** (per layer 0 1 2 3): it starts at 1.00 and the latent values grow back during
the hold — seed 2: .92 .94 .97 .60 at step 250, .97 .92 .82 .80 at 1,000; seed 0: .95 .87 .82 .76 at 1,000. Zero
`W_uv` recovers most of the scaffold's init share (.67) within a few hundred steps, whether or not the head forms.

**4. Tiny Shakespeare** (nano preset, 300 steps, seed 0, loss at length 128; skip held 100 steps, annealed over 100):

| variant | val loss @128 |
|---|---|
| `mla32r32` (plain MLA) | **3.066** (same as parts 2b-ii – 2b-iii-b-1) |
| `mla32r32-nopegate-vskip100d100` | 3.209 (same as part 2b-iii-b-1) |
| `mla32r32-nopegate-vskip100d100-uvzero` | 3.117 |
| `mla32r32-nopegate-vskip100d100-uvramp` | 3.080 |

Starting the values without the latent removes most of the scaffold's language-modelling cost (3.209 → 3.080 with
the ramp), but nothing beats plain MLA at this scale. One seed: the noise floor of these 300-step runs is not measured
here, so read the ordering, not the third digit.

## What this changes
Part 2b-iii-b-2a left two suspects for "what stops the head forming while the skip is on". This part clears the
first: values that are pure skip — from the start, until the hand-over, or for the whole run — fail seeds 2 and 3
exactly like the scaffold, and seed 0 learns without the latent in its values at all. The blocker on those seeds is
on the key side of MLA (the gated content logits, the shared down-projection of `k_rope`) or in the random draw of
the value matrix — the next backlog items. As a by-product, `-uvramp` is a cheaper scaffold for language modelling
than the plain skip (3.080 vs 3.209 on Tiny Shakespeare).

## Exercises
1. Separate the value-matrix draw from the keys: copy the `nonope+vx` ablation's `wv_x` weights into the scaffold's
   `W_vx` (`-vskip10000d0-uvramp`) on seeds 2 / 3. If it still fails, the keys are the difference; if it learns, the
   init draw was.
2. Freeze the content gate at 0 (`nope_gate.requires_grad_(False)`) in `-vskip10000d0-uvramp`: that run has the
   ablation's values *and* rotary-only logits — only the shared `w_dkv` remains. Does it learn seeds 2 / 3?
3. Log `nope_gate` during training next to `skip_share` (add it to `ProbeLogger`): does the gate open on the failing
   seeds before step 750, when the head forms on seed 0?
4. `-uvzero` regrows the latent values during the hold. Combine it with `-uvramp` (allowed): is that slower to regrow,
   and does it change the Tiny Shakespeare number?
5. Measure the noise floor of the 300-step Tiny Shakespeare runs (seeds 0–4 for `mla32r32` and `-uvramp`): is the
   3.066 vs 3.080 gap real?
