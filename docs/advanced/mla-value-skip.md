# Advanced — Why plain MLA does not learn MQAR, part 2b-iii-b-1: an annealed value skip lets MLA learn MQAR

**Code:** [`llm/mla.py`](../../llm/mla.py) (`ModelConfig(mla_v_skip=True)`, `MLAttention.w_vx` / `v_skip`, `v_skip_at`, `set_v_skip`), [`llm/trainer.py`](../../llm/trainer.py) (`TrainConfig.mla_v_skip_hold` / `mla_v_skip_decay`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (MLA modifier `-vskip<H>d<D>`), [`scripts/train.py`](../../scripts/train.py) (`--mla-v-skip HOLD DECAY`) · **Test:** `tests/test_54_mla_value_skip.py` · **Builds on:** [part 2b-iii-a: the values are the blocker](mla-nope-gate.md), [part 2b-ii: MLA vs GQA over ten seeds](mla-vs-gqa-seeds.md)
**Used by:** the skip is a training scaffold of this course, not a published MLA technique — DeepSeek-V2 / V3 / R1 / V3.2 and Kimi K2 train MLA without one. The pattern (an extra path that helps early optimisation and is annealed away so the final model is the plain architecture) is common, though: the dense warm-up of DeepSeek-V3.2's sparse attention ([DSA](sparse-attention.md)), progressive dropping of auxiliary heads, and the zero-initialised / faded-in branches of ReZero and Flamingo, run in reverse. The circuit it helps form is the induction head of Olsson et al. (2022), "In-context learning and induction heads".

## The idea
[Part 2b-iii-a](mla-nope-gate.md) narrowed the question: on the MQAR yardstick (length 64, 8 pairs, 3,000 steps;
GQA learns on 10 / 10 seeds) MLA never forms the previous-token head, and with the content logits removed
(`nonope`) it still fails 0 / 5 — but taking the latent out of the values too (`nonope+vx`) learns on 4 / 5. Those
ablations change the architecture for good. Can MLA's own architecture learn the task if it gets the easy route
only **at the start**?

The scaffold: give every MLA layer a second value path straight from its input, and fade it out.

    v_h = W_uv[h] · c_kv   +   alpha · W_vx[h] · x            alpha: 1 for H steps, then linear to 0 over D steps

After step H + D the layer is plain MLA again: only `c_kv` and `k_rope` are cached, absorption, merged weights and
DSA's gathered decoding work unchanged. If the induction head built with the help of `W_vx x` survives the
anneal, the latent value path *can* carry it — it just could not get there on its own.

## How it works
* `ModelConfig(mla_v_skip=True)` gives each `MLAttention` a `w_vx` (`d_model → n_heads · head_dim`, std 0.02) and a
  scalar buffer `v_skip` (alpha, starts at 1, saved in checkpoints). `w_vx` is built **after** everything else in
  `GPT.__init__`, so every other weight starts exactly as in plain MLA (tested).
* The naive (training) path adds `alpha · W_vx x` to the values from the latent before the attention
  (`_naive(..., v_extra=...)`). The output is linear in alpha (tested), and at alpha = 0 `W_vx` is not even called:
  the logits are bit-identical to plain MLA (tested).
* While alpha > 0 the skip needs `x` of every key, which the latent cache does not hold, so cached decoding, the
  absorbed path and `merge_weights` raise; after the anneal they all work (tested on query compression, split
  latents and DSA).
* `TrainConfig(mla_v_skip_hold=H, mla_v_skip_decay=D)` sets alpha every step with `v_skip_at(step, H, D)` /
  `set_v_skip(model, alpha)`. Both 0 (default) leaves alpha alone; a schedule on a model without the skip is an error.
* Everything is opt-in: default models, checkpoints and the existing tests are unchanged.

## How to run
```bash
# the scaffold together with the zero-initialised content gate of part 2b-iii-a (≈ 6 min per run on one CPU thread)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32r32-nopegate-vskip1000d1000

# the scaffold alone (content logits on from step 0)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 3 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32r32-vskip1000d1000

# Tiny Shakespeare check
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/recall_experiment.py lm --steps 300 --lengths 128 --seeds 0 --variants mla32r32 mla32r32-nopegate-vskip100d100

# in a real training run: alpha = 1 for 1,000 steps, then 0 by step 2,000
python scripts/train.py --mla-kv-rank 32 --mla-rope-dim 32 --mla-nope-gate --mla-v-skip 1000 1000 ...
```

## Measured result
Same yardstick as parts 2b-ii / 2b-iii-a: MQAR length 64, 8 pairs, 4 layers, d_model 64, 2 heads of 32, batch 32,
lr 1e-3, no weight decay, warm-up 100, 3,000 steps; "learns" = recall ≥ .9 at the training length (after the
anneal, i.e. as plain MLA); guessing a stored value ≈ .2. Schedule `vskip1000d1000`: alpha = 1 until step 1,000,
0 from step 2,000 on — the last 1,000 steps are plain MLA (+ gate).

| variant | recall per seed 0 1 2 3 4 · 5 6 7 8 9 | learns | 95 % CI | Fisher p vs GQA 10 / 10 |
|---|---|---|---|---|
| GQA attention (part 2b-ii) | ≥ .98 on every seed | 10 / 10 | .72–1.00 | — |
| `mla32r32` (part 2b-ii) | .175–.219 | 0 / 10 | .00–.28 | 1.1e-5 |
| `mla32r32-nopegate` (part 2b-iii-a) | .190 .199 .197 .185 .176 | 0 / 5 | .00–.43 | 3.3e-4 |
| `nonope+vx` ablation (part 2b-iii-a — latent nowhere, *not* MLA) | 1.000 .214 1.000 1.000 1.000 | 4 / 5 | .38–.96 | .33 |
| `mla32r32-vskip1000d1000` (skip alone) | .207 at step 1,250 (seed 0), .238 at step 750 (seed 3) — stopped | 0 / 2 | — | — |
| **`mla32r32-nopegate-vskip1000d1000`** | **.999 .997** .218 .197 **.999** · **.999** .221 .213 .208 .194 | **4 / 10** | .17–.69 | .011 |

The scaffold against plain `mla32r32` (0 / 10): Fisher p = .087 — suggestive, **not significant at .05** with ten
seeds each.

Training dynamics of the scaffolded runs (probes every 250 steps; "head" = answer mass ≥ .5 in some layer; prev =
best head's mass on the previous token, max over layers):

| seed | head forms | accuracy ≥ .9 | max prev during training | recall at step 2,000 (alpha just reached 0) | at step 3,000 (end) | prev at 3,000 |
|---|---|---|---|---|---|---|
| 0 | 1,000 | 1,250 | .73 | .977 | .996 | .62 |
| 1 | 750 | 1,250 | .67 | .984 | .988 | .53 |
| 4 | 750 | 1,000 | .80 | .992 | 1.000 | .76 |
| 5 | 750 | 1,000 | .69 | .965 | 1.000 | .54 |
| 2, 3, 6, 7, 8, 9 | never | never | .16–.22 | .15–.22 | .20–.27 | .12–.19 |

Tiny Shakespeare, nano preset, context 128, 300 steps, seed 0, validation loss at 128 (schedule scaled down:
alpha = 1 for 100 steps, 0 from step 200):

| variant | val loss |
|---|---|
| `mla32r32` | 3.066 (same number as parts 2b-ii / 2b-iii-a) |
| `mla32r32-nopegate` (part 2b-iii-a) | 3.103 |
| `mla32r32-nopegate-vskip100d100` | 3.209 |

## What this changes
**For the first time in this series an MLA model with the latent in its keys *and* values learns MQAR** — on 4
of 10 seeds, where every earlier MLA variant learned on none (0 / 10 each in part 2b-ii, 0 / 5 in part 2b-iii-a).
On those four seeds the previous-token head forms at step 750–1,000 — while the values still come mostly from
`x`, at GQA's pace (median 750) — and it **survives the anneal every time**: from step 2,000 on the values are read
through the latent only, and recall stays at .965–1.000 and climbs to ≥ .988 by the end. So the latent value path
can represent and keep the induction circuit; the problem is *finding* it. That makes part 2b-iii-a's "the values
are the blocker" an optimisation statement, not a capacity one.

Be careful with the size of the effect: 4 / 10 against plain MLA's 0 / 10 is p = .087, and it is still clearly
below GQA (p = .011). Every failure is a failure to *form* the head (max previous-token mass ≤ .22, like plain
MLA), never a head lost in the hand-over to the latent (4 / 4 kept). The skip alone, with the content logits on
from step 0, formed nothing by step 1,250 / 750 on the two seeds tried (stopped), in line with part 1's one-seed
`vx` (.229). And the scaffold is not the same as removing the latent: `nonope+vx` learned seeds 0, 2, 3, 4, the
scaffold seeds 0, 1, 4 of those five — with `W_uv c` still added to the values from step 0, the latent path
still gets in the way on some seeds.

On Tiny Shakespeare the scaffold does not help at this scale: 3.209 vs 3.066 for plain MLA after 300 steps (one
seed). Most of the gap is probably the anneal itself — 100 of 300 steps with the value path changing under the
model, and the run ends 100 steps after the switch — plus the gate's +.037 from part 2b-iii-a. The scaffold is a
diagnostic for the recall task, not a recipe for language modelling.

## Exercises
1. Shorten the hold: `vskip500d500`, `vskip250d250`. Does the head still survive if alpha starts falling before it
   has formed (it forms at step 750–1,000 on the learning seeds)? And for Tiny Shakespeare: does a shorter anneal
   (`vskip50d50`) close the 3.209 vs 3.066 gap?
2. Log `nope_gate` at the end of the scaffolded runs. Did the content logits come back in, or does the trained
   model stay rotary-only?
3. On seeds 2 and 3 the scaffold fails while `nonope+vx` learns. Run `mla32r32-nopegate-vskip10000d0` (alpha stays
   1 for the whole run) on those seeds: does the extra `W_uv c` in the values stop the head from forming even
   without any anneal? Then try zero-initialising `W_uv` for the scaffold.
4. Measure how much of the value norm comes from `W_uv c` vs `alpha · W_vx x` at steps 0, 1,000 and 2,000. When does
   the latent path take over?
5. Rerun DSA on MLA (`mla32r32-nopegate-vskip1000d1000-dsa16-explore16-anneal1000`, on the backlog): on the seeds
   where the scaffolded trunk learns MQAR, does the indexer find the stored pairs?
