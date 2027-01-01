# Advanced — Why plain MLA does not learn MQAR, part 2b-i: an MQAR setting where GQA learns on every seed

**Code:** [`llm/recall.py`](../../llm/recall.py) (`wilson_interval`, `seed_reliability`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (`--warmup`, `--data-seed`, `--init-seed`, reliability summary over `--seeds`) · **Test:** `tests/test_51_mqar_reliability.py` · **Builds on:** [part 2a: split K / V latents + seed control](mla-split-kv.md), [part 1](mla-recall.md), [recall evaluation](../../llm/recall.py)
**Used by:** this is evaluation practice rather than a model feature. Zoology (Arora et al., 2023), which introduced MQAR, reports the best of several learning rates per model for the same reason: a single small run on a synthetic recall task is a noisy draw. Seed-sweeps with confidence intervals are standard in the mechanistic-interpretability work on induction heads (Olsson et al., 2022; the "phase change" is known to arrive at different steps on different seeds).

## The idea
[Part 2a](mla-split-kv.md) found that the MQAR setting used for the MLA investigation (length 128, 8 pairs, 2,000
steps) is a bad yardstick: GQA attention itself learns it on only 2 of 5 seeds. With a baseline that fails more
often than it succeeds, "MLA does not learn it" (0 / 5) is not distinguishable from bad luck. Before comparing MLA
again, this part finds a setting where the baseline learns *every time*, and asks what decides a run at length 128:
the initialisation or the order of the batches.

Three small tools make that easy:

* **`seed_reliability(rows)`** counts, per variant, how many seeds reach recall ≥ .9 at the training length and gives
  the **Wilson 95 % interval** for that rate (`wilson_interval(k, n)`). With five seeds, 5 / 5 is still compatible
  with a true rate of .57, and 2 / 5 with anything from .12 to .77 — the interval says how much a count is worth.
  `recall_experiment.py mqar` prints this summary whenever it runs more than one seed.
* **`--data-seed S` / `--init-seed S`** pin one of the two sources of randomness (the `MQARDataset` generator and the
  `torch.manual_seed` before `GPT(cfg)`) while `--seeds` varies the other. By default both follow `--seeds`, as before.
* **`--warmup N`** sets the lr warm-up (default unchanged: `min(100, steps // 10)`).

## How it works
The Wilson score interval for k successes in n trials, with z = 1.96:

    centre = (p + z²/2n) / (1 + z²/n),   half = z / (1 + z²/n) · sqrt(p(1−p)/n + z²/4n²),   p = k/n

Unlike the normal approximation p ± z·sqrt(p(1−p)/n), it is not degenerate at k = 0 or k = n (where small seed
counts tend to land) and stays inside [0, 1]. `seed_reliability` also reports the failed seeds and, if the runs
were logged with `--probe-every`, the median step at which the runs that learned crossed accuracy .9.

There is no dropout in these models and `MQARDataset` has its own generator, so a run is fully determined by
(data seed, init seed); pinning both makes two runs bit-identical (tested).

## How to run
```bash
# the setting where GQA learns every time: length 64, 8 pairs (≈ 3 min per 2,000-step run on one CPU thread)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 2000 --seeds 0 1 2 3 4 5 6 7 8 9 \
    --lengths 1 --more-pairs --probe-every 250 --variants attention
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 9 --lengths 1 --more-pairs \
    --probe-every 250 --variants attention

# fewer pairs at length 128
python scripts/recall_experiment.py mqar --seq-len 128 --pairs 4 --seeds 0 1 2 3 4 --lengths 1 --more-pairs \
    --probe-every 250 --variants attention

# init or batch order? pin one, vary the other
python scripts/recall_experiment.py mqar --seq-len 128 --data-seed 0 --seeds 1 2 4 --lengths 1 --more-pairs --variants attention
python scripts/recall_experiment.py mqar --seq-len 128 --init-seed 0 --seeds 1 2 4 --lengths 1 --more-pairs --variants attention

# longer training + longer warm-up on the seeds that failed
python scripts/recall_experiment.py mqar --seq-len 128 --steps 4000 --warmup 500 --seeds 1 2 4 --lengths 1 \
    --more-pairs --variants attention
```

## Measured result
GQA attention (4 layers, d_model 64, 2 heads of 32 dims, 1 KV head), 32 keys / 32 values / 8 noise tokens, batch 32,
lr 1e-3, no weight decay, 2,000 steps unless noted; "learns" = recall ≥ .9 at the training length; solved step =
first logged step (every 250) with accuracy ≥ .9. The length-128 / 8-pair rows on seeds 0–4 are from part 2a.

**Which setting is reliable?**

| setting | recall per seed | learns | 95 % CI | median solved step |
|---|---|---|---|---|
| length 128, 8 pairs (part 2a) | 1.000 .208 .213 .991 .197 | 2 / 5 | .12 – .77 | — |
| length 128, **4** pairs | .314 .303 .311 .311 .314 | **0 / 5** | .00 – .43 | — |
| length 128, 8 pairs, 4,000 steps, warm-up 500 (seeds 1, 2, 4) | .211 .218 .230 | 0 / 3 | .00 – .56 | — |
| **length 64, 8 pairs** (seeds 0–9) | 1.000 1.000 .998 1.000 1.000 · .998 1.000 .998 1.000 .883 | **9 / 10** | .60 – .98 | 750 |
| length 64, 8 pairs, **3,000 steps** (seeds 0, 9) | 1.000 · .969 | 2 / 2 | .34 – 1.00 | 750 · 2,500 |

**Length 128: initialisation or batch order?** (recall at length 128; diagonal = part 2a's runs)

| data seed ↓ / init seed → | 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| 0 | **1.000** | **.998** | .193 | .206 |
| 1 | .239 | .208 | | |
| 2 | .219 | | .213 | |
| 4 | **.987** | | | .197 |

## What this changes
**Length 64 is the yardstick, with 3,000 steps.** With the same model, task density and step budget, GQA learns MQAR
at length 64 on 9 of 10 seeds in 2,000 steps, eight of them by step 1,000 (median 750). The tenth (seed 9) is a late
starter, not a failure: its induction head forms at step 1,500 and it sits at .883 when the 2,000-step run ends; given
3,000 steps it forms the head at step 2,000 and reaches .969 (seed 0 is unchanged at 3,000 steps, 1.000, solved at
750). So the recommended setting for the MLA comparison is **length 64, 8 pairs, 3,000 steps** — measured to learn
on every seed tried (the eight early seeds were not rerun at 3,000 steps; a longer cosine schedule only keeps the lr
higher for longer, and they were already solved by step 1,000). At length 128 the same model is on a knife edge.

**Fewer pairs is *harder*, not easier.** With 4 pairs at length 128, all five seeds stall at .30–.31 — the level of
"answer with one of the four stored values" — and none forms the induction head. MQAR asks one query per pair, so
4 pairs also means half the scored tokens per sequence; the gradient signal for the lookup circuit is weaker while
the shortcut (copy *some* stored value) is just as easy to find.

**At length 128 neither seed alone decides.** Pinning the batch order to the one that worked (data seed 0) learns
with init 1 but not with inits 2 or 4; pinning the initialisation that worked (init 0) learns with data seed 4 but
not 1 or 2. Over the 11 length-128 / 8-pair runs, 4 learn (95 % CI .15 – .65) — close to a coin flip, set jointly by both. Training
twice as long with a 5× longer warm-up does not rescue the failing seeds, so they are stuck on the plateau, not slow.

## Exercises
1. Run `mla32r32`, `mla32r32-split` and `mla32r32-upinit` at length 64, 3,000 steps on seeds 0–9 (the next backlog
   item). If GQA is at 10 / 10 there, how many MLA successes would it take before you could call the gap significant (Fisher exact)?
2. Add `--queries` to `recall_experiment.py` (pass `n_queries` to `mqar_batch`) and rerun the 4-pair setting with 8
   queries per sequence. Does doubling the scored tokens make it learnable, i.e. was it the signal or the pair count?
3. The length-128 grid has 11 cells. Fill in the rest of the 5 × 5 grid. Is there a data seed that learns with every
   init (a "good curriculum") or an init that learns with every batch order?
4. Log `--prev-token` for the length-64 runs. Does the previous-token head form in layer 0 on every seed, as in the
   two length-128 runs that learned?
5. `wilson_interval` uses z = 1.96. Replace it with the exact Clopper-Pearson interval (via the beta quantiles) and
   compare the two on 0 / 5, 2 / 5 and 10 / 10.
