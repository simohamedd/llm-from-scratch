# Advanced — Why plain MLA does not learn MQAR, part 2b-iii-b-2a: where the values come from

**Code:** [`llm/value_probe.py`](../../llm/value_probe.py) (`value_parts`, `value_path_norms`, `value_grad_norms`, `mean_value_grad_norms`), [`llm/recall.py`](../../llm/recall.py) (`ProbeLogger(value_norms=True)`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (`--value-norms`), [`scripts/value_path_probe.py`](../../scripts/value_path_probe.py) · **Test:** `tests/test_55_value_paths.py` · **Builds on:** [part 2b-iii-b-1: an annealed value skip](mla-value-skip.md), [part 2b-iii-a: the values are the blocker](mla-nope-gate.md)
**Used by:** a diagnostic of this course. Measuring which path carries a layer's signal (per-branch norms, the "residual stream share" of each component) is standard interpretability practice — e.g. the logit-lens / attribution style of Elhage et al. (2021), "A Mathematical Framework for Transformer Circuits" — and per-parameter-group gradient norms are what every large training run (DeepSeek-V3, OLMo 2) logs to catch a stuck block.

## The idea
[Part 2b-iii-b-1](mla-value-skip.md) gave every MLA layer a second value path from its input,
`v_h = W_uv[h] c_kv + alpha · W_vx[h] x`, held alpha at 1 for 1,000 steps and annealed it to 0. With the zero-initialised
content gate, MLA with the latent in K and V learned MQAR on 4 / 10 seeds (0 / 10 without). Two open questions:

1. **Do the six failing seeds fail because of the anneal, or before it?** Every failure there was a head that never
   formed, but alpha starts falling at step 1,000 — maybe they just needed longer with the skip on.
2. **What is different about the values on the seeds that learn?** Does the skip take over the values, and does
   the latent path come back when the head forms? And at step 0, is the gradient on MLA's value weights just
   smaller than GQA's (which learns on 10 / 10)?

This part adds the probes to answer them, and runs the skip **without ever annealing it** on two failing seeds.

## How it works
* `value_parts(attn, x)` splits one layer's values by path: `(W_uv c_kv, alpha · W_vx x)` for MLA (skip `None` without
  a skip or at alpha = 0), `(W_v x, None)` for GQA. Their sum is exactly what the layer attends over (tested by
  rebuilding the layer output by hand).
* `value_path_norms(model, seq_len, n_pairs)` captures each attention layer's input with a forward pre-hook on fixed
  MQAR sequences and reports per layer the RMS of both parts and the **skip share**
  `||skip||² / (||latent||² + ||skip||²)` — 0 for plain MLA / GQA, 1 if the values are all skip.
  `ProbeLogger(value_norms=True)` (`--value-norms`) logs it during training as `skip_share`.
* `value_grad_norms(model, x, y)` backpropagates the loss with `torch.autograd.grad` (nothing lands in `.grad`) and
  reports per layer `||dL/dW|| / ||W||` on the weights that make the values: `wv` for GQA, the `W_uv` rows of `w_ukv`
  for MLA (masked for split latents), `w_vx` for the skip, and the ablation's `wv_x` for `@vx`.
  `mean_value_grad_norms` averages it over batches from its own seeded generator, so every model sees the same
  sequences and the dataset's streams do not move (tested).
* `scripts/value_path_probe.py` builds each variant exactly as `recall_experiment.py` does (same init seed),
  optionally with an ablation of `scripts/mla_recall_ablation.py` (`mla32r32@nonope+vx`; the patch is undone after),
  and prints the numbers at init. Everything runs under `fork_rng` and restores train / eval mode: logging does not
  change a run (tested: same weights with or without the probe).

## How to run
```bash
# value-weight gradients and skip share at init, ten seeds (≈ 1 min)
python scripts/value_path_probe.py --per-seed --seeds 0 1 2 3 4 5 6 7 8 9 \
    --variants attention mla32r32 mla32r32@nonope mla32r32@nonope+vx mla32r32-nopegate-vskip1000d1000

# the scaffold with the skip share logged (≈ 7 min per run on one CPU thread)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 2 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --value-norms --variants mla32r32-nopegate-vskip1000d1000

# a skip that is never annealed (alpha = 1 for all 3,000 steps) on the failing seeds
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 2 3 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --value-norms --variants mla32r32-nopegate-vskip10000d0
```

## Measured result
Same yardstick as parts 2b-ii – 2b-iii-b-1: MQAR length 64, 8 pairs, 4 layers, d_model 64, 2 heads of 32 (GQA: one
KV head), batch 32, lr 1e-3, warm-up 100, 3,000 steps, one CPU thread; learns = recall ≥ .9. The two scaffold runs
reproduce part 2b-iii-b-1 exactly (seed 0: .999, head at step 1,000; seed 2: .218), and logging the share does not
change the trajectory (step-250 probes identical with and without `--value-norms`).

**1. A never-annealed skip does not rescue the failing seeds.**

| variant | seed 2 | seed 3 | max prev-token mass during training |
|---|---|---|---|
| `nonope+vx` ablation (part 2b-iii-a — latent nowhere) | 1.000 | 1.000 | — |
| `mla32r32-nopegate-vskip1000d1000` (part 2b-iii-b-1) | .218 | .197 | .16–.22 (part 2b-iii-b-1) |
| **`mla32r32-nopegate-vskip10000d0`** (alpha = 1 throughout) | **.197** | **.200** | .16 / .20 |

With the skip at full strength for all 3,000 steps, seeds 2 and 3 never form a previous-token head (prev mass .10–.16
after step 500) — the same as with the anneal, and through step 1,000 the never-annealed run on seed 2 is
step-for-step the annealed one. **The anneal is not what loses these seeds; the head never forms while the skip is on.**
Since `nonope+vx` learns both, what still stands in the way is what the scaffold keeps and that ablation removes:
`W_uv c` added to the values from step 0, and the (gated) content logits.

**2. The skip share during training** (per layer 0 1 2 3; alpha = 1 until step 1,000, 0 from step 2,000):

| step | seed 0 (learns) share | prev / acc | seed 2 (fails) share | prev / acc | seed 2, never annealed |
|---|---|---|---|---|---|
| 0 | .68 .66 .68 .66 | .10 / .00 | .67 .67 .67 .67 | .10 / .00 | .67 .67 .67 .67 |
| 500 | .80 .84 .74 .53 | .16 / .16 | .85 .79 .79 .68 | .11 / .22 | same |
| 750 | .80 .86 .72 .58 | .20 / .22 | .87 .79 .77 .69 | .13 / .19 | same |
| 1,000 | .84 **.67** .74 .76 | **.72** / .77 | .89 .79 .78 .73 | .14 / .19 | .89 .79 .78 .73 |
| 1,250 | .86 **.47** .67 .68 | .71 / .94 | .83 .69 .69 .69 | .13 / .21 | .90 .80 .77 .76 |
| 1,500 | .78 .28 .58 .57 | .73 / .93 | .68 .50 .62 .52 | .13 / .19 | .90 .80 .79 .71 |
| 3,000 | 0 | .62 / 1.00 | 0 | .15 / .24 | .91 .80 .81 .73 |

At init two thirds of the value energy is already the skip (the RMS-normalised latent through a std-.02 `W_uv` is
about √½ of `W_vx x`). In the first 750 steps the skip grows on both seeds — the model leans on the easy path. On
the learning seed, layer 1's share **drops from .86 to .67 at step 1,000, while alpha is still 1**, exactly when the
previous-token head appears (prev .20 → .72), and to .47 by step 1,250 (alpha = .75 on the step-750 norms alone would give ≈ .78): the
latent value path grows as the circuit forms and has taken over layer 1 before the anneal removes the skip. On the
failing seed the skip only grows (to .89 in layer 0), and without the anneal it stays there.

**3. Value-weight gradients at init** (`||dL/dW_v|| / ||W_v||` per layer, mean over seeds 0–9, 8 batches each):

| variant | layer 0 1 2 3 | learns (earlier parts) |
|---|---|---|
| GQA `wv` (64 → 32, one KV head) | .155 .152 .148 .147 | 10 / 10 |
| `mla32r32` `W_uv` | .093 .099 .097 .098 | 0 / 10 |
| `mla32r32@nonope` `W_uv` | .093 .099 .097 .098 (same to 4 digits) | 0 / 5 |
| `mla32r32@nonope+vx` `wv_x` (64 → 64) | .104 .102 .102 .102 | 4 / 5 |
| `mla32r32-nopegate-vskip1000d1000` `W_uv` / `W_vx` | .114 .116 .112 .116 / .117 .116 .114 .112 | 4 / 10 |

MLA's value weights get about two thirds of GQA's relative gradient at init — but `nonope+vx`, which learns, gets
almost the same as `nonope`, which does not (.10 vs .10), so **the size of the push at step 0 does not explain who
learns.** Removing the content logits changes the value gradient not at all (attention is near-uniform at init).
Within the scaffold, the four learning seeds have W_uv gradients .123 .110 .130 .119 and the six failing ones
.108 .113 .113 .103 .112 .114 — the two largest are learners, but the rank-sum test gives one-sided p = .057 (two-sided
.11): a hint at most. The skip share at init (.66–.68) does not separate them at all. Caveat: relative norms depend on
the weight's shape (GQA's single KV head collects gradient from both query heads), so compare within a row more
than across rows.

No Tiny Shakespeare run this time: this part adds probes, not a model change — the trained models are bit-identical
with or without them.

## What this changes
The failing seeds are not lost to the anneal: they never form the head **while the skip is on**, even if it is never
taken away. That moves the question from "how do we hand over to the latent" to "what stops the head forming in the
first 1,000 steps", and leaves two suspects that differ between the scaffold and the `nonope+vx` ablation that learns
those seeds: the `W_uv c` term that is in the values from step 0, and the content logits the gate lets back in
(part 2b-iii-b-2b and -2c on the backlog). The share trajectory adds a second fact: on a learning seed the latent
value path is not passive — it grows exactly when the head forms, before alpha moves, which is why the hand-over
never failed in part 2b-iii-b-1. And the init gradients rule out the simplest story ("MLA's values just get a
smaller gradient"): the ablation that learns gets the same.

## Exercises
1. Zero-initialise `W_uv` in the scaffold (`nn.init.zeros_` on the value rows of `w_ukv`), so the values start as
   pure skip: do seeds 2 and 3 learn now? (Backlog part 2b-iii-b-2b.)
2. Log `nope_gate` next to `skip_share` on seeds 0 and 2. Does the content gate open on the failing seed before the
   head would have formed?
3. `value_path_norms` uses one batch of 32 sequences. How noisy is the share — rerun the step-1,000 checkpoint with
   five different probe seeds.
4. Extend `value_grad_norms` to the key side (`W_uk` rows, `k_rope` rows of `w_dkv`, GQA `wk`) and compare the key and
   value gradients of `nonope` and GQA at init — the half of the original backlog question this part did not do.
5. Repeat table 3 at step 250 instead of step 0 (save a checkpoint from `recall_experiment.py`): do the learning
   seeds pull ahead once training has started?
