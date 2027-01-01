# Advanced — Why plain MLA does not learn MQAR, part 2b-ii: MLA vs GQA over ten seeds, with a Fisher exact test

**Code:** [`llm/recall.py`](../../llm/recall.py) (`fisher_exact`), [`llm/model.py`](../../llm/model.py) (`GPT.configure_optimizer(lr_mults=…)`), [`llm/trainer.py`](../../llm/trainer.py) (`TrainConfig.lr_mults`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (MLA modifier `-latentlr<M>`, Fisher p-value in the reliability summary) · **Test:** `tests/test_52_mla_vs_gqa_seeds.py` · **Builds on:** [part 2b-i: a reliable MQAR yardstick](mqar-reliability.md), [part 2a: split K / V latents](mla-split-kv.md), [part 1](mla-recall.md)
**Used by:** the statistics are evaluation practice: Fisher's exact test is the standard test for two success counts out of a handful of trials (where a chi-square test is not valid). Per-parameter-group learning rates are everyday practice in real training code — every PyTorch optimizer takes param groups with their own `lr` — e.g. μP (Yang et al., 2022) scales the lr per weight matrix by its width, and LoRA+ (Hayou et al., 2024) trains LoRA's `B` matrix faster than `A`; DeepSeek's released MLA models use one lr for all weights.

## The idea
Parts 1 and 2a said "MLA does not learn MQAR", but at length 128 even GQA learned on only 2 of 5 seeds, so the gap
was not significant (Fisher p ≈ .44). [Part 2b-i](mqar-reliability.md) found a setting where GQA learns every time:
**length 64, 8 pairs, 3,000 steps**. This part runs the comparison on that yardstick, ten seeds per variant, and
tests the gap properly:

* GQA attention (the baseline),
* `mla32r32` — MLA with a 32-dim latent and a 32-dim rotary key (as wide as a GQA head),
* `mla32r32-split` — separate K and V latents (part 2a),
* `mla32r32-upinit` — `W_uk` / `W_uv` initialised with std 1/sqrt(d_c) (part 2a),
* `mla32r32-latentlr3` — **new**: the latent projections `w_dkv` (x → latent) and `w_ukv` (latent → K, V) trained
  with 3× the learning rate of every other weight. Part 1 found that a higher *global* lr (3e-3) does not help and
  stalls GQA itself; this asks whether the *factorised* path x → c → K, V is simply too slow to train — a product
  of two matrices moves slower than one matrix when both start small.

## How it works
**Fisher exact test.** Put the two seed counts in a 2 × 2 table with fixed margins:

|  | learned | failed |
|---|---|---|
| variant A | k₁ | n₁ − k₁ |
| variant B | k₂ | n₂ − k₂ |

If both variants had the same success rate, the top-left count given the margins is hypergeometric,
P(X = x) = C(K, x) · C(N − K, n₁ − x) / C(N, n₁) with K = k₁ + k₂ and N = n₁ + n₂. The two-sided p-value is the sum
of P(X = x) over every table at most as likely as the observed one (`fisher_exact(k1, n1, k2, n2)`, ~15 lines,
same convention as `scipy.stats.fisher_exact`). Useful numbers with ten seeds per side and the baseline at 10 / 10:
the other variant must learn on **5 or fewer** seeds for p < .05 (6 / 10 gives .087), and 0 / 10 gives p ≈ 1.1e-5.
`recall_experiment.py mqar` now prints this p-value against the first `--variants` entry in its reliability summary.

**Per-parameter learning rates.** `GPT.configure_optimizer(lr, wd, lr_mults={"w_dkv": 3, "w_ukv": 3})` puts every
parameter whose name contains a fragment into its own AdamW group with `"lr_mult": 3` (decay / no-decay split kept);
the trainer sets each group's lr to `schedule(step) · lr_mult`, so warm-up and cosine decay apply to all groups alike.
`TrainConfig(lr_mults=…)` passes it through; `None` (default) gives exactly the old two groups. A fragment that matches
no parameter is an error (a typo should not silently do nothing). The variant modifier `-latentlr<M>` sets it for MLA.

## How to run
```bash
# ≈ 4 min per 3,000-step run on one CPU thread; run variants in separate processes to use more cores
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 5 6 7 8 9 --lengths 1 \
    --more-pairs --probe-every 250 --prev-token --variants attention mla32r32 mla32r32-split mla32r32-upinit \
    mla32r32-latentlr3

# Tiny Shakespeare check of the faster latent lr
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/recall_experiment.py lm --steps 300 --lengths 128 --seeds 0 1 --variants mla32r32 mla32r32-latentlr3
```

## Measured result
MQAR length 64, 8 pairs (32 keys, 32 values, 8 noise tokens), 4 layers, d_model 64, 2 heads of 32, 1 KV head,
batch 32, lr 1e-3, no weight decay, warm-up 100, 3,000 steps, seeds 0–9 (data and init seed = the seed);
"learns" = recall ≥ .9 at the training length; probes logged every 250 steps; guessing ≈ .03 (one of 32 values),
"some stored value" ≈ .2. Previous-token mass = the best layer-head's mean weight on t − 1 over the value tokens
(≈ .10 for uniform attention at this length; the first half of an induction head).

| variant | recall per seed (0 … 9) | learns | 95 % CI | Fisher p vs GQA | max previous-token mass (range over seeds) |
|---|---|---|---|---|---|
| GQA attention | 1.000 .999 1.000 1.000 1.000 · 1.000 1.000 1.000 1.000 .969 | **10 / 10** | .72 – 1.00 | — | .64 – .83 |
| `mla32r32` | .188 .189 .219 .189 .192 · .193 .205 .198 .175 .191 | 0 / 10 | .00 – .28 | **1.1e-5** | .16 – .19 |
| `mla32r32-split` | .163 .190 .192 .177 .197 · .197 .202 .203 .197 .189 | 0 / 10 | .00 – .28 | 1.1e-5 | .17 – .20 |
| `mla32r32-upinit` | .197 .204 .209 .189 .213 · .216 .203 .217 .203 .212 | 0 / 10 | .00 – .28 | 1.1e-5 | .17 – .21 |
| `mla32r32-latentlr3` | .181 .176 .193 .188 .199 · .206 .200 .196 .179 .203 | 0 / 10 | .00 – .28 | 1.1e-5 | .13 – .16 |

GQA solved step (first logged step with accuracy ≥ .9) per seed: 750 750 1000 1000 750 · 750 750 750 750 2500
(median 750); its previous-token head (mass ≥ .5) forms at step 500 on eight seeds, 750 on seed 2 and 1,750 on
seed 9 — at the same probe or one interval (250 steps) before the matching head (answer mass ≥ .5 in some layer).

Tiny Shakespeare, nano preset, context 128, 300 steps, validation loss at 128:

| variant | seed 0 | seed 1 |
|---|---|---|
| GQA attention | 3.024 | — |
| `mla32r32` | 3.066 | 3.055 |
| `mla32r32-latentlr3` | 3.058 | 3.124 |

## What this changes
**The gap is now established.** On a yardstick where GQA learns on every one of ten seeds, plain MLA learns on none
— p ≈ 1.1e-5 — and so do the two part-2a fixes (separate K / V latents, bigger up-projection init). Part 1's
observation holds on every seed: no MLA run ever puts more than .21 on the previous token, while every GQA run builds
a previous-token head (.64 – .83). MLA does not fail at the second half of the induction circuit; it never starts
the first half.

**A faster latent does not help either.** Training `w_dkv` / `w_ukv` 3× faster leaves recall at the "some stored
value" plateau on all ten seeds, and its previous-token mass is even a little lower (.13 – .16). So the failure is
not "the factorised path is too slow to train" at this lr ratio. On Tiny Shakespeare the 3× latent lr is within the
seed noise at 300 steps (−.008 on seed 0, +.069 on seed 1): it does not help language modelling either.

What is left from part 1's list. With one KV head, GQA's key here is a single 32-dim rotary projection of x per
token; `mla32r32` has the same thing (`k_rope`, straight from `w_dkv`) *plus* a 32-dim content key from the RMSNorm'd
latent with no positions, and its values come from the same latent. Part 1's only ablation that learned removed the
latent from both K and V (`nonope+vx`), leaving exactly that GQA-like rotary key. So the suspects are the
position-free content logits (which can swamp the rotary ones that a previous-token head needs) and values squeezed
through the shared latent. Part 2b-iii is to find the smallest change to a real MLA config — latent in both K and V —
that learns on this yardstick (e.g. a learned or zero-initialised scale on the content logits, or no norm on the
latent), now with a test that can tell 10 / 10 from luck.

## Exercises
1. With the baseline at 10 / 10, how many seeds would a variant that truly learns half the time need before
   `fisher_exact` reports p < .05 with probability ≥ .8? Simulate it with `random.binomialvariate`.
2. Sweep `-latentlr1`, `-latentlr10`, `-latentlr30` on three seeds. Does any multiplier move the previous-token mass
   off .15? What happens to the training loss at 30×?
3. Multiply the content (no-RoPE) logits by a learned per-head scalar initialised at 0, so MLA starts as a pure
   rotary-key attention, and rerun `mla32r32` on seeds 0–9. Does layer 0 now build a previous-token head?
4. Run part 1's `nonope+vx` ablation (`scripts/mla_recall_ablation.py`) on this yardstick. Does it still learn on
   every seed at length 64, or was its 1.000 at length 128 also partly luck?
5. Replace `fisher_exact` with Barnard's exact test (unconditional; maximise over the nuisance success rate). How
   much smaller is the p-value for 10 / 10 vs 6 / 10?
