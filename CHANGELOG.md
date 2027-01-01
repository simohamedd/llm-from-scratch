# Changelog

One entry per daily improvement (newest first). Work lands on `develop`; merge `develop` → `main`
when you're happy with it.

## 2027-01-01 — Why plain MLA does not learn MQAR, part 2b-iii-b-2c: keys vs the init draw — the failing seeds are one unlucky draw
- `llm/mla.py` / `llm/config.py`: `ModelConfig(mla_nope_gate_frozen=True)` (needs `mla_nope_gate`) keeps the content
  gate a buffer fixed at 0 — no content logits, same state-dict key, not seen by the optimizer, folds into the merged
  weights. Off by default: existing models, checkpoints and tests unchanged
- `scripts/mla_recall_ablation.py`: `ablation_init(cfg, seed)` builds the `nonope+vx` ablation at a seed and returns
  its weights (global RNG and `MLAttention` left as they were); `load_ablation_init(model, state, part)` copies them
  into a value-skip scaffold (`wv_x` → `W_vx`; `part` = `"all"`, `"vx"` or `"trunk"`)
- `scripts/recall_experiment.py`: MLA modifiers `-gatefreeze` (needs `-nopegate`), `-abinit` / `-abinitvx` /
  `-abinittrunk` (need `-vskip<H>d<D>`), `build_model`; `scripts/train.py --mla-nope-gate-frozen`
- `tests/test_57_mla_key_side.py` (5 tests: defaults + validation + GQA no-op, the frozen gate never moves while a
  free one opens and merged / cached decoding still works, the ablation init gives bit-identical logits to the
  ablation with either gate and `vx` / `trunk` copy exactly their halves, frozen gate + ablation init trains like
  the ablation (12 steps, 1e-4), modifiers + train flag); full suite: 460 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (MQAR yardstick: length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3, pure-skip values
  `mla32r32-nopegate-vskip10000d0-uvramp`): failing seeds 2 / 3 with a frozen gate **.222 / .196** (0 / 2, max prev
  mass .15 / .17); with the ablation's init **1.000 / 1.000** with a trainable gate and with a frozen one (head at
  step 500, acc ≥ .9 at 750 — the frozen one is the ablation); only the ablation's value matrices (`-abinitvx`)
  **1.000 / 1.000**, only the rest of its init (`-abinittrunk`) **1.000 / 1.000**. Learning seed 0 with a frozen
  gate: 1.000 (head at 500). So the keys are not the blocker, and neither are the values: seeds 2 / 3 fail only with
  the scaffold's own joint draw, and a re-draw of either half rescues them; part 2b-iii-a's per-seed `nonope` vs
  `nonope+vx` comparison was confounded by the draw (the `vx` patch re-draws most of the trunk). No Tiny Shakespeare
  run (a diagnostic on MQAR only). Backlog: new part 2d (learn rates over seeds 0–9 instead of two seeds), old 2d →
  2e. Doc: `docs/advanced/mla-key-side.md`

## 2026-12-31 — Why plain MLA does not learn MQAR, part 2b-iii-b-2b: values that start as pure skip — `W_uv c` is not the blocker
- `llm/mla.py` / `llm/model.py`: `ModelConfig(mla_uv_init="zero")` initialises the value rows of `w_ukv` (W_uv) at 0
  (in `GPT.__init__`, no RNG used, so every other weight — the key rows included — starts bit-identical);
  `ModelConfig(mla_uv_ramp=True)` (needs `mla_v_skip`) scales the latent values by `1 - alpha`
  (`MLAttention.latent_v_scale`), so they are handed in exactly as the skip is annealed out. At alpha = 0 the layer is
  plain MLA bit for bit; nothing new is cached or saved. `llm/value_probe.py`: `value_parts` follows the ramp.
  Off by default: existing models, checkpoints and tests unchanged
- `scripts/recall_experiment.py`: MLA modifiers `-uvzero` / `-uvramp` (`-uvramp` without `-vskip<H>d<D>` is an error);
  `scripts/train.py --mla-uv-zero --mla-uv-ramp`
- `tests/test_56_mla_uv_zero.py` (5 tests: defaults + validation + GQA no-op, the zero init touches only the value
  rows incl. split latents and still gets a gradient / share 1.0, the ramp scales the latent part by 1 − alpha, is
  linear and is exactly plain MLA at 0 with cache / merged decoding working, the trainer runs both with no new state
  keys, modifiers + train flags); full suite: 455 passed, 10 skipped (`tokenizers` / `transformers` not installed in
  this run)
- Measured (MQAR yardstick: length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3, `-nopegate`): failing seeds
  2 / 3 — `vskip1000d1000-uvzero` **.213 / .181**, `vskip1000d1000-uvramp` **.218 / .190**, never annealed
  `vskip10000d0-uvramp` (values exactly `W_vx x` for 3,000 steps) **.231 / .198**: 0 / 2 for each, no previous-token
  head (max prev mass .16–.21), where `nonope+vx` learns both — so `W_uv c` in the values is not what stops the head;
  what is left is on the key side (gated content logits, `k_rope` sharing `w_dkv`) or the value-matrix init draw.
  Learning seed 0: 1.000 with both, the head forming with pure-skip values (step 500 with `-uvramp`, 750 with
  `-uvzero`, vs 1,000 for the scaffold). Tiny Shakespeare nano, 300 steps, seed 0, loss @128: `mla32r32` 3.066,
  `-nopegate-vskip100d100` 3.209, `+uvzero` 3.117, `+uvramp` 3.080 — the ramp removes most of the scaffold's cost,
  nothing beats plain MLA (one seed). Backlog: new part 2c (frozen gate / copied value init on pure-skip values), old
  2c → 2d. Doc: `docs/advanced/mla-uv-zero.md`

## 2026-12-30 — Why plain MLA does not learn MQAR, part 2b-iii-b-2a: where the values come from — a never-annealed skip still fails the failing seeds
- `llm/value_probe.py` (new): `value_parts` splits a layer's values into the latent part `W_uv c` and the skip
  `alpha · W_vx x` (GQA: `W_v x`); `value_path_norms` gives per layer the RMS of both and the skip's energy share on
  fixed MQAR sequences (forward pre-hooks, no model change); `value_grad_norms` / `mean_value_grad_norms` the loss
  gradient on the value weights (`wv`, `W_uv` rows of `w_ukv`, `w_vx`), raw and relative to the weight, via
  `torch.autograd.grad` (nothing accumulated, dataset streams untouched)
- `llm/recall.py`: `ProbeLogger(value_norms=True)` logs `skip_share` per layer; `scripts/recall_experiment.py
  --value-norms`; `scripts/value_path_probe.py` (new) prints the numbers at init for any variant, optionally with a
  `scripts/mla_recall_ablation.py` patch (`mla32r32@nonope+vx`, undone afterwards). Off by default, nothing in the
  models changes: existing runs, checkpoints and tests unchanged
- `tests/test_55_value_paths.py` (7 tests: the two parts rebuild the layer output by hand + GQA / no-skip cases,
  share 0 without a skip / falls with alpha / 1 with `W_uv` zeroed / leaves mode and RNG alone, gradients equal
  `backward()` on GQA / skip / split latents without touching `.grad`, reproducible batch mean, the logger does not
  change training, the script incl. an ablation and its undo); full suite: 450 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (MQAR yardstick: length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3): the skip never annealed
  (`mla32r32-nopegate-vskip10000d0`) on the failing seeds 2 / 3: **.197 / .200, 0 / 2** — no previous-token head
  (max prev mass .16 / .20), where `nonope+vx` learns both; the anneal is not what loses them. Skip share: .67 at
  init on every seed; on learning seed 0 layer 1 drops .86 → .67 → .47 at steps 750–1,250 while alpha is still ≈ 1, as
  the head forms (prev .20 → .72); on failing seed 2 it only grows (to .89 in layer 0). Value-weight gradient at init
  (relative, mean of 10 seeds): GQA .15, `mla32r32` .10, `nonope` .10 (identical), `nonope+vx` .10 (learns 4 / 5),
  scaffold `W_uv` .11 — the push at step 0 does not explain who learns; within the scaffold learners vs failures
  rank-sum p = .057 one-sided (a hint at most). Scaffold reruns reproduce part 2b-iii-b-1 (seed 0 .999, seed 2 .218).
  No Tiny Shakespeare run: probes only, no model change. Backlog: part 2b-iii-b-2 split into 2a (this), 2b (zero-init
  `W_uv` in the scaffold), 2c (own down-projection for `k_rope`, shorter holds). Doc: `docs/advanced/mla-value-paths.md`

## 2026-12-29 — Why plain MLA does not learn MQAR, part 2b-iii-b-1: an annealed value skip — MLA with the latent in K and V learns MQAR on 4 / 10 seeds
- `llm/mla.py`: `ModelConfig(mla_v_skip=True)` — a training scaffold: every MLA layer adds a direct value path from
  its input, `v_h = W_uv[h] c_kv + alpha · W_vx[h] x`, with `alpha` a saved buffer starting at 1; `v_skip_at(step,
  hold, decay)` (1 for `hold` steps, then linear to 0) and `set_v_skip(model, alpha)`. At alpha = 0 the layer is
  bit-identical to plain MLA (only `c_kv` / `k_rope` cached; absorption, merged weights, DSA gathering unchanged);
  while alpha > 0 cached decoding, the absorbed path and `merge_weights` refuse. `W_vx` is built after everything
  else in `GPT.__init__`, so the trunk starts from the same weights. Off by default: existing models, checkpoints
  and tests unchanged
- `llm/trainer.py`: `TrainConfig(mla_v_skip_hold=H, mla_v_skip_decay=D)` sets alpha every step (error without
  `mla_v_skip`); `scripts/recall_experiment.py`: MLA modifier `-vskip<H>d<D>` (e.g. `mla32r32-nopegate-vskip1000d1000`);
  `scripts/train.py --mla-v-skip HOLD DECAY`
- `tests/test_54_mla_value_skip.py` (7 tests: defaults unchanged + no-op on GQA, same trunk init / same cache width /
  alpha = 0 is exactly plain MLA, the skip by hand + linear in alpha, cached / absorbed / merged paths refuse the
  skip and work after the anneal incl. query compression / split latents / DSA, schedule values + gradients, the
  trainer anneals alpha and saves it in the checkpoint, variant modifier + train flag); full suite: 443 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (MQAR length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3; learns = recall ≥ .9, as plain MLA
  after the anneal): `mla32r32-nopegate-vskip1000d1000` **4 / 10** (seeds 0 1 4 5: .999 .997 .999 .999; the head
  forms at step 750–1,000 and all four keep it through the anneal, ≥ .965 at step 2,000) — the first MLA runs with
  the latent in K and V to learn MQAR (plain `mla32r32` 0 / 10: p = .087, not significant; GQA 10 / 10: p = .011).
  The six failing seeds never form a previous-token head (max mass ≤ .22). The skip alone (content logits on): no
  head by step 1,250 / 750 on seeds 0 / 3 (stopped). Tiny Shakespeare nano, 300 steps, seed 0: `mla32r32` 3.066,
  `mla32r32-nopegate-vskip100d100` 3.209 — no help at this scale. Backlog: part 2b-iii-b split; DSA-on-MLA rerun now
  uses the scaffold. Doc: `docs/advanced/mla-value-skip.md`

## 2026-12-28 — Why plain MLA does not learn MQAR, part 2b-iii-a: a zero-initialised gate on the content logits does not help — the values through the latent are the blocker
- `llm/mla.py`: `ModelConfig(mla_nope_gate=True)` — a learned per-head scalar `nope_gate` on the content (no-RoPE)
  logits, initialised at 0, so each MLA head starts as rotary-key-only attention (`MLAttention.gate_nope` scales
  `q_nope`; exact on the naive, absorbed and merged paths — `merge_weights` folds it into `W_qlat` — and in the DSA
  indexer's KL target; nothing new cached, trunk init unchanged). Off by default: existing models, checkpoints and
  tests unchanged
- `scripts/recall_experiment.py`: MLA modifier `-nopegate` (e.g. `mla32r32-nopegate`); `scripts/train.py --mla-nope-gate`
- `tests/test_53_mla_nope_gate.py` (7 tests: defaults unchanged, zero init + same trunk weights + same cache width + no-op
  without MLA, g = 0 gives exactly the rotary-only logits and ignores `W_uk`, per-head blend of rotary and full
  logits, naive = absorbed = merged and cached decoding = full forward incl. query compression / split latents / DSA,
  the gate gets gradient while `W_uk` does not at g = 0 and a gated model trains, variant modifier + train flag); full
  suite: 436 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3; learns = recall ≥ .9):
  `mla32r32-nopegate` **0 / 5** (.176–.199, max previous-token mass .16–.19; p ≈ 3.3e-4 vs GQA's 10 / 10). Part 1's
  ablations on this yardstick: `nonope` (latent in the values only) 0 / 5, `nonope+vx` (latent nowhere) **4 / 5**
  (p = .048 vs `nonope`), `nonope+nonorm` 0 / 2, `nonope` with `W_uv` std 1/sqrt(d_c) 0 / 3, `nonope` with a 64-dim
  latent 0 / 3 — the content logits are not the blocker, values read through the latent are. Tiny Shakespeare nano,
  300 steps, seed 0: `mla32r32` 3.066 (same as part 2b-ii), `-nopegate` 3.103 — no help. Backlog: part 2b-iii split;
  2b-iii-b = make values through the latent learn. Doc: `docs/advanced/mla-nope-gate.md`

## 2026-12-27 — Why plain MLA does not learn MQAR, part 2b-ii: GQA 10 / 10, MLA 0 / 10 on every variant (Fisher p ≈ 1.1e-5)
- `llm/recall.py`: `fisher_exact(k1, n1, k2, n2)` — two-sided Fisher exact test on two seed counts (hypergeometric,
  same convention as `scipy.stats.fisher_exact`, no new dependency)
- `llm/model.py`: `GPT.configure_optimizer(..., lr_mults={fragment: mult})` puts matching parameters in their own
  AdamW groups with `"lr_mult"` (unknown fragments are an error, Muon refuses it); `llm/trainer.py`:
  `TrainConfig(lr_mults=...)`, every group's lr = schedule · `lr_mult`. Default `None`: the old two groups, unchanged
- `scripts/recall_experiment.py`: MLA modifier `-latentlr<M>` (`w_dkv` / `w_ukv` at M × lr, e.g.
  `mla32r32-latentlr3`); the reliability summary adds the Fisher p-value of each variant against the first one
- `tests/test_52_mla_vs_gqa_seeds.py` (6 tests: Fisher known values / brute-force enumeration / symmetries / the
  5-of-10 significance threshold, default optimizer groups unchanged, `lr_mults` groups cover every parameter once
  with the right decay, a 4× multiplier moves only the latent weights ~4× on the first step and 1.0 = no multiplier,
  `-latentlr` parsing + summary output, end-to-end MQAR run); full suite: 429 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (MQAR length 64, 8 pairs, 4 layers d_model 64, 3,000 steps, lr 1e-3, seeds 0–9; learns = recall ≥ .9):
  GQA attention **10 / 10** (CI .72–1.00, median solved step 750, seed 9 at 2,500); `mla32r32` 0 / 10 (.175–.219),
  `mla32r32-split` 0 / 10 (.163–.203), `mla32r32-upinit` 0 / 10 (.189–.217), `mla32r32-latentlr3` 0 / 10
  (.176–.206) — each p ≈ 1.1e-5 vs GQA. Max previous-token mass: GQA .64–.83 on every seed, MLA ≤ .21 on every run
  (≤ .16 with the 3× latent lr). Tiny Shakespeare nano, 300 steps: `mla32r32` 3.066 / 3.055 (seeds 0 / 1) vs
  `-latentlr3` 3.058 / 3.124 — no help; GQA 3.024 (seed 0). Doc: `docs/advanced/mla-vs-gqa-seeds.md`

## 2026-12-26 — Why plain MLA does not learn MQAR, part 2b-i: GQA learns MQAR reliably at length 64, and length 128 is a coin flip
- `llm/recall.py`: `wilson_interval(k, n)` (95 % Wilson score interval for a success count, not degenerate at 0 / n
  or n / n) and `seed_reliability(rows, key="len_x1", threshold=.9)` (per variant: runs, learned, rate, interval,
  failed seeds, median solved step)
- `scripts/recall_experiment.py`: prints the reliability summary whenever `mqar` runs more than one seed;
  `--data-seed` / `--init-seed` pin the MQAR batch order or the model initialisation while `--seeds` varies the other
  (rows gain `data_seed` / `init_seed`); `--warmup N` (default unchanged: `min(100, steps // 10)`). Defaults and
  existing commands unchanged
- `tests/test_51_mqar_reliability.py` (5 tests: Wilson textbook values and edge cases, counts / order / threshold /
  key of `seed_reliability`, script defaults unchanged, pinning both seeds makes two runs identical and the summary
  prints only for >1 seed, flags present); full suite: 423 passed, 10 skipped (`tokenizers` / `transformers` not
  installed in this run)
- Measured (GQA attention, 4 layers d_model 64, 8 pairs unless noted, 2,000 steps, lr 1e-3; learns = recall ≥ .9):
  length 128 with **4** pairs 0 / 5 (all stuck at .30–.31); length 128, 4,000 steps + warm-up 500 on part 2a's
  failing seeds 1 / 2 / 4: 0 / 3 (.211 .218 .230); init-vs-data grid at length 128: data seed 0 learns with init 1
  (.998) but not 2 / 4, init 0 learns with data seed 4 (.987) but not 1 / 2 — 4 of 11 runs learn (CI .15–.65), set
  jointly by both. **Length 64: 9 / 10 seeds** at 2,000 steps (CI .60–.98, median solved step 750); the tenth (seed 9)
  forms its head late (step 1,500, .883) and reaches .969 at 3,000 steps. Backlog: part 2b split into 2b-ii (MLA vs
  GQA over 10 seeds on length 64 / 3,000 steps) and 2b-iii. No Tiny Shakespeare run: nothing in the model changed.
  Doc: `docs/advanced/mqar-reliability.md`

## 2026-12-25 — Why plain MLA does not learn MQAR, part 2a: separate K / V latents, a bigger up-projection init, and GQA's 1.000 was one lucky seed
- `llm/mla.py`: `ModelConfig(mla_split_kv=True)` — one RMSNorm'd latent each for keys and values (`[c_k ; c_v]`,
  cache 2·d_c + d_r), built as one 2·d_c latent whose up-projection has its cross blocks masked to zero
  (`MLAttention._ukv_weight`, `MLAttention.latent`), so the cache, absorption, `merge_mla_weights()` and DSA's gathered
  decoding work unchanged; `ModelConfig(mla_up_std=s)` redraws `W_uk` / `W_uv` from N(0, s²) after the usual init
  (0 = off). Both off by default: existing models, checkpoints and tests unchanged
- `scripts/recall_experiment.py`: MLA modifiers `-split` / `-upinit` (s = 1/sqrt(d_c)), e.g. `mla32r32-split-upinit`;
  `scripts/train.py --mla-split-kv --mla-up-std`; `scripts/mla_recall_ablation.py` goes through `_ukv_weight`
- `tests/test_50_mla_split_kv.py` (8 tests: defaults unchanged, split shapes / cache width / mask, scores ignore the
  value latent and the cross blocks get no gradient, split layer = hand-written two-latent attention, naive = absorbed
  = merged and cached decoding = full forward incl. query compression and DSA, `mla_up_std` redraws only `w_ukv` and is
  a no-op without MLA, a split model trains, variant modifiers); full suite: 418 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (MQAR length 128, 8 pairs, 4 layers d_model 64, 2,000 steps; guessing ≈ .13–.2): seed 0 `mla32r32-split`
  .200, `mla32r32-upinit` .199, `mla32r32-split-upinit` .210, `mla32-split-upinit` .213 — max previous-token mass
  ≤ .23, no induction head. Seed control: GQA attention learns on seeds 0 and 3 only (1.000, .991; .208 / .213 / .197
  on seeds 1, 2, 4) — 2 / 5 — vs `mla32r32` 0 / 5 (.196–.221), not a significant gap (Fisher p ≈ .44). Consistent
  across seeds: every GQA run builds at least a partial previous-token head (.32–.64), no MLA run above .19.
  Tiny Shakespeare nano, 300 steps, seed 0: GQA 3.024, `mla32` 3.117, `mla32-split` 3.059. Backlog: part 2b first
  finds an MQAR setting where GQA learns on every seed. Doc: `docs/advanced/mla-split-kv.md`

## 2026-12-24 — Why plain MLA does not learn MQAR, part 1: no previous-token head, and the latent is in the way
- `llm/recall.py`: `previous_token_mass` (per softmax-attention layer, the best head's mean weight on t − 1 over the
  MQAR value tokens — the first half of an induction head; ≈ .09 for uniform attention at length 128, ≈ 1 for a
  previous-token head), `ProbeLogger(prev_token=True)` logs it as `"prev_mass"` (off by default: rows unchanged)
- `scripts/recall_experiment.py`: variants `mla<D>r<R>` (RoPE width; `mla<D>` keeps 16), flag `--prev-token`
  (+ `prev_token_step` in `--json`)
- `scripts/mla_recall_ablation.py` (new diagnostic): patches `MLAttention` in its own process — `nonorm`, `ropeall`,
  `nonope` (no content logits), `vx` (values from x), `scale` (1/sqrt(d_r)), combined with `+` — and runs
  `recall_experiment.py`. Nothing in `llm/` changes behaviour
- `tests/test_49_mla_recall.py` (8 tests: probe = hand computation on GQA and MLA, uniform attention gives the
  harmonic baseline, a pure previous-token pattern gives 1, logger rows + bit-identical weights with the probe,
  variant names, ablation names, `nonope` / `vx` / both make the output ignore the latent's key / value rows and the
  patch is undone, `scale` = hand-written attention); full suite: 410 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR length 128, 8 pairs, 4 layers d_model 64, 2 heads of 32, seed 0, 2,000 steps; guessing ≈ .13–.2):
  GQA attention 1.000, its layer-0 previous-token head ≥ .5 from step 750 (.58 at the end), the same step the
  layer-1 matching head forms. MLA: d_c 32 / d_r 16 .209, d_r 32 .196, d_c 128 .200, lr 3e-3 .217, 4,000 steps .215
  — no MLA layer ever puts more than .20 on the previous token. Ablations: `nonorm` .112, `ropeall` .196, `scale` .217,
  `nonope` .188, `vx` .229, `nonope+vx` on d_r 16 .208, `nonope+vx` on d_r 32 **.998** (GQA-like trajectory, solved at
  step 1,000), `nonope+vx+scale` .999. MLA learns the lookup only with the latent out of both K and V and a rotary key
  as wide as a GQA head; the mechanism (sharing, factorised init, lr) is the next backlog item, and DSA on MLA waits
  for it. Doc: `docs/advanced/mla-recall.md`

## 2026-12-23 — DSA training dynamics: the failing runs pick the answer from step 100, but indexer and attention agree too early
- `llm/trainer.py`: `train(..., on_step=fn)` — optional hook called as `fn(step, model)` at every step 0..max_steps,
  before that step's update and after the DSA schedules are set (main rank only). Default `None`, nothing changes
- `llm/recall.py`: `ProbeLogger` (an `on_step` hook: every N steps records accuracy, the current exploration keys,
  `dense_mass` per attention layer and, for DSA, `hit` / `kept_mass` / `stored_hit` / `pairs_share` / `local_share`;
  runs under `torch.random.fork_rng` so the training run is bit-identical with or without it), `answer_mass` (dense
  mass on the answer for every softmax-attention layer of any model), `selection_layout` (where each indexer's top-k
  goes: stored value, pairs block, k most recent), `first_step` (first logged step a probe passes a threshold)
- `scripts/recall_experiment.py`: `--probe-every N` (trajectories printed and written to `--json` as `history`, plus
  `induction_step` / `solved_step`)
- `tests/test_48_dsa_training_dynamics.py` (7 tests: hook sees every step before its update, logging leaves the weights
  bit-identical under exploration, logger rows + exploration schedule + plain-model rows, `answer_mass` = the probe's
  `dense_mass`, `selection_layout` checked by hand + full selection, `first_step`, script flag); full suite: 402
  passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR length 128, 8 pairs, k=16, 2,000 steps, seed 0, probes every 100 steps): final recall dense .998,
  DSA .210, DSA + all-keys KL .206, DSA + explore 16 → 0 / 1,000 .998 (same as the earlier runs, so logging did not
  perturb training). Induction head (layer-1 dense mass ≥ .5) at step 700 for both dense and explore 16 → 0
  (accuracy ≥ .9 at 900 / 800): exploration does not delay it. In both failing runs layer 1's indexer holds the stored
  value for 99 % of queries at step 100 and 100 % from step 300, with 58–82 % of its keys in the 16-token pairs block —
  the answer is in the selection from the start. What differs: their `kept_mass` reaches .90 by step 300 while the
  attention's mass on the answer sits at .11–.12 (≈ 1/8, as if spread over the 8 pairs — not measured directly), a
  stable plateau; in the successful run `kept_mass` stays .36–.42 until step 500 and jumps to .95 in the same 100
  steps as the head forms. New backlog item to test the "agree too early" reading. Doc:
  `docs/advanced/dsa-training-dynamics.md`

## 2026-12-22 — DSA on top of MLA (DeepSeek-V3.2's pairing): the indexer picks which cached latents the absorbed attention reads
- `llm/mla.py`: `MLAttention` gets a lightning indexer when `dsa_topk > 0` (`_select`: top-k mask in training / prefill;
  when decoding one token the k selected latents `c_kv` and rotary keys are gathered from the cache, so the absorbed
  attention — unmerged or merged weights — reads k latents instead of S), `latent_logits` (main logits in latent space,
  q_lat·c + q_rope·k_rope, soft-capped) for the indexer's KL target, `dense_logits` for probes
- `llm/sparse_attention.py`: `partial_rope` (index heads rotate only the `mla_rope_dim` dims the MLA RoPE tables cover,
  like V3.2's indexer; full RoPE for GQA as before), `indexer_kl_from_logits` (`indexer_kl` now calls it, same
  numbers), `softmax_attention_blocks`; `selection_recall` / `indexer_masks` / `attention_probs` / `stored_pair_probe`
  cover MLA layers. `llm/model.py`: DSA no longer refused with MLA (needs `head_dim >= mla_rope_dim`); still refused
  with sliding windows / grad checkpointing. Defaults unchanged
- Scripts: `scripts/sparse_attention_experiment.py --mla D`, `scripts/recall_experiment.py` variants `mla<D>` /
  `mla<D>-<variant>`, new `scripts/dsa_mla_decode_benchmark.py`
- `tests/test_47_dsa_mla.py` (12 tests: indexer on every MLA layer with the same trunk + refusal + partial RoPE,
  k ≥ S and dense warm-up = plain MLA, layer output = latent attention over the selected latents written by hand,
  decoding reads exactly k latents and matches the full forward for plain / soft-capped / query-compressed MLA with
  merged and unmerged weights + cache cut / rollback, padded batch = single rows, latent logits = naive q·k and the KL =
  `indexer_kl`, only the indexer learns from the KL + exploration anneal + probes); `test_43` no longer expects MLA to
  be refused; full suite: 395 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (Tiny Shakespeare, nano on MLA d_c 64 / d_r 16, 400 steps, seed 0): dense MLA 2.8802; DSA k=32 + 100
  warm-up 2.8818 (+0.002), k=16 + warm-up 2.8753, k=16 sparse from step 0 2.8753 (−0.005) — a tie, as on GQA; indexer
  keeps .844 / .742 / .764 of the dense attention mass vs .767 / .643 / .692 for the k most recent latents. MQAR
  (length 128, seed 0, 2,000 steps): plain MLA d_c 32 .209 and d_c 64 .224, MLA + DSA k=16 with explore 16 → 0 .211 —
  the MLA trunk never formed the induction head (probe: dense mass on the answer ≤ .12), so DSA had nothing to find;
  new backlog item. Decoding (random weights, 1 thread, k=64): 1.9–2.4× fewer cached numbers read per token at
  S = 512–4,096 but 2.01 → 3.92 / 3.38 → 7.69 / 4.23 → 7.82 ms per token, i.e. ~2× slower in plain PyTorch at this
  size (top-k sort + indexer outweigh the tiny latent attention). Doc: `docs/advanced/dsa-mla.md`

## 2026-12-21 — DSA exploration schedule: 4 random keys on average are enough if they come early; the all-keys KL fails in the trunk
- `llm/sparse_attention.py`: `explore_at(step, start, N)` (linear decay of the exploration keys to 0 over N steps),
  `set_explore`, `indexer_masks` (the eval top-k of every DSA layer); `selection_recall` now shares the
  input-capturing helper `_attention_inputs` (same numbers)
- `llm/trainer.py`: `TrainConfig(dsa_explore_anneal=0)` — when > 0, `ModelConfig.dsa_explore` is the starting number of
  random keys and decays to 0 over that many steps; refused on a model without exploration. Default unchanged
- `llm/recall.py`: `answer_positions` (the earlier positions holding each MQAR query's answer) and `stored_pair_probe`
  (per DSA layer: does the top-k contain the answer, dense attention mass on the answer, kept dense mass)
- `scripts/recall_experiment.py`: variants `dsa<K>-explore<n>-anneal<N>`, flag `--probe`
- `tests/test_46_dsa_explore_schedule.py` (6 tests: schedule values + `set_explore`, the trainer sets 8, 6, 4, 2, 0, …
  per step and refuses a model with nothing to anneal, answer positions hold the right value right after a copy of the
  key and include the stored pair, `indexer_masks` is causal with exactly min(k, t+1) keys and no exploration in eval,
  probe bounds + full selection hits every answer, variant parsing); full suite: 383 passed, 10 skipped
  (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR length 128, 8 pairs, 4 layers d_model 64, k=16, 2,000 steps, seed 0, no dense warm-up; guessing ≈
  0.13–0.2): explore 12 **1.000** (explore 8 was .215, so the threshold is between 8 and 12); explore 32 → 0 over 500
  steps **.998** (4× length .775, 2× pairs .914) and 16 → 0 over 1,000 steps **.998** (.816 / .872), both with 4 extra
  keys per query on average (constant explore 4 fails) and at least as good as constant explore 16 (rerun: .998 / .764
  / .880, identical to yesterday). Probe: in every model, failing or not, layers 0–1's indexers pick an answer for
  100 % of queries; in the successful models layer 1's dense attention puts .84–.87 of its mass on the answer, in plain
  DSA and the all-keys-KL model only .11–.12 — the trunk never formed the induction head, the indexer is not the
  bottleneck. New backlog item: log the probe during training. Doc: `docs/advanced/dsa-explore-schedule.md`

## 2026-12-20 — DSA without a dense warm-up: 16 random exploration keys find the far pairs, an all-keys KL does not
- `llm/sparse_attention.py`: `explore_mask` (the top-k plus n random unselected causal keys per query) and two opt-in
  training-only knobs: `ModelConfig(dsa_explore=n)` (each query also reads n random keys it did not pick, and they enter
  the indexer's KL target) and `ModelConfig(dsa_kl_target="all")` (attention stays sparse, the indexer is distilled
  against the dense softmax of the same q·k on all keys). Defaults (`0`, `"selected"`) unchanged; eval / generation
  always use the plain top-k; bad values are refused
- `scripts/recall_experiment.py`: variants `dsa<K>-explore<n>`, `dsa<K>-klall`, combinable with `-warm<N>`
- `tests/test_45_dsa_explore.py` (6 tests: defaults + config round-trip + refusals, `explore_mask` adds exactly
  min(n, free) causal keys and is random, exploration is training-only and exploring every key = the dense warm-up's
  loss, the KL gradient is zero on unpicked keys under DeepSeek's target but not under the all-keys target or for
  explored keys, all-keys KL keeps the sparse logits and equals the dense KL in layer 0, variant parsing); full suite:
  377 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR length 128, 8 pairs, 4 layers d_model 64, k=16, 2,000 steps, no dense warm-up; guessing ≈ 0.13–0.2):
  explore 16 on seed 0 **.998** (100 % at ≥ 64 tokens back), better than the 300-step warm-up past the training length
  (4×: .764 vs .679; 16 pairs @256: .880 vs .792, dense .829); explore 4 .213 / .204 and explore 8 .215 stay at
  guessing level; all-keys KL .206 / .213 does not help (likely because the sparse trunk never learns q·k for keys it
  never reads, so there is nothing to distil). Seeds 1 / 2, where dense attention itself fails, fail for every variant.
  Exploration doubles the keys read per query in training (32 vs 16); inference unchanged. New backlog item:
  exploration schedule + threshold. Doc: `docs/advanced/dsa-explore.md`

## 2026-12-19 — DSA vs sliding window on long-range recall: same 16 keys, very different reach
- `llm/recall.py`: `query_distances` (query position − position of its stored key in an MQAR batch) and
  `recall_by_distance` (exact recall split into distance buckets, same sequences as `recall_accuracy`, so the
  count-weighted bucket mean equals it)
- `scripts/recall_experiment.py mqar`: new variants `window<W>` (sliding window), `dsa<K>` (DeepSeek Sparse Attention
  top-K) and `dsa<K>-warm<N>` (after N dense warm-up steps) via `parse_variant`; `--distance-edges` adds the distance
  split at every length; `--more-pairs` may be empty. Existing variants and defaults unchanged
- `tests/test_44_dsa_recall.py` (4 tests: distances point at the stored key and its value is the target, buckets add up
  to `recall_accuracy` and edges are left-inclusive, a window-4 model's logits are exactly unchanged when every token
  more than 2·(4−1) back is replaced while DSA k=4's are not, variant-name parsing + refusals); full suite: 371 passed,
  10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (MQAR, length 128, 8 pairs, 4 layers d_model 64, 2,000 steps, seeds 0 / 1 / 2; guessing a stored value
  ≈ 0.13–0.2): dense attention 1.000 / .208 / .213 — the induction head formed on seed 0 only (4,000 steps did not
  rescue seeds 1 / 2); sliding window 16 .180 / .163 / .166 (never learns, at any distance); DSA k=16 sparse from step 0
  .209 / .208 (never finds the pairs: the KL target only covers keys it already picked); DSA k=16 + 300 dense warm-up
  steps **.999** / .212 / .224 — on seed 0 100 % up to 63 tokens back and 99.8 % beyond 64, i.e. a tie with dense
  attention at 1/8 of the keys. At 4× length (512): dense .781, DSA .641 (≥ 64 back: .755 vs .641); 16 pairs at 256:
  dense .829, DSA .792. DSA steps 2.5× slower on CPU (no sparse kernel). New backlog item: DSA without a dense warm-up.
  Doc: `docs/advanced/dsa-recall.md`

## 2026-12-18 — DeepSeek Sparse Attention: a lightning indexer picks the top-k keys (DeepSeek-V3.2)
- Backlog was empty and the radar page has not run yet, so this item was added to `ROADMAP.md` as a notable 2025
  technique, together with two follow-ups (long-range recall vs a sliding window, DSA on top of MLA)
- `llm/sparse_attention.py`: `LightningIndexer` (H_I ReLU index heads, one shared LayerNorm'd key, per-token head
  weights, RoPE; own `cache.index_k`), `topk_indices` / `topk_mask` (stable tie-break towards the most recent key —
  plain `torch.topk` broke ReLU ties differently in full forward vs decoding), `sparse_attention` (mask on SDPA or the
  soft-cap / sink path for training and prefill; decoding gathers only the k selected keys), `indexer_kl` (KL from the
  head-summed main attention on the selected keys, detached target and detached indexer input), `set_sparse`,
  `selection_recall` (dense attention mass kept by indexer / most-recent / random top-k)
- `ModelConfig(dsa_topk=0)` (default unchanged), `dsa_index_heads`, `dsa_index_weight`; `TrainConfig(dsa_dense_steps)`
  for DeepSeek's dense warm-up; indexers built after the trunk so the trunk starts from the dense model's weights;
  prefix-cache snapshots / cuts and speculative rollback trim the indexer keys; refused with sliding windows, MLA,
  gradient checkpointing and HF export; `scripts/train.py --dsa-topk / --dsa-index-heads / --dsa-dense-steps`; new
  `scripts/sparse_attention_experiment.py`
- `tests/test_43_sparse_attention.py` (12 tests: default unchanged + parameter count + identical trunk + refusals,
  top-k mask = per-row `topk` and ties → sliding window, indexer score formula by hand, k ≥ context = dense and
  dense warm-up mode = dense model, layer output = softmax over the selected keys written out by hand, cached gathered
  decoding = full forward for plain / soft-cap / sinks / gated attention plus cache trimming, padded batch = single
  rows, KL = 0 for a perfect indexer, the KL trains only indexer weights + training with warm-up improves recall +
  config round-trip); full suite: 367 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (nano, Tiny Shakespeare vocab 512, context 128, 400 steps, seeds 0 / 1; noise floor ≈ 0.03): dense
  2.8503 / 2.8726 (mean 2.8615); DSA k=32 2.8342 / 2.8373 (**−0.026**), k=32 + 100 dense warm-up steps −0.000,
  k=16 −0.026, k=16 + warm-up −0.008 — a tie with dense at 4–8× fewer keys per query. The indexer's top-k keeps
  73–89 % of the dense attention mass vs 68–83 % for the same number of most-recent keys (every run) and 29–46 % for
  random keys; switching the selection off after training moves the loss ≤ 0.008. But plain sliding windows of the
  same size do better here (window 32 −0.042, window 16 **−0.049**): at 128 tokens a recency prior wins, DSA's case is
  long context. Steps 1.7–1.9× slower on CPU (masked dense attention + indexer, no sparse kernel), +84K indexer params.
  Doc: `docs/advanced/sparse-attention.md`

## 2026-12-17 — Kimi Linear's low-rank sigmoid output gate for KDA (and why its initial bias decides everything)
- `llm/kda.py`: `KimiDeltaAttention.output_gate` — `ModelConfig(kda_out_gate="silu")` (default unchanged: inherited
  full-rank `SiLU(W_z x)`), `"sigmoid"` (same `W_z`, sigmoid activation — isolates the activation change) and
  `"lowrank_sigmoid"` (Kimi Linear: `sigmoid(W_up W_down x + b)`, d_model → head_dim → H·head_dim with a bias, `W_z`
  removed: −8,064 params per nano layer); `kda_out_gate_bias` sets that bias's initial value (default 0)
- `llm/gated_deltanet.py`: the output gate moved into `GatedDeltaNet.output_gate` (same numbers);
  `scripts/train.py --kda-out-gate / --kda-out-gate-bias`; `kda-sig` / `kda-lrsig` / `kda-lrsig-b3` variants in
  `scripts/deltanet_experiment.py`
- `tests/test_42_kda_output_gate.py` (9 tests: default unchanged + layout + parameter count + same state size + bad
  value refused, bias init sets the starting gate and changes nothing else, base gate is exactly SiLU, sigmoid gates
  stay in [0, 1] where SiLU does not, low-rank gate with `W_z = W_up·W_down` = full-rank sigmoid model, cached decoding
  = full forward and padded batch = single rows for both sigmoid gates, training + gate gradients + config round-trip);
  full suite: 355 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (nano, all-KDA, Tiny Shakespeare vocab 512, 400 steps, seeds 0 / 1 / 2; noise floor ≈ 0.03): SiLU
  2.7425 / 2.7469 / 2.7747 (mean **2.7547**); full-rank sigmoid 2.8731 / 2.8877 / 2.9004 (**+0.132**, every seed);
  Kimi's low-rank sigmoid with bias 0 2.9101 / 2.8778 / 2.9824 (**+0.169**); the same with the bias initialised at −3
  2.7539 / 2.7385 / 2.7437 (mean **2.7454, −0.009 — a tie within noise**, 3.3 % fewer params). `sigmoid(0) = ½` opens
  every gate halfway at step 0 while `SiLU` of a small input starts near 0; starting the gates almost shut removes the
  whole gap. The Kimi-faithful defaults stay unchanged and the −3 bias is opt-in. Doc: `docs/advanced/kda-output-gate.md`

## 2026-12-16 — Two-level chunks for Kimi Delta Attention (64-token chunks, no overflow)
- `llm/kda.py`: `chunk_kda_two_level` (64-token chunks split into 16-token sub-chunks: explicit per-channel decay
  tensor inside a sub-chunk, `exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s)·exp(Γ_s − Γ_j)` around the earlier sub-chunk's end `s`
  between them — both factors ≤ 1, so the 6 off-diagonal blocks are plain matmuls and nothing overflows);
  `chunk_kda` refactored into shared helpers `_split_chunks` / `_pairwise_explicit` / `_scan_chunks` (same results)
- `ModelConfig(kda_chunk="flat")` (default unchanged; `"two_level"` swaps the kernel, no parameter change),
  `scripts/train.py --kda-chunk`, `kda-2l` variant in `scripts/deltanet_experiment.py`, new
  `scripts/kda_kernel_benchmark.py`
- `tests/test_41_kda_two_level.py` (10 tests: off-diagonal blocks = explicit tensor for sub-chunks 1 / 4 / 8 / 16,
  kernel = token loop = flat kernel for chunk/sub 64/16, 16/4, 20/6, 7/3, 1/1, 128/32 incl. split sequences,
  gradients of q / k / v / gate, decay up to e⁻⁴⁰ per token stays finite and exact, model flag gives the same logits
  and cached decoding, bad flag refused); full suite: 346 passed, 10 skipped (`tokenizers` / `transformers` not
  installed in this run)
- Measured, kernel (4 heads × 32 dims, CPU 2 cores, fwd+bwd): 32×128 0.120 → 0.126 s (0.95×), 8×512 0.160 → 0.145 s
  (1.10×), 2×2048 0.296 → **0.198 s (1.50×)**; forward alone not faster. Nano all-KDA training at context 128: 408 →
  443 s (8 % slower) — it only pays off on long sequences
- Measured, noise floor (nano all-KDA, 400 steps, seed 0, same weights and data): four exactly-equivalent kernels
  (flat C=16 / C=8, two-level sub 16 / 32) end at 2.7406 / 2.7671 / 2.7668 / 2.7572 — a **0.026** spread from float
  rounding alone, larger than yesterday's −0.019 all-KDA vs all-DeltaNet gap, which `docs/advanced/kda.md` now flags
  as within noise. Backlog: the KDA item is split; Kimi's low-rank sigmoid output gate is next, to be judged against
  this noise floor. Doc: `docs/advanced/kda-two-level.md`

## 2026-12-15 — Kimi Delta Attention: a decay gate per key channel in the delta rule (Kimi Linear)
- `llm/kda.py`: `chunk_kda` (chunkwise delta rule with `log α` of shape `(B, H, T, d_k)`: the in-chunk decay
  `exp(Γ_t − Γ_j)` moves inside the `k·k` / `q·k` products, built as an explicit masked `(C × C × d_k)` tensor —
  every exponent ≤ 0, so no overflow — and both products come from one matmul; 16-token chunks, since chunk 64 was
  9× slower on CPU), `KimiDeltaAttention` (subclass of `GatedDeltaNet`: β projection + low-rank channel gate
  d_model → head_dim → H·d_k, `log α = −exp(A_log[h])·softplus(f(x) + dt_bias[h, c])`; conv, q/k norm, output gate,
  recurrent cache and padded batches inherited), `channel_decay_stats` (mean α, channel spread, slowest / fastest
  memory length per layer)
- `ModelConfig(deltanet_gate="head")` (default unchanged; `"channel"` = KDA); `recurrent_gated_delta_rule` accepts a
  per-channel gate; `GatedDeltaNet.delta_rule` hook; `scripts/train.py --deltanet-gate`; `kda-hybrid` / `kda` variants
  in `scripts/deltanet_experiment.py` and `scripts/recall_experiment.py` (opt-in, defaults unchanged)
- `tests/test_40_kda.py` (12 tests: layout + parameter count + same state size + bad-gate refusal, one step by hand
  `S = (I − βkkᵀ) Diag(α) S0 + βkvᵀ`, chunked = recurrent for chunk 1 / 4 / 7 / 64 incl. split sequences and gradients
  of q / k / v / gate, equal channels = Gated DeltaNet, cached decoding = full forward, padded batch = single rows,
  rollback refusal, training + gate gradients + decay stats); full suite: 336 passed, 10 skipped (`tokenizers` /
  `transformers` not installed in this run)
- Measured (nano, Tiny Shakespeare vocab 512, 400 steps, seeds 0 / 1): all DeltaNet 2.7592 / 2.7648 → all KDA
  **2.7406 / 2.7452** (−0.019 on both seeds, best model in the table, +3.3 % params); hybrid 3:1 2.7645 / 2.7730 →
  KDA hybrid 2.7790 / 2.7438 (mixed, −0.007 mean, within noise); attention 2.860. Steps 1.4× slower than head-wise
  DeltaNet on CPU, same inference state size. An MQAR capacity comparison is left as an exercise (≈ 30 min / seed).
  Next backlog item queued: two-level chunking + Kimi's low-rank sigmoid output gate. Doc: `docs/advanced/kda.md`

## 2026-12-14 — Recall and long-context evaluation: attention vs Gated DeltaNet hybrid vs all DeltaNet
- `llm/recall.py`: `mqar_batch` (Zoology multi-query associative recall: N key-value pairs, then noise with
  "k v" queries in random slots; only the value after each query key is scored, −100 elsewhere; queries drawn with
  replacement because asking every pair once let attention answer the last queries by elimination — 100 % on the
  4th query, 32 % on the 1st, no induction head), `MQARDataset` (the `.batch()` interface `llm.trainer.train` uses),
  `recall_accuracy` (exact argmax recall, any length), `ensure_length` (grows the plain RoPE table so models run past
  their training length), `lm_loss_by_length` (next-token loss on 1× / 2× / 4× windows of real text)
- `scripts/recall_experiment.py mqar | lm` (attention / hybrid 3:1 / all DeltaNet, `--seeds`, `--json`). MQAR
  default lr 1e-3: at 3e-3 the attention model stayed near the guess-among-stored-values level (33 % at 1,500 steps)
- `tests/test_39_recall.py` (6 tests: task layout + targets = stored values + noise elsewhere, reproducible train/val
  generators, accuracy at 5× the training length for attention and hybrid, `ensure_length` leaves short-sequence
  outputs unchanged, an oracle lookup scores 100 %, a 2-layer attention model learns 4-pair MQAR > 60 % on CPU);
  full suite: 324 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured, MQAR (4 layers, d_model 64, 2 heads × 32 dims, trained at length 64 with 8 pairs, 2,000 steps, seeds
  0 / 1): at the training length attention 100 %, hybrid 99.5 %, all DeltaNet 99.9 %. At 2× / 4× / 8× the length
  attention drops to 94 % / 84 % / **54 %**; hybrid and all DeltaNet stay at **≥ 99.9 %** at 8×. With 16 / 32 pairs
  (32 = d_k) in 2× / 4× longer sequences: hybrid 94.8 % / **64.9 %**, all DeltaNet 93.5 % / 61.7 % (hybrid ahead on
  both seeds at 32 pairs, mixed at 16), attention 64.5 % / 20.6 % (confounded by the longer sequence)
- Measured, Tiny Shakespeare (nano, vocab 512, trained at context 128, 400 steps, seed 0), val loss at 128 / 256 /
  512 tokens: attention 2.878 / 3.055 / **3.484** (+0.61 at 4×), hybrid 2.755 / 2.712 / 2.711, all DeltaNet
  2.754 / 2.730 / 2.713 (more context helps, nothing breaks). Small models and short runs: the method carries over,
  the exact margins may not. Doc: `docs/advanced/recall-eval.md`

## 2026-12-13 — Gated DeltaNet: linear-attention layers in a hybrid 3:1 stack (Qwen3-Next, Kimi Linear)
- `llm/gated_deltanet.py`: `recurrent_gated_delta_rule` (token-by-token reference: `S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1}
  + β_t k_t v_tᵀ`, `o_t = S_tᵀ q_t`), `chunk_gated_delta_rule` (chunks of 64: the intra-chunk corrections solve a unit
  lower-triangular system with `torch.linalg.solve_triangular`, only the state is carried across chunks),
  `causal_conv` (streaming depthwise conv), `GatedDeltaNet` (Qwen3-Next layout: fused qkv → short causal conv + SiLU →
  L2-normed q/k → `log α = −exp(A_log)·softplus(a + dt_bias)`, `β = sigmoid(b)` → per-head RMSNorm × SiLU(z) → W_o,
  no RoPE), `is_deltanet_layer`, `state_bytes`
- `ModelConfig(deltanet_ratio=0, deltanet_conv=4)` (default off, existing models unchanged): N DeltaNet layers per
  attention layer. `KVCache.rec` holds a fixed-size `(conv buffer, S)` per DeltaNet layer; cached decoding and
  left-padded batched generation work (pads leave the state untouched); speculative rollback raises, the prefix cache
  only reuses whole entries; refused by the HF export; MTP blocks stay attention; `scripts/train.py --deltanet-ratio`;
  `scripts/deltanet_experiment.py` (attention / hybrid / deltanet / attention-wide control, `--seeds`, `--json`)
- Backlog item split: the long-context / associative-recall evaluation and Kimi Delta Attention (channel-wise gate)
  are queued as follow-ups in `ROADMAP.md`
- `tests/test_38_gated_deltanet.py` (15 tests: defaults + layer layout + parameter count + export refusal, delta-rule
  math by hand incl. exact recall, chunked = recurrent for chunk 1 / 4 / 7 / 64 incl. split sequences and gradients,
  streaming conv, cached decoding = full forward for plain / conv 2 / sliding-window / gated attention layers,
  padded batch = single rows, rollback refusal + prefix-cache reuse, constant state size, training + gate gradients);
  full suite: 318 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (nano, Tiny Shakespeare vocab 512, 400 steps, seeds 0 / 1): val loss attention 2.860 → hybrid 3:1
  **2.769** (−0.092, +13 % params) → all DeltaNet **2.762** (−0.098); a parameter-matched wider-FFN attention control
  only reaches 2.823 (−0.037). Better on both seeds. Inference cache at 32k tokens: 64 MiB → 16 MiB (hybrid) → 82 KiB
  (all DeltaNet, constant). 2.4× / 2.9× slower steps on CPU (plain-PyTorch chunkwise form vs fused SDPA). The 128-token
  context never tests long-range recall, which is the next item. Doc: `docs/advanced/gated-deltanet.md`

## 2026-12-12 — Learned attention sinks: one extra softmax logit per head (gpt-oss)
- `llm/attention_sinks.py`: `SinkLogits` (one `(H,)` parameter per layer, init 0 = "softmax + 1"),
  `softmax_with_sink` (append `s_h` as a virtual key with no value, softmax, drop the column; fully masked rows read
  nothing instead of NaN), `sink_gate` (`sigmoid(logsumexp − s)` — a sink is a head-wise output gate with a fixed
  input), probes `sink_logits` / `sink_mass`
- `ModelConfig(attn_sinks=False)` (default off, existing models and their initial weights unchanged); sink models use
  the hand-written attention in `stability.py` (`softcapped_attention(..., sinks=)`), so they work with KV cache /
  sliding window / padding masks / QK-norm + soft-cap / `attn_gate`; `gated_attention.attention_probs` now includes the
  sink; refused with MLA and by the HF export; `scripts/train.py --attn-sinks`; `scripts/attention_sink_experiment.py`
  (none / sinks / headwise / sinks+headwise, `--seeds`, `--lr`, `--json`)
- `tests/test_37_attention_sinks.py` (9 tests: defaults + parameter count + identical trunk init + refusals, sink
  softmax math incl. s=0 = softmax+1 / s→−∞ = plain / fully masked row, sink = `y_plain · sigmoid(lse − s)`, cached
  decoding = full forward for plain / QK-norm + soft-cap / sliding window / + headwise gate, very negative sinks =
  plain model and recomputed probabilities reproduce the layer output, training + sink gradients);
  full suite: 303 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (nano, Tiny Shakespeare vocab 512, 400 steps, seeds 0 / 1): val loss plain 2.860 → sinks **2.862**
  (+16 params) → headwise gate 2.829 → both 2.835. At lr 1e-2: plain 2.966, sinks 2.965, headwise 2.911; max residual
  activation 166 / 165 plain, **189 / 284 with sinks**, 84 / 108 gated. Sinks take 2–4 % of attention mass (logits
  0 → +0.35…+0.67), but there is no first-token sink to replace at this scale (0.005–0.012 vs 0.023 uniform), so at
  this scale they do not help; ~12 % slower steps on CPU (no fused SDPA). Doc: `docs/advanced/attention-sinks.md`

## 2026-12-11 — Gated attention: a sigmoid gate on each head's attention output (Qwen3-Next)
- Backlog was complete, so a notable recent technique was added to `ROADMAP.md` and built: Qiu et al., "Gated
  Attention for LLMs" (Qwen, NeurIPS 2025 best paper), used in Qwen3-Next. Two follow-ups queued (learned
  attention-sink logits as in gpt-oss; Gated DeltaNet hybrid layers)
- `llm/gated_attention.py`: `OutputGate` — `out = W_o · concat_h(sigmoid(x·W_g,h) ⊙ attn_h)`, `"headwise"` (one
  scalar per head, +d_model·H params / layer) or `"elementwise"` (one per head dim, the size of W_q); probes
  `attention_probs`, `attention_sink_share`, `max_activation`, `mean_gate`
- `ModelConfig(attn_gate="" | "headwise" | "elementwise")` (default off, existing models unchanged), applied in
  both the SDPA and the soft-capped attention paths (`Attention._out`), works with KV cache / sliding window /
  padding masks; refused with MLA and by the HF export; `scripts/train.py --attn-gate`;
  `scripts/gated_attention_experiment.py` (baseline vs headwise vs elementwise, `--seeds`, `--lr`, `--json`)
- `tests/test_36_gated_attention.py` (6 tests: defaults + parameter counts + refusals, gate math incl. fully
  open = identity / closed = zero, cached decoding = full forward for both gates × plain / QK-norm + soft-cap /
  sliding window, recomputed attention probabilities reproduce the layer output, training + gate gradients);
  full suite: 294 passed, 10 skipped (`tokenizers` / `transformers` not installed in this run)
- Measured (nano, Tiny Shakespeare vocab 512, 400 steps, seeds 0 / 1): val loss plain 2.860 → headwise **2.829**
  (+0.3 % params) → elementwise **2.812** (+8.2 %), better on both seeds. At lr 1e-2 (3.3× default) the plain
  model's largest residual activation jumps 5 → 166 and loss 2.966; gated 84–108 and 2.911 / 2.873. No attention
  sink exists at this scale (first-token share 0.005–0.011 for all models vs 0.023 uniform), so the paper's
  sink-removal effect is not reproduced here. ~5 % slower steps on CPU. Doc: `docs/advanced/gated-attention.md`

## 2026-12-10 — Keep Arabic harakat (combining marks) inside words in the split regex (opt-in)
- `llm/tokenizer.py`: `BPETokenizer(split_pattern=...)` — None / `"default"` = `SPLIT_PATTERN` (unchanged),
  `"marks"` = `marks_split_pattern()`, or any regex. `mark_runs()` lists every Unicode combining mark (Mn / Mc / Me,
  310 runs, 0.09 s, cached); the word branch ` ?[^\W\d_]+` becomes ` ?[^\W\d_](?:[^\W\d_]|[marks])*`, so harakat,
  NFD accents and Indic vowel signs continue a word instead of being cut out of it (`'َ'.isalnum()` is False,
  so Python's `\w` never matched them). The pattern is saved in the tokenizer file only when non-default (default
  files unchanged) and loaded back; `train_bpe(..., split_pattern=)`; `scripts/prepare_data.py --split-pattern marks`
- `llm/hf_tokenizer.py`: the HF export now writes the tokenizer's own pattern — the marks class as the same explicit
  code-point runs for Oniguruma — and `load_hf_tokenizer` restores it; an untranslated custom pattern raises
  instead of silently exporting the default one
- `llm/multilingual.py`: `strip_marks`, `mark_share`, `split_stats` (chunks per word, % of words cut by a mark),
  `parse_quran_json`; `scripts/harakat_tokenizer.py` (fully vocalised Quran from `semarketir/quranjson`, every 10th
  verse held out, Bible ar / en as the control, `--lm-steps` / `--seeds`, `--json`)
- `tests/test_35_harakat_split.py` (7 tests: words kept whole for Arabic / NFD / Devanagari and splits identical on
  text without marks, mark runs = exactly the M* categories, train / save / load + fast trainer = reference trainer,
  letter+mark tokens only learnable with the option, measurement helpers + Quran parser, HF export round trip +
  `tokenizers` ids identical, Oniguruma split = Python on every assigned BMP character); full suite: 298 passed
  (`tokenizers` / `transformers` installed here, so the previously skipped HF tests ran too)
- Measured (635 held-out vocalised verses, 43 % of characters are marks): default regex cuts **94.4 % of words**,
  6.74 chunks / word → 1.00 with marks. BPE on the vocalised training verses: the default **stops after 359
  merges** (nothing left to merge) and stays at 6.74 tokens / word at vocab 1,024 / 2,048 / 4,096; marks: 4.02 /
  2.82 / 2.18 / **1.79** at 512 / 1,024 / 2,048 / 4,096 (stripped text: 1.47 at 4,096). Control: Tiny Shakespeare
  and the English Bible give identical merges and token counts; unvocalised Arabic Bible −0.11 % tokens. nano LM
  (vocab 1,024, 400 steps): bits per byte **0.864 / 0.869 → 0.730 / 0.737** (seeds 0 / 1) — but the default
  tokenizer given the same bytes (941 steps) reaches 0.738, so at this scale the gain is efficiency (2.35× fewer
  tokens for the same text), not better modelling per byte. Doc: `docs/advanced/harakat-split.md`

## 2026-12-09 — Multilingual tokenizer experiment: English / French / Arabic on parallel text
- `llm/multilingual.py`: `train_bpe` — the same merges as `BPETokenizer.train` (identical order and tie-breaking,
  checked by the tests) but counting each distinct chunk once × frequency and re-counting only the chunks that
  contain the merged pair: **0.21 s vs 21.0 s** on 100k chars / vocab 1,024; `mix_weights` / `temperature_mix`
  (XLM-R / mT5 language sampling p ∝ n^α, small languages up-sampled); `compression_stats` (bytes / chars per
  token, tokens per word), `parity` (tokens relative to English on parallel text), `count_tokens` (chunk-cached),
  `script_of` / `vocab_by_script` (learned tokens per writing system); `parse_bible_xml` + `parallel_split` for the
  verse-aligned Bible corpus (Christodoulopoulos & Steedman 2015). No new dependency
- `scripts/multilingual_tokenizer.py`: downloads en / fr / ar once to `data/bible/` (git-ignored), holds out every
  10th verse (3,111 parallel verses), runs raw-UTF-8 / monolingual-vs-shared / imbalanced-mix-with-α experiments,
  `--lm-steps N` trains the nano model per tokenizer and compares bits per byte, `--json`
- `tests/test_34_multilingual_tokenizer.py` (7 tests: merges + vocab + encodings identical to the reference trainer,
  save / load, chunk-cached counts = `encode`, unseen script = raw bytes and parity, α weights + up-sampling,
  script classification, XML parsing + aligned split); full suite: 283 passed, 8 skipped
- Measured (held-out parallel verses): raw UTF-8 costs the same per verse (en 132.8 / fr 135.3 / ar 135.9 bytes —
  Arabic is 1.81 bytes/char but 75 vs 133 chars). An English-only tokenizer leaves Arabic at raw bytes at every
  vocab (135.9 tokens / verse): **ar parity 2.41 → 3.94** as the vocab grows 512 → 4,096, fr 1.60 → 2.02. A shared
  equal-mix tokenizer at 2,048: en 45.7 (+20 % vs en-only), fr parity 1.13, **ar 0.74**. Imbalanced data
  (100 : 20 : 5): α = 1 gives Arabic 107 of 1,787 learned tokens and 50.2 tokens / verse, α = 0.3 gives 463 and
  37.1 (−26 %) for +9 % on English. nano LM (0.87M, vocab 1,024, 400 steps on 1.5M chars of en + fr + ar):
  shared tokenizer lower bits per byte on all three — en 2.199 → 2.020, fr 2.546 → 2.162, ar 1.921 → 1.694
  (one seed; it reads ~2× more text per step). Doc: `docs/advanced/multilingual-tokenizer.md`

## 2026-12-08 — The whole course in one Google Colab notebook (+ a headless notebook runner)
- `notebooks/colab_course.ipynb` (17 code cells): clone + install, then every chapter end to end — BPE on Tiny
  Shakespeare, model + cached-vs-full check, pre-training, greedy / top-p / top-k sampling, LoRA-SFT + DPO, int8 /
  int4 table, `llm.serve` on a free port called over HTTP (plain + SSE streaming), BM25 RAG over the course docs,
  the calculator tool-calling experiment, evaluation + safetensors / `tokenizer.json` export with `--check`, an
  advanced-flag experiment (`FLAGS = "--qk-norm --optimizer muon"` vs a same-length baseline), zip + download.
  GPU → `micro` preset / 3,000 steps; CPU → `nano` / 600 steps; `COURSE_QUICK=1` → ~1 min smoke run.
  Open-in-Colab badge in README
- `scripts/run_notebook.py`: runs any notebook top to bottom without Jupyter — code cells `exec`'d in one shared
  namespace, `!cmd` (with IPython `{expr}` expansion and `\` continuations), `%cd`, `%pip` translated, cwd on
  `sys.path` like a kernel, stops on the first failing cell, per-cell timings (`--json`). Standard library only
- `scripts/train.py --out-dir` (default `checkpoints`, unchanged behaviour) so two runs keep separate `best.pt`
- fix: `scripts/eval_quant.py` crashed on its int8 row since QLoRA gave `Int8Linear` a `dequantize()` (the script
  then read a missing `.weight`); now uses `dequantize()` for int8 and int4 — found by running the notebook
- `tests/test_33_colab_notebook.py` (6 tests: nbformat structure / clean outputs / every cell parses, every
  `!python` command uses an existing script and only flags it declares + every `{VAR}` is configured, magic
  translation, runner namespace + stop-on-error, `eval_quant.weight_error` int8 < int4 regression, **the notebook
  runs end to end** in quick mode on a repo copy with no network, 43 s); full suite: 276 passed, 8 skipped
- Measured (full CPU run, 2 cores, no GPU available here): **all 17 cells in 501 s**. Pre-training nano 600 steps
  131 s, val ppl 511 → 15.2; SFT answers `"Say hello."` correctly but base ppl 15.3 → 94.4 (forgetting); int8 ppl =
  fp32 at 1.06 vs 3.25 MB; tool calling at 600 steps 3.3 % → 43.3 % (mul still 0 %; 100 % needs the chapter's
  1,500 steps); section 9 QK-norm + Muon **ppl 16.72 vs 19.19** at 300 steps. GPU timings not measured; a 150-step
  CPU run of `micro` trains smoothly (ppl 1063 → 42.7). Doc: `docs/advanced/colab.md`

## 2026-12-07 — Hugging Face `tokenizer.json` for our byte-level BPE (`AutoTokenizer` loads the export)
- `llm/hf_tokenizer.py`: our BPE written as a `tokenizers` pipeline from scratch — GPT-2 `bytes_to_unicode`
  (bijective byte → printable map), vocab + merges in rank order, special tokens as `added_tokens`,
  `Split` (Isolated) + `ByteLevel(use_regex=False)` pre-tokenizer, `ByteLevel` decoder, `ignore_merges: false`;
  `hf_split_pattern()` rewrites `SPLIT_PATTERN` for Oniguruma with classes equal to Python's by construction
  (`[^\W\d_]` → `[\p{L}\p{Nl}\p{No}]`, `\d` → `\p{Nd}`, `\s` → the explicit 29 code points Python calls
  whitespace); duplicate byte strings are detected and warned about; `tokenizer_config.json` with bos / eos / pad,
  `model_max_length` and a Jinja `chat_template` identical to `format_chat`; `load_hf_tokenizer()` reads the file
  back into a `BPETokenizer` (classic `"a b"` and `["a", "b"]` merge spellings). No new dependency
- `llm/export.py`: `save_pretrained(..., hf_tokenizer=True)` (opt-in, default output unchanged) also writes the
  tokenizer files and `bos/eos/pad_token_id` into `config.json` + `generation_config.json`;
  `scripts/export_hf.py --hf-tokenizer` (`--check` compares `AutoTokenizer` with our encoder and runs
  `transformers`' `generate` end to end)
- `tests/test_32_hf_tokenizer.py` (9 tests: byte map, whitespace class == `str.isspace` on every code point,
  file structure + round trip, duplicate warning, `tokenizers` ids + decode identical on tricky strings and a
  tokenizer trained on Arabic / `½²` / NFD text, the naive pasted regex shown wrong, split identical to `re` on
  every assigned BMP code point, `AutoTokenizer` + `apply_chat_template` + `generate` identical to ours — the
  `tokenizers` / `transformers` tests skip when those optional libraries are absent); full suite: 278 passed
- Measured (nano, 0.80M params, 400 steps on Tiny Shakespeare, val ppl 18.34, vocab 512): `AutoTokenizer`
  (`TokenizersBackend`, transformers 5.27) ids **identical on all 61,975 validation tokens** and 3,536 / 3,536
  lines, decode identical, `transformers`-only greedy `generate` 64/64 tokens identical to ours (max |Δlogit|
  8.6e-6); encode 91 ms ours vs 49 ms Rust. Split check over every code point: our regex pasted unchanged differs
  on 7,941 (3,508 assigned: combining marks, `½²³`, `‿`, U+001C–1F), `hf_split_pattern()` on 0 assigned ones
  (the 4,382 left are unassigned in Python 3.13's Unicode 15.1). On English the naive copy gives 0 wrong ids, on
  diacritised Arabic words 2/8 and on `½ ² ³` words 3/10 — the translated one 0. Doc: `docs/advanced/hf-tokenizer.md`

## 2026-12-06 — Export to safetensors + a Hugging Face-style config.json
- `llm/export.py`: the safetensors format written and read from scratch (`save_safetensors` / `load_safetensors`:
  u64 header length, JSON header with dtype / shape / data_offsets, 8-byte-aligned data block, `__metadata__`;
  the reader checks offsets tile the data exactly and byte counts match shape × dtype; tensors sharing memory are
  refused), Llama / Qwen3 parameter names (`hf_name` / `our_name`), the interleaved → rotate-half RoPE row
  permutation of W_q / W_k (and QK-norm weights) inside each head, `hf_config()` (LlamaForCausalLM, or
  Qwen3ForCausalLM with `qk_norm`; linear / YaRN scaling in both the transformers v4 `rope_scaling` and v5
  `rope_parameters` spelling), `save_pretrained()` (fp32 / fp16 / bf16, tied head not stored, MTP heads dropped,
  our exact ModelConfig in the metadata, tokenizer copied) and `load_pretrained()` (also builds the config from a
  plain Llama / Qwen3 config.json incl. `rms_norm_eps`). MoE, MLA, soft-caps, sliding windows and static NTK raise
  a clear error instead of writing a file transformers would run differently. No new dependency
- `scripts/export_hf.py` (`--dtype`, `--check`: reload with our loader and — if installed, optional —
  `transformers`, compare logits / greedy text / perplexity / load time)
- `tests/test_31_export.py` (14 tests: file layout + alignment + corrupt-header detection, shared tensors refused,
  byte-compatible with the reference `safetensors` library both ways, names + permutation exactness incl. RoPE
  equivalence, bit-identical round trip for plain / QK-norm / untied / YaRN, bf16 file half the size, unsupported
  architectures raise and MTP is dropped, config from a foreign config.json, `transformers` Llama / Qwen3 / YaRN
  logits match to 1e-4 — the last two skip when the optional libraries are absent); full suite: 269 passed
- Measured (nano, 0.80M params, 400 steps on Tiny Shakespeare, val ppl 17.149): fp32 export 3.22 MB, our reload
  bit-exact, **`transformers` LlamaForCausalLM max |Δlogit| 9.5e-6, 64/64 greedy tokens identical**; fp16 / bf16
  1.61 MB, max |Δlogit| 5.8e-3 / 4.6e-2, ppl 17.149 / 17.150, greedy still 64/64. Exporting **without** the RoPE
  permutation loads silently but gives ppl **49.75**. Doc: `docs/advanced/safetensors-export.md`

## 2026-12-05 — Multi-step agent: chained tool calls + learning to recover from tool errors
- `llm/multistep.py`: 2-step task `(a op1 b) op2 c` (`chained_problems` / `chained_question` / `chained_answer`,
  `chained_trajectory` — step 2 copies step 1's result into its arguments), `inject_error()` (one failure +
  recovery inserted before a random call: environment error `ToolUnavailable` → retry the same call; invented
  tool name / wrong argument names → corrected call; error strings produced by the real `execute_call`; the
  mistaken call is loss-masked), `agent_dataset()` (1-step + 2-step mix, `error_frac` with kinds cycled),
  evaluation harness `flaky_tools()` (seeded failure probability) and `corrupting_chat_fn()` (swaps the model's
  call for a typical mistake, at most once per episode)
- `llm/tools.py` (all opt-in, defaults unchanged): assistant messages with `"train": False` are rendered but not
  trained; `run_agent(max_consecutive_errors=k)` gives up after k failed calls in a row; `sft_conversations` now
  logs a warning when conversations are longer than the context (their end — the retry, the answer — was silently
  never trained; found while building this)
- `scripts/multistep_agent_experiment.py` (clean vs recovery arm, three eval conditions, per-error-count breakdown,
  `--train-on-mistakes` ablation)
- `tests/test_30_multistep_agent.py` (8 tests: chained task + template, masking keeps ids identical and drops only
  the masked turn's labels, the three error kinds with real error text and non-mutated input, dataset mix counts,
  seeded flaky tools + once-per-episode corruption, scripted chain with a recovered mistake + give-up guard +
  unchanged default, SFT on injected timeouts teaches a tiny model to retry end to end, truncation warning);
  full suite: 255 passed
- Measured (bytes tokenizer, 0.77M model, context 512, 1500 steps, 3,000 one-step + 6,000 two-step problems, 30 %
  with one injected error in the recovery arm; 150 held-out 2-step problems, p_fail 0.3). Clean SFT vs recovery
  SFT: 2-step clean 100 % vs 98.0 %, **flaky tools 54.0 % vs 78.0 %**, **corrupted calls 50.7 % vs 93.3 %**;
  episodes with exactly one error answered correctly **0/69 and 0/74 vs 38/42 and 65/74**. The recovery model
  never saw two failures in a row and loses all 27 episodes where the retry failed again (0/27) — a clear next
  step. An earlier run with a different batch order gave the recovery arm 100 / 82 / 100 %, so ±2–7 points is
  noise at this size. Doc: `docs/advanced/multistep-agent.md`

## 2026-12-04 — MCP: serving tools from another process (JSON-RPC 2.0 over stdio)
- `llm/mcp.py`: `MCPServer` (`initialize` with protocol-version negotiation, `notifications/initialized`, `ping`,
  `tools/list`, `tools/call`; standard JSON-RPC error codes for protocol errors — parse error, invalid request /
  batches, unknown method, unknown tool — and `isError: true` results for the model's mistakes; `check_arguments()`
  validates required / unexpected keys and primitive types against the tool's JSON schema before running it;
  dict results also sent as `structuredContent`; `serve()` = newline-delimited JSON on stdin / stdout, logs on
  stderr), `MCPClient` (spawns the server, reader thread + per-request timeout, id matching, `nextCursor`
  pagination, answers server-initiated requests with "method not found", clean shutdown by closing stdin;
  `tools()` returns ordinary `Tool`s for `run_agent`), `mcp_tools()` (several servers, duplicate names rejected),
  `docs_search_tool()` (BM25 over local .md / .txt via `llm/rag.py`, no checkpoint needed);
  `python -m llm.mcp --calculator --docs docs/` is a server any MCP client can launch
- `llm/tools.py`: `execute_call` shows an exception's `tool_message` (set by `MCPToolError`) as-is, so a remote
  tool's error reads exactly like a local one; every other error text is unchanged
- `scripts/agent.py --mcp CMD` (repeatable): take the agent's tools from MCP servers; `scripts/mcp_experiment.py`
- `tests/test_29_mcp.py` (9 tests: handshake / version negotiation / list / call wire format, protocol errors vs
  tool errors incl. bool-is-not-integer, structured content, the stdio line protocol, a real subprocess server
  incl. clean exit, timeout on a silent server + error on a dead one, scripted agent transcript identical with
  local and MCP tools incl. a tool exception and an unknown tool, two servers merged + name clash, docs search);
  full suite: 247 passed
- Measured (the 0.77M tool-calling model, retrained: 1500 steps, direct 4.0 % vs tools 100 % on 300 held-out
  2-digit add / sub / mul, as on 12-03). In-process tools vs MCP stdio vs HTTP model + MCP tools: 100 % / 100 % /
  100 % accuracy, **300 / 300 transcripts identical**, 73.6 / 72.9 / 164.2 ms per question. One tool call:
  0.2 µs in-process vs **90.4 µs over MCP stdio**, against 64.6 ms for one model turn (~0.1 % overhead). No
  accuracy change expected or seen — MCP is plumbing; it buys process separation and reuse, not quality.
  Doc: `docs/advanced/mcp.md`

## 2026-12-03 — Tool calling + agent loop over the OpenAI-compatible API
- `llm/tools.py`: `Tool` (JSON schema inferred from the signature + docstring), `tool_schema()`, `render_tools()`
  (compact `<tools>add(a,b) …</tools>` line), `format_tool_chat()` / `conversation_segments()` (system / user /
  assistant + `tool_calls` / `tool` roles, Hermes / Qwen 2.5 `<tool_call>` / `<tool_response>` text tags, no new
  special tokens), `parse_tool_calls()` (OpenAI-style `tool_calls`, malformed or unterminated calls reported, not
  raised), `encode_conversation()` + `sft_conversations()` (multi-turn SFT, loss only on the assistant's calls and
  answers, never on tool results), `chat_with_tools()`, `run_agent()` (call → execute → observe loop, unknown tools
  / bad arguments / exceptions returned to the model as `error: …`, `max_turns`), `execute_call()`,
  `http_chat_fn()` (drive any OpenAI-compatible server), calculator tools + toy task helpers
- `llm/serve.py`: `/v1/chat/completions` accepts `tools`, `tool_choice` ("none" hides them), assistant messages with
  `tool_calls` and `role: "tool"` messages; returns `message.tool_calls` + `finish_reason: "tool_calls"`; streaming
  with tools sends OpenAI-style content / tool_calls / finish chunks; optional `repetition_penalty` field (default
  1.1 as before). Requests without tools render with the original `format_chat` — unchanged
- `llm/tokenizer.py` fix: the pre-tokenisation regex matched no branch for `_`, so underscores were silently dropped
  (`"tool_call"` → `"toolcall"`); `_` now joins the punctuation branch. Text without `_` encodes exactly as before
- `scripts/tool_calling_experiment.py` (direct vs tools arm, `--out` saves the tools model),
  `scripts/agent.py` (agent loop against a running server or a hosted OpenAI-compatible API)
- `tests/test_28_tool_calling.py` (8 tests: underscore round-trip, schema from signature, template layout + piecewise
  encoding = whole-string encoding + only assistant tokens trained, parser incl. string arguments / broken JSON /
  unterminated call, scripted agent loop incl. unknown tool / exceptions / `max_turns`, server wire format with a
  forced model incl. streaming / `tool_choice="none"` / tool-message follow-ups, plain requests identical to before,
  SFT → agent loop over HTTP end to end with local == HTTP output); full suite: 238 passed
- Measured (byte tokenizer, fresh 0.77M nano-sized model, context 256; 9,000 train / 300 held-out 2-digit
  add / sub / mul + 60 held-out "Repeat: word" prompts; tools arm evaluated through the HTTP server + `run_agent`).
  Held-out arithmetic accuracy, direct vs tools: 400 steps 1.3 % vs 2.0 % (tools format already learned: 100 % call
  rate, 0 / 60 false calls on chit-chat, but only 0.3 % exact arguments); **1500 steps 4.0 % vs 100 %** (mul 0 % vs
  100 %, 100 % exact calls, 2.00 turns, 0 parse errors); 3000 steps 4.3 % vs 100 %. Copying random chit-chat words
  is 0 % in both arms until 3000 steps (100 % then) — induction forms late at this size. A tools step costs ~3–4×
  a direct step (170 vs 25 tokens). Doc: `docs/advanced/tool-calling.md`

## 2026-12-02 — RAG over local documents: own-model embeddings, BM25 and hybrid search
- `llm/rag.py`: `chunk_text()` (line-aware packing to ≤ `chunk_tokens`, over-long lines cut into token windows,
  optional line overlap, lossless without overlap), `load_documents()` (files / folders of .txt / .md),
  `hidden_states(model, idx, layer)` (any block's output or the final normed states), `embed_texts()` (batched,
  right-padded mean pooling, batch-invariant), `BM25` (Okapi, k1 1.5 / b 0.75), `reciprocal_rank_fusion()`,
  `RAGIndex` (`add` / `add_documents` / `build` / `ranking` / `search`, methods "dense" | "bm25" | "hybrid",
  centred cosine, `model=None` = BM25 only), `build_prompt()` (numbered context, drops the weakest chunk until it
  fits, plain or chat template), `rag_generate()`. `scripts/rag.py` (ask questions about your docs, interactive or
  one-shot, `--search-only`, `--no-model`), `scripts/rag_experiment.py`. Read-only: no model / training code changed
- `tests/test_27_rag.py` (10 tests: chunk budget + lossless rebuild for 4 sizes, overlap repeats trailing lines and
  loses nothing, over-long line split, hidden states reproduce the model's logits, embeddings batch-invariant and =
  mean of hidden states, BM25 equals the hand formula, RRF values, exact chunk is its own top hit for dense / bm25 /
  hybrid, centring lowers mean pairwise cosine, BM25-only index, prompt budget drops the weakest chunk, chat
  template, `rag_generate` end to end); full suite: 230 passed
- Measured (nano 0.80M, Tiny Shakespeare vocab 512, 400 / 1200 steps, val 2.861 / 2.728). Inverse cloze retrieval
  (299 lines removed from 716 held-out chunks of ≤ 96 tokens): random MRR 0.010, **BM25 R@1 6.4 % / R@5 14.0 % /
  MRR 0.107**, best dense (final normed layer) R@1 1.7–2.0 % / MRR 0.038–0.039 (earlier layers worse, centring ≈
  no change, 1200 steps no better than 400), hybrid RRF 2.7–3.3 % / MRR 0.064–0.075 (a weak dense ranking drags
  BM25 down). Retrieval-augmented loss on the next 48 held-out tokens with a top-1 training chunk prepended
  (300 positions, 13,897 chunks): nano1200 none 2.6690 / random 2.6716 / BM25 2.6696 / dense 2.6751 / hybrid
  2.6730 / true preceding text 2.6637 — no gain at this scale (nano400 the same within ±0.001). Indexing 538k
  tokens takes ~11 s on 2 CPU cores. Doc: `docs/advanced/rag.md`

## 2026-12-01 — Evaluation: strided perplexity, bits per byte, exact match and multiple choice
- `llm/evaluate.py`: `strided_windows()` (every validation target scored exactly once, optional overlap),
  `perplexity(model, ids, stride, tokenizer)` (batched, right-padded, returns loss / ppl / bits per token / bits
  per byte), `exact_match()` (greedy batched decoding, `extract` + SQuAD-style `normalize_answer`, `chat=True`
  for fine-tuned models), `last_word_tasks()` (LAMBADA-style next word of a held-out passage),
  `option_logprobs()` + `multiple_choice()` (log-likelihood ranking, `acc` and byte-normalised `acc_norm`),
  `cloze_tasks()` (true word vs 3 frequency-sampled distractors). `scripts/evaluate.py --ckpt a.pt b.pt` prints
  one Markdown table. Read-only: no training code or defaults changed
- `tests/test_26_evaluate.py` (17 tests: windows cover every target once for 5 stride/length combos, matches a
  manual non-overlapping loss, stride 1 = brute-force full-context NLL, batch-size invariance with a short last
  window, bits-per-byte identity + random init ≈ ln V, memorised text ppl < 1.5, normalisation / extraction,
  task construction, exact match 100 % / 0 % on memorised text, chat mode agrees with `grpo.accuracy`, option
  log-probs = a full forward, cloze MC 100 % on memorised text, acc_norm flips a length-biased choice); full
  suite: 220 passed
- Measured (nano 0.80M, Tiny Shakespeare vocab 512, full val split 60,006 tokens, stride 128, 500 items each;
  0 / 100 / 400 / 1200 training steps): loss 6.238 / 3.914 / 2.886 / **2.694**, ppl 512.0 / 50.1 / 17.9 / 14.8,
  bits/byte 5.00 / 3.14 / 2.32 / 2.16, last-word EM 0.0 / 1.4 / 4.2 / 5.4 %, cloze acc 27.8 / 32.4 / 44.2 /
  53.0 %, acc_norm 28.8 / 33.2 / 51.4 / 59.4 %. Stride 64 lowers the 1200-step loss by 0.029 (2.664), stride 32
  adds nothing. The trainer's random-window val loss on the same checkpoint varies by std 0.021 over 10 seeds
  (2.658–2.732). Exact match is near the floor at this scale; multiple choice gives the graded signal. ~7 s per
  checkpoint on CPU. Doc: `docs/advanced/evaluation.md`

## 2026-11-30 — QLoRA: LoRA on a frozen 4-bit base (NF4 + double quantization)
- `llm/qlora.py`: `NF4_CODE` (bitsandbytes table) + `nf4_codebook()` (derives it from normal quantiles with
  `torch.special.ndtri`, matches to 1e-6), `quantize_nf4()` / `dequantize_nf4()` (blockwise absmax, nearest level
  via `bucketize`, two codes per byte), `quantize_scales()` / `dequantize_scales()` (double quantization: centred
  int8 scales + one fp32 scale per 256), `NF4Linear` (frozen, read-only `.weight`, `storage_tensors()`),
  `apply_qlora(model, quant="nf4"|"int4"|"int8", targets=all 7 linears, r, alpha, block_size=64,
  double_quant=True)` (quantizes every Linear except `lm_head` / routers, wraps targets in the existing
  `LoRALinear`), `merge_qlora(model, requantize=None)` (exact fold into fp32, or re-quantize), `memory_report()`
  (frozen / trainable / AdamW-state MB). `Int8Linear` gains `in_features` / `out_features` / `dequantize()`;
  `bits_per_weight()` counts NF4 layers. `scripts/finetune.py --qlora nf4|int4|int8`,
  `scripts/qlora_experiment.py`. Opt-in: `apply_lora` / int8 / int4 paths unchanged
- `tests/test_25_qlora.py` (15 tests: codebook derivation, nearest-level round-trip + exact block max + exact
  zeros + padding, NF4 lower error than uniform int4 on Gaussian weights, double-quant error bound and 4.5 →
  < 4.2 bits/weight, NF4Linear vs fp32 + state_dict, structure + identity at init for nf4 / int4 / int8, only
  adapters change during SFT, loss drops and tracks fp32 LoRA, exact fp32 merge + close re-quantized merge for
  all three, memory report, bad args); full suite: 203 passed
- Measured (nano, Tiny Shakespeare vocab 512, 400-step base val 2.885; LoRA r 8 on all linears, 200 steps,
  identical batches; seed 0 / seed 1): fp32 LoRA 2.8506 / 2.8556 · int8 QLoRA 2.8485 / 2.8594 · Q4_0 g64
  2.8517 / 2.8547 · NF4 2.8543 / 2.8616 · **NF4 + double quant 2.8544 / 2.8616 at 4.22 bits/weight** (NF4 alone
  4.60). Frozen weights 3.25 → 0.69 MB. 4-bit arms land −0.001…+0.006 from fp32 LoRA, inside the ±0.011
  seed noise: QLoRA ≈ LoRA here. NF4 has lower weight error than Q4_0 (0.0919 vs 0.0944) but no better loss.
  fp32 merge exact; re-quantizing the merged model costs 0.007–0.010 for 4-bit. No CPU speed-up (103–117
  ms/step for all). Doc: `docs/advanced/qlora.md`

## 2026-11-29 — GRPO: reinforcement learning with verifiable rewards (2-digit addition)
- `llm/grpo.py`: `group_advantages()` ((r − group mean) / std; `scale=False` = Dr. GRPO), `token_logprobs()`
  (completion tokens only), `grpo_loss()` (PPO-style clipped ratio + k3 KL to a frozen reference, always ≥ 0;
  `loss_type` "grpo" per-sequence mean / "token" DAPO / "dr_grpo" constant normaliser; reports KL and clip
  fraction), `grpo()` (sample G completions per prompt with `batch_generate_ids` at temperature 1, give stopped
  completions their `<|eos|>` back, score with any `reward_fn(prompt, completion)`, `num_iterations` PPO epochs,
  `beta=0` skips the reference). Toy task: `addition_problems()`, `addition_reward()` (exact match, parses the
  question from the prompt), greedy `accuracy()`. `scripts/grpo_addition.py` (SFT warm-up, then SFT-only vs
  SFT + GRPO from the same checkpoint). Opt-in: `sft()` / `dpo()` / model unchanged; works with LoRA
- `tests/test_24_grpo.py` (10 tests: reward + problem split, advantages zero-mean / unit-std / flat group = 0 /
  no-std, log-prob masking, first-step loss gradient = REINFORCE exactly, clipping zeroes the gradient, KL zero
  at the reference and pulls back toward it, the three loss normalisers, GRPO raises a dense toy reward
  0.03 → 0.6+, KL + PPO epochs, LoRA-only updates, accuracy on memorised sums); full suite: 188 passed
- Measured (byte tokenizer, 0.77 M model from scratch, 6,000 train / 500 disjoint test sums, greedy exact match;
  SFT warm-up 400 steps → 0.186, then 200 more steps of each arm, lr 1e-4): **SFT only 0.782, SFT + GRPO 0.516**
  (16 prompts × 8 samples, β 0.04; sampled reward 0.17 → 0.32). 600 steps: SFT 0.896 vs GRPO 0.714. From a
  0.744 warm-up: 0.978 vs 0.942. Variants (200 steps): β 0 0.530, Dr. GRPO 0.590, DAPO token loss 0.550, G 16
  0.500. GRPO learns from questions + a checker alone, but with gold answers for every question SFT is
  better per step and ~5× cheaper here; GRPO's case is tasks where only the final answer can be checked. Doc:
  `docs/advanced/grpo.md`

## 2026-11-28 — Prefix caching for repeated system prompts
- `llm/prefix_cache.py`: `PrefixCache(model, max_entries=8, min_reuse=1)` — LRU store of `prompt ids → KV-cache
  snapshot`; `lookup()` finds the longest common token prefix (capped at `len - 1` so one token is always prefilled),
  `cut_cache()` slices K/V to it, `prefill()` runs only the suffix on top and `insert()`s the new prompt. Snapshots
  share the K/V tensors (`KVCache.update` only reassigns), so no memory is copied and decoding can't corrupt an
  entry. Sliding-window models reuse only whole entries (a rolling buffer can't be cut). Thread-safe;
  `PrefixCacheStats` (lookups, hits, reused / prefilled tokens, hit rate). `stream(..., prefix_cache=pc)`;
  server `build_app(..., prefix_cache=N)` / `--prefix-cache N` adds OpenAI-style
  `usage.prompt_tokens_details.cached_tokens` and cache stats on `/health`. `scripts/bench_prefix_cache.py`.
  Opt-in: default `stream()` / server unchanged. Limits: batch 1, count-based eviction, linear scan
- `tests/test_23_prefix_cache.py` (28 tests: cached-prefill logits = full prefill and greedy output identical for
  dense / SWA / local-global / soft-cap / QK-norm / MLA / MLA + q-rank / MoE + shared / YaRN, reuse counts, sliding
  window whole-entry rule, stored entry intact after decoding, snapshot sharing, LRU, `min_reuse`, seeded sampling,
  6 threads, server `cached_tokens` + `/health` + same answer as uncached); full suite: 178 passed
- Measured (Tiny Shakespeare, vocab 512, CPU 2 threads, greedy, 16 new tokens, fastest of 3): nano (val 2.848)
  shared 88–94-token system prompt × 16 requests: prefilled 1440 → 204 tokens (−85.8 %), TTFT 3.43 → 2.29 ms
  (1.50×), end-to-end 1.05×; nano 4-turn chat −61.1 %, TTFT 1.40×. micro (step-200 checkpoint, val 2.888; the
  400-step run hit the time limit) 208–214-token system prompt: 3360 → 324 (−90.4 %), **TTFT 18.77 → 5.75 ms
  (3.26×)**, end-to-end 1.27×; 7-turn chat −78.2 %, TTFT 2.05×, 1.24×. Text identical in every case. End-to-end
  gains are small here because 16 decode steps outweigh one prefill at this size. Doc:
  `docs/advanced/prefix-caching.md`

## 2026-11-27 — int4 group-wise quantization (GGUF Q4_0 / Q4_1 style)
- `llm/quantize.py`: `quantize_groups_int4()` / `dequantize_groups_int4()` (one fp16 scale per `group_size` input
  weights; Q4_0 symmetric `d = m / -8` with the signed max so the extreme lands exactly on −8, Q4_1 asymmetric
  scale + min; zero-pads a partial last group; `group_size=0` = per-row), `pack_int4()` / `unpack_int4()` (two codes
  per uint8), `Int4Linear` (weight-only: dequantize + `F.linear`; read-only `.weight` property so MLA's absorbed path
  works), `quantize_int4(model, group_size=32, symmetric=True)` (skips `lm_head` and MoE routers),
  `bits_per_weight()` (counts stored codes + scales + offsets, int8 too). `scripts/eval_quant.py` (fp32 / int8 /
  Q4_0 / Q4_1 × group sizes: bits, MB, weight error, val loss, top-1 agreement). Opt-in: int8 path unchanged
- `tests/test_22_int4_quantization.py` (16 tests: pack/unpack round-trip + nibble order, per-element error ≤ ½ step
  (Q4_1) / 1 step (Q4_0 clip), Q4_0 extreme exact, Q4_1 beats Q4_0 on shifted weights, smaller groups → lower error
  with planted outliers, padding, all-zero groups, bad group size, model close + smaller than int8, bits/weight =
  4.5 / 5.0, state_dict round-trip, MoE (router kept fp32) / MLA / MTP + generation); full suite: 150 passed
- Measured (Tiny Shakespeare, vocab 512, 400 steps, 128 val windows): micro (4.6 M) fp32 val 2.723 / 18.30 MB; int8
  2.723 / 5.09 MB; **Q4_0 g=32 2.723 / 3.09 MB at 4.50 bits per weight** (weight error 0.086, 93.7 % top-1 agreement);
  Q4_1 g=32 2.728 (5.0 bits); Q4_0 g=16 / 64 / 128 2.724 / 2.724 / 2.726; per-row Q4_0 2.725 (4.05 bits). nano: fp32
  2.899, Q4_0 g=32 2.901. Group size and Q4_1 lower weight error (0.114 per-row → 0.065 Q4_1 g=16) but **make no
  measurable loss difference at this scale** (no outlier weights yet). Decoding is slower on CPU (no fused kernel):
  micro 473 → 127 tok/s, nano 1006 → 402. Doc: `docs/advanced/int4-quantization.md`

## 2026-11-26 — Batched generation with left padding + key-padding attention masks
- `llm/batching.py`: `left_pad()` (pads on the left so every row ends in the same column), `padded_attention_mask()`
  (causal / sliding-window mask AND `cache.key_valid`, plus "always see yourself" so pad queries never get an all
  -inf row → NaN), `batch_stream()` (one prefill for all rows, one (B, 1) step per token, per-row stop ids, finished
  rows fed a masked pad, repetition penalty ignores pads), `batch_generate_ids()`, `generate_batch()` (text in/out,
  `<|pad|>` as pad). RoPE needs no per-row positions (scores depend only on distances). `KVCache.key_valid` (default
  `None` = no mask code runs); mask threaded through GQA / soft-capped / sliding-window / MLA (naive, absorbed,
  merged) attention. `scripts/bench_batched.py`. Opt-in: `stream()` / `generate()` / training unchanged. Limits:
  static batching, stops at the context length
- `tests/test_21_batched_generation.py` (26 tests: left_pad, mask shape / self-attend rule, padded prefill logits =
  unpadded and batched greedy = one-at-a-time for dense / SWA / local-global / soft-cap / QK-norm / MLA / MLA + q-rank +
  soft-cap / MoE + shared / YaRN, merged MLA weights, pad id irrelevant + repetition penalty, independent stops,
  context limit, seeded sampling, `generate_batch` = `generate`); full suite: 134 passed
- Measured (Tiny Shakespeare, vocab 512, nano 400 steps val 2.843, 32 prompts × 100 greedy tokens, CPU 2 threads, two
  runs): `stream()` one at a time 919–950 tok/s; batch 1 0.79–0.81× (explicit-mask overhead), batch 2 1.32–1.56×,
  4 2.53–2.55×, 8 3.86–4.43×, 16 7.01–7.37×, **32 10.4–11.2×** — generated ids identical to one-at-a-time for 32/32
  prompts at every batch size. Doc: `docs/advanced/batched-generation.md`

## 2026-11-25 — Speculative decoding with a separate draft model
- `llm/speculative.py`: `draft_speculative_stream(target, draft, …)` (drop-in for `stream()`): a small model with the
  same tokenizer drafts K tokens autoregressively on its own KV cache (first step catches up on uncached committed
  tokens, d_K never fed), one target forward verifies `[pending, d_1..d_K]`, same `accept_or_resample()` /
  `filtered_probs()` as the MTP version (exact target distribution; greedy = argmax match), bonus token when all
  accepted, both caches rolled back with `truncate_cache()`. `speculative_generate(..., draft=model)`;
  `scripts/bench_speculative.py --draft nano.pt --n-draft 1 2 4` (also times the draft alone = cost ratio c).
  Opt-in: `stream()` / `generate()` / MTP path unchanged. Limits: batch 1, no repetition penalty, no sliding-window
  layers, stops at the smaller context window. Proposal from `feature/speculative-decoding` copied to
  `docs/proposals/` and ticked
- `tests/test_20_draft_speculative.py` (10 tests: greedy output = target greedy for random dense / smaller / MLA / MoE
  drafts and K ∈ {1, 3, 7}, draft = target accepts 100 % with 1 + 4 target passes for 21 tokens, trained draft is
  accepted + saves passes, cached drafts = cache-free recomputation, end-of-context, sampled 2nd-token marginal = exact,
  errors / stop ids / `speculative_generate`); full suite: 108 passed
- Measured (Tiny Shakespeare, vocab 512, 400 steps each, target micro 4.6 M val 2.677, draft nano 0.8 M val 2.865,
  8 prompts × 100 tokens, CPU 2 threads): greedy K=1 57.9 % acceptance, 1.57 tokens / target pass, 0.82× wall-clock;
  K=2 1.94, 0.78×; K=4 2.20, 0.56×; K=6 2.29, 0.46× — text identical to plain every time. T=0.8: K=2 64.0 %,
  2.24 tokens / pass, 0.93×; K=4 2.72, 0.74×. **No wall-clock gain on CPU at this size**: nano is only ~1.9× cheaper
  than micro (c ≈ 0.52; overhead-dominated), so the Leviathan formula predicts ≈ 1.0× at best for K=1.
  Doc: `docs/advanced/draft-model-speculative-decoding.md`

## 2026-11-24 — Self-speculative decoding with the MTP heads as the draft
- `llm/speculative.py`: `mtp_speculative_stream()` (drop-in for `stream()`): MTP depths 1..D draft the next tokens
  from the trunk's hidden state, one main forward verifies `[pending, d_1..d_D]`, speculative-sampling accept /
  residual resample (`accept_or_resample()`, exact target distribution; greedy = argmax match), bonus token when all
  accepted. Main KV cache rolled back with `truncate_cache()`; one KV cache per MTP depth that only keeps positions
  whose inputs are committed tokens. `filtered_probs()` applies temperature / top-k / top-p to both p and q;
  `SpecStats` (acceptance rate, tokens per main pass, per-depth acceptance); `speculative_generate()`;
  `scripts/bench_speculative.py`. Opt-in: `stream()` / `generate()` unchanged. Limits: batch 1, no repetition penalty,
  no sliding-window layers, stops at a full context
- `tests/test_19_mtp_speculative.py` (12 tests: greedy output = plain greedy for dense / MLA / MoE / QK-norm and every
  n_draft, accepts drafts + fewer main passes on a trained tiny model, cached drafts = uncached recomputation,
  end-of-context, accept/resample reproduces p and Σ min(p, q) acceptance, sampled 2nd-token marginal = exact,
  stop ids / errors); full suite: 98 passed
- Measured (nano, vocab 512, 400 steps, 8 prompts × 100 tokens, CPU 2 threads): D=1 checkpoint greedy — 70.1 %
  acceptance, **1.68 tokens per main pass**, identical text, wall-clock 0.98–1.04× plain (T=0.8: 73.4 %, 1.72, 0.97×);
  D=2 checkpoint, 2 drafts greedy — 54.1 % (64 % / 44 % per depth), **2.04 tokens per pass**, 0.92× (T=0.8: 2.23, 0.92×).
  Fewer main passes but no wall-clock gain at nano size: one MTP block is ~27 % of a 4-block step and a multi-token
  verify costs ~1.17× a single-token one. Doc: `docs/advanced/mtp-speculative-decoding.md`

## 2026-11-23 — Multi-token prediction (MTP) auxiliary heads (DeepSeek-V3)
- `llm/mtp.py`: `MTPModule` (RMSNorm(h) ‖ RMSNorm(Emb(t_{i+k})) → Linear 2d→d → one `Block` → RMSNorm) and
  `MultiTokenPrediction` (D sequential depths sharing the main embedding + output head; depth k runs on length T − k and
  predicts t_{i+k+1}, `ignore_index=-100` respected, depths longer than the sequence skipped)
- `ModelConfig(mtp_depth, mtp_weight)` — off by default; loss = main + λ · mean MTP loss, **training only** (eval loss,
  `generate()` and checkpoints-without-MTP unchanged). Heads are built after the trunk is initialised, so the same seed gives
  an identical trunk with or without MTP. MoE aux losses of MTP blocks included; `num_params(include_mtp=False)`,
  `model.last_mtp_losses`, ` | mtp …` in the train log; `scripts/train.py --mtp-depth 1 --mtp-weight 0.3`
- `tests/test_18_mtp.py` (10 tests: default off + shared weights, identical trunk / eval output, loss = main + λ·mean,
  depth-k targets re-derived by hand, ignore-index + short sequences, gradients reach trunk + heads for dense / MoE / MLA /
  grad-checkpoint, train → generate → reload); full suite: 86 passed
- Measured (nano, vocab 512, 400 steps, CPU 2 threads), main-head val loss @400, baseline → MTP D=1 λ=0.3: seed 1337
  2.854 → 2.823, seed 7 2.832 → 2.847, seed 42 2.835 → 2.844 (means 2.840 vs 2.838 — no measurable gain at this scale, as
  the literature predicts for small models); D=2 2.834, λ=0.1 2.840 (seed 1337). Cost +29 % wall time per depth
  (116 → 150 → 182 s). Doc: `docs/advanced/multi-token-prediction.md`; follow-up added to ROADMAP (MTP as speculative draft)

## 2026-11-22 — Multi-GPU data-parallel training (`torchrun`)
- `llm/distributed.py`: `setup_distributed()` (reads torchrun's `RANK` / `LOCAL_RANK` / `WORLD_SIZE`, NCCL on GPU, gloo on
  CPU, a no-op single-process `DistEnv` otherwise), `broadcast_parameters()`, from-scratch `GradReducer` (flattens gradients
  into ~25 MB buckets in reverse parameter order, one `all_reduce` per bucket, ÷ world size), `all_reduce_mean()`,
  `sync_buffers()` (averages persistent float buffers such as MoE `expert_bias`)
- `train()` goes data-parallel only inside an initialised process group: broadcast rank 0's weights, seed `seed + rank` for
  different batches, reduce once per optimizer step after the last micro-batch (≈ DDP `no_sync`), average eval losses
  over ranks, rank 0 alone logs and saves. Single-process behaviour unchanged (rank 0 seed = old seed).
  `torchrun --nproc_per_node 2 scripts/train.py --batch-size 16` (`--backend gloo|nccl`); `--batch-size` is per rank
- `tests/test_17_distributed.py` (8 tests, 2 gloo processes: reduced grads = single-process full-batch grads for dense /
  tiny buckets / MLA, = `torch.nn.parallel.DistributedDataParallel`, `train()` keeps replicas bit-identical incl. MoE bias
  balancing + only rank 0 logs, buffer sync + mean, single-process no-op); full suite: 76 passed
- Measured (nano, vocab 512, 400 steps, 2-core CPU), val loss @400: single 1×32 2.851 / 2.849 (two seeds, 101 s / 99 s),
  DDP 2×16 2.801 (99 s), DDP 2×32 (global 64) 2.729 (195 s) — same global batch tracks the single run; no speed-up on
  2 CPU cores because one process already uses both through intra-op threads (the gain needs one device per rank).
  Caveat documented: MoE aux-loss statistics are per rank, so that gradient is not the global-batch one;
  doc: `docs/advanced/distributed-training.md`

## 2026-11-21 — Gradient checkpointing (activation recomputation)
- `llm/checkpointing.py`: from-scratch `checkpoint(fn, *args)` built on `torch.autograd.graph.saved_tensors_hooks` — forward
  swaps every saved tensor for a ticket, backward re-runs the block once (RNG state and autocast restored) and hands the
  recomputed tensors back in order (non-reentrant design: works with frozen inputs/LoRA, side outputs and `autograd.grad`);
  `is_recomputing()`, `should_checkpoint()`, `count_saved_bytes()` (bytes autograd keeps for backward)
- `ModelConfig(grad_checkpoint, checkpoint_every)` — off by default; only active in training with grad on and no KV cache;
  `scripts/train.py --grad-checkpoint --checkpoint-every 2`. MoE bias balancing skips its update during recompute and
  routes with the bias the batch originally used
- `tests/test_16_grad_checkpoint.py` (11 tests: gradients = plain backward for dense / dropout / MoE aux / MoE bias + shared /
  MLA / sliding-window + QK-norm + soft-cap, MoE bias updated once, matches `torch.utils.checkpoint`, LoRA with frozen
  embedding gets gradients, less saved memory + eval untouched, training reduces loss); full suite: 68 passed
- Measured (CPU, 2 threads): nano 400 steps on Tiny Shakespeare, same init — val loss 2.8363 for off / every-2nd / every block
  (curves identical to 4 decimals), wall time 88.8 s / 103.2 s (+16 %) / 113.3 s (+28 %). Peak extra RSS for one fwd+bwd,
  micro (T=256): B=32 1914 → 1250 → 726 MiB, B=64 3858 → 2440 → 1751 MiB (2.2–2.6× less); saved activations micro B=32
  1115.5 → 578.1 → 40.7 MiB. Not needed at nano scale; doc: `docs/advanced/gradient-checkpointing.md`

## 2026-11-20 — Warmup-Stable-Decay (WSD) learning-rate schedule
- `llm/schedules.py`: `cosine_lr()` (the existing warm-up + cosine, moved out of the trainer), `wsd_lr()` (linear warm-up,
  constant peak LR, decay over the last `decay_frac` of steps to `lr·min_lr_ratio`) and `decay_factor()` with `linear`,
  `cosine` and `1-sqrt` shapes
- `TrainConfig(schedule, decay_frac, decay_shape)` — default stays `"cosine"` (bit-for-bit the old formula, tested);
  `scripts/train.py --schedule wsd --decay-frac 0.2 --decay-shape sqrt --min-lr-ratio 0.1`
- `tests/test_15_wsd_schedule.py` (7 tests: default unchanged, warm-up / flat plateau / monotone decay to min for 3 shapes,
  shape values, edge cases + bad args rejected, WSD training reduces loss and logs the plateau LR); full suite: 57 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, 40 warm-up, AdamW 3e-3, CPU), val loss @400: cosine 2.852
  (min 0 → 2.881), WSD 1-sqrt 20 % 2.804 (min 0 → 2.813), linear 20 % 2.808, 1-sqrt 10 % 2.817; second seed cosine 2.832 vs
  WSD 2.790 — WSD ends ~0.045 lower on both seeds while trailing by ~0.07 before its decay (step 300); same wall time;
  doc: `docs/advanced/wsd-schedule.md`

## 2026-11-19 — Muon optimizer for matrix weights
- `llm/muon.py`: `newton_schulz()` (5-step quintic iteration, coefficients 3.4445 / −4.7750 / 2.0315, ≈ `U·Vᵀ` with matmuls only),
  `Muon` optimiser (Nesterov momentum 0.95 → orthogonalise → `0.2·√max(m, n)` Moonlight RMS scaling, decoupled weight decay)
  that runs Muon on `use_muon` groups and a built-in AdamW on the rest; `muon_param_groups()` keeps the tied embedding/head
  and 1-D norms on AdamW
- `GPT.configure_optimizer(..., optimizer="muon")`, `TrainConfig(optimizer)`, `scripts/train.py --optimizer muon` — default stays AdamW
- `tests/test_14_muon.py` (7 tests: NS orthogonalises ill-conditioned matrices of 3 shapes, param split, AdamW branch = `torch.optim.AdamW`,
  update RMS ≈ 0.2, Muon training reduces loss, unknown optimizer rejected); full suite: 50 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed), val loss: AdamW lr 1.5e-3 / 3e-3 / 6e-3 = 2.921 / 2.850 / 2.934;
  Muon lr 3e-3 / 6e-3 / 1.2e-2 = 2.870 / 2.803 / 2.778 — same LR no gain, but Muon takes a 4× larger LR and its best beats AdamW's
  best by 0.07; ~7 % slower per step on CPU; doc: `docs/advanced/muon.md`

## 2026-11-18 — MLA query compression + precomputed absorbed weights
- `llm/mla.py`: low-rank queries `c_q = RMSNorm(W_dq x)`, `q = W_uq c_q` (`ModelConfig(mla_q_rank)`, off by default = full-rank `wq`);
  `MLAttention.merge_weights()` multiplies out `W_qlat = W_ukᵀ·W_qnope` and `W_ov = W_o·W_uv` (non-persistent buffers,
  dropped by `.train()`, refused on LoRA/int8 layers) so a decode step skips both per-head einsums; shared `_latent_attention()`
- `GPT.merge_mla_weights()`; `scripts/train.py --mla-q-rank 64`
- `tests/test_13_mla_decoding.py` (5 tests: naive = absorbed = merged incl. windows/soft-cap/q-compression, cached generation,
  train() unmerges, LoRA refused, q-compressed model trains); full suite: 43 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed), val loss: GQA 2.858, MLA d_c 32 2.934,
  + d_q 64 2.898, + d_q 32 2.918 (0.829M → 0.813M / 0.771M params) — query compression shows no measurable cost at this scale.
  Greedy decode tok/s absorbed → merged (2 threads): B=1 565 → 701, 475 → 605, 562 → 672; B=16 4752 → 5393,
  4241 → 5621, 5273 → 6106 — merging is 1.1–1.3× faster with identical outputs; doc: `docs/advanced/mla-decoding.md`

## 2026-11-17 — RoPE scaling: Position Interpolation, NTK-aware, YaRN
- `llm/rope_scaling.py`: `scaled_inv_freq()` / `rope_tables()` — linear (PI) `θ/s`, NTK-aware `base·s^(d/(d-2))`,
  and YaRN (per-pair ramp between keep and `θ/s` by turns-in-context, `beta_fast=32`, `beta_slow=1`, cos/sin × `0.1·ln s + 1`)
- `ModelConfig(rope_scaling, rope_factor, rope_original_context)` — off by default; `cfg.max_seq_len` sizes the RoPE table
  and the context `generate.py` keeps; `GPT.set_rope_scaling(kind, factor)` switches a trained model in place
- `scripts/eval_long_context.py` (val loss per length × method); `scripts/train.py --rope-scaling yarn --rope-factor 4`
- `tests/test_12_rope_scaling.py` (7 tests); full suite: 38 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps at context 128, CPU, one seed), zero-shot val loss at
  256 / 512 / 1024 tokens: plain 2.927 / 3.075 / 3.364, linear 3.578 / 4.146 / 4.313, NTK 2.886 / 2.999 / 3.307,
  YaRN 2.924 / 2.991 / 3.134 (2.887 at 128 for all). After 100 fine-tune steps at 512 (×4), val loss @512: plain 2.812,
  linear 2.874, NTK 2.800, YaRN 2.797 — YaRN best zero-shot at 4–8×, differences after fine-tuning within noise;
  doc: `docs/advanced/rope-scaling.md`

## 2026-11-16 — Shared experts + aux-loss-free MoE balancing
- `llm/moe.py`: `MoEFFN(n_shared, balance, bias_rate)` — always-on shared experts added to the routed output, and
  DeepSeek-V3 bias routing: sigmoid scores, `top_k(s + b)` for selection only, mixing weights from raw scores,
  `b -= rate * sign(load - mean)` after each training forward (buffer, no gradient, saved in checkpoints, frozen in eval)
- `ModelConfig(moe_shared_experts, moe_balance, moe_bias_rate)` — off by default (`0`, `"aux"`, `1e-3`);
  `expert_hidden(..., n_shared)` keeps active compute at the dense budget
- `scripts/train.py --shared-experts 1 --moe-balance bias --moe-bias-rate 1e-3`
- `tests/test_11_moe_deepseek.py` (5 tests); full suite: 31 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed, MoE 4/top-2), val loss / MaxVio:
  no balancing 2.820 / 0.576, Switch aux 2.795 / 0.142, bias γ=1e-3 2.825 / 0.080, bias γ=1e-2 2.787 / 0.067,
  +shared aux 2.788 / 0.111, +shared bias γ=1e-2 2.822 / 0.047 (dense 2.844) — bias routing balances better,
  loss differences are within noise at this scale; doc: `docs/advanced/deepseek-moe.md`

## 2026-11-15 — Multi-head Latent Attention
- `llm/mla.py`: `MLAttention` — cached latent `c_kv` (RMSNorm'd low-rank down-projection), per-head K/V up-projection,
  decoupled RoPE with one shared rotary key, and a weight-absorbed decode path that never builds full K/V (equal to the naive path, tested)
- `ModelConfig(mla_kv_rank, mla_rope_dim)` — off by default (`mla_kv_rank=0`); `cfg.rope_dim` sizes the RoPE table;
  reuses `KVCache` (latent in the `k` slot, rotary key in `v`), works with sliding windows and attention soft-capping
- `kv_cache_numbers_per_token(cfg)`; `scripts/train.py --mla-kv-rank 32 --mla-rope-dim 16`
- `tests/test_10_mla.py` (4 tests); full suite: 26 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed), val loss: GQA 2.864, MHA 2.856,
  MLA d_c 64 2.906, d_c 32 2.942, d_c 16 3.027 — MLA is worse at this scale; KV cache per token per layer
  128 (GQA) → 80 / 48 / 24 numbers (1.6–5.3× smaller); decoding ~0.7× slower on CPU at this size;
  doc: `docs/advanced/multi-head-latent-attention.md`

## 2026-11-14 — Sliding-window attention
- `llm/sliding_window.py`: `attention_mask(T, S, window)` (banded causal mask, KV-cache aware) and `layer_window()` for local/global layer patterns
- `ModelConfig(sliding_window, global_every)` — off by default; works with SDPA and the soft-capped attention path
- Rolling KV cache: `KVCache(n_layers, windows)` / `GPT.new_cache()` keeps only `window − 1` keys per local layer; `generate.py` uses it
- `scripts/train.py --sliding-window 32 --global-every 2`
- `tests/test_09_sliding_window.py` (6 tests); full suite: 22 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed), val loss: full 2.843, window 32 2.808,
  window 16 2.796, window 16 + every-2nd-layer global 2.829 — no quality loss at this scale; KV cache after 512
  tokens 1024 KiB → 62 KiB (all local) / 543 KiB (alternating); no speed-up (dense masked scores); doc:
  `docs/advanced/sliding-window-attention.md`

## 2026-11-13 — QK-norm + logit soft-capping
- `llm/stability.py`: `softcap()` (cap·tanh(x/cap)) and hand-written `softcapped_attention()` with KV-cache-aware causal mask
- `ModelConfig(qk_norm, attn_softcap, final_softcap)` — all off by default; per-head RMSNorm on Q/K before RoPE; `GPT.logits()` applies the final cap
- `scripts/train.py --qk-norm --attn-softcap 50 --final-softcap 30`
- `tests/test_08_stability.py` (5 tests); full suite: 16 passed
- Measured on Tiny Shakespeare (nano, vocab 512, 400 steps, CPU, one seed), val loss: baseline 2.880,
  QK-norm 2.826, soft-cap 2.874, both 2.799. At lr 1e-2 nothing diverges and both is worse
  (3.087 vs 2.966) — no instability to fix at this scale; doc: `docs/advanced/qk-norm-softcap.md`

## 2026-11-13 — Mixture of Experts
- `llm/moe.py`: SwiGLU experts, top-k router, Switch-Transformer load-balancing loss, `last_load` inspection
- `ModelConfig(n_experts, moe_top_k, moe_aux_weight)`; `GPT` adds the aux loss during training
- `scripts/train.py --experts N --top-k K`
- `tests/test_07_moe.py` (4 tests); full suite: 11 passed
- Measured on Tiny Shakespeare (nano, 400 steps, CPU): dense val loss 2.856 vs MoE-4/top-2 2.864 —
  equal quality at this scale; doc: `docs/advanced/mixture-of-experts.md`

## 2026-10-29 — v0.1.0
- Chapters 1-7, LLM Radar weekly bot, chapter and feature branches
