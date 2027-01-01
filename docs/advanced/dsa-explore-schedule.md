# Advanced — DSA exploration schedule: how many random keys, for how long, and why the all-keys KL fails

**Code:** [`llm/sparse_attention.py`](../../llm/sparse_attention.py) (`explore_at`, `set_explore`, `indexer_masks`), [`llm/trainer.py`](../../llm/trainer.py) (`TrainConfig(dsa_explore_anneal=N)`), [`llm/recall.py`](../../llm/recall.py) (`answer_positions`, `stored_pair_probe`) · **Experiment:** `scripts/recall_experiment.py mqar` (variants `dsa<K>-explore<n>-anneal<N>`, flag `--probe`) · **Test:** `tests/test_46_dsa_explore_schedule.py` · **Builds on:** [DSA without a dense warm-up: exploration](dsa-explore.md)
**Used by:** decaying exploration is standard practice in RL (ε-greedy with ε annealed to 0, as in DQN). DeepSeek-V3.2 uses a dense warm-up instead (its indexer is first trained on a fully dense model); this chapter asks whether a short burst of exploration can do the same job.

## The idea
The [previous chapter](dsa-explore.md) showed that DeepSeek Sparse Attention with k=16 keys per query, trained sparse from
step 0, learns a long-range lookup if each query also reads 16 random keys during training. 4 or 8 random keys did
nothing. It left three questions open:

1. **Where is the threshold** between 8 (fails) and 16 (works)?
2. **Does exploration have to last the whole run?** Once the indexer has found the stored pairs, the random keys
   should not be needed any more. Decaying them to 0 would cut the extra training reads.
3. **Why does distilling the indexer on all keys (`dsa_kl_target="all"`) fail?** The previous chapter guessed that the
   indexer was fine and the trunk was the bottleneck, but did not measure it.

## How it works
- **Schedule.** `explore_at(step, start, N)` decays linearly: `start` at step 0, `start/2` at step N/2, 0 from step N
  on. `TrainConfig(dsa_explore_anneal=N)` calls `set_explore(model, explore_at(step, cfg.dsa_explore, N))` at every
  step, so `ModelConfig.dsa_explore` is the *starting* number of random keys. The default (`0`) keeps exploration
  constant, as before. The trainer refuses an anneal on a model with nothing to anneal (tested). The schedule counts
  from step 0, also when combined with a dense warm-up.
- **Probe.** `answer_positions(x, y)` marks, for every scored MQAR query, the earlier positions that hold its answer:
  each value token right after a copy of the same key (the stored pair, plus any earlier query of the same pair).
  An induction head attends exactly there. `stored_pair_probe` then reports, per DSA layer:
  - `hit`: share of queries whose top-k (eval selection, no exploration; `indexer_masks`) contains an answer position;
  - `dense_mass`: the dense softmax attention mass (mean over heads) on the answer positions, i.e. whether the trunk's
    `q·k` points at the answer at all, if it were allowed to read every key;
  - `kept_mass`: the share of the dense attention mass the top-k keeps (`selection_recall`'s indexer number).

  Low `hit` with high `dense_mass` = the indexer is the bottleneck. Low `dense_mass` = the trunk never learned to look
  for the answer, so the indexer has nothing to imitate.

## How to run
```bash
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 --probe \
    --variants dsa16-explore12 dsa16-explore32-anneal500 dsa16-explore16-anneal1000 dsa16-klall dsa16-explore16 dsa16 \
    --distance-edges 16 32 64 --lengths 1 4 --more-pairs 2
```
Same setup as [dsa-recall.md](dsa-recall.md) and [dsa-explore.md](dsa-explore.md): MQAR, length 128, 8 pairs (up to
110 tokens between a query and its stored key), 4 layers, d_model 64, GQA 2:1, 4 index heads per layer, 2,000 steps,
lr 1e-3, CPU, seed 0 (the seed where dense attention learns the task; seeds 1 and 2 fail for every variant, dense
included). Two runs shared 2 CPU cores with one thread each; 627–745 s per run.

## Measured result
Exact recall over 128 sequences; always guessing one of the 8 stored values ≈ 0.13–0.2. "Extra keys" is the mean number
of random keys each query read per training step, on top of the 16 picked by the indexer. Rows marked † are from
[dsa-explore.md](dsa-explore.md) (same code path, same seed).

| variant | extra keys (mean over 2,000 steps) | @128 | @512 (4×) | 16 pairs @256 | ≥ 64 back @128 · @512 |
|---|---|---|---|---|---|
| DSA k=16, sparse from step 0 | 0 | .210 | .175 | .119 | .219 · .170 |
| explore 4 † | 4 | .213 | .165 | .114 | — |
| explore 8 † | 8 | .215 | .164 | .136 | .225 · .163 |
| **explore 12** | 12 | **1.000** | .717 | .752 | 1.000 · .684 |
| explore 16 (rerun, same numbers as †) | 16 | .998 | .764 | .880 | 1.000 · .736 |
| **explore 32 → 0 over 500 steps** | **4.0** | **.998** | .775 | **.914** | 1.000 · .750 |
| **explore 16 → 0 over 1,000 steps** | **4.0** | **.998** | **.816** | .872 | 1.000 · **.795** |
| KL on all keys | 0 | .206 | .173 | .128 | .219 · .174 |

Probe at the training length (per layer 0 · 1 · 2 · 3):

| variant | `hit` | `dense_mass` on the answer | `kept_mass` |
|---|---|---|---|
| DSA k=16 (fails) | 1.00 · 1.00 · .045 · .068 | .124 · .111 · .005 · .014 | .94 · .97 · .49 · .36 |
| KL on all keys (fails) | 1.00 · 1.00 · .059 · .164 | .120 · .119 · .008 · .020 | .94 · .99 · .49 · .34 |
| explore 12 | 1.00 · 1.00 · .188 · .408 | .114 · **.870** · .004 · .024 | .99 · .97 · .56 · .36 |
| explore 16 | 1.00 · 1.00 · .365 · .553 | .114 · **.842** · .009 · .028 | .99 · .93 · .68 · .39 |
| explore 32 → 0 / 500 | 1.00 · 1.00 · .225 · .545 | .118 · **.856** · .006 · .029 | .99 · .93 · .57 · .47 |
| explore 16 → 0 / 1,000 | 1.00 · 1.00 · .172 · .625 | .113 · **.844** · .005 · .030 | .99 · .98 · .57 · .40 |

What this says, honestly:
- **The threshold is between 8 and 12 random keys** (one seed): explore 12 learns the lookup perfectly at the training
  length, explore 8 stays at guessing level. Above the threshold, more exploration helps past the training length
  (4×: .717 → .764 for 12 → 16 keys; 2× pairs: .752 → .880).
- **Exploration only has to start the lookup.** Decaying 32 → 0 over the first 500 steps, or 16 → 0 over 1,000, costs
  on average 4 random keys per query per step, the same as constant explore 4 (which fails), and both reach 99.8 %.
  They extrapolate at least as well as constant explore 16: .775 / .816 vs .764 at 4× length and .914 / .872 vs .880
  with twice as many pairs. So the amount of exploration matters early, when the induction head forms, and the
  random keys can then go. That is 4× less extra training reads than constant explore 16 (and 3× less than explore 12).
  The ranking among the four successful variants is one seed, within a few points, and should not be over-read.
- **The all-keys KL failure is the trunk, but not for the reason the previous chapter guessed.** In every model,
  including the two that fail, the indexers of layers 0 and 1 pick an answer position for 100 % of the queries. (Most
  likely they just pick the 16-token block that holds the 8 stored pairs, which is exactly k tokens; this was not
  checked separately.) So at the end of training layer 1 *can* read the answer. What differs is the trunk: in the
  successful models layer 1's dense attention puts .84–.87 of its mass on the answer (an induction head), in the two
  failed models only .11–.12, the same as layer 0 everywhere. The indexer is not the bottleneck; the trunk never
  formed the induction head. The earlier explanation ("the trunk never reads far keys") is therefore too simple: by
  the end the far keys are in the selection, so the failure must happen earlier in training, before that selection
  settled. Logging the probe during training would show when (exercise 2).
- **Cost.** The anneal runs took 655–674 s vs 735 s for constant explore 16 on CPU, but on CPU the selection is a mask on
  dense attention, so wall-clock barely reflects the reads saved. With a sparse kernel, the extra attention work in
  training would fall from +100 % (explore 16) to +25 % of plain DSA (4 extra keys on 16). Inference is unchanged.

## Exercises
1. Narrow the threshold further: `dsa16-explore10`, and check whether it is a ratio or an absolute number with
   `dsa8-explore6` / `dsa8-explore8`.
2. Log `stored_pair_probe` every 100 steps for `dsa16`, `dsa16-klall` and `dsa16-explore16-anneal1000`. When does
   layer 1's `dense_mass` jump in the successful run, and what is `hit` in layer 1 *before* that in the failed runs?
3. How short can the burst be? Try `dsa16-explore32-anneal200` and `dsa16-explore64-anneal100`.
4. Anneal on a schedule that ends earlier than it starts: step-decay (32 for 300 steps, then 0) vs the linear decay
   here. Hint: `explore_at` is the only function to change.
5. Combine with a short warm-up: `dsa16-warm100-explore8-anneal300`. Does it need fewer total extra reads than either?
