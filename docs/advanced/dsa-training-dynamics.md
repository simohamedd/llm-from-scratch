# Advanced — DSA training dynamics: watching the induction head form (or not)

**Code:** [`llm/recall.py`](../../llm/recall.py) (`ProbeLogger`, `answer_mass`, `selection_layout`, `first_step`), [`llm/trainer.py`](../../llm/trainer.py) (`train(..., on_step=fn)`) · **Experiment:** `scripts/recall_experiment.py mqar --probe-every N` · **Test:** `tests/test_48_dsa_training_dynamics.py` · **Builds on:** [DSA exploration schedule + stored-pair probe](dsa-explore-schedule.md)
**Used by:** logging mechanistic probes during training is how induction heads were found in the first place (Olsson et al., 2022, "In-context Learning and Induction Heads": the head forms in a sudden phase change, visible as a bump in the loss). Here the same idea is used to debug a sparse-attention training failure.

## The idea
The [previous chapter](dsa-explore-schedule.md) ended with a puzzle. DeepSeek Sparse Attention with k=16 keys per query,
trained sparse from step 0, fails on long-range recall (MQAR, length 128) unless each query also reads random
exploration keys during training. But at the *end* of the failing runs, layer 1's indexer does pick an answer
position for 100 % of the queries. So why did the trunk never learn to use it? A snapshot at step 2,000 cannot tell;
a probe logged during training can. This chapter asks:

1. **When does the induction head form** in a run that works, and is it later than in plain dense attention?
2. **What does the indexer pick before that** in the runs that fail? Is the answer outside the selection early on?

## How it works
- **Hook.** `train(model, dataset, tc, on_step=fn)` calls `fn(step, model)` at every step 0..max_steps, before that
  step's update and after the DSA schedules (warm-up, exploration anneal) are set for it. Main rank only. Default
  `None`: nothing changes.
- **Logger.** `ProbeLogger(seq_len, n_pairs, every=100, **task)` is such a hook. Every `every` steps it records one row:
  - `accuracy`: exact recall on fixed MQAR sequences (`recall_accuracy`);
  - `dense_mass`: per attention layer, the dense softmax mass on each query's answer (`answer_mass`, the same number
    as `stored_pair_probe`'s, but for any model, so the dense baseline can be watched too);
  - for DSA models: `hit` and `kept_mass` from `stored_pair_probe`, and three numbers from `selection_layout`, on the
    eval top-k (no exploration):
    - `stored_hit`: share of queries whose top-k holds the *stored* value (the copy in the pairs block; `hit` also
      counts earlier queries of the same pair);
    - `pairs_share`: share of the k selected keys inside the stored-pairs block (the first 2·n_pairs = 16 tokens);
    - `local_share`: share of the k selected keys among the query's k most recent positions (1 = a sliding window).
- **No side effects.** The probes use their own seeded sequences and run inside `torch.random.fork_rng`, so the
  exploration keys drawn by training do not shift. The same seed gives bit-identical weights with or without the
  logger (tested), and the final accuracies below match the previous chapter's to the third decimal.
- `first_step(history, "dense_mass", 0.5)` = the first logged step where some layer puts half its mass on the answer
  (the induction head); `first_step(history, "accuracy", 0.9)` = when the task is solved.

## How to run
```bash
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 --probe-every 100 \
    --variants attention dsa16 dsa16-klall dsa16-explore16-anneal1000 --lengths 1 --more-pairs --json dyn.json
```
Same setup as [dsa-explore-schedule.md](dsa-explore-schedule.md): MQAR, length 128, 8 pairs, 4 layers, d_model 64,
GQA 2:1, k=16, 4 index heads, 2,000 steps, lr 1e-3, CPU, seed 0. Two processes on 2 cores, one thread each; 395 s
(dense) and 998–1,099 s (DSA) per run including the probes. The trajectories go into `--json` (`history`).

## Measured result
Final exact recall at length 128 (128 sequences): dense attention .998, DSA k=16 **.210**, DSA + all-keys KL **.206**, DSA + explore
16 → 0 over 1,000 steps **.998** (identical to the previous chapter: logging does not perturb training). Guessing
one of the 8 stored values ≈ 0.13–0.2.

| variant | induction head (layer-1 `dense_mass` ≥ .5) | accuracy ≥ .9 |
|---|---|---|
| dense attention | step 700 | step 900 |
| DSA k=16 + explore 16 → 0 / 1,000 | step 700 | step 800 |
| DSA k=16 (sparse from step 0) | never | never |
| DSA k=16 + KL on all keys | never | never |

Layer 1 over training (eval probes; the induction head is in layer 1 in every successful model):

| step | dense: acc · `dense_mass` | DSA (fails): acc · `dense_mass` · `kept_mass` · `stored_hit` | explore 16 → 0: acc · `dense_mass` · `kept_mass` · `stored_hit` |
|---|---|---|---|
| 100 | .109 · .04 | .152 · .05 · .53 · .99 | .129 · .03 · .36 · .77 |
| 300 | .188 · .06 | .215 · .11 · .90 · 1.00 | .180 · .04 · .42 · .97 |
| 500 | .223 · .13 | .219 · .11 · .95 · 1.00 | .277 · .14 · .41 · .80 |
| 600 | .453 · .35 | .203 · .11 · .96 · 1.00 | .617 · .45 · **.95** · .96 |
| 700 | .805 · .63 | .215 · .11 · .96 · 1.00 | .699 · .54 · .96 · .79 |
| 1,000 | .918 · .76 | .188 · .11 · .95 · 1.00 | .945 · .77 · .98 · 1.00 |
| 2,000 | .996 · .85 | .223 · .11 · .97 · 1.00 | .996 · .84 · .98 · 1.00 |

The all-keys-KL run tracks plain DSA within ±.01 on every layer-1 number (`kept_mass` .52 → .91 → .97 at steps 100 /
300 / 500, `dense_mass` stuck at .12). In both failing runs 58–82 % of layer 1's 16 selected keys are in the 16-token
pairs block (`pairs_share`) from step 100 on.

What this says, honestly (one seed, one task, one size):
- **Exploration does not slow the induction head down.** With 16 → 0 random keys the head forms at step 700, the same
  logged step as with dense attention, and accuracy passes .9 even 100 steps earlier (800 vs 900). Both show the
  same sudden jump: layer-1 mass on the answer goes .13 → .35–.45 → .54–.63 between steps 500 and 700.
- **The failing runs have the answer in the selection from the start.** Layer 1's indexer holds the stored value for
  99 % of the queries at step 100 and 100 % from step 300 on. So the answer to question 2 is: the indexer picks the
  pairs block, which is the right place. The previous chapter's guess ("the trunk never reads far keys") is wrong
  for this setup; the far keys are read from the first hundred steps.
- **What differs is agreement between the indexer and the attention, too early.** In the failing runs layer 1's
  `kept_mass` climbs to .90 by step 300: the indexer and the attention agree on where to look, while the attention
  puts only .11–.12 of its mass on the answer, about 1/8, i.e. as if spread evenly over the 8 stored pairs (an
  interpretation, not measured directly; exercise 1). That is a stable state: averaging the 8 stored values gives the
  ~.2 accuracy of the plateau, and nothing pushes either side out of it. In the successful run `kept_mass` stays at
  .36–.42 until step 500 (the random keys keep the attention from collapsing onto the selection), and it jumps to .95
  at step 600, the same 100 steps in which the induction head forms. Agreement comes *after* the head, not before.
  The dense model's layer-1 mass on the answer also stays low (.04–.06) before the jump, while the failing runs sit at
  .11 from step 300: they settle early into "look at the pairs, all of them".
- **Layer 0 behaves differently too.** In dense attention, layer 0's mass on the answer falls from .12 to .01 as the
  head forms (layer 0 turns into something else, plausibly the previous-token head the induction circuit needs). In
  every DSA run, successful or not, it stays at .10–.13. Layer 0 is not where the failure is decided.
- **Cost of logging: not measured cleanly.** The DSA runs took 998–1,099 s here vs 655–745 s in the previous chapter.
  The 21 probe rows (32 sequences each) account for part of that, but the machine load differed between the two
  days, so the overhead is not a number to quote. The accuracy column in the trajectory uses 32 sequences per row,
  so it is noisier than the final 128-sequence number (e.g. .996 vs .998 at step 2,000).

## Exercises
1. Test the "spread over the 8 pairs" reading directly: add a `pairs_mass` (dense attention mass on the whole pairs
   block) to `selection_layout` and check it is ≈ 1 in layer 1 of the failing runs and lower in the successful one
   before step 600.
2. If early agreement is the trap, delay it: keep the indexer's KL off (or its learning rate at 0) for the first 300
   steps with random top-k instead of learned top-k. Does plain DSA then form the head?
3. Log every 20 steps between 400 and 800 (`--probe-every 20`) to see whether `kept_mass` jumps before or after
   `dense_mass` in the successful run.
4. Seeds 1 and 2 fail for every variant, dense included. Log them: do they reach the same plateau (`dense_mass` ≈ 1/8)
   or a different one?
5. Run `--probe-every 100` on `mla32` (see [dsa-mla.md](dsa-mla.md)): does plain MLA sit at the same plateau as the
   failing DSA runs?
