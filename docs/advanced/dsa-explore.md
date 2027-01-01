# Advanced — DeepSeek Sparse Attention without a dense warm-up: letting the indexer explore

**Code:** [`llm/sparse_attention.py`](../../llm/sparse_attention.py) (`explore_mask`, `ModelConfig(dsa_explore=n)`, `ModelConfig(dsa_kl_target="all")`) · **Experiment:** `scripts/recall_experiment.py mqar` (variants `dsa<K>-explore<n>`, `dsa<K>-klall`) · **Test:** `tests/test_45_dsa_explore.py` · **Builds on:** [DeepSeek Sparse Attention](sparse-attention.md), [DSA vs sliding window on long-range recall](dsa-recall.md)
**Used by:** DeepSeek-V3.2 sidesteps this question with a dense warm-up (its indexer is first trained on a fully dense model). Random exploration of the attention pattern is the same idea as ε-greedy in RL and random "global" keys in BigBird (Zaheer et al., 2020).

## The idea
In the [recall chapter](dsa-recall.md), DSA with 16 keys per query matched dense attention on long-range recall, but
only after 300 dense warm-up steps. Sparse from step 0, it never found the stored pairs. The reason is a blind spot in
the indexer's loss:

```
L_I = KL( main attention on the SELECTED keys || softmax(index scores on the selected keys) )
```

A key the indexer never picks is never in the target, so nothing ever says that it would have been useful. Once a
random indexer is stuck on noise tokens, it stays there. The dense warm-up fixes this by brute force: for a few hundred
steps every key is selected.

This chapter tries two cheaper ways to break the loop, both opt-in, both training-only:

1. **Exploration, `dsa_explore=n`.** During training each query also reads *n random causal keys it did not pick*.
   The main attention can now actually use a far key by chance. Because the explored keys are part of the selection,
   they enter the KL target, so a random key that gets attention mass pulls the indexer towards it. Evaluation and
   generation use the plain top-k.
2. **All-keys distillation, `dsa_kl_target="all"`.** The attention stays sparse, but the indexer is distilled against
   what the main attention *would* do on every key: the dense softmax of the same `q·k`. This costs one dense score
   matrix per layer during training, which is exactly what DSA wants to avoid at 128K tokens.

## How it works
- `explore_mask(sel, allowed, n)`: draw uniform random scores, take the top-n among `allowed & ~sel`, and OR them into
  the selection. It adds exactly `min(n, free keys)` per query and never leaves the causal mask (tested).
- In `sparse_attention`, when the layer is training and the indexer is sparse, `sel = explore_mask(sel, allowed, n)`
  before the attention and before the KL. Eval mode is untouched: the logits equal plain DSA's (tested). With
  `n ≥ context`, exploration selects every key and training is exactly the dense warm-up (tested: same loss).
- With `dsa_kl_target="all"`, `indexer_kl` gets `allowed` instead of `sel`. The forward pass is unchanged (same
  logits as plain DSA), and layer 0's KL equals the dense warm-up's (tested). The gradient on index scores is exactly
  zero for every unpicked key under DeepSeek's target and non-zero under the all-keys target or for explored keys
  (tested on `indexer_kl` directly).
- `scripts/recall_experiment.py` variants: `dsa16-explore4`, `dsa16-klall`, and combinations in this order:
  `dsa16-warm100-explore4-klall`.

## How to run
```bash
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 1 \
    --variants dsa16-explore4 dsa16-explore8 dsa16-explore16 dsa16-klall \
    --distance-edges 16 32 64 --lengths 1 4 --more-pairs 2
```
Same setup as [dsa-recall.md](dsa-recall.md): MQAR, length 128, 8 pairs (up to 110 tokens between a query and its
stored key), 4 layers, d_model 64, GQA 2:1, 4 index heads per layer, 2,000 steps, lr 1e-3, CPU.

## Measured result
Exact recall over 128 sequences. Always guessing one of the 8 stored values ≈ 0.13–0.2. Rows marked † are from
[dsa-recall.md](dsa-recall.md) (same code path, same seeds).

| variant | keys / query (train → eval) | seed 0 @128 | @512 (4×) | 16 pairs @256 | seed 1 @128 | seed 2 @128 |
|---|---|---|---|---|---|---|
| dense attention † | all → all | **1.000** | .781 | .829 | .208 | .213 |
| DSA k=16 + 300 dense warm-up steps † | all, then 16 → 16 | .999 | .679 | .792 | .212 | .224 |
| DSA k=16, sparse from step 0 † | 16 → 16 | .209 | .169 | .116 | .208 | — |
| DSA k=16 + explore 4 | 20 → 16 | .213 | .165 | .114 | .204 | — |
| DSA k=16 + explore 8 | 24 → 16 | .215 | .164 | .136 | — | — |
| DSA k=16 + explore 16 | 32 → 16 | **.998** | **.764** | **.880** | .214 | .219 |
| DSA k=16, KL on all keys | 16 → 16 | .206 | .173 | .128 | .213 | — |

Seed 0, split by distance (query → stored key):

| variant | @128: <16 · 16-31 · 32-63 · ≥64 | @512: <16 · 16-31 · 32-63 · ≥64 |
|---|---|---|
| DSA + 300 warm-up † | 1.000 · 1.000 · 1.000 · .998 | 1.000 · 1.000 · 1.000 · .641 |
| DSA + explore 16 | .968 · 1.000 · 1.000 · 1.000 | 1.000 · 1.000 · 1.000 · .736 |
| DSA + explore 8 | .194 · .255 · .179 · .225 | .167 · .200 · .167 · .163 |
| DSA, KL on all keys | .097 · .236 · .189 · .219 | .167 · .133 · .183 · .174 |

What this says, honestly:
- **Exploration can replace the dense warm-up, but it needs a lot of it.** With 16 random extra keys per query
  (one random key for every key the indexer picks: 32 keys read per query, a quarter of a 128-token context) DSA learns
  the lookup with no dense step at all: 99.8 % at the training length, 100 % for queries 64+ tokens away. It also
  extrapolates better than the warm-up version: .764 vs .679 at 4× length (.736 vs .641 at ≥ 64 tokens back) and
  .880 vs .792 with twice as many pairs, slightly above dense attention (.829) there. That last comparison is one seed.
- **4 or 8 extra keys do nothing here.** Both stay at the guessing level on seed 0, where dense attention and the
  16-key version succeed. The jump is between 8 and 16, so a run with 12 would be a useful next point.
- **Distilling the indexer against all keys does not help at all** (.206 / .213). This was the surprise. The indexer
  learns where the main attention's `q·k` points, but under sparse attention the trunk never gets a gradient through a
  key it does not read, so its `q·k` on the far pairs is never shaped into an induction head. There is nothing useful
  for the indexer to copy. Exploration works because it lets the *main attention* see, and learn from, the far keys.
  The indexer then follows. (This explanation fits all the numbers but was not measured directly; exercise 2 tests it.)
- **It does not fix the seeds where dense attention itself fails.** Seeds 1 and 2 fail for every variant, dense
  included. Exploration removes DSA's own failure mode; it cannot do better than the dense model's optimisation.
- **Cost:** with explore 16 each query reads 32 keys during training instead of 16 (more than DeepSeek's budget, less
  than dense at long context; with a sparse kernel this would be about 2× the attention work of plain DSA). Inference
  is unchanged. On CPU, where the selection is a mask on dense attention, steps took about as long as plain DSA
  (685–733 s per 2,000-step run, two runs sharing 2 cores); the all-keys KL runs were faster (579–595 s).

**Follow-up:** [DSA exploration schedule](dsa-explore-schedule.md) answers exercises 1–3: the threshold is between
8 and 12 keys, a decaying burst (32 → 0 over 500 steps) works with 4 extra keys on average, and the all-keys-KL
model's indexer does find the answers — its trunk never forms the induction head.

## Exercises
1. Find the threshold: run `dsa16-explore12`, and `dsa8-explore8` (is the useful ratio "as many random keys as picked
   keys", or an absolute number?).
2. Test the explanation for the all-keys failure: after training `dsa16-klall`, run `selection_recall` from
   `llm/sparse_attention.py` on MQAR sequences. If the indexer keeps most of the dense mass while recall stays at
   guessing level, the indexer did its job and the trunk is the bottleneck.
3. Anneal the exploration: start at 32 random keys and decay to 0 over the first 500 steps. Does it keep the success of
   `explore16` with less training compute? (Hint: `ix.explore` is a plain attribute; the trainer already toggles
   `ix.sparse` per step for the dense warm-up.)
4. Explore *far* keys only: draw the random keys from outside the last 16 positions. Does that lower the number needed?
5. Combine: `dsa16-warm100-explore4`. Does a short warm-up plus a little exploration beat either alone?
