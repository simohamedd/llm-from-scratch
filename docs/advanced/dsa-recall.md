# Advanced — Long-range recall with a fixed key budget: sliding window vs DeepSeek Sparse Attention

**Code:** [`llm/recall.py`](../../llm/recall.py) (`query_distances`, `recall_by_distance`) · **Experiment:** `scripts/recall_experiment.py mqar` (variants `window<W>`, `dsa<K>`, `dsa<K>-warm<N>`, flag `--distance-edges`) · **Test:** `tests/test_44_dsa_recall.py` · **Builds on:** [DeepSeek Sparse Attention](sparse-attention.md), [Sliding-window attention](sliding-window-attention.md), [Recall & long-context evaluation](recall-eval.md)
**Used by:** the question DeepSeek-V3.2 answers with DSA (2K keys per query out of 128K, picked by content) and Mistral / Gemma answer with sliding windows (the last W keys, interleaved with global layers); MQAR is the Zoology recall probe (Arora et al., 2023)

## The idea
The [DSA chapter](sparse-attention.md) ended on an awkward result: on 128 tokens of Shakespeare, a plain sliding window
of 16 keys beat DSA with 16 keys picked by a lightning indexer. On short text the most recent tokens are usually the
ones that matter, so a hard recency prior is a gift. That says nothing about the case DSA was built for: **the token a
query needs was written long ago**.

This chapter gives both methods the same budget — **16 keys per query** — and a task where recency is useless:
multi-query associative recall ([MQAR](recall-eval.md)). Eight key-value pairs sit at the start of a 128-token sequence;
the queries come later, most of them 32–110 tokens after the pair they ask about:

```
k₁ v₁ … k₈ v₈ │ n n n k₅ v₅ n n … n k₂ v₂ n …
 positions 0–15                ↑ the answer is 2 + 2·(slot) … 110 tokens back
```

- A **sliding window of 16** cannot see the pair, period. With 4 layers, stacked windows reach at most 4 · 15 = 60
  tokens back, and only by relaying information through intermediate tokens that are random noise here.
- **DSA with k = 16** may read *any* 16 earlier tokens. Eight pairs are exactly 16 tokens. If the indexer learns to point
  at the stored pairs, the attention can do the same induction-head lookup as dense attention.
- **Dense attention** (all ≤ 128 keys) is the upper bound.

## How it works
- `query_distances(x, y, n_pairs)`: for each scored query, `t − position of the stored key` (−1 where nothing is
  scored). The stored value sits one token later.
- `recall_by_distance(model, seq_len, n_pairs, edges)`: exact recall split into distance buckets (`edges=(16, 32, 64)`
  → `<16`, `16-31`, `32-63`, `>=64`), on the same sequences as `recall_accuracy` with the same seed, so the
  count-weighted mean of the buckets is the overall accuracy (tested). The `<16` bucket is tiny: the first query slot
  is at position 16.
- `scripts/recall_experiment.py mqar` now accepts `window<W>` (`ModelConfig.sliding_window`), `dsa<K>`
  (`dsa_topk`) and `dsa<K>-warm<N>` (DSA after N dense warm-up steps, `TrainConfig.dsa_dense_steps`) next to the
  existing `attention` / `hybrid` / `deltanet` / `kda*` variants, and `--distance-edges` adds the distance split at
  every evaluated length.
- The structural difference is tested directly: in a 2-layer window-4 model, replacing every token more than 6 positions
  back leaves the logits *exactly* unchanged; in a DSA k=4 model it does not.

## How to run
```bash
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 1 2 \
    --variants attention window16 dsa16 dsa16-warm300 --distance-edges 16 32 64 --lengths 1 2 4 --more-pairs 2
```
Same model as [recall-eval.md](recall-eval.md): 4 layers, d_model 64, 2 heads of 32 (GQA 2:1), 32 keys / 32 values /
8 noise tokens, batch 32, lr 1e-3, no weight decay, cosine schedule, CPU. DSA adds 4 index heads per layer
(+42K parameters, 244,032 vs 201,792). About 2.3 min per 2,000 steps for attention / window and 6 min for DSA on
2 CPU cores (no sparse kernel: the top-k is a mask on dense attention, plus the indexer and its KL target).

## Measured result
Trained at length 128 with 8 pairs. Exact recall over 128 sequences; chance among the 32 values is 0.03, always
guessing one of the 8 stored values ≈ 0.125–0.2 (a model can learn which values were stored without looking them up).

**2,000 steps, seeds 0 / 1 / 2:**

| variant | keys / query | @128 (train) | @256 (2×) | @512 (4×) | 16 pairs @256 |
|---|---|---|---|---|---|
| dense attention | ≤ 128 | **1.000** / .208 / .213 | .949 / .172 / .190 | .781 / .182 / .181 | .829 / .110 / .115 |
| sliding window 16 | 16 | .180 / .163 / .166 | .133 / .144 / .128 | .108 / .109 / .108 | .093 / .099 / .099 |
| DSA k=16, sparse from step 0 | 16 | .209 / .208 / — | .175 / .156 / — | .169 / .104 / — | .116 / .136 / — |
| DSA k=16, 300 dense warm-up steps | 16 | **.999** / .212 / .224 | **.966** / .177 / .169 | .679 / .184 / .185 | .792 / .110 / .122 |

Seed 0, split by distance (query → stored key), at the training length and at 4×:

| variant | @128: <16 · 16-31 · 32-63 · ≥64 | @512: <16 · 16-31 · 32-63 · ≥64 |
|---|---|---|
| dense attention | 1.000 · 1.000 · 1.000 · 1.000 | 1.000 · 1.000 · 1.000 · .755 |
| sliding window 16 | .226 · .217 · .218 · .142 | .167 · .200 · .217 · .097 |
| DSA k=16, sparse from step 0 | .081 · .236 · .211 · .215 | .111 · .200 · .233 · .165 |
| DSA k=16 + 300 warm-up | 1.000 · 1.000 · 1.000 · .998 | 1.000 · 1.000 · 1.000 · .641 |

**Longer training on the seeds that failed (4,000 steps):** dense attention seed 1 / 2 = .199 / .200 at the training
length, DSA k=16 + warm-up seed 1 = .200 (seed 2 not run: its dense warm-up start had already failed). Doubling the
steps did not make the induction head form on these seeds; at this length the bottleneck is dense attention's own
optimisation, not the key budget.

What this says, honestly:
- **When the model learns the lookup at all, DSA with 16 keys matches dense attention, and a 16-key window cannot get
  started.** On seed 0, DSA + warm-up is at 99.9 % (100 % up to 63 tokens back, 99.8 % beyond 64) with 1/8 of the keys
  at the far end of the sequence; the sliding window sits at the "guess a stored value" level (.18) at every distance,
  including 16–31 where four stacked windows could in principle relay the key.
- **The dense warm-up is not optional here.** DSA sparse from step 0 never learned the task (seeds 0 and 1). The
  indexer is trained by KL against the attention *on the keys it already selected*: a random indexer picks random
  noise tokens, the attention on them carries no signal about the stored pairs, and nothing ever points the indexer
  at them. 300 dense steps let the main attention find the pairs first, and the indexer copies that. (On Shakespeare,
  where recent tokens are a good default, the warm-up made no difference — see [sparse-attention.md](sparse-attention.md).)
- **Most of the variance is in dense attention itself.** At length 128, 2,000 steps, lr 1e-3, the induction head formed
  on 1 seed out of 3 (it did on 2 of 2 at length 64 in [recall-eval.md](recall-eval.md)). DSA's warm-up shares the dense
  model's first 300 steps, so DSA inherits that coin flip. Doubling the steps to 4,000 did not rescue seeds 1 and 2.
- **Past the training length DSA keeps the near keys perfectly and loses the far ones a bit faster than dense**
  (≥ 64 back at 4×: .641 vs .755). The indexer uses RoPE too, and its 16 slots now compete with 4× more noise tokens.
  Both are far above the window, whose output provably cannot depend on the pairs.
- **Capacity: 16 pairs = 32 stored tokens > k = 16.** DSA still gets .792 vs .829 for dense on seed 0: the second
  layer does not need the key tokens, only the value tokens whose previous-token features match — 16 slots are almost
  enough.
- Cost on CPU: DSA steps take 2.5× longer here (masked dense attention + indexer + KL; no sparse kernel). The point is
  the *reach* at a fixed key budget, not speed at 128 tokens.

## Exercises
1. Interleave global layers into the window model (`global_every=2`, as Gemma does). How many global layers does the
   window model need to match DSA, and how many keys does that cost at 4× length?
2. Make the indexer find the pairs without a dense warm-up: add a small fraction of random *far* keys to every
   selection during training (exploration), or train the indexer against the dense attention on *all* keys for the
   first steps while the main model is already sparse. (Done in [dsa-explore.md](dsa-explore.md): 16 random keys work,
   the all-keys KL does not.)
3. Shrink k to 8, then 4. Where does DSA break, and does it break on the key tokens or the value tokens first? Use
   `selection_recall` from `llm/sparse_attention.py` on the MQAR sequences to see what the indexer picks.
4. Put the pairs in the *middle* of the sequence with queries on both sides. Do the queries before the pairs (that must
   fail) get worse calibration under DSA than under dense attention?
5. Compare against the [Gated DeltaNet hybrid](gated-deltanet.md): a constant-size state instead of 16 keys. Which
   degrades more gracefully as you go from 8 to 32 pairs?
