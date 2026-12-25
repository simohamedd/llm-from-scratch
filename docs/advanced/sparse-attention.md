# Advanced — DeepSeek Sparse Attention (a lightning indexer picks the top-k keys)

**Code:** [`llm/sparse_attention.py`](../../llm/sparse_attention.py), wired into [`llm/model.py`](../../llm/model.py) and [`llm/trainer.py`](../../llm/trainer.py) · **Test:** `tests/test_43_sparse_attention.py` · **Experiment:** `scripts/sparse_attention_experiment.py` · **Builds on:** [Chapter 2](../02-transformer.md), [Sliding-window attention](sliding-window-attention.md), [Multi-head Latent Attention](multi-head-latent-attention.md)
**Used by:** DeepSeek-V3.2-Exp / DeepSeek-V3.2 (DeepSeek, Sep–Dec 2025: DSA on top of MLA, 64 index heads of dim 128, k = 2048 keys per query, 128K context) · related: Native Sparse Attention (DeepSeek, 2025), MoBA (Moonshot, 2025)

## The idea
Full causal attention reads every earlier key for every query: O(L²) work, and at long context that is most of the
bill. A [sliding window](sliding-window-attention.md) cuts it to O(L·w) but decides *in advance* that only the most
recent `w` tokens matter. DeepSeek Sparse Attention (DSA) keeps the attention layer exactly as it is and puts a tiny,
cheap scorer in front of it — the **lightning indexer** — that decides *per query* which `k` earlier tokens are worth
reading. The attention then runs on those `k` keys only.

The indexer is a miniature multi-query attention with ReLU instead of softmax:

```
I_t,s = Σ_j  w_t,j · ReLU( q_t,j · k_s )        j = 1 .. H_I index heads
S_t   = top-k_s  I_t,s                           (causal keys only)
y_t   = Attention(q_t, K[S_t], V[S_t])           the unchanged main attention, on k keys
```

- `q_t,j` — one small query per index head, from the token's hidden state
- `k_s` — **one** key per token shared by all index heads, so the indexer's own cache is a single small vector per token
- `w_t,j` — how much the token trusts each index head, also from the hidden state

The indexer still looks at every earlier token, so it is O(L²) too — but with few heads, no softmax and (in
DeepSeek's kernels) FP8, it is far cheaper than the attention it prunes. The expensive part (MLA with 128 heads)
becomes O(L·k).

### Training the indexer: distillation, not backprop through top-k
`top-k` has no gradient, so the language-model loss can't teach the indexer which keys matter. DeepSeek trains it to
**imitate the main attention** instead. Take the main attention's probabilities, sum them over heads and renormalise —
that is where the layer actually looks — and pull the indexer's `softmax(I_t,·)` towards it with a KL loss:

```
L_I = Σ_t KL( p_t,S_t  ||  softmax(I_t,S_t) )
```

Two `detach`es keep the jobs separate: the indexer's **input** is detached (it never pushes gradients into the trunk)
and the **target** is detached (the attention is not pulled towards the indexer). The LM loss trains the model, `L_I`
trains the indexer, and they only meet through the selection. DeepSeek starts with a short **dense warm-up** (full
attention, indexer learning by imitation; they also freeze the model there) and then switches to sparse training,
where the KL is computed on the selected set `S_t` only.

## How it is built here
- `LightningIndexer(cfg, layer)` — `wq` (H_I queries of `head_dim`), shared `wk` + LayerNorm, per-token head weights
  `w`; RoPE from the model's tables on both; scores scaled by `1/√d` and `1/√H_I`. It keeps its keys in
  `cache.index_k` (one `(B, 1, seen, head_dim)` tensor per layer), which prefix caching and speculative rollback trim
  like the K/V cache.
- `topk_indices` / `topk_mask` — the selection. ReLU makes exact ties common (many scores are exactly 0), and
  `torch.topk` breaks ties arbitrarily — which made a full forward and token-by-token decoding pick *different* keys
  (0.04 logit mismatch). A stable sort over the reversed key axis sends ties to the most recent key, deterministically.
- `sparse_attention(...)` — training / prefill: the selection becomes a boolean mask on ordinary attention (SDPA, or
  the hand-written path with soft-cap / sinks). Decoding one token: **gathers** the `k` selected keys and values and
  attends over those only — the real saving. Both paths give the same logits (tests).
- `indexer_kl(...)` — `L_I` above; `GPT.forward` adds `dsa_index_weight · mean(L_I)` in training
  (`model.last_index_loss` keeps the last value).
- `set_sparse(model, on)` and `TrainConfig(dsa_dense_steps=N)` — the dense warm-up.
- `selection_recall(model, idx)` — how much of the **dense** attention mass the top-k keeps when picked by the indexer,
  by recency (a sliding window of `k`) or at random.
- Indexers are built **after** the trunk is initialised, so a DSA model starts from exactly the dense model's weights.
  Not combined with sliding windows or gradient checkpointing; those raise `NotImplementedError`, as does Hugging Face
  export. On top of MLA (DeepSeek's actual pairing) it works too: see [DSA on MLA](dsa-mla.md).

Honest note on speed: for training and prefill the selection is applied as a mask, so it computes as much as dense
attention (plus the indexer). A real speed-up needs a kernel that only *loads* the selected keys (DeepSeek's FlashMLA
sparse kernel). Here the point is the mechanism and what it costs in quality.

## Run it
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --dsa-topk 32 --dsa-dense-steps 100     # opt-in; default is dense
python scripts/sparse_attention_experiment.py --steps 400 --seeds 0 1 \
       --variants dense k32 k32-warm100 k16 k16-warm100 window32 window16
```

```python
from llm.config import ModelConfig
from llm.model import GPT
from llm.sparse_attention import selection_recall, set_sparse
model = GPT(ModelConfig(dsa_topk=32, dsa_index_heads=4))   # each query reads its 32 best keys
```

## Measured (nano, Tiny Shakespeare, vocab 512, context 128, 400 steps, CPU, seeds 0 / 1)
Validation loss on 128 fixed windows. "Recall" = share of the dense attention mass inside the selected keys
(indexer / most recent `k` / random `k`, mean over layers, queries with more than `k` keys to choose from).
Noise floor between equivalent runs at this scale: ≈ 0.03.

| variant | keys / query | val loss (seed 0 / 1) | mean | Δ vs dense | recall: indexer / recent / random |
|---|---|---|---|---|---|
| dense | all ≤ 128 | 2.8503 / 2.8726 | 2.8615 | — | — |
| DSA k=32, sparse from step 0 | 32 | 2.8342 / 2.8373 | 2.8358 | −0.026 | **0.873** / 0.820 / 0.457 |
| DSA k=32, 100 dense warm-up steps | 32 | 2.8556 / 2.8670 | 2.8613 | −0.000 | 0.849 / 0.800 / 0.455 |
| DSA k=16, sparse from step 0 | 16 | 2.8399 / 2.8310 | 2.8355 | −0.026 | 0.793 / 0.727 / 0.290 |
| DSA k=16, 100 dense warm-up steps | 16 | 2.8494 / 2.8569 | 2.8532 | −0.008 | 0.755 / 0.707 / 0.290 |
| control: sliding window 32 | 32 | 2.8158 / 2.8228 | 2.8193 | −0.042 | — |
| control: sliding window 16 | 16 | 2.7944 / 2.8299 | 2.8122 | **−0.049** | — |

What this says, honestly:
- **The indexer learns.** Its top-k keeps 73–89 % of the dense attention mass — more than the same number of
  most-recent keys (68–83 %) on every one of the 8 runs, and far more than random keys (29–46 %). Turning the selection off after training
  changes the loss by ≤ 0.008 — the pruned keys really carried little.
- **Quality is a tie with dense attention.** All DSA variants land within the noise floor of dense (−0.026 to 0.000),
  with 4× / 8× fewer keys per query.
- **But a plain sliding window of the same size is better at this scale** (−0.042 / −0.049). At 128 tokens of
  Shakespeare after 400 steps, a hard recency bias is a *useful* prior for a 0.8M-parameter model, and the indexer —
  which starts random and must learn recency from scratch — hasn't caught up. DSA's case is long context (DeepSeek: 2K
  keys out of 128K) where the tokens that matter are *not* recent; the recall evaluation in
  [recall-eval.md](recall-eval.md) is the natural next test.
- **The dense warm-up did not help here** (k=32: 0.000 vs −0.026 without). With the input detached, the indexer learns
  the same thing sparse or dense; at 400 steps the warm-up just shortens the sparse phase.
- Wall time: DSA steps are 1.7–1.9× slower on CPU (mask on dense attention + the indexer + the KL target), as expected
  without a sparse kernel. The indexer adds 84K parameters (+10 %) that never affect the LM loss directly.

## Exercises
1. Run the multi-query associative-recall task from [recall-eval.md](recall-eval.md) with `dsa_topk` vs
   `sliding_window` of the same size: the keys a query needs are *far* back. Who wins now? (Worked through in
   [dsa-recall.md](dsa-recall.md).)
2. Freeze the trunk during the dense warm-up (DeepSeek does) and train only the indexers. Does the switch to sparse
   still cost nothing?
3. Replace the KL target with the attention of a *single* head instead of the sum over heads. How much recall do you lose?
4. Count FLOPs: at what context length does `H_I · d · L²` (indexer) + `H · d · L · k` (sparse attention) beat
   `H · d · L²` (dense) for DeepSeek-V3.2's sizes (`H_I = 64, d = 128, H = 128, k = 2048`)?
5. Combine DSA with MLA, as DeepSeek does: the indexer selects which latent vectors `c_kv` the absorbed attention reads
   (done in [DSA on MLA](dsa-mla.md)).
