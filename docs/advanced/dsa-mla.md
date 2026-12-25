# Advanced — DeepSeek Sparse Attention on top of MLA (DeepSeek-V3.2's actual pairing)

**Code:** [`llm/mla.py`](../../llm/mla.py) (`MLAttention._select`, `latent_logits`, `dense_logits`), [`llm/sparse_attention.py`](../../llm/sparse_attention.py) (`partial_rope`, `indexer_kl_from_logits`, `softmax_attention_blocks`) · **Experiments:** `scripts/sparse_attention_experiment.py --mla 64`, `scripts/recall_experiment.py mqar` (variants `mla<D>` / `mla<D>-dsa…`), `scripts/dsa_mla_decode_benchmark.py` · **Test:** `tests/test_47_dsa_mla.py` · **Builds on:** [DeepSeek Sparse Attention](sparse-attention.md), [Multi-head Latent Attention](multi-head-latent-attention.md), [MLA decoding](mla-decoding.md)
**Used by:** DeepSeek-V3.2-Exp / DeepSeek-V3.2 (2025): DeepSeek-V3's MLA (d_c = 512, d_r = 64, 128 heads) with a lightning indexer in front (64 index heads of dim 128, RoPE on 64 of those dims, k = 2048), continued-pretrained from V3.1 with a dense warm-up. DeepSeek's FlashMLA ships the sparse kernel that reads only the selected latents.

## The idea
The [DSA chapter](sparse-attention.md) put the lightning indexer in front of the plain GQA attention of Chapter 2 and
refused MLA. But DeepSeek-V3.2 is *not* GQA: it is DeepSeek-V3 (Multi-head Latent Attention) plus an indexer. The two
ideas attack different costs and fit together:

- **MLA** shrinks *what each cached token costs*: one latent `c_kv` (d_c numbers) + one shared rotary key (d_r) per
  token per layer instead of full per-head K/V.
- **DSA** shrinks *how many cached tokens each query reads*: k instead of S.

Together, one decoding step reads `k · (d_c + d_r)` numbers of the main cache per layer (plus the indexer's tiny keys),
instead of `S · 2 · n_kv · head_dim`. With weight absorption the attention never builds per-head keys at all: the
indexer picks k positions, those k latents are *gathered* out of the cache, and the absorbed query
`q_lat = W_ukᵀ q_nope` is dotted with just those.

## How it works
- **Same switch, now also on MLA.** `ModelConfig(mla_kv_rank=d_c, dsa_topk=k)` attaches one `LightningIndexer` to
  every `MLAttention` layer (built after the trunk, so the trunk starts from exactly the plain MLA model's weights —
  tested). Sliding windows and gradient checkpointing are still refused with DSA.
- **Partial RoPE in the indexer.** Under MLA the RoPE tables only cover the `mla_rope_dim` decoupled dims, while index
  heads are `head_dim` wide. `partial_rope` rotates the first `mla_rope_dim` dims and leaves the rest unrotated —
  exactly what V3.2's indexer does (RoPE on 64 of its 128 dims). For GQA models it is plain RoPE, so nothing changes.
  DSA on MLA needs `head_dim ≥ mla_rope_dim` (refused otherwise).
- **Selection (`MLAttention._select`).** After the cache update, the indexer scores the S cached tokens (from the
  detached hidden state, its own `cache.index_k`), and:
  - in training / prefill the top-k becomes a boolean mask on the usual naive or absorbed attention;
  - when decoding one token, `topk_indices` picks k positions and the k latents `c_kv` and rotary keys are gathered
    out of the cache, so the absorbed attention (unmerged *or* merged weights) runs over k latents, not S
    (tested by spying on `_latent_attention`: it sees exactly k keys). The cache itself keeps every latent —
    a later query may pick different ones.
- **KL target in latent space.** The indexer is distilled against where the main attention looks. MLA's logits are
  computed without building keys: `latent_logits = (q_lat · c_kv + q_rope · k_rope) / √(head_dim + d_r)`, soft-capped
  like the real attention. It equals the naive `q · k` (tested), and `indexer_kl_from_logits` gives the same loss as
  `indexer_kl` on the naive q, k. Exploration (`dsa_explore`, with `dsa_explore_anneal`), the all-keys KL target and
  the dense warm-up all work unchanged.
- **Probes see MLA too.** `attention_probs`, `selection_recall`, `indexer_masks` and `stored_pair_probe` now iterate
  over `softmax_attention_blocks` (Attention *and* MLAttention layers) and compute MLA's probabilities from
  `dense_logits`.
- Prefix-cache snapshots / cuts, speculative rollback and left-padded batches work as with DSA on GQA (tested).

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/sparse_attention_experiment.py --mla 64 --steps 400 --seeds 0 --variants dense k32-warm100 k16-warm100 k16

python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 --probe \
    --variants mla32 mla32-dsa16-explore16-anneal1000 --distance-edges 16 32 64 --lengths 1 4 --more-pairs 2

python scripts/dsa_mla_decode_benchmark.py --contexts 512 2048 4096 --topk 64
```
In code:
```python
cfg = ModelConfig(..., mla_kv_rank=64, mla_rope_dim=16, dsa_topk=32)   # DeepSeek-V3.2-style attention
model = GPT(cfg)
train(model, ds, TrainConfig(..., dsa_dense_steps=100))
model.merge_mla_weights()          # decoding: indexer -> gather k latents -> absorbed attention
```

## Measured result
**Tiny Shakespeare, nano preset on MLA** (d_model 128, 4 layers, 4 heads of 32 dims, `mla_kv_rank=64`,
`mla_rope_dim=16` → 80 cached numbers per token per layer vs 128 for the GQA nano; context 128, 400 steps, batch 32,
lr 3e-3, seed 0, BPE 512; validation loss on the same 128 fixed windows; CPU, 2 threads):

| variant | keys / query | val loss | Δ vs dense MLA | val loss with the selection off | kept dense mass: indexer / recent / random |
|---|---|---|---|---|---|
| dense MLA | all ≤ 128 | 2.8802 | — | — | — |
| MLA + DSA k=32, 100 dense warm-up steps | 32 | 2.8818 | +0.002 | 2.8828 | **0.844** / 0.767 / 0.457 |
| MLA + DSA k=16, 100 dense warm-up steps | 16 | 2.8753 | −0.005 | 2.8779 | **0.742** / 0.643 / 0.295 |
| MLA + DSA k=16, sparse from step 0 | 16 | 2.8753 | −0.005 | 2.8749 | **0.764** / 0.692 / 0.290 |

Reading: the same picture as DSA on GQA ([sparse-attention.md](sparse-attention.md): Δ −0.000 to −0.026 there).
Restricting MLA to 16 or 32 of up to 128 latents costs nothing measurable at this scale (all within ±0.005, below
the seed-to-seed spread of ~0.02 seen in the GQA runs; one seed only), and the indexer keeps 7–10 points more of
the dense attention mass than the k most recent latents. For reference, the GQA nano reached 2.8503 on the same
seed, so MLA with d_c = 64 itself costs ~0.03 here; DSA does not add to that. Training steps were ~1.7× slower
(219–231 s vs 133 s) because training applies the selection as a mask on dense attention plus the indexer.

**MQAR long-range recall on MLA** (length 128, 8 pairs, 4 layers d_model 64, 2 heads of 32 dims, 2,000 steps, seed 0;
guessing ≈ 0.13–0.2):

| variant | recall @128 | @512 (4×) | 16 pairs @256 | probe per layer: hit / dense mass on answer |
|---|---|---|---|---|
| dense MLA, d_c = 32 | 0.209 | 0.171 | 0.120 | — |
| dense MLA, d_c = 64 | 0.224 | 0.188 | 0.112 | — |
| MLA d_c 32 + DSA k=16, explore 16 → 0 over 1,000 steps | 0.211 | 0.169 | 0.110 | hit 1.00 / .06 / .09 / .49, dense mass .12 / .01 / .00 / .03 |

Negative result, reported as is: on this seed and budget the **MLA trunk itself never forms the induction head**
(the GQA attention model reached 1.000 on the same seed and setup in [dsa-recall.md](dsa-recall.md)), so there is
nothing for the indexer to find — the probe shows the dense attention mass on the answer stays at .00–.12. MQAR
can't judge DSA-on-MLA until plain MLA learns the task; that is a new backlog item.

**Decoding cost** (`scripts/dsa_mla_decode_benchmark.py`, random weights, merged absorbed weights, batch 1, 1 CPU
thread, best of 3 × 32 tokens; d_model 128, 4 layers, d_c 64, d_r 16, 4 index heads of 32, k = 64):

| context S | MLA ms / token | MLA + DSA ms / token | cache numbers read per layer: MLA | MLA + DSA (index keys + k latents) |
|---|---|---|---|---|
| 512 | 2.01 | 3.92 | 40,960 | 21,504 |
| 2,048 | 3.38 | 7.69 | 163,840 | 70,656 |
| 4,096 | 4.23 | 7.82 | 327,680 | 136,192 |

DSA reads 1.9–2.4× fewer cached numbers per token, but on CPU in plain PyTorch it is ~2× *slower*: the indexer is
not small next to a model this tiny (4 × 32 index dims vs 4 heads over an 80-number latent), and choosing the top-k
with a stable sort over S keys, plus a gather, costs more than the dense latent attention it saves. In DeepSeek-V3.2
the trade is very different: 128 heads read a 576-number latent each, the indexer runs in FP8, and S reaches 128K,
so reading 2,048 latents instead of 128K is what matters. A real speed-up needs that scale and a kernel that loads
only the selected latents (FlashMLA's sparse kernel).

## Exercises
1. Make plain MLA learn MQAR: try more steps, lr 3e-3 vs 1e-3, a larger `mla_rope_dim` (the shared rotary key is the
   only place position enters the keys), or `mla_kv_rank=128`. Then rerun `mla32-dsa16-explore16-anneal1000`.
2. Replace the stable sort in `topk_indices` with `torch.topk` plus a tie-break on a tiny recency bonus. How much of
   the decoding gap closes, and does the full-forward vs decoding equality test still pass?
3. Count bytes, not numbers: with an FP8 indexer key (1 byte) and a BF16 latent (2 bytes), at what S does
   MLA + DSA read half the bytes of plain MLA for V3.2's shapes (d_c 512, d_r 64, index dim 128, k 2048)?
4. Share the indexer across layers (one indexer for layers 1–3). How much of the kept dense mass is lost?
5. Prefill is still dense-cost here. Write the training-time version that gathers k latents per query
   (`c_kv[b, idx[b, t]]`, shape (B, T, k, d_c)) and compare memory against the masked version.
