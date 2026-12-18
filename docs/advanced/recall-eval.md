# Advanced — Recall and long-context evaluation: attention vs Gated DeltaNet

**Code:** [`llm/recall.py`](../../llm/recall.py) · **Test:** `tests/test_39_recall.py` · **Experiment:** `scripts/recall_experiment.py` · **Builds on:** [Gated DeltaNet hybrid](gated-deltanet.md), [RoPE scaling](rope-scaling.md), [Evaluation](evaluation.md)
**Used by:** the MQAR task is from Zoology (Arora et al., *Zoology: Measuring and Improving Recall in Efficient Language Models*, 2023) and is the standard recall probe in the Based, Mamba-2, DeltaNet / Gated DeltaNet and Kimi Linear papers; "train short, test long" is how every long-context model (Qwen3-Next, Kimi Linear, Llama 3.1) is checked

## The idea
The [Gated DeltaNet chapter](gated-deltanet.md) found that DeltaNet layers lower validation loss on Tiny
Shakespeare. But a 128-token window of Shakespeare hardly ever needs exact recall: most next tokens can be guessed
from the last few words. The real question about a fixed-size memory is whether it can still **find one fact written
once, far back**, and whether a model **keeps working past the length it was trained on**. This chapter measures
both.

**Multi-query associative recall (MQAR)**: the sequence starts with N key-value pairs, then random noise with
queries scattered through it. After each query key, the model must predict that key's value:

```
k₁ v₁ k₂ v₂ … k₈ v₈ │ n n n k₅ v₅ n n k₂ v₂ n n n n k₅ v₅ n …
   8 pairs          │ queries: only the token after each query key is scored
```

The only way to score is to look the pair up. Softmax attention can do it with an *induction head* (layer 1: "the
token before me was k₅"; layer 2: "find the position whose previous token equals my token, copy it"). A DeltaNet
layer has to store all N associations in its fixed `d_k × d_v` state `S`. The short causal conv already gives each
token its predecessor, so writing `k → v` takes one layer.

Two stress tests on a model trained at length L with N pairs:
- **longer sequences**: the same 8 pairs, but 2×, 4×, 8× more noise between the pairs and the queries. Attention
  layers now see RoPE positions they never trained on. DeltaNet layers have no positions, but must keep `S` intact
  through much more noise.
- **more pairs**: 2× and 4× more pairs in 2× / 4× longer sequences (same density). This tests memory **capacity**:
  32 pairs is as many as `d_k = 32`, so one DeltaNet head cannot store them exactly.

On real text, `lm_loss_by_length` measures next-token loss on windows 1×, 2×, 4× the training context.

## How it works
- `mqar_batch(B, seq_len, n_pairs, n_keys, n_values, n_noise)`: token ids `[0, n_noise)` are noise, then keys,
  then values. The pairs come first, with distinct keys. Queries go into random non-overlapping 2-token slots after
  the pairs. `y` is −100 everywhere except at the query keys, so `GPT.forward`'s cross-entropy (`ignore_index=-100`)
  trains only on the lookups.
- **Queries are drawn with replacement.** A first version asked about every pair exactly once. The attention model
  then learned to answer the *last* query by elimination ("the only value not asked about yet"): 100 % on the 4th
  query, 32 % on the 1st, about 57 % overall, and no induction head at all. Sampling queries with replacement
  removes that shortcut.
- `MQARDataset` has the same `.batch(split, batch_size, device)` method as `TokenDataset`, so the normal
  `llm.trainer.train` loop trains on it unchanged.
- `recall_accuracy(model, seq_len, n_pairs)` is the exact-match (argmax) rate at the scored positions, on fresh
  sequences from a fixed seed. `ensure_length` grows the RoPE table (plain RoPE, same angles for the old positions)
  so a model can run past its training length instead of hitting the assertion in `GPT.forward`.
- **Learning rate matters for attention.** On 4 pairs at length 32, a 2-layer attention model trained at lr 3e-3
  was still at 33 % after 1,500 steps, about the level of guessing among the stored values. At 1e-3 it reached 99 %
  by step 2,000. An all-DeltaNet model reached 99 % at 3e-3 (on the first version of the task). The script's MQAR
  default is 1e-3.

## How to run
```bash
python scripts/recall_experiment.py mqar --seeds 0 1                    # synthetic, no data needed (~16 min / seed on 2 CPU cores)
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/recall_experiment.py lm --steps 400 --lengths 128 256 512  # Tiny Shakespeare, past the training length
```
```python
from llm.recall import MQARDataset, recall_accuracy
ds = MQARDataset(seq_len=64, n_pairs=8, n_keys=32, n_values=32, n_noise=8)
# train(model, ds, TrainConfig(lr=1e-3, weight_decay=0.0, ...))
recall_accuracy(model, seq_len=512, n_pairs=8, n_keys=32, n_values=32, n_noise=8)   # 8× the training length
```

## Measured result
**MQAR.** 4 layers, d_model 64, 2 heads of 32 dims (GQA 2:1), trained at length 64 with 8 pairs (32 keys,
32 values, 8 noise tokens), 2,000 steps, batch 32, lr 1e-3, AdamW (no weight decay) + cosine, CPU. Exact recall
over 128 sequences × all queries; chance is 1/32.

Seeds 0 / 1 (mean):

| variant | params | 64 (train) | 128 (2×) | 256 (4×) | 512 (8×) | 16 pairs @128 | 32 pairs @256 |
|---|---|---|---|---|---|---|---|
| attention (4 × attn) | 201,792 | 1.000 / 1.000 (**1.000**) | .962 / .925 (.944) | .874 / .799 (.837) | .584 / .497 (**.541**) | .647 / .642 (.645) | .195 / .216 (.206) |
| hybrid 3:1 | 229,548 | 1.000 / .990 (.995) | .999 / .998 (.999) | 1.000 / 1.000 (1.000) | 1.000 / .997 (**.999**) | .959 / .937 (**.948**) | .640 / .658 (**.649**) |
| all DeltaNet | 238,800 | .999 / .998 (.999) | .997 / .998 (.998) | .998 / .999 (.999) | .999 / 1.000 (**1.000**) | .919 / .951 (.935) | .597 / .636 (.617) |

The length columns keep 8 pairs and add noise. The last two columns scale the pairs and the length together. About
5 minutes of CPU per model.

**Tiny Shakespeare past the training length.** nano preset (4 layers, d_model 128), BPE vocab 512, trained at
context 128 for 400 steps (lr 3e-3), seed 0. Validation loss on 64 fixed windows per length, plain RoPE (no scaling).

| variant | @128 (train length) | @256 | @512 |
|---|---|---|---|
| attention | 2.878 | 3.055 (+0.18) | 3.484 (+0.61) |
| hybrid 3:1 | 2.755 | 2.712 (−0.04) | **2.711** (−0.04) |
| all DeltaNet | 2.754 | 2.730 (−0.02) | 2.713 (−0.04) |

What this shows, honestly:
- **At the training length, all three solve MQAR** (99.5–100 %). With 8 pairs in a 32 × 32 state per head, the
  DeltaNet memory has room to spare, and the attention model forms an induction head.
- **Past the training length, attention degrades and DeltaNet does not.** Attention: 94 % → 84 % → 54 % at 2× /
  4× / 8×, on both seeds. The lookups are the same; only the positions are new. The hybrid and all-DeltaNet models
  stay at 99.9–100 % at 8×, because their state does not care how much noise came in between. The hybrid's single
  attention layer does not break it.
- **Capacity is where the fixed state shows.** With 32 pairs (as many as `d_k`) all models drop: DeltaNet to 62 %,
  hybrid to 65 %. The attention model's 21 % mostly reflects the 4× length, since the pairs and the length grow
  together. A fair capacity test for attention needs training at that length (exercise 1). At 32 pairs the hybrid is
  ahead of all-DeltaNet on both seeds (+4.3 / +2.2 points). This is the attention layer's job: exact lookups that the
  compressed state can no longer hold. At 16 pairs the seeds disagree (+4.0 / −1.4), so it is a small margin at this
  scale.
- **On text, attention falls apart past its training length** (+0.61 nats at 4×: the unseen RoPE positions; see
  [RoPE scaling](rope-scaling.md) for the usual fix). Both DeltaNet models get slightly *better* with longer windows,
  because more context helps and nothing breaks. The hybrid's one attention layer does not cause the same
  collapse: with three DeltaNet layers in front of it, it seems to rely less on positions. Qwen3-Next and Kimi Linear
  report the same kind of length robustness for their hybrids. (Kimi Linear goes further and drops RoPE from its
  attention layers.)
- **Scale caveat.** These are 0.2M–0.9M-parameter models with 2 heads of 32 dims and very short training. The
  Zoology result that attention beats linear attention on recall shows up when the number of pairs is large
  compared to the state (here, from 32 pairs on), and at much larger scale the gap between hybrid and pure linear
  models gets wider. What carries over is the *method*: score exact lookups, not average loss, and always test
  past the training length.

## Exercises
1. **Capacity curve.** Keep `seq_len` fixed at 512 and sweep `n_pairs` from 8 to 128 for all three variants. Where
   does each curve fall? Does it move when you double `d_model` (a bigger `d_k`)?
2. **Fix attention's extrapolation.** Repeat the length test with `model.set_rope_scaling("yarn", 8)` on the
   attention model ([RoPE scaling](rope-scaling.md)). How much of the drop at 8× comes back?
3. **NoPE attention.** Kimi Linear's attention layers use no positional encoding at all, because the DeltaNet layers
   already know the order. Add a flag that skips `apply_rope` in the hybrid's attention layer and rerun both tests.
4. **Ablate the conv.** Train all-DeltaNet with `deltanet_conv=1`. Without the conv, a token no longer sees its
   predecessor. Does MQAR now need two layers, the way it does for attention?
5. **Elimination shortcut.** Set the queries back to "every pair once" (`torch.randperm`) and record accuracy for each
   query position. Do DeltaNet models take the shortcut too?
