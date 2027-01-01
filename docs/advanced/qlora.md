# Advanced — QLoRA: LoRA on a 4-bit base model (NF4 + double quantization)

**Code:** [`llm/qlora.py`](../../llm/qlora.py) (`NF4Linear`, `nf4_codebook`, `quantize_nf4`, `quantize_scales`, `apply_qlora`, `merge_qlora`, `memory_report`) · **Experiment:** [`scripts/qlora_experiment.py`](../../scripts/qlora_experiment.py) · **CLI:** `scripts/finetune.py --qlora nf4` · **Test:** `tests/test_25_qlora.py` · **Builds on:** [Chapter 5 — LoRA](../05-finetuning.md), [int4 quantization](int4-quantization.md)
**Used by:** Hugging Face PEFT + bitsandbytes (`load_in_4bit`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`), Unsloth, Axolotl, torchtune (`qlora_*` recipes), the Guanaco models from the QLoRA paper, and most "fine-tune a 7-70 B model on one GPU" tutorials

## The idea
LoRA (Chapter 5) freezes the base weights `W` and trains only a small update `B·A`. But a frozen
weight is never written to, so there is no reason to keep it in fp16/fp32 — it only has to be
*read* in the forward pass and in the backward pass (to send the gradient on to the layer below).

QLoRA (Dettmers et al., 2023) stores the frozen base in **4 bits**, dequantizes it on the fly, and
keeps only the adapters and their optimizer state in full precision:

```
y = dequant(W_4bit) · x  +  (α / r) · B · (A · x)        gradients reach A and B only
```

A 65 B-parameter model goes from ~130 GB (fp16) to ~35 GB for the base, so it fits — with
adapters, optimizer state and activations — on one 48 GB GPU. The paper's claim: fine-tuning on
the 4-bit base matches 16-bit LoRA *and* full 16-bit fine-tuning, because the adapters also learn
to compensate for the quantization error.

## How it works
**1. NF4 — a 4-bit data type for bell-shaped weights.** The int4 formats from the previous lesson
use 16 *evenly spaced* levels. Trained weights are roughly normal: most sit near 0, few in the
tails, so evenly spaced levels waste resolution in the tails. NF4 puts its 16 levels at the
**quantiles of N(0, 1)**, so each level is used about equally often:

```python
p_pos = linspace(0.9677, 0.5, 9)[:-1]   # 8 positive levels
p_neg = linspace(0.9677, 0.5, 8)[:-1]   # 7 negative levels
levels = sort([ndtri(p_pos), 0, -ndtri(p_neg)]); levels /= max(|levels|)    # in [-1, 1]
```

`nf4_codebook()` derives the table with `torch.special.ndtri` and the test checks it equals the
hard-coded bitsandbytes table (`NF4_CODE`) to 1e-6. The table is asymmetric (8 positive levels,
7 negative) so that **0 is exact** — zero weights and padding stay zero. The offset 0.9677 keeps
the outermost quantile finite (`ndtri(1) = ∞`).

Each row is cut into blocks of 64 weights; each block is divided by its absmax (now in [-1, 1])
and every weight is rounded to the nearest level (`torch.bucketize` against the midpoints between
levels). Two 4-bit codes go in one byte (`pack_int4` from the int4 lesson).

**2. Double quantization.** One fp32 absmax per 64 weights costs 32 / 64 = **0.5 bits per weight** —
an 8th of the whole budget. QLoRA quantizes the scales too: subtract their mean (they are all
positive), then store them as 8-bit codes with one fp32 scale per 256 of them:
8 / 64 + 32 / (64 · 256) ≈ **0.127 bits per weight**. (The paper uses FP8 for the second level;
here it's int8, which is simpler and just as accurate for a set of similar positive numbers.)

**3. Paged optimizers** move optimizer state to CPU RAM when the GPU runs out (NVIDIA unified
memory). That's a CUDA memory-management trick rather than a modelling idea, so it isn't here.

**Putting it together.** `apply_qlora(model, quant="nf4")` replaces every `nn.Linear` (except
`lm_head` and MoE routers) by an `NF4Linear`, wraps those in the existing `LoRALinear` (any module
with `in_features` / `out_features` works as a LoRA base), and freezes everything else. Adapters go
on **all seven linear layers** (`wq wk wv wo w_gate w_up w_down`) as in the paper — attention-only
adapters were not enough to match full fine-tuning there. `quant="int4"` (Q4_0) and `"int8"` reuse
the earlier quantizers, so all three can be compared.

`merge_qlora(model)` folds the adapters back: `W = dequant(W_q) + (α/r)·B·A`, giving plain fp32
layers whose output equals the adapted model's exactly. `merge_qlora(model, requantize="nf4")`
quantizes the merged weight again for deployment — a second rounding, measured below.

One deliberate simplification: `NF4Linear.forward` is `F.linear(x, dequantize(), bias)`, so autograd
keeps the dequantized fp32 weight alive until backward. bitsandbytes re-dequantizes inside backward
instead, so only the 4-bit copy is ever stored (exercise 1).

## How to run
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400
python scripts/qlora_experiment.py --steps 200 --seed 0      # LoRA vs QLoRA arms, table below

python scripts/finetune.py --qlora nf4                      # SFT with a 4-bit base, merged to fp32
```
```python
from llm.qlora import apply_qlora, merge_qlora, memory_report
apply_qlora(model, quant="nf4", r=8, alpha=16, block_size=64, double_quant=True)
print(memory_report(model))           # frozen / trainable / AdamW-state MB
sft(model, tok, examples)             # or dpo() / grpo() — they only see the trainable adapters
merge_qlora(model)                    # fp32 model, adapters folded in
```

## Measured result
nano model (0.80 M params, vocab 512) pre-trained 400 steps on Tiny Shakespeare (val 2.885 on the
128 fixed windows). Then every arm continues training on the train split with LoRA r = 8, α = 16
on all linear layers, AdamW lr 2e-3, batch 16, **200 steps, identical batches**; CPU, 2 threads.

Seed 0 (seed 1 in brackets for the trained columns):

| arm | base bits / weight | frozen MB | trainable MB | val before | val after LoRA | merged → fp32 | merged → re-quantized |
|---|---|---|---|---|---|---|---|
| LoRA, fp32 base | 32 | 3.249 | 0.299 | 2.8846 | 2.8506 (2.8556) | 2.8506 | — |
| QLoRA, int8 per-row | 8.21 | 1.056 | 0.299 | 2.8847 | 2.8485 (2.8594) | 2.8485 | 2.8485 (2.8595) |
| QLoRA, int4 Q4_0 g=64 | 4.34 | 0.700 | 0.299 | 2.8897 | 2.8517 (2.8547) | 2.8517 | 2.8620 (2.8616) |
| QLoRA, NF4 b=64 | 4.60 | 0.723 | 0.299 | 2.8894 | 2.8543 (2.8616) | 2.8543 | 2.8612 (2.8685) |
| QLoRA, NF4 b=64 + double quant | 4.22 | 0.688 | 0.299 | 2.8893 | 2.8544 (2.8616) | 2.8544 | 2.8613 (2.8684) |

Relative RMS weight error of the quantized base (all 28 Linears): int8 0.0066 · Q4_0 g=64 0.0944 ·
NF4 0.0919 · NF4 + double quant 0.0919. Training speed: 103–117 ms / step for every arm (no
speed-up on CPU — dequantizing costs time, as in the int4 lesson). Bits / weight include the
zero padding of the 352-wide `w_down` input up to 384.

What this shows, honestly:
- **The 4-bit base costs almost nothing after fine-tuning.** Quantizing to 4 bits raises val loss by
  0.005 before training; after 200 LoRA steps every 4-bit arm lands between −0.001 and +0.006 of fp32 LoRA,
  and the two seeds differ by up to 0.011 for the *same* arm. So at this scale QLoRA ≈ LoRA, within
  noise — the paper's main claim, reproduced in miniature.
- **The frozen weights shrink 4.5–4.7×** (3.25 → 0.69–0.72 MB, embeddings and norms included —
  they stay fp32). Trainable adapters (0.30 MB) and AdamW state (0.60 MB) are unchanged.
- **NF4 vs uniform int4 Q4_0: NF4 has lower weight error (0.0919 vs 0.0944) but no better loss** —
  Q4_0 is even slightly ahead on both seeds (by less than the seed noise), and it already uses fewer
  bits here (fp16 scales vs NF4's fp32 absmax). NF4's advantage is real but small for these
  Gaussian-ish tiny-model weights, and lower weight MSE ≠ lower loss, as in the int4 lesson.
- **Double quantization is free:** 4.60 → 4.22 bits / weight with identical loss to 4 decimals.
- **Merging back to fp32 is exact** (same loss to 4 decimals). **Re-quantizing the merged model
  costs 0.007–0.010** for the 4-bit formats — the adapters partly learned to fix the *original*
  rounding, and a new rounding undoes some of that. Serving with the adapters kept separate on the
  4-bit base (or merging into fp16) avoids it. int8 re-quantization is free.
- The memory win is the point, and it only matters at scale: here the whole model is 3 MB.

## Exercises
1. Write a `torch.autograd.Function` that dequantizes in forward, saves only the packed codes, and
   dequantizes again in backward to compute `grad_x = grad_y @ W`. Check with
   `torch.cuda.max_memory_allocated` (or the saved-tensor hooks from the gradient-checkpointing lesson)
   that the fp32 weight is no longer kept.
2. Put adapters on attention only (`targets=("wq","wk","wv","wo")`) and compare the NF4 arm with
   the table. Does the gap to fp32 LoRA grow, as the paper reports for large models?
3. Plant outliers (multiply 1 % of the input columns of every `w_up` by 20) before quantizing, then
   rerun the experiment. Which of int4 / NF4 / block size 32 recovers best after LoRA?
4. Initialise the adapters from the quantization error instead of zero (LoftQ, Li et al. 2023): take
   the top-r SVD of `W − dequant(W_q)` as `B·A`. How much of the "val before" gap disappears at step 0?
5. Implement FP8 (E4M3) for the second-level scales as in the paper and compare with int8.

## References
- Dettmers, Pagnoni, Holtzman, Zettlemoyer, *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) — NF4, double quantization, paged optimizers
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Li et al., *LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models* (2023)
- bitsandbytes `functional.py` — `create_normal_map`, `quantize_4bit` (the NF4 table)
