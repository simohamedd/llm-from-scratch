# Advanced — Evaluation: perplexity, bits per byte, exact match and multiple choice

**Code:** [`llm/evaluate.py`](../../llm/evaluate.py), [`scripts/evaluate.py`](../../scripts/evaluate.py) · **Test:** `tests/test_26_evaluate.py` · **Builds on:** [Chapter 3](../03-pretraining.md), [Chapter 4](../04-inference.md)
**Used by:** every model report — perplexity / bits-per-byte (GPT-2, The Pile, Llama), LAMBADA last-word accuracy (GPT-2, GPT-3), log-likelihood multiple choice as in EleutherAI's lm-evaluation-harness (HellaSwag, ARC, MMLU on base models), exact match after generation (GSM8K, TriviaQA, SQuAD)

## The idea
During training the course prints `val loss 2.889`. That number is the mean over 20 batches of
*random* windows: run the same estimate ten times on the same checkpoint and it moves by ±0.02
(measured below). That is as large as many of the improvements this course measures, and it says
nothing about whether the model can actually *do* something.

A proper evaluation is **fixed and repeatable** (same tokens, same items, every time) and looks at
the model from more than one side:

| measurement | what it asks | how |
|---|---|---|
| perplexity | how surprised is the model by held-out text? | score every validation token exactly once |
| bits per byte | same, but comparable across tokenizers | total NLL in bits ÷ UTF-8 bytes |
| exact match | can it *produce* the right answer? | greedy decode, extract, normalise, compare |
| multiple choice | does it *prefer* the right answer? | compare log p(option \| context), no generation |

## How it works

### 1. Strided perplexity over the whole split
The validation stream (60,006 tokens here) is longer than the context (128). Cut it into windows and
score each target once:

```
stride = context (default)          stride < context (overlap)
[ x x x x ][ x x x x ][ x x ]        [ x x x x ]
  score all  score all  rest              [ - - x x ]     "-" = context only, not scored
                                               [ - - x x ]
```

`strided_windows(n, context, stride)` returns `(begin, end, n_scored)` triples; a test checks that
together they score targets `1 … n-1` exactly once for any stride. With `stride = context` the first
token of each window has no history at all, which inflates the loss a little; with a smaller stride
every scored token sees at least `context − stride` tokens of history (with `stride = 1`, the full
context — a brute-force test checks exactly that). Windows are batched with right padding: under
causal attention padding at the end can never affect real positions, so `batch_size` does not change
the result (also tested).

From the summed negative log-likelihood `NLL` over `N` tokens:

```
loss = NLL / N             (nats per token)      ppl = exp(loss)
bits_per_token = loss / ln 2
bits_per_byte  = NLL / ln 2 / (UTF-8 bytes of the scored tokens)
```

Perplexity per *token* depends on the tokenizer: a vocabulary with longer tokens has fewer, harder
tokens. Bits per byte divides by a quantity every tokenizer agrees on, so a vocab-512 and a
vocab-32k model of the same text can be compared directly. A random model scores `ln V` per token
(uniform guess), which is also a test.

### 2. Exact match (generation)
`exact_match(model, tokenizer, prompts, answers, extract=..., chat=False)` greedily decodes all
prompts with the batched generator (`llm/batching.py`), pulls the answer out with `extract`
(`first_line` by default, `first_word` for word tasks) and compares after SQuAD-style normalisation
(lowercase, no punctuation, single spaces). `chat=True` wraps each prompt in the chat template, so
the same function scores fine-tuned models — a test checks it agrees with `llm/grpo.py`'s `accuracy()`
on the addition task.

Built-in task: **last word**, LAMBADA-style. `last_word_tasks(text, n)` cuts 200-character passages
out of the held-out tail of the corpus and asks for the next word (≥ 3 letters). The passage stops
right before the space, so the model has to produce `" word"` — the same token it would see in
running text.

### 3. Multiple choice (log-likelihood)
Generation is strict: one wrong token and the item is lost. Base models are usually evaluated by
*ranking* instead. `option_logprobs(model, tokenizer, context, options)` computes, in one padded
forward pass, `Σ log p(option tokens | context)` for each option; `multiple_choice` picks the argmax:

- `acc` — raw sum. Every extra token adds a negative term, so short options are favoured.
- `acc_norm` — sum divided by the option's length in bytes (lm-evaluation-harness divides by
  characters), removing most of that bias.

Built-in task: **4-way cloze**. `cloze_tasks(text, n)` uses the same passages as the last-word task;
the options are the true word plus three words drawn *by frequency* from the same text (so common
words like "that" or "shall" show up often as distractors). Chance is 25 %.

## Run it
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400
python scripts/evaluate.py --ckpt checkpoints/best.pt                     # one checkpoint
python scripts/evaluate.py --ckpt run_a/best.pt run_b/best.pt --tasks 500 --stride 64 --json results.json
```
```python
from llm.evaluate import perplexity, exact_match, multiple_choice, last_word_tasks, cloze_tasks, first_word
r = perplexity(model, val_ids, stride=64, tokenizer=tok)   # {'tokens', 'loss', 'ppl', 'bits_per_token', 'bits_per_byte'}
items = last_word_tasks(val_text, 300)
em = exact_match(model, tok, [p for p, _ in items], [w for _, w in items], extract=first_word)
mc = multiple_choice(model, tok, cloze_tasks(val_text, 300))
exact_match(model, tok, ["12+34="], ["46"], chat=True)    # fine-tuned / chat models
```
Nothing here changes training or any existing default; the module only reads the model.

## Measured result (Tiny Shakespeare, nano 0.80M params, vocab 512, CPU)
Four checkpoints of the same model and seed, trained for 0 / 100 / 400 / 1200 steps (batch 32,
AdamW lr 3e-3, cosine). Perplexity over the full validation split (60,006 tokens, stride 128);
500 items per benchmark from the last 10 % of the text. About 7 s per checkpoint on CPU.

| steps | val loss | ppl | bits / byte | last-word EM | cloze acc | cloze acc_norm |
|---|---|---|---|---|---|---|
| 0 (random init) | 6.2383 | 511.99 | 5.0049 | 0.0 % | 27.8 % | 28.8 % |
| 100 | 3.9135 | 50.07 | 3.1397 | 1.4 % | 32.4 % | 33.2 % |
| 400 | 2.8863 | 17.93 | 2.3157 | 4.2 % | 44.2 % | 51.4 % |
| 1200 | **2.6936** | **14.79** | **2.1611** | **5.4 %** | **53.0 %** | **59.4 %** |

Stride (1200-step checkpoint):

| stride | min. history per scored token | val loss | ppl | bits / byte | time |
|---|---|---|---|---|---|
| 128 (= context) | 0 | 2.6936 | 14.79 | 2.1611 | 0.9 s |
| 64 | 64 | 2.6645 | 14.36 | 2.1377 | 1.9 s |
| 32 | 96 | 2.6639 | 14.35 | 2.1372 | 3.9 s |

Trainer's random-window estimate (`estimate_loss`, 20 × 32 windows) on the same 1200-step checkpoint,
10 seeds: mean 2.6946, **std 0.021**, range 2.658 – 2.732. The deterministic number has no spread.

What this shows, honestly:
- **The random init is exactly uniform**: ppl 512.0 = the vocabulary size, 5.0 bits per byte.
- **Perplexity and the task scores move together** but at very different rates. Going from 400 to
  1200 steps lowers the loss by only 0.19, yet cloze accuracy rises 44 → 53 % (acc_norm 51 → 59 %).
- **Exact match is brutal for a 0.8M-parameter model**: 5 % of next words right after 1200 steps.
  The model has learned spelling and local syntax, not much meaning. Multiple choice gives a much
  more graded signal at this scale — which is exactly why small-model papers report it.
- **Length normalisation helps**: acc_norm is 6–7 points above acc after 400+ steps; raw sums favour
  short frequent distractors. At 0 and 100 steps the two are within noise.
- **Stride 128 overstates the loss by 0.03** because the first tokens of each window are predicted
  from little or no history. Stride 64 recovers almost all of it for 2× the compute; 32 adds nothing.
  Always report the stride with a perplexity.
- **The trainer's val loss is a ±0.02 estimate.** Several daily experiments in this course measured
  differences of that size; for those, a deterministic re-evaluation with `scripts/evaluate.py` is
  the honest way to compare.
- 500 items gives a standard error of about ±2.2 points on a 50 % accuracy, so cloze differences
  under ~6 points between two checkpoints are not significant (95 % level).

## Exercises
1. Train two tokenizers (vocab 512 and 2048), train a nano model on each and compare: which wins on
   perplexity per token, and which on bits per byte? Which comparison is fair?
2. Replace `acc_norm`'s byte normalisation with per-token normalisation. Does the ranking change?
3. Make the cloze task harder: draw distractors only from words of the same length as the answer.
   How much does `acc` drop, and does the gap to `acc_norm` close?
4. Re-run the int4 / QLoRA comparisons from earlier days with `scripts/evaluate.py` and see whether
   their conclusions survive a deterministic evaluation.
5. Add a bootstrap confidence interval to `exact_match` / `multiple_choice` (resample items 1,000
   times) and print it in the table.

## In real models
- **Bits per byte** is the standard metric when tokenizers differ: GPT-2's and Gopher's language
  modelling tables, The Pile, and Llama 3 / DeepSeek's BPB on held-out corpora.
- **Strided perplexity** with overlap is the recipe from the Hugging Face docs "Perplexity of
  fixed-length models".
- **LAMBADA** (Paperno et al. 2016) — last word of a passage — was GPT-2 / GPT-3's headline
  zero-shot result.
- **Log-likelihood multiple choice** with `acc` and `acc_norm` is how lm-evaluation-harness (and the
  Open LLM Leaderboard) scores HellaSwag, ARC, PIQA, Winogrande and MMLU on base models.
- **Exact match after normalisation** comes from SQuAD and is used by TriviaQA, GSM8K (on the final
  number) and most "verifiable" reasoning benchmarks.
