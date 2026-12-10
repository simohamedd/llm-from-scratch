# Advanced — multilingual tokenization: what the *same* sentence costs in English, French and Arabic

**Code:** [`llm/multilingual.py`](../../llm/multilingual.py) (`train_bpe`, `temperature_mix`, `mix_weights`, `compression_stats`, `parity`, `vocab_by_script`, `parse_bible_xml`, `parallel_split`) · **Script:** [`scripts/multilingual_tokenizer.py`](../../scripts/multilingual_tokenizer.py) · **Test:** `tests/test_34_multilingual_tokenizer.py` · **Builds on:** [Chapter 1 — the tokenizer](../01-tokenizer.md)
**Used by:** every multilingual LLM chooses a vocabulary and a language mix for it — Llama 3 (100K tiktoken tokens + 28K added for non-English), Gemma (256K vocab), BLOOM (250K, trained on the multilingual ROOTS corpus), Qwen, Jais (Arabic–English, tokenizer trained on balanced Arabic + English), XLM-R and mT5 (language sampling p ∝ n^0.3)

## The idea
Our byte-level BPE can encode *any* text: an unseen script simply falls back to raw UTF-8 bytes. But
it only *compresses* what it saw while learning its merges. If the tokenizer was trained on English,
an Arabic sentence comes out as one token per byte — and an Arabic letter is 2 bytes. Every extra
token is paid for three times: more compute per sentence, a higher price per API call, and less
content in the same context window. Petrov et al. (2023) called this *tokenization (un)fairness*
and measured up to 15× differences between languages for the same text.

To measure it honestly you need **parallel text** — the same content in every language — otherwise
"Arabic needs more tokens" may just mean "the Arabic sample was longer". We use the verse-aligned
multilingual Bible corpus (Christodoulopoulos & Steedman 2015): 31,102 verses in English, French and
Arabic, aligned by verse id. Every 10th verse (3,111) is held out and all numbers below are measured
on those, so "tokens per verse" compares the cost of the *same* content.

## How it works
**Parity.** For one tokenizer, `parity(lang) = tokens(lang) / tokens(English)` over the same
verses. 1.0 = as cheap as English, 2.0 = the same content costs twice the tokens.
Also reported: bytes per token, tokens per word ("fertility") and how many of the learned tokens
belong to each writing system (`vocab_by_script`: `latin`, `arabic`, `other`, `mixed`, or `partial`
— a piece of a multi-byte character that is not valid UTF-8 on its own).

**Language mix — temperature sampling.** Real data is imbalanced (far more English than Arabic on the
web). XLM-R and mT5 sample language *i* with probability

```
p_i = n_i^α / Σ_j n_j^α        α = 1: natural proportions · α = 0: uniform · α ≈ 0.3: the usual compromise
```

so small languages are *up-sampled* (their lines repeat). `temperature_mix(corpora, total_chars, α)`
builds such a training text; the same knob decides how much of the vocabulary each language gets.

**A fast BPE trainer with the same result.** Chapter 1's `BPETokenizer.train` re-counts every pair
in the whole corpus for every merge — fine for 100 kB, far too slow for several megabytes in three
languages. `train_bpe` applies the two speed-ups every real trainer uses:

1. *Words repeat*: pre-tokenise once, keep each distinct chunk with its count, count pairs per
   distinct chunk × count.
2. *A merge is local*: keep `where[pair]` (the chunks that contain it); after merging, only those
   chunks have their old pair counts subtracted and their new ones added.

Ties are broken exactly like the reference (`max` over a `Counter` returns the pair seen first when
reading the corpus left to right; distinct chunks are kept in first-occurrence order), so the merges
are **identical** — the test checks merge lists, vocab and encodings against `BPETokenizer.train`.
On 100,000 characters at vocab 1,024: **0.21 s vs 21.0 s** (100×), same 763 merges in the same order.

## Run it
```bash
python scripts/multilingual_tokenizer.py                     # experiments 1–3, a minute or two on CPU (downloads 18 MB once to data/bible/)
python scripts/multilingual_tokenizer.py --vocab-sizes 1024 --alphas 1 0 --lm-steps 400   # + the LM experiment
python scripts/multilingual_tokenizer.py --json results.json # all numbers as JSON
```
To train the course model on the mixed text, write a mix with `temperature_mix` to a file and use
the normal pipeline: `python scripts/prepare_data.py --file mix.txt` then `scripts/train.py`.

## Measured result
CPU, 3,111 held-out parallel verses per language; every tokenizer trained on 600,000 characters.

**1. Before any merge (raw UTF-8).** Arabic has 1.81 bytes per character but its verses are much
shorter (75 vs 133 characters: clitics such as و "and", ال "the", ب "with" are written attached to
the word, 14 words per verse vs 25.5 in English). In raw bytes the three languages cost the same:

| lang | chars / verse | bytes / char | bytes / verse |
|---|---:|---:|---:|
| en | 132.8 | 1.00 | 132.8 |
| fr | 131.7 | 1.03 | 135.3 |
| ar | 75.0 | 1.81 | 135.9 |

So a byte-level model is fair here — **the unfairness is created by the merges**.

**2. Tokens per held-out verse** (parity = tokens / English tokens with the same tokenizer):

| vocab | tokenizer trained on | en | fr | ar | fr parity | ar parity |
|---:|---|---:|---:|---:|---:|---:|
| 512 | en only | 56.4 | 90.1 | 135.9 | 1.60 | 2.41 |
| 512 | en+fr+ar (1/3 each) | 69.9 | 76.3 | 51.1 | 1.09 | 0.73 |
| 1024 | en only | 44.6 | 79.2 | 135.9 | 1.78 | 3.05 |
| 1024 | en+fr+ar (1/3 each) | 54.5 | 60.6 | 40.3 | 1.11 | 0.74 |
| 2048 | en only | 38.2 | 72.9 | 135.9 | 1.91 | **3.56** |
| 2048 | fr only | 76.7 | 43.6 | 135.9 | 0.57 | 1.77 |
| 2048 | ar only | 132.8 | 135.3 | 28.2 | 1.02 | 0.21 |
| 2048 | en+fr+ar (1/3 each) | 45.7 | 51.7 | 33.8 | 1.13 | **0.74** |
| 4096 | en only | 34.5 | 69.5 | 135.9 | 2.02 | 3.94 |
| 4096 | en+fr+ar (1/3 each) | 40.7 | 45.6 | 29.7 | 1.12 | 0.73 |

- An English-only tokenizer **never** compresses Arabic: 135.9 tokens per verse = exactly its UTF-8
  bytes, at every vocab size. Growing the vocab makes the gap *worse* (parity 2.4 → 3.9), because
  every new merge helps English only. French gets partial help from shared Latin letters and words.
- One shared tokenizer on an equal mix costs English 20 % more tokens (38.2 → 45.7 at 2,048) and
  brings French to 1.13 and Arabic to 0.74 — Arabic becomes the *cheapest* language per verse,
  because its verses are short. Fertility at 2,048 (tokens per word): en 1.79, fr 2.21, ar 2.40.
- Monolingual tokenizers are best on their own language, but at 1/3 of the budget per language the
  shared one is close: Arabic 33.8 vs 28.2 tokens per verse.

**3. Imbalanced data and temperature sampling.** Available training text en : fr : ar = 100 : 20 : 5
(a realistic web-like skew), vocab 2,048, 600,000 sampled characters:

| α | share en / fr / ar | en tok / verse | fr | ar | fr parity | ar parity | ar bytes / token | learned tokens latin / arabic / other / partial |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1.0 | 81 % / 16 % / 2 % | 37.8 | 51.8 | 50.2 | 1.37 | 1.33 | 2.71 | 1672 / 107 / 0 / 8 |
| 0.5 | 62 % / 28 % / 10 % | 39.9 | 49.7 | 39.9 | 1.25 | 1.00 | 3.41 | 1453 / 328 / 0 / 6 |
| 0.3 | 51 % / 31 % / 18 % | 41.3 | 49.7 | 37.1 | 1.20 | 0.90 | 3.67 | 1318 / 463 / 0 / 6 |
| 0.0 | 33 % / 33 % / 33 % | 44.1 | 50.7 | 34.3 | 1.15 | 0.78 | 3.96 | 1082 / 699 / 0 / 6 |

With natural proportions Arabic gets 107 of 1,787 learned tokens (6 %) and pays 50 tokens per verse;
α = 0.3 gives it 463 tokens and 37 per verse (−26 %) for +9 % on English. That trade-off is exactly
why XLM-R and mT5 sample with α = 0.3.

**4. Does it matter for the model?** Same nano model (0.87M params, vocab 1,024), same 1.5M
characters of interleaved en + fr + ar verses, 400 steps × 32 × 128 tokens, only the tokenizer
differs. Bits per byte on the held-out verses (lower is better, comparable across tokenizers):

| tokenizer | training tokens | en bits / byte | fr bits / byte | ar bits / byte | ar held-out tokens |
|---|---:|---:|---:|---:|---:|
| en only | 1,348,145 | 2.199 | 2.546 | 1.921 | 425,927 |
| en+fr+ar (1/3 each) | 685,294 | **2.020** | **2.162** | **1.694** | 128,481 |

The shared tokenizer wins on **all three** languages, English included. With a fixed token budget
per step, a model whose tokens carry more bytes simply reads more text (here ~2× — 2.7 passes over
its training split vs 1.4), and every 128-token window holds 3.3× more Arabic. Caveat: one seed and a tiny
model; with a fixed number of *bytes* instead of steps the gap would be smaller. (Wall-clock times
were not comparable in this run — the machine was shared with the test suite.)

**Pre-tokenisation note.** Our split regex keeps a word together with `[^\W\d_]+`; Arabic letters
match it, but harakat (short-vowel marks such as ـَ, ـّ) are combining marks, not word characters, so
a vocalised word is cut at every mark. This Arabic text is mostly unvocalised (7,607 marks in 2.4M
characters), so it barely matters here — on fully vocalised text (Quran, children's books) it does.
The opt-in fix and its measurements: [Keeping harakat inside words](harakat-split.md).

## Exercises
1. Add a fourth language from the same corpus (e.g. `Chinese.xml` or `Russian.xml`: 3 bytes / 2 bytes per
   character). Where does it land with the English-only tokenizer and with the shared one?
2. Find the α that equalises French and Arabic parity at vocab 2,048. How much does English lose?
3. Fix the harakat split: add `\p{Mn}`-style marks to the word branch of `SPLIT_PATTERN` (in Python
   `re`, list the ranges explicitly, e.g. `ً-ٰٟ`) and compare on a vocalised text. (Solution:
   [harakat-split.md](harakat-split.md), `split_pattern="marks"`.)
4. Repeat experiment 4 with the *same number of bytes* (not steps) for both tokenizers. Is the shared
   tokenizer still better per byte?
5. Vocabulary transfer: start from an English tokenizer and *append* Arabic merges learned on Arabic
   only (what Llama 3 did with its 28K extra tokens). Compare with training the shared one from scratch.

## Further reading
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages* (NeurIPS 2023)
- Rust et al., *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models* (ACL 2021)
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R, 2020) — α = 0.3 sampling
- Xue et al., *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer* (2021)
- Christodoulopoulos & Steedman, *A massively parallel corpus: the Bible in 100 languages* (LREC 2015)
