# Advanced — keeping Arabic harakat (combining marks) inside words

**Code:** [`llm/tokenizer.py`](../../llm/tokenizer.py) (`BPETokenizer(split_pattern="marks")`, `marks_split_pattern`, `mark_runs`) · [`llm/multilingual.py`](../../llm/multilingual.py) (`strip_marks`, `mark_share`, `split_stats`, `parse_quran_json`, `train_bpe(..., split_pattern=)`) · [`llm/hf_tokenizer.py`](../../llm/hf_tokenizer.py) (exports and reloads the pattern) · **Script:** [`scripts/harakat_tokenizer.py`](../../scripts/harakat_tokenizer.py) · **Test:** `tests/test_35_harakat_split.py` · **Builds on:** [Multilingual tokenization](multilingual-tokenizer.md), [Chapter 1](../01-tokenizer.md)
**Used by:** GPT-4o's `o200k_base` split regex puts `\p{M}` (marks) inside its word classes; GPT-4's `cl100k_base` and Llama 3's regex do not, so they cut marks out of words like our default does. SentencePiece tokenizers (T5 / mT5, Gemma) split only on whitespace, so marks stay inside words. Many Arabic pipelines (e.g. AraBERT's preprocessing) take the third route and strip the harakat before tokenizing.

## The idea
Arabic is usually written without short vowels. When they *are* written — the Quran, poetry,
children's books, dictionaries, religious and educational text — each consonant carries a mark:
fatha `ـَ`, kasra `ـِ`, damma `ـُ`, sukun `ـْ`, shadda `ـّ`, tanwin... In Unicode these are
**combining marks** (category `Mn`), stored *after* the letter they sit on.

Chapter 1's split regex keeps a word together with `[^\W\d_]+`, and for Python's `re` a mark is
not a word character (`'َ'.isalnum()` is `False`). So the regex cuts a vocalised word at every
mark, and BPE — which never merges across a chunk boundary — can never learn a token that spans one:

```
default  "بِسْمِ ٱللَّهِ"  ->  ب | ِ | س | ْ | م | ِ |  ٱلل | َّ | ه | ِ        (10 chunks, 2 words)
marks    "بِسْمِ ٱللَّهِ"  ->  بِسْمِ |  ٱللَّهِ                                 (2 chunks)
```

The same thing happens to decomposed (NFD) Latin accents (`e` + U+0301), Hebrew points, and the
vowel signs of Indic scripts (Devanagari `नमस्ते` is cut into 6 pieces).

## How it works
`mark_runs()` scans the Unicode database once (0.09 s, cached) and returns every code point of
category `Mn`, `Mc` or `Me` as 310 contiguous runs. `marks_split_pattern()` rewrites one branch of
`SPLIT_PATTERN`:

```
 ?[^\W\d_]+                     # default: a run of letters
 ?[^\W\d_](?:[^\W\d_]|[marks])* # marks:   a letter, then letters and marks in any order
```

A word must still *start* with a letter, so a mark after a space or a digit (or a Quranic pause
sign `ۚ` written between words) falls into the punctuation branch exactly as before. On text with
no marks the two patterns are identical — checked on Tiny Shakespeare (same 251 merges, same
600,067 tokens) and on the English Bible (same 763 merges).

It is **opt-in**: `BPETokenizer(split_pattern="marks")`, `train_bpe(text, v, split_pattern="marks")`,
`python scripts/prepare_data.py --split-pattern marks`. The pattern is saved in `tokenizer.json`
only when it is not the default (default files are byte-for-byte unchanged) and loaded back.
The Hugging Face export (`save_hf_tokenizer`) writes the mark class as the same explicit
code-point runs for Oniguruma, so `tokenizers` splits identically to Python on every assigned BMP
character (tested), and `load_hf_tokenizer` recognises the pattern. Before this change the export
always wrote the default pattern; now a custom, untranslated pattern raises instead of silently
exporting the wrong one.

## Run it
```bash
python scripts/harakat_tokenizer.py                                        # experiments 1–3, ~1 min on CPU
python scripts/harakat_tokenizer.py --vocab-sizes 1024 --lm-steps 400 --seeds 0 1   # + nano LM per pattern
python scripts/prepare_data.py --file my_vocalised.txt --split-pattern marks          # use it in the course pipeline
```
Data (downloaded once, git-ignored): the Quran in fully vocalised Uthmani script from
`semarketir/quranjson` (114 files → 6,348 verses: 6,236 plus the basmala that opens 112 surahs, `data/quran/`; every 10th verse held out: 5,713
training / 635 held-out) and, as the control, the Arabic and English Bible of the multilingual
experiment (`data/bible/`).

## Measured result
CPU, Python 3.13 (Unicode 15.1), one run of `scripts/harakat_tokenizer.py --lm-steps 400 --seeds 0 1`.

**1. How the regex cuts words** (held-out text):

| text | marks / chars | chunks / word, default | chunks / word, marks | words cut by a mark, default | marks |
|---|---:|---:|---:|---:|---:|
| Quran (vocalised) | 43.1 % | **6.74** | **1.00** | **94.4 %** | 0.0 % |
| Quran, marks stripped | 0 % | 1.00 | 1.00 | 0 % | 0 % |
| Bible ar (unvocalised) | 0.3 % | 1.12 | 1.09 | 1.7 % | 0 % |
| Bible en | 0 % | 1.16 | 1.16 | 0 % | 0 % |

**2. BPE trained on the vocalised training verses, measured on the held-out ones.** Tokens per
word is the comparable number (bytes per token is inflated by the 2-byte marks):

| vocab | split | merges learned | tokens / word | bytes / token | learned tokens letter + mark |
|---:|---|---:|---:|---:|---:|
| 512 | default | 251 | 6.75 | 2.44 | 0 |
| 512 | marks | 251 | **4.02** | 4.09 | 71 |
| 1,024 | default | **359** (of 763) | 6.74 | 2.44 | 0 |
| 1,024 | marks | 763 | **2.82** | 5.83 | 465 |
| 2,048 | default | 359 | 6.74 | 2.44 | 0 |
| 2,048 | marks | 1,787 | **2.18** | 7.53 | 1,403 |
| 4,096 | default | 359 | 6.74 | 2.44 | 0 |
| 4,096 | marks | 3,835 | **1.79** | 9.19 | 3,391 |
| 4,096 | *marks stripped from train + test* | 3,835 | 1.47 | 6.42 | – |

With the default regex the tokenizer **runs out of things to merge**: every chunk is a letter or a
mark cluster, so after 359 merges there is no pair left and vocab 1,024 / 2,048 / 4,096 all give
the same 6.74 tokens per word — a bigger vocabulary buys nothing. With the marks pattern the vocab
fills with vocalised subwords and tokens per word fall 3.8× at vocab 4,096. Writing the harakat at
all still costs ~22 % more tokens than the stripped text (1.79 vs 1.47).

**3. Control** (vocab 1,024): English Bible — 763 / 763 identical merges, identical token count.
Unvocalised Arabic Bible (0.3 % marks) — the merge lists diverge after 275 merges (a few counts
change), held-out tokens 101,304 → 101,189 (−0.11 %).

**4. nano LM** (0.82–0.87M params, vocab 1,024, 400 steps × 32 × 128 tokens on the vocalised
training verses; bits per byte on the 635 held-out verses, comparable across tokenizers):

| tokenizer | seed | training tokens | held-out tokens | bits / byte |
|---|---:|---:|---:|---:|
| default | 0 | 505,963 | 55,630 | 0.864 |
| default | 1 | 505,963 | 55,630 | 0.869 |
| marks | 0 | 215,128 | 23,653 | **0.730** |
| marks | 1 | 215,128 | 23,653 | **0.737** |
| default, **941 steps** (= the bytes the marks model read in 400) | 0 | 505,963 | 55,630 | 0.738 |

At the same number of steps the marks tokenizer wins clearly (−15 % bits per byte, both seeds). But
the last row is the honest control: each marks token carries 2.35× more text, so in 400 steps that
model reads 2.35× more bytes. Give the default tokenizer the same bytes (941 steps, 2.3× the
compute) and it reaches 0.738 — within seed noise of 0.730–0.737. **At this scale the gain is
efficiency, not better modelling per byte**: the same quality for ~43 % of the training steps,
2.35× fewer tokens to process at inference, and 2.35× more vocalised text in the same context window.
(The default tokenizer's vocab is also smaller — 620 instead of 1,024 — since it could not learn
more merges.)

## Exercises
1. Mixed text: train on unvocalised Arabic (the Bible) and encode the vocalised Quran with both
   patterns. Which one degrades more gracefully when the training data had no harakat?
2. Hindi or Hebrew: download `Hindi.xml` / `Hebrew.xml` from the same Bible corpus and repeat
   experiments 1–2. How much do Indic vowel signs (`Mc`) cost with the default pattern?
3. NFD vs NFC: normalise the French Bible to NFD (`unicodedata.normalize("NFD", ...)`) and compare
   tokens per verse with the default pattern, the marks pattern, and NFC text.
4. Make the marks pattern allow a mark to *start* a word too. What happens to the Quranic pause
   signs (`ۚ ۖ ۗ`), and is it better or worse?
5. Repeat experiment 4 with several more seeds and a fixed byte budget for both tokenizers; is the
   0.008 bits-per-byte gap real?

## Further reading
- The Unicode Standard, ch. 9.2 *Arabic* (combining marks, the Uthmani orthography)
- Antoun et al., *AraBERT: Transformer-based Model for Arabic Language Understanding* (2020) — strips tashkeel in preprocessing
- OpenAI `tiktoken` — compare the `cl100k_base` and `o200k_base` split patterns
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages* (NeurIPS 2023)
