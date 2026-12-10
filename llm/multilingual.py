"""Multilingual tokenization — how many tokens does the *same* sentence cost in English, French and Arabic?

A byte-level BPE can encode any language, but it only *compresses* the languages it saw while
learning its merges. Train it on English and an Arabic sentence falls back to (almost) raw UTF-8
bytes — and Arabic letters are 2 bytes each, so it starts twice as expensive as ASCII before BPE
even begins. More tokens per sentence means a model pays more compute, more money per API call
and gets a shorter effective context for the same content ("tokenization parity", Petrov et al.
2023, *Language Model Tokenizers Introduce Unfairness Between Languages*).

This module gives everything the experiment in `scripts/multilingual_tokenizer.py` needs:

* `train_bpe` — the same merges as `BPETokenizer.train` (same tie-breaking), but fast enough for
  megabytes of text: it counts each distinct pre-token chunk once (×frequency) and, after a
  merge, only re-counts the chunks that contained the merged pair.
* `temperature_mix` — the corpus-balancing trick of XLM-R / mT5 / Llama-style multilingual data
  mixes: sample language i with probability p_i ∝ n_i^α. α = 1 keeps the natural (skewed)
  proportions, α = 0 gives every language the same share, α ≈ 0.3 is the usual compromise.
* `compression_stats`, `parity` and `vocab_by_script` — the measurements: bytes / chars per
  token, tokens per word ("fertility"), tokens relative to English on *parallel* text, and how
  much of the learned vocabulary went to each writing system.
* `parse_bible_xml` / `parallel_split` — read the verse-aligned multilingual Bible corpus
  (Christodoulopoulos & Steedman 2015) so every language is measured on the same content.
* `strip_marks`, `mark_share`, `split_stats`, `parse_quran_json` — the harakat follow-up: how the
  split regex cuts vocalised Arabic, and the opt-in `split_pattern="marks"` that keeps combining
  marks inside words (`llm.tokenizer.marks_split_pattern`, `scripts/harakat_tokenizer.py`).
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict

from .tokenizer import BPETokenizer, _merge


# ---------------------------------------------------------------------------- fast BPE training
def _pairs(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


def train_bpe(text: str, vocab_size: int, special_tokens: list[str] | None = None,
              split_pattern: str | None = None) -> BPETokenizer:
    """Train a `BPETokenizer` with exactly the merges `BPETokenizer.train` would pick, but fast.

    The reference trainer re-counts every pair in the whole corpus for every merge. Two classic
    speed-ups (used by every real BPE trainer) make that unnecessary:

    1. Words repeat. Pre-tokenise once, keep each distinct chunk with its frequency, and count
       pairs per distinct chunk × frequency.
    2. A merge only changes the chunks containing the merged pair. Keep `where[pair]` (which
       chunks contain it), and for just those chunks subtract their old pair counts and add the
       new ones.

    Ties: `max` over a Counter returns the pair inserted first, i.e. the pair that occurs first
    when the corpus is read left to right. Distinct chunks are kept in first-occurrence order, so
    breaking ties by (first chunk, position in chunk) reproduces the reference merges exactly.

    `split_pattern` is passed to `BPETokenizer` (e.g. "marks" keeps Arabic harakat inside words).
    """
    tok = BPETokenizer(special_tokens=special_tokens, split_pattern=split_pattern)
    n_special = len(tok._init_special)
    n_merges = vocab_size - 256 - n_special
    assert n_merges >= 0, "vocab_size must be >= 256 + number of special tokens"

    freq = Counter(tok._pattern.findall(text))              # dict keeps first-occurrence order
    chunks = [list(c.encode("utf-8")) for c in freq]
    weights = list(freq.values())
    counts: Counter = Counter()
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i, (ch, w) in enumerate(zip(chunks, weights)):
        for p, c in _pairs(ch).items():
            counts[p] += c * w
            where[p].add(i)

    def first_seen(pair):
        for i in sorted(where[pair]):
            ch = chunks[i]
            for j in range(len(ch) - 1):
                if (ch[j], ch[j + 1]) == pair:
                    return i, j
        return float("inf"), 0

    for k in range(n_merges):
        if not counts:
            break
        best = max(counts.values())
        tied = [p for p, c in counts.items() if c == best]
        pair = tied[0] if len(tied) == 1 else min(tied, key=first_seen)
        new_id = 256 + k
        for i in list(where.pop(pair)):
            old = chunks[i]
            new = _merge(old, pair, new_id)
            if new == old:
                continue
            w = weights[i]
            for p, c in _pairs(old).items():
                counts[p] -= c * w
                if counts[p] <= 0:
                    del counts[p]
            for p, c in _pairs(new).items():
                counts[p] += c * w
                where[p].add(i)
            chunks[i] = new
        counts.pop(pair, None)
        tok.merges[pair] = new_id
        tok.vocab[new_id] = tok.vocab[pair[0]] + tok.vocab[pair[1]]
    base = 256 + len(tok.merges)
    tok.special_tokens = {s: base + i for i, s in enumerate(tok._init_special)}
    return tok


# ---------------------------------------------------------------------------- corpus balancing
def mix_weights(sizes: dict[str, int], alpha: float) -> dict[str, float]:
    """Sampling probability of each language: p_i = n_i^α / Σ_j n_j^α."""
    z = sum(n ** alpha for n in sizes.values())
    return {lang: n ** alpha / z for lang, n in sizes.items()}


def temperature_mix(corpora: dict[str, list[str]], total_chars: int, alpha: float,
                    seed: int = 0) -> tuple[str, dict[str, int]]:
    """Build a training text of ~`total_chars` characters with language shares ∝ n_i^α.

    `corpora` maps a language to its lines (the *available* data; its size n_i is the number of
    characters). A language whose share exceeds what it has is up-sampled (its lines repeat) —
    exactly what α < 1 does to low-resource languages in mT5 / XLM-R. Returns the text and the
    number of characters taken per language.
    """
    rng = random.Random(seed)
    sizes = {lang: sum(len(x) + 1 for x in lines) for lang, lines in corpora.items()}
    p = mix_weights(sizes, alpha)
    parts, taken = [], {}
    for lang, lines in corpora.items():
        budget, n, out = round(p[lang] * total_chars), 0, []
        order = list(range(len(lines)))
        while n < budget and lines:
            rng.shuffle(order)                       # each pass over the data in a new order
            for i in order:
                if n >= budget:
                    break
                out.append(lines[i])
                n += len(lines[i]) + 1
        parts.append("\n".join(out))
        taken[lang] = n
    return "\n".join(parts), taken


# ---------------------------------------------------------------------------- measurements
def count_tokens(tok: BPETokenizer, texts: list[str]) -> int:
    """Total tokens of `texts` (no special tokens), = Σ len(tok.encode(t)) but with each distinct
    pre-token chunk encoded only once — measuring a few hundred kB stays quick."""
    cache: dict[str, int] = {}
    n = 0
    for t in texts:
        for chunk in tok._pattern.findall(t):
            if chunk not in cache:
                cache[chunk] = len(tok._encode_chunk(chunk.encode("utf-8")))
            n += cache[chunk]
    return n


def compression_stats(tok: BPETokenizer, texts: list[str]) -> dict[str, float]:
    """Tokens, bytes / token, chars / token and tokens / word over a list of texts."""
    n_tok = count_tokens(tok, texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_chars = sum(len(t) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    return {"tokens": n_tok, "bytes": n_bytes, "chars": n_chars, "words": n_words,
            "bytes_per_token": n_bytes / max(n_tok, 1), "chars_per_token": n_chars / max(n_tok, 1),
            "tokens_per_word": n_tok / max(n_words, 1)}


def parity(tok: BPETokenizer, parallel: dict[str, list[str]], ref: str = "en") -> dict[str, float]:
    """Tokens for the same content relative to the reference language (1.0 = as cheap as `ref`).

    `parallel[lang][i]` must be a translation of `parallel[ref][i]`.
    """
    n = {lang: count_tokens(tok, texts) for lang, texts in parallel.items()}
    return {lang: n[lang] / n[ref] for lang in n}


def script_of(token: bytes) -> str:
    """Writing system of a vocabulary entry: 'latin', 'arabic', 'other', 'mixed' or 'partial'.

    'partial' = the bytes are not valid UTF-8 on their own (a piece of a multi-byte character).
    Spaces, digits and punctuation are ignored, so " the" is latin and "." is 'other'.
    """
    try:
        s = token.decode("utf-8")
    except UnicodeDecodeError:
        return "partial"
    scripts = set()
    for ch in s:
        if not ch.isalpha() and unicodedata.category(ch) != "Mn":
            continue
        name = unicodedata.name(ch, "")
        scripts.add("latin" if name.startswith("LATIN") else "arabic" if name.startswith("ARABIC") else "other")
    if not scripts:
        return "other"
    return scripts.pop() if len(scripts) == 1 else "mixed"


def vocab_by_script(tok: BPETokenizer) -> Counter:
    """How many of the *learned* tokens (merges, not the 256 bytes) belong to each script."""
    return Counter(script_of(tok.vocab[i]) for i in tok.merges.values())


# ---------------------------------------------------------------------------- combining marks (harakat)
def is_mark(ch: str) -> bool:
    """Unicode combining mark (Mn / Mc / Me): Arabic harakat, NFD accents, Indic vowel signs..."""
    return unicodedata.category(ch)[0] == "M"


def strip_marks(text: str) -> str:
    """Drop every combining mark — vocalised Arabic becomes the usual unvocalised spelling."""
    return "".join(ch for ch in text if not is_mark(ch))


def mark_share(texts: list[str]) -> float:
    """Fraction of characters that are combining marks (≈0 for news Arabic, ~0.4 for the Quran)."""
    n = sum(len(t) for t in texts)
    return sum(is_mark(ch) for t in texts for ch in t) / max(n, 1)


def split_stats(texts: list[str], split_pattern: str | None = None) -> dict[str, float]:
    """How a pre-tokenisation pattern cuts whitespace-separated words.

    `chunks_per_word`: regex chunks per word (BPE can never merge across a chunk boundary, so this
    is a floor on tokens per word). `words_cut_by_marks`: share of words that get *more* chunks than
    the same word with its marks stripped — i.e. words a combining mark breaks apart (a "word" that
    is only a mark, like the Quranic pause signs ۚ ۖ written between words, does not count).
    """
    rx = re.compile(BPETokenizer(split_pattern=split_pattern).split_pattern)
    words = chunks = cut = 0
    for t in texts:
        for w in t.split():
            n = len(rx.findall(w))
            words += 1
            chunks += n
            cut += n > max(len(rx.findall(strip_marks(w))), 1)   # a lone mark (Quranic pause sign) is no cut
    return {"words": words, "chunks_per_word": chunks / max(words, 1), "words_cut_by_marks": cut / max(words, 1)}


# ---------------------------------------------------------------------------- data
_SEG = re.compile(r'<seg id="([^"]+)"[^>]*>(.*?)</seg>', re.S)


def parse_bible_xml(xml: str) -> dict[str, str]:
    """Verse id -> verse text from one file of the multilingual Bible corpus (CES XML).

    A regex instead of an XML parser keeps it dependency-free and tolerant of the few
    malformed entities some translations have; entities are unescaped by hand.
    """
    out = {}
    for vid, body in _SEG.findall(xml):
        text = " ".join(body.split())
        for a, b in (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&apos;", "'"), ("&amp;", "&")):
            text = text.replace(a, b)
        if text:
            out[vid] = text
    return out


def parse_quran_json(js: str) -> list[str]:
    """Verses, in order, from one surah file of the `semarketir/quranjson` repository.

    Fully vocalised Uthmani script: every consonant carries its haraka, which makes it the standard
    stress test for how a tokenizer handles Arabic diacritics.
    """
    verses = json.loads(js)["verse"]
    keys = sorted(verses, key=lambda k: int(k.split("_")[1]))
    return [" ".join(verses[k].replace("﻿", "").split()) for k in keys if verses[k].strip()]


def parallel_split(bibles: dict[str, dict[str, str]], every: int = 10) -> tuple[dict, dict]:
    """Keep verses present in every language; every `every`-th one is held out for measuring.

    Returns (train, test), each lang -> list of verse texts, with test lists aligned verse by
    verse across languages (that is what makes `parity` meaningful).
    """
    langs = list(bibles)
    common = [v for v in bibles[langs[0]] if all(v in bibles[lang] for lang in langs[1:])]
    train = {lang: [bibles[lang][v] for i, v in enumerate(common) if i % every] for lang in langs}
    test = {lang: [bibles[lang][v] for i, v in enumerate(common) if i % every == 0] for lang in langs}
    return train, test
