"""Harakat experiment: does keeping Arabic combining marks inside words help a byte-level BPE?

    python scripts/harakat_tokenizer.py                              # experiments 1-3 (~1 min on CPU)
    python scripts/harakat_tokenizer.py --vocab-sizes 1024 --lm-steps 400   # + a nano LM per tokenizer
    python scripts/harakat_tokenizer.py --json results.json

Our split regex keeps a word together with `[^\\W\\d_]+`. Harakat (fatha, kasra, shadda, sukun...) are
Unicode *combining marks*, not word characters for Python's `re`, so on vocalised text every word is
cut at every mark and BPE can never learn a token spanning one. `split_pattern="marks"`
(`llm.tokenizer.marks_split_pattern`) lets marks continue a word.

Data
  * the Quran in fully vocalised Uthmani script (semarketir/quranjson, 114 files, downloaded once into
    data/quran/) — every 10th verse held out
  * the Arabic + English Bible from experiment `scripts/multilingual_tokenizer.py` (data/bible/), almost
    unvocalised — the control: the opt-in pattern should change (almost) nothing there

Experiments
  1. how the two patterns cut words (chunks per word, % of words cut by a mark)
  2. tokenizers trained on the vocalised training verses with each pattern, at each vocab size:
     held-out tokens / word, bytes / token, how many learned tokens carry a mark
  3. control: the same on unvocalised Arabic and on English — merges identical or nearly so?
  4. (opt-in, --lm-steps N) the same nano model trained on the vocalised verses with each tokenizer:
     bits per byte on the held-out verses (comparable across tokenizers)
"""
import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.multilingual import (compression_stats, count_tokens, is_mark, mark_share, parse_bible_xml,  # noqa: E402
                              parse_quran_json, split_stats, strip_marks, train_bpe)

QURAN_URL = "https://raw.githubusercontent.com/semarketir/quranjson/master/source/surah/surah_{}.json"
BIBLE_URL = "https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/{}.xml"
PATTERNS = ("default", "marks")


def load_quran(data_dir: Path) -> list[str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    verses = []
    for i in range(1, 115):
        f = data_dir / f"surah_{i}.json"
        if not f.exists():
            urllib.request.urlretrieve(QURAN_URL.format(i), f)
        verses += parse_quran_json(f.read_text(encoding="utf-8"))
    return verses


def load_bible(data_dir: Path, name: str) -> list[str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    f = data_dir / f"{name}.xml"
    if not f.exists():
        print(f"downloading {BIBLE_URL.format(name)}")
        urllib.request.urlretrieve(BIBLE_URL.format(name), f)
    return list(parse_bible_xml(f.read_text(encoding="utf-8")).values())


def split(lines: list[str], every: int = 10) -> tuple[list[str], list[str]]:
    return [x for i, x in enumerate(lines) if i % every], lines[::every]


def take(lines: list[str], n_chars: int) -> list[str]:
    out, n = [], 0
    for x in lines:
        if n >= n_chars:
            break
        out.append(x)
        n += len(x) + 1
    return out


def marked_tokens(tok) -> tuple[int, int]:
    """(learned tokens containing a letter followed by a mark, learned tokens that are marks only)."""
    with_mark = only_marks = 0
    for i in tok.merges.values():
        s = tok.vocab[i].decode("utf-8", errors="ignore").strip()
        if s and all(is_mark(c) for c in s):
            only_marks += 1
        elif any(is_mark(b) and a.isalpha() for a, b in zip(s, s[1:])):
            with_mark += 1
    return with_mark, only_marks


def encode(tok, text: str) -> list[int]:
    cache, out = {}, []
    for chunk in tok._pattern.findall(text):
        if chunk not in cache:
            cache[chunk] = tok._encode_chunk(chunk.encode("utf-8"))
        out.extend(cache[chunk])
    return out


def lm_experiment(train: list[str], test: list[str], vocab: int, steps: int, seed: int) -> list[dict]:
    from llm.config import PRESETS
    from llm.data import TokenDataset
    from llm.evaluate import perplexity
    from llm.model import GPT
    from llm.trainer import TrainConfig, train as train_model

    text = "\n".join(train)
    rows = []
    for pat in PATTERNS:
        tok = train_bpe(text, vocab, split_pattern=pat)
        ids = torch.tensor(encode(tok, text), dtype=torch.long)
        cfg = PRESETS["nano"]
        cfg.vocab_size = tok.vocab_size
        torch.manual_seed(seed)
        model = GPT(cfg)
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            tc = TrainConfig(max_steps=steps, batch_size=32, eval_every=steps, warmup_steps=min(100, steps // 10),
                             out_dir=d, seed=1337 + seed)
            model = train_model(model, TokenDataset(ids, cfg.context_length), tc, device="cpu")
        held = torch.tensor(encode(tok, "\n".join(test)), dtype=torch.long)
        r = perplexity(model, held, tokenizer=tok)
        rows.append({"split": pat, "seed": seed, "train_tokens": len(ids), "held_tokens": len(held),
                     "bits_per_byte": r["bits_per_byte"], "train_s": time.time() - t0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quran-dir", default="data/quran")
    ap.add_argument("--bible-dir", default="data/bible")
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--control-chars", type=int, default=600_000, help="tokenizer training chars, control corpora")
    ap.add_argument("--lm-steps", type=int, default=0, help="also train a nano LM per pattern (0 = off)")
    ap.add_argument("--lm-vocab", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--json", help="write all numbers to this file")
    a = ap.parse_args()

    quran = load_quran(Path(a.quran_dir))
    q_train, q_test = split(quran)
    ar_bible, en_bible = load_bible(Path(a.bible_dir), "Arabic"), load_bible(Path(a.bible_dir), "English")
    _, ar_test = split(ar_bible)
    _, en_test = split(en_bible)
    corpora = {"Quran (vocalised)": q_test, "Quran, marks stripped": [strip_marks(x) for x in q_test],
               "Bible ar (unvocalised)": ar_test, "Bible en": en_test}
    print(f"Quran: {len(q_train):,} training / {len(q_test):,} held-out verses, "
          f"{sum(map(len, q_train)):,} training chars\n")
    res = {"quran_train_verses": len(q_train), "quran_test_verses": len(q_test)}

    # 1. how the patterns cut words ---------------------------------------------------------------
    print("## 1. Pre-tokenisation (held-out text)\n")
    print("| text | marks / chars | chunks / word default | chunks / word marks | words cut by a mark, default | marks |")
    print("|---|---:|---:|---:|---:|---:|")
    res["split"] = {}
    for name, texts in corpora.items():
        d, m = split_stats(texts, "default"), split_stats(texts, "marks")
        res["split"][name] = {"mark_share": mark_share(texts), "default": d, "marks": m}
        print(f"| {name} | {100 * mark_share(texts):.1f}% | {d['chunks_per_word']:.2f} | {m['chunks_per_word']:.2f} | "
              f"{100 * d['words_cut_by_marks']:.1f}% | {100 * m['words_cut_by_marks']:.1f}% |")

    # 2. tokenizers on vocalised text -------------------------------------------------------------
    print("\n## 2. BPE trained on the vocalised training verses — held-out vocalised verses\n")
    print("| vocab | split | merges learned | tokens / word | bytes / token | learned tokens letter+mark | mark-only | train s |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    res["quran_bpe"] = []
    text = "\n".join(q_train)
    stripped_train = strip_marks(text)
    for v in a.vocab_sizes:
        for pat in PATTERNS:
            t0 = time.time()
            tok = train_bpe(text, v, split_pattern=pat)
            dt = time.time() - t0
            s = compression_stats(tok, q_test)
            wm, om = marked_tokens(tok)
            res["quran_bpe"].append({"vocab": v, "split": pat, "merges": len(tok.merges), "stats": s, "letter_mark_tokens": wm,
                                     "mark_only_tokens": om, "train_s": dt})
            print(f"| {v} | {pat} | {len(tok.merges)} | {s['tokens_per_word']:.2f} | {s['bytes_per_token']:.2f} | {wm} | {om} | {dt:.1f} |")
        rtok = train_bpe(stripped_train, v)
        ref = compression_stats(rtok, corpora["Quran, marks stripped"])
        res["quran_bpe"].append({"vocab": v, "split": "stripped text (reference)", "merges": len(rtok.merges),
                                 "stats": ref})
        print(f"| {v} | *marks stripped from train + test* | {len(rtok.merges)} | {ref['tokens_per_word']:.2f} | "
              f"{ref['bytes_per_token']:.2f} | – | – | – |")

    # 3. control: unvocalised Arabic and English ------------------------------------------------------
    print("\n## 3. Control — text with (almost) no marks, vocab 1024\n")
    print("| text | identical merges | tokens default | tokens marks | Δ |")
    print("|---|---:|---:|---:|---:|")
    res["control"] = {}
    for name, (train_lines, test) in {"Bible ar (unvocalised)": (split(ar_bible)[0], ar_test),
                                      "Bible en": (split(en_bible)[0], en_test)}.items():
        tr = "\n".join(take(train_lines, a.control_chars))
        td, tm = train_bpe(tr, 1024), train_bpe(tr, 1024, split_pattern="marks")
        same = sum(x == y for x, y in zip(td.merges, tm.merges))
        nd, nm = count_tokens(td, test), count_tokens(tm, test)
        res["control"][name] = {"same_merges": same, "merges": len(td.merges), "tokens_default": nd, "tokens_marks": nm}
        print(f"| {name} | {same} / {len(td.merges)} | {nd:,} | {nm:,} | {100 * (nm - nd) / nd:+.2f}% |")

    # 4. language model -------------------------------------------------------------------------------
    if a.lm_steps:
        print(f"\n## 4. nano LM, {a.lm_steps} steps on the vocalised training verses, vocab {a.lm_vocab}\n")
        print("| seed | split | train tokens | held-out tokens | bits / byte | train s |")
        print("|---:|---|---:|---:|---:|---:|")
        res["lm"] = []
        for seed in a.seeds:
            for r in lm_experiment(q_train, q_test, a.lm_vocab, a.lm_steps, seed):
                res["lm"].append(r)
                print(f"| {seed} | {r['split']} | {r['train_tokens']:,} | {r['held_tokens']:,} | "
                      f"{r['bits_per_byte']:.3f} | {r['train_s']:.0f} |")

    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
