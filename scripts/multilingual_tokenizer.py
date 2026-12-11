"""Multilingual tokenizer experiment: English / French / Arabic compression on parallel text.

    python scripts/multilingual_tokenizer.py                       # experiments 1-3 (a minute or two on CPU)
    python scripts/multilingual_tokenizer.py --vocab-sizes 512 1024 --sample-chars 200000   # quicker
    python scripts/multilingual_tokenizer.py --json results.json

Data: the verse-aligned Bible corpus (Christodoulopoulos & Steedman 2015), downloaded once into
data/bible/. Every 10th verse is held out; all numbers are measured on those held-out verses, which
are translations of each other, so "tokens per verse" compares the cost of the *same* content.

Experiments
  1. raw UTF-8: bytes per character before any merge (Arabic letters are 2 bytes)
  2. monolingual tokenizers (en / fr / ar) vs one shared tokenizer on an equal mix, at each vocab size
  3. imbalanced data (en : fr : ar = 100 : 20 : 5 available) mixed with α = 1, 0.5, 0.3, 0
     (p_i ∝ n_i^α): parity vs English and how the vocabulary is split between scripts
  4. (opt-in, --lm-steps N) train the same nano model on the same en+fr+ar text with an English-only
     tokenizer and with a shared one, and compare bits per byte per language on the held-out verses

    python scripts/multilingual_tokenizer.py --vocab-sizes 1024 --alphas 1 0 --lm-steps 400
"""
import argparse
import json
import random
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.multilingual import (compression_stats, parallel_split, parity, parse_bible_xml,  # noqa: E402
                              temperature_mix, train_bpe, vocab_by_script)

URL = "https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/{}.xml"
LANGS = {"en": "English", "fr": "French", "ar": "Arabic"}


def load(data_dir: Path) -> dict[str, dict[str, str]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for code, name in LANGS.items():
        f = data_dir / f"{name}.xml"
        if not f.exists():
            print(f"downloading {URL.format(name)}")
            urllib.request.urlretrieve(URL.format(name), f)
        out[code] = parse_bible_xml(f.read_text(encoding="utf-8"))
    return out


def take(lines: list[str], n_chars: int) -> list[str]:
    out, n = [], 0
    for x in lines:
        if n >= n_chars:
            break
        out.append(x)
        n += len(x) + 1
    return out


def measure(tok, test):
    stats = {lang: compression_stats(tok, texts) for lang, texts in test.items()}
    par = parity(tok, test)
    n_verses = len(next(iter(test.values())))
    for lang in stats:
        stats[lang]["tokens_per_verse"] = stats[lang]["tokens"] / n_verses
        stats[lang]["parity"] = par[lang]
    return stats


def encode(tok, text: str) -> list[int]:
    """tok.encode(text) (no special tokens) with each distinct chunk encoded once."""
    cache, out = {}, []
    for chunk in tok._pattern.findall(text):
        if chunk not in cache:
            cache[chunk] = tok._encode_chunk(chunk.encode("utf-8"))
        out.extend(cache[chunk])
    return out


def lm_experiment(train, test, vocab: int, sample_chars: int, steps: int, lm_chars: int) -> list[dict]:
    """Same nano model, same en+fr+ar training text, two tokenizers: bits per byte per language."""
    from llm.config import PRESETS
    from llm.data import TokenDataset
    from llm.evaluate import perplexity
    from llm.model import GPT
    from llm.trainer import TrainConfig, train as train_model

    lines = [x for lang in LANGS for x in take(train[lang], lm_chars // 3)]
    random.Random(0).shuffle(lines)                       # languages interleaved, not in blocks
    text = "\n".join(lines)
    equal = "\n".join("\n".join(take(train[lang], sample_chars // 3)) for lang in LANGS)
    toks = {"en only": train_bpe("\n".join(take(train["en"], sample_chars)), vocab),
            "en+fr+ar (1/3 each)": train_bpe(equal, vocab)}
    rows = []
    for name, tok in toks.items():
        ids = torch.tensor(encode(tok, text), dtype=torch.long)
        cfg = PRESETS["nano"]
        cfg.vocab_size = tok.vocab_size
        ds = TokenDataset(ids, cfg.context_length)
        torch.manual_seed(0)
        model = GPT(cfg)
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            tc = TrainConfig(max_steps=steps, batch_size=32, eval_every=steps, warmup_steps=min(100, steps // 10),
                             out_dir=d)
            model = train_model(model, ds, tc, device="cpu")
        dt = time.time() - t0
        row = {"tokenizer": name, "train_tokens": len(ids), "train_s": dt, "lang": {}}
        for lang, verses in test.items():
            held = torch.tensor(encode(tok, "\n".join(verses)), dtype=torch.long)
            r = perplexity(model, held, tokenizer=tok)
            row["lang"][lang] = {"tokens": len(held), "bits_per_byte": r["bits_per_byte"], "loss": r["loss"]}
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/bible")
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--sample-chars", type=int, default=600_000, help="tokenizer training chars (every tokenizer)")
    ap.add_argument("--mix-vocab", type=int, default=2048, help="vocab size of the imbalanced-mix experiment")
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.0])
    ap.add_argument("--lm-steps", type=int, default=0, help="also train a nano LM per tokenizer (0 = off)")
    ap.add_argument("--lm-vocab", type=int, default=1024)
    ap.add_argument("--lm-chars", type=int, default=1_500_000, help="LM training text (equal en/fr/ar)")
    ap.add_argument("--json", help="write all numbers to this file")
    a = ap.parse_args()

    train, test = parallel_split(load(Path(a.data_dir)))
    n_test = len(test["en"])
    print(f"{len(train['en']):,} training / {n_test:,} held-out parallel verses per language\n")
    results = {"n_test_verses": n_test}

    # 1. raw bytes ---------------------------------------------------------------------------
    print("## 1. Raw UTF-8 (no merges)\n\n| lang | chars / verse | bytes / char | bytes / verse |\n|---|---:|---:|---:|")
    results["raw"] = {}
    for lang, texts in test.items():
        c, b = sum(map(len, texts)), sum(len(t.encode()) for t in texts)
        results["raw"][lang] = {"chars_per_verse": c / n_test, "bytes_per_char": b / c, "bytes_per_verse": b / n_test}
        print(f"| {lang} | {c / n_test:.1f} | {b / c:.2f} | {b / n_test:.1f} |")

    # 2. monolingual vs shared -----------------------------------------------------------------
    print("\n## 2. Tokens per held-out verse (parity = tokens / English tokens)\n")
    print("| vocab | tokenizer trained on | en | fr | ar | fr parity | ar parity | train s |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    results["mono_vs_mixed"] = []
    equal_mix = {lang: "\n".join(take(train[lang], a.sample_chars // 3)) for lang in LANGS}
    for v in a.vocab_sizes:
        corpora = {f"{lang} only": "\n".join(take(train[lang], a.sample_chars)) for lang in LANGS}
        corpora["en+fr+ar (1/3 each)"] = "\n".join(equal_mix.values())
        for name, text in corpora.items():
            t0 = time.time()
            tok = train_bpe(text, v)
            dt = time.time() - t0
            s = measure(tok, test)
            results["mono_vs_mixed"].append({"vocab": v, "trained_on": name, "train_s": dt, "stats": s})
            print(f"| {v} | {name} | {s['en']['tokens_per_verse']:.1f} | {s['fr']['tokens_per_verse']:.1f} | "
                  f"{s['ar']['tokens_per_verse']:.1f} | {s['fr']['parity']:.2f} | {s['ar']['parity']:.2f} | {dt:.1f} |")

    # 3. imbalanced data + temperature sampling --------------------------------------------------
    avail = {"en": 1.0, "fr": 0.2, "ar": 0.05}
    pool = {lang: take(train[lang], int(sum(len(x) + 1 for x in train[lang]) * f)) for lang, f in avail.items()}
    print(f"\n## 3. Imbalanced data (en : fr : ar = 100 : 20 : 5 available), vocab {a.mix_vocab}, "
          f"{a.sample_chars:,} training chars\n")
    print("| α | share en / fr / ar | en tok/verse | fr | ar | fr parity | ar parity | ar bytes/token | "
          "vocab latin / arabic / other / partial |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    results["temperature"] = []
    for alpha in a.alphas:
        text, taken = temperature_mix(pool, a.sample_chars, alpha)
        tok = train_bpe(text, a.mix_vocab)
        s = measure(tok, test)
        vs = vocab_by_script(tok)
        tot = sum(taken.values())
        share = " / ".join(f"{100 * taken[lang] / tot:.0f}%" for lang in LANGS)
        results["temperature"].append({"alpha": alpha, "taken_chars": taken, "stats": s, "vocab_scripts": dict(vs)})
        print(f"| {alpha} | {share} | {s['en']['tokens_per_verse']:.1f} | {s['fr']['tokens_per_verse']:.1f} | "
              f"{s['ar']['tokens_per_verse']:.1f} | {s['fr']['parity']:.2f} | {s['ar']['parity']:.2f} | "
              f"{s['ar']['bytes_per_token']:.2f} | {vs['latin']} / {vs['arabic']} / {vs['other'] + vs['mixed']} / "
              f"{vs['partial']} |")

    # 4. language model ---------------------------------------------------------------------------
    if a.lm_steps:
        print(f"\n## 4. nano LM, {a.lm_steps} steps on {a.lm_chars:,} chars of en+fr+ar, vocab {a.lm_vocab}\n")
        rows = lm_experiment(train, test, a.lm_vocab, a.sample_chars, a.lm_steps, a.lm_chars)
        results["lm"] = rows
        print("| tokenizer | train tokens | en bits/byte | fr bits/byte | ar bits/byte | ar held-out tokens | train s |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            L = r["lang"]
            print(f"| {r['tokenizer']} | {r['train_tokens']:,} | {L['en']['bits_per_byte']:.3f} | "
                  f"{L['fr']['bits_per_byte']:.3f} | {L['ar']['bits_per_byte']:.3f} | {L['ar']['tokens']:,} | "
                  f"{r['train_s']:.0f} |")

    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
