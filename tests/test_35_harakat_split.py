import json
import re
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT  # noqa: E402
from llm.hf_tokenizer import hf_split_pattern, load_hf_tokenizer, save_hf_tokenizer  # noqa: E402
from llm.multilingual import (is_mark, mark_share, parse_quran_json, split_stats, strip_marks,  # noqa: E402
                              train_bpe)
from llm.tokenizer import SPLIT_PATTERN, BPETokenizer, mark_runs, marks_split_pattern  # noqa: E402

# fully vocalised Arabic (Al-Fatiha, Uthmani script): almost every letter carries a haraka
VOCALISED = ["بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ", "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ", "ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
             "مَٰلِكِ يَوْمِ ٱلدِّينِ", "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ", "ٱهْدِنَا ٱلصِّرَٰطَ ٱلْمُسْتَقِيمَ"]


def test_marks_pattern_keeps_words_whole_and_changes_nothing_else():
    marks = re.compile(marks_split_pattern())
    default = re.compile(SPLIT_PATTERN)
    assert default.findall("بِسْمِ") == ["ب", "ِ", "س", "ْ", "م", "ِ"]                    # cut at every haraka
    assert marks.findall("بِسْمِ ٱللَّهِ") == ["بِسْمِ", " ٱللَّهِ"]
    assert marks.findall("café au lait") == ["café", " au", " lait"]          # NFD accent
    assert marks.findall("नमस्ते दुनिया") == ["नमस्ते", " दुनिया"]                            # Devanagari (Mn + Mc)
    assert marks.findall(" ْx 1َ") == default.findall(" ْx 1َ")     # no letter before: as before
    for s in [TEXT, "Hello, world! it's 2026 — tool_call_id=7\n\n  x", "البيت كبير. الشمس تشرق"]:
        assert marks.findall(s) == default.findall(s)                                    # no marks: identical
    for s in VOCALISED + [TEXT]:
        assert "".join(marks.findall(s)) == s                                            # nothing dropped


def test_mark_runs_cover_exactly_the_combining_marks():
    runs = mark_runs()
    inside = {c for a, b in runs for c in range(a, b + 1)}
    assert all(unicodedata.category(chr(c))[0] == "M" for c in inside)
    assert all(c in inside for c in range(0x10000) if unicodedata.category(chr(c))[0] == "M")
    assert {0x064E, 0x0651, 0x0652, 0x0670, 0x0301, 0x093E} <= inside and 0x0627 not in inside


def test_tokenizer_option_trains_saves_and_loads(tmp_path):
    corpus = " ".join(VOCALISED * 20)
    tok = BPETokenizer(split_pattern="marks")
    tok.train(corpus, vocab_size=330)
    assert tok.split_pattern == marks_split_pattern()
    fast = train_bpe(corpus, 330, split_pattern="marks")
    assert list(fast.merges.items()) == list(tok.merges.items())         # fast trainer = reference trainer
    tok.save(tmp_path / "m.json")
    back = BPETokenizer.load(tmp_path / "m.json")
    assert back.split_pattern == tok.split_pattern
    for s in VOCALISED + ["Ça va? 你好! 🙂"]:
        assert back.encode(s) == tok.encode(s) and back.decode(back.encode(s)) == s
    plain = BPETokenizer()
    plain.train(TEXT, vocab_size=300)
    plain.save(tmp_path / "d.json")
    assert "split_pattern" not in json.loads((tmp_path / "d.json").read_text())     # default file format unchanged
    assert BPETokenizer(split_pattern="default").split_pattern == SPLIT_PATTERN == BPETokenizer.load(
        tmp_path / "d.json").split_pattern


def test_marks_pattern_compresses_vocalised_text():
    corpus = " ".join(VOCALISED * 20)
    default, marks = train_bpe(corpus, 400), train_bpe(corpus, 400, split_pattern="marks")
    n_default = sum(len(default.encode(s)) for s in VOCALISED)
    n_marks = sum(len(marks.encode(s)) for s in VOCALISED)
    assert n_marks < n_default / 2

    def letter_then_mark(tok):
        out = 0
        for i in tok.merges.values():
            s = tok.vocab[i].decode("utf-8", errors="ignore")
            out += any(a.isalpha() and is_mark(b) for a, b in zip(s, s[1:]))
        return out
    assert letter_then_mark(default) == 0 < letter_then_mark(marks)      # default can never merge across a mark


def test_measurement_helpers():
    assert strip_marks("بِسْمِ ٱللَّهِ") == "بسم ٱلله" and strip_marks("café") == "cafe"
    assert mark_share(["ab"]) == 0 and abs(mark_share(["بِ"]) - 0.5) < 1e-12
    d = split_stats(VOCALISED, "default")
    m = split_stats(VOCALISED + ["ۚ"], "marks")                          # a lone pause sign is no cut
    assert d["words_cut_by_marks"] == 1.0 and d["chunks_per_word"] > 4
    assert m["words_cut_by_marks"] == 0.0 and m["chunks_per_word"] == 1.0
    assert split_stats(["The cat sat."])["words_cut_by_marks"] == 0.0
    js = json.dumps({"index": "001", "verse": {"verse_2": "ٱلْحَمْدُ  لِلَّهِ", "verse_1": "﻿بِسْمِ ٱللَّهِ",
                                               "verse_10": "x"}, "count": 3})
    assert parse_quran_json(js) == ["بِسْمِ ٱللَّهِ", "ٱلْحَمْدُ لِلَّهِ", "x"]       # numeric order, BOM dropped


def test_hf_export_keeps_the_marks_pattern(tmp_path):
    tok = train_bpe(" ".join(VOCALISED * 20) + " " + TEXT, 450, split_pattern="marks")
    save_hf_tokenizer(tok, tmp_path)
    d = json.loads((tmp_path / "tokenizer.json").read_text())
    assert d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == hf_split_pattern(marks_split_pattern())
    assert hf_split_pattern(marks_split_pattern()) != hf_split_pattern()
    back = load_hf_tokenizer(tmp_path)
    assert back.split_pattern == marks_split_pattern() and back.merges == tok.merges
    tokenizers = pytest.importorskip("tokenizers")
    hf = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    for s in VOCALISED + ["café नमस्ते", TEXT[:500]]:
        assert hf.encode(s).ids == tok.encode(s), s


def test_hf_marks_pattern_matches_python_on_every_assigned_bmp_character():
    tokenizers = pytest.importorskip("tokenizers")
    split = tokenizers.pre_tokenizers.Split(tokenizers.Regex(hf_split_pattern(marks_split_pattern())), "isolated")
    pat = re.compile(marks_split_pattern())
    cps = [c for c in range(0x10000) if unicodedata.category(chr(c)) not in ("Cs", "Cn")]
    for i in range(0, len(cps), 4000):
        s = "".join(f"x{chr(c)}x 1{chr(c)}1 {chr(c)}{chr(c)} 'b{chr(c)}َ" for c in cps[i:i + 4000])
        assert pat.findall(s) == [t for t, _ in split.pre_tokenize_str(s)]
