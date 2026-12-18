import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT  # noqa: E402
from llm.multilingual import (compression_stats, count_tokens, mix_weights, parallel_split, parity,  # noqa: E402
                              parse_bible_xml, script_of, temperature_mix, train_bpe, vocab_by_script)
from llm.tokenizer import BPETokenizer  # noqa: E402

# a tiny parallel corpus: the same sentences in English, French and Arabic
PARALLEL = {
    "en": ["The house is big.", "I read a book every day.", "The children play in the garden.",
           "We drink water and eat bread.", "The sun rises in the morning."],
    "fr": ["La maison est grande.", "Je lis un livre chaque jour.", "Les enfants jouent dans le jardin.",
           "Nous buvons de l'eau et mangeons du pain.", "Le soleil se lève le matin."],
    "ar": ["البيت كبير.", "أقرأ كتابا كل يوم.", "الأطفال يلعبون في الحديقة.",
           "نشرب الماء ونأكل الخبز.", "الشمس تشرق في الصباح."],
}


def _text(lang, reps=30):
    return " ".join(PARALLEL[lang] * reps)


def test_fast_trainer_gives_the_reference_merges():
    mixed = _text("en", 8) + " " + _text("fr", 8) + " " + _text("ar", 8) + " aaaa aaa abab ababab"
    for text, vocab in [(TEXT, 300), (TEXT, 420), (mixed, 500)]:
        ref = BPETokenizer()
        ref.train(text, vocab_size=vocab)
        fast = train_bpe(text, vocab)
        assert list(ref.merges.items()) == list(fast.merges.items())       # same merges, same order
        assert ref.special_tokens == fast.special_tokens and ref.vocab == fast.vocab
        for s in PARALLEL["ar"] + ["Ça va? 你好! 🙂 123456"]:
            assert fast.encode(s) == ref.encode(s) and fast.decode(fast.encode(s)) == s


def test_fast_trainer_saves_and_loads(tmp_path):
    tok = train_bpe(_text("fr") + _text("ar"), 400)
    tok.save(tmp_path / "t.json")
    back = BPETokenizer.load(tmp_path / "t.json")
    s = "Le soleil se lève — الشمس تشرق"
    assert back.encode(s) == tok.encode(s) and back.decode(back.encode(s)) == s


def test_count_tokens_and_stats_match_encode():
    tok = train_bpe(_text("en") + _text("fr"), 400)
    texts = PARALLEL["en"] + PARALLEL["fr"] + PARALLEL["ar"]
    n = sum(len(tok.encode(t, allow_special=False)) for t in texts)
    assert count_tokens(tok, texts) == n
    st = compression_stats(tok, PARALLEL["ar"])
    assert st["bytes"] == sum(len(t.encode()) for t in PARALLEL["ar"]) and st["chars"] == sum(map(len, PARALLEL["ar"]))
    assert abs(st["bytes_per_token"] - st["bytes"] / st["tokens"]) < 1e-12


def test_unseen_script_falls_back_to_bytes_and_parity_shows_it():
    en_tok = train_bpe(_text("en"), 400)
    # no Arabic merge was learned: every Arabic UTF-8 byte is its own token (2 per letter)
    assert compression_stats(en_tok, PARALLEL["ar"])["bytes_per_token"] == 1.0
    p_en = parity(en_tok, PARALLEL)
    assert p_en["en"] == 1.0 and p_en["ar"] > 1.5 and p_en["fr"] > 1.0
    shared = train_bpe(_text("en") + " " + _text("fr") + " " + _text("ar"), 600)
    p_shared = parity(shared, PARALLEL)
    assert p_shared["ar"] < p_en["ar"] and p_shared["fr"] < p_en["fr"]       # sharing the vocab closes the gap


def test_mix_weights_and_temperature_sampling():
    sizes = {"en": 1000, "fr": 200, "ar": 50}
    w1, w0, w3 = mix_weights(sizes, 1.0), mix_weights(sizes, 0.0), mix_weights(sizes, 0.3)
    assert abs(w1["en"] - 1000 / 1250) < 1e-12 and all(abs(v - 1 / 3) < 1e-12 for v in w0.values())
    assert abs(sum(w3.values()) - 1) < 1e-12 and w1["ar"] < w3["ar"] < w0["ar"]   # α flattens the mix
    corpora = {"en": ["english line"] * 100, "ar": ["سطر عربي"] * 5}
    text, taken = temperature_mix(corpora, 2000, alpha=0.0)
    assert abs(taken["en"] - 1000) < 20 and abs(taken["ar"] - 1000) < 20      # equal shares
    assert text.count("سطر عربي") > 5                                          # the small corpus was up-sampled
    _, natural = temperature_mix(corpora, 2000, alpha=1.0)
    assert natural["ar"] < natural["en"] / 10


def test_script_of_and_vocab_by_script():
    assert script_of(b" the") == "latin" and script_of(" élève".encode()) == "latin"
    assert script_of("ال".encode()) == "arabic" and script_of("شَ".encode()) == "arabic"   # with a haraka
    assert script_of(b".") == "other" and script_of(b" ") == "other" and script_of("你".encode()) == "other"
    assert script_of("aب".encode()) == "mixed" and script_of("ب".encode()[:1]) == "partial"
    en = vocab_by_script(train_bpe(_text("en"), 350))
    ar_tok = train_bpe(_text("ar"), 350)
    ar = vocab_by_script(ar_tok)
    assert en["arabic"] == 0 and en["latin"] > 0
    assert ar["latin"] == 0 and ar["arabic"] + ar["partial"] > 0
    assert sum(ar.values()) == len(ar_tok.merges) > 0          # every learned token counted once


def test_parse_bible_xml_and_parallel_split():
    def xml(lang, verses):
        segs = "".join(f'<seg id="b.GEN.1.{i}" type="verse">\n   {v}\n </seg>' for i, v in verses)
        return f'<cesDoc><text><body lang="{lang}">{segs}</body></text></cesDoc>'
    en = parse_bible_xml(xml("en", [(1, "In the  beginning &amp; more"), (2, "two"), (3, "three"), (4, " ")]))
    fr = parse_bible_xml(xml("fr", [(1, "Au commencement"), (3, "trois"), (4, "quatre")]))
    assert en == {"b.GEN.1.1": "In the beginning & more", "b.GEN.1.2": "two", "b.GEN.1.3": "three"}
    train, test = parallel_split({"en": en, "fr": fr}, every=2)
    assert test == {"en": ["In the beginning & more"], "fr": ["Au commencement"]}   # aligned, verse 2 dropped
    assert train == {"en": ["three"], "fr": ["trois"]}
