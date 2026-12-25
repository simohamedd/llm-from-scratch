import json
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_model, tiny_tok  # noqa: E402
from llm.export import save_pretrained  # noqa: E402
from llm.finetune import format_chat  # noqa: E402
from llm.hf_tokenizer import (_python_whitespace, bytes_to_unicode, chat_template, hf_split_pattern,  # noqa: E402
                              hf_tokenizer_json, load_hf_tokenizer, save_hf_tokenizer, token_bytes, token_string)
from llm.tokenizer import SPLIT_PATTERN, BPETokenizer  # noqa: E402

# strings where Python's `re` and a naive Oniguruma copy of the pattern disagree
TRICKY = ["Hello world", "I'll  don't   x\n\n  y", "tool_call_x __ a_b", "Ça va? 你好! 🙂 123456",
          "½ ² Ⅻ x½x 1²3", "مَرْحَبًا بِكُمْ", "e\u0301te\u0301 cafe\u0301", "a\x1cb\x1f c\u00a0d\u2003e\u3000f",
          "x\u203fy", "<|bos|><|user|>hi<|assistant|>yo<|eos|>", "\t\tx  \n", "", "  ", "'s's 1234567"]
# training text in which merges cross the places where the two regex dialects split differently
MIXED = (TEXT + " x½x 1²3 " * 40 + "e\u0301te\u0301 cafe\u0301 " * 40 + "مَرْحَبًا بِكُمْ " * 40
         + "a\x1cb a\x1fb " * 40 + "x\u203fy " * 40)


def _mixed_tok():
    t = BPETokenizer()
    t.train(MIXED, vocab_size=400)
    return t


def test_byte_map_is_printable_and_reversible():
    table = bytes_to_unicode()
    assert sorted(table) == list(range(256)) and len(set(table.values())) == 256
    assert all(c.isprintable() and not c.isspace() for c in table.values())
    assert table[ord(" ")] == "Ġ" and table[ord("\n")] == "Ċ" and table[ord("a")] == "a"
    for s in [" the", "é", "你好", "🙂"]:
        b = s.encode("utf-8")
        assert token_bytes(token_string(b)) == b
    assert token_string("é".encode()[:1]) == "Ã"           # half a character is still representable


def test_whitespace_class_is_exactly_pythons():
    body = _python_whitespace()
    cps = set()
    for a, b in re.findall(r"\\x\{([0-9A-F]+)\}(?:-\\x\{([0-9A-F]+)\})?", body):
        cps.update(range(int(a, 16), int(b or a, 16) + 1))
    assert cps == {c for c in range(sys.maxunicode + 1) if chr(c).isspace()}
    assert 0x1C in cps and 0x85 in cps and 0x200B not in cps   # the cases dialects disagree on


def test_tokenizer_json_structure_and_roundtrip(tmp_path):
    tok = tiny_tok()
    d = hf_tokenizer_json(tok)
    json.dumps(d)
    m = d["model"]
    assert m["type"] == "BPE" and m["ignore_merges"] is False and m["byte_fallback"] is False
    assert len(m["vocab"]) == 256 + len(tok.merges) and len(m["merges"]) == len(tok.merges)
    assert m["vocab"]["Ġ"] == ord(" ")
    first = min(tok.merges, key=tok.merges.get)                # merges are listed by rank
    assert m["merges"][0] == f"{token_string(tok.vocab[first[0]])} {token_string(tok.vocab[first[1]])}"
    assert {t["content"]: t["id"] for t in d["added_tokens"]} == tok.special_tokens
    assert all(t["special"] and not t["normalized"] for t in d["added_tokens"])
    assert d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == hf_split_pattern()
    save_hf_tokenizer(tok, tmp_path, model_max_length=32)
    back = load_hf_tokenizer(tmp_path)
    assert back.merges == tok.merges and back.special_tokens == tok.special_tokens
    for s in TRICKY:
        assert back.encode(s) == tok.encode(s)
    d["model"]["merges"] = [m.split(" ") for m in d["model"]["merges"]]     # tokenizers >= 0.20 spelling
    (tmp_path / "pairs.json").write_text(json.dumps(d))
    assert load_hf_tokenizer(tmp_path / "pairs.json").merges == tok.merges
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert cfg["eos_token"] == "<|eos|>" and cfg["model_max_length"] == 32 and cfg["chat_template"]
    with pytest.raises(NotImplementedError):
        hf_split_pattern(r"\w+")


def test_duplicate_byte_strings_warn_and_still_load(tmp_path):
    tok = BPETokenizer()
    tok.merges = {(97, 98): 256, (256, 99): 257, (98, 99): 258, (97, 258): 259}   # 257 and 259 are both b"abc"
    for (a, b), i in tok.merges.items():
        tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
    tok.special_tokens = {"<|eos|>": 260}
    with pytest.warns(UserWarning, match="1 token"):
        save_hf_tokenizer(tok, tmp_path)
    assert load_hf_tokenizer(tmp_path).merges == tok.merges


def test_huggingface_tokenizers_encodes_identically(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    for tok in (tiny_tok(), _mixed_tok()):
        save_hf_tokenizer(tok, tmp_path)
        hf = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
        assert hf.get_vocab_size() == tok.vocab_size
        for s in TRICKY + [MIXED[:3000]]:
            ids = hf.encode(s).ids
            assert ids == tok.encode(s), repr(s)
            assert hf.decode(ids, skip_special_tokens=False) == tok.decode(ids)


def test_naive_regex_copy_would_be_wrong():
    """Pasting Python's pattern unchanged into tokenizer.json gives different tokens."""
    tokenizers = pytest.importorskip("tokenizers")
    tok = _mixed_tok()
    d = hf_tokenizer_json(tok)
    d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = SPLIT_PATTERN
    naive = tokenizers.Tokenizer.from_str(json.dumps(d))
    s = "½ ² Ⅻ x½x 1²3"                # Python: '½' is a letter-like `[^\W\d_]` char -> ' x½x' is one chunk
    assert naive.encode(s).ids != tok.encode(s)
    naive_split = tokenizers.pre_tokenizers.Split(tokenizers.Regex(SPLIT_PATTERN), "isolated")
    good_split = tokenizers.pre_tokenizers.Split(tokenizers.Regex(hf_split_pattern()), "isolated")
    for s in ["a\x1c\x1c!", "e\u0301t", "x\u203fy"]:      # Python: \x1c is whitespace, marks and '‿' are not \w
        assert [t for t, _ in good_split.pre_tokenize_str(s)] == re.findall(SPLIT_PATTERN, s)
        assert [t for t, _ in naive_split.pre_tokenize_str(s)] != re.findall(SPLIT_PATTERN, s), repr(s)


def test_split_pattern_matches_python_on_every_assigned_bmp_character():
    tokenizers = pytest.importorskip("tokenizers")
    split = tokenizers.pre_tokenizers.Split(tokenizers.Regex(hf_split_pattern()), "isolated")
    pat = re.compile(SPLIT_PATTERN)
    # skip surrogates and unassigned code points (Oniguruma may know a newer Unicode version than Python)
    cps = [c for c in range(0x10000) if unicodedata.category(chr(c)) not in ("Cs", "Cn")]
    for i in range(0, len(cps), 4000):
        s = "".join(f"x{chr(c)}x 1{chr(c)}1 {chr(c)}{chr(c)} '{chr(c)}" for c in cps[i:i + 4000])
        assert pat.findall(s) == [t for t, _ in split.pre_tokenize_str(s)]


def test_auto_tokenizer_loads_the_export_and_generates(tmp_path):
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size).eval()
    save_pretrained(model, tmp_path, tokenizer=tok)
    assert not (tmp_path / "tokenizer.json").exists()                       # opt-in: default unchanged
    with pytest.raises(ValueError):
        save_pretrained(model, tmp_path / "x", hf_tokenizer=True)
    config = save_pretrained(model, tmp_path, tokenizer=tok, hf_tokenizer=True)
    assert config["eos_token_id"] == tok.token_id("<|eos|>")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hf_tok = transformers.AutoTokenizer.from_pretrained(tmp_path)
        hf_model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    for s in TRICKY:
        assert hf_tok(s)["input_ids"] == tok.encode(s)
    assert hf_tok.eos_token_id == tok.token_id("<|eos|>") and hf_tok.pad_token == "<|pad|>"
    msgs = [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "And?"}]
    text = hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text == format_chat(msgs, add_generation_prompt=True)
    ids = tok.encode("The quick")
    with torch.no_grad():
        gen = hf_model.generate(torch.tensor([ids]), max_new_tokens=8, do_sample=False,
                                eos_token_id=None, pad_token_id=tok.token_id("<|pad|>"))
        seq = torch.tensor([ids])
        for _ in range(8):
            seq = torch.cat([seq, model(seq, all_logits=True)[0][:, -1:].argmax(-1)], 1)
    assert gen[0].tolist() == seq[0].tolist()
    assert hf_tok.decode(gen[0]) == tok.decode(seq[0].tolist())


def test_chat_template_needs_chat_tokens():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train("hello hello", vocab_size=260)
    assert chat_template(tok) is None
