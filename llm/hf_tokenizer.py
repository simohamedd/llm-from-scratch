"""Advanced — write our byte-level BPE as a Hugging Face `tokenizer.json` (so `AutoTokenizer` loads it).

`llm/export.py` makes the *weights* loadable by `transformers`, but a model is useless without the exact
tokenizer it was trained with. The ecosystem's format is the `tokenizers` library's `tokenizer.json`:
one JSON file describing a pipeline

    normalizer -> pre_tokenizer -> model -> post_processor          (encode)
    model ids  -> decoder                                           (decode)

plus `added_tokens` (our special tokens). Our tokenizer maps onto it piece by piece:

  pre_tokenizer  Sequence[ Split(our regex, "Isolated"), ByteLevel(use_regex=False) ]
                 Split cuts the text into the same chunks as `SPLIT_PATTERN.findall`; ByteLevel then turns
                 each chunk's UTF-8 bytes into printable characters (see `bytes_to_unicode`).
  model          BPE: `vocab` (string -> id) + `merges` in *rank* order. Our merge with new id 256 + k is
                 rank k, and HF's BPE — like ours — repeatedly applies the lowest-rank pair present.
                 `ignore_merges` must stay False (Llama 3 sets it True: a chunk that is a whole vocab
                 entry is taken directly, which can differ from what the merges would produce).
  decoder        ByteLevel: printable characters -> bytes -> UTF-8 text.
  added_tokens   `<|bos|>`, `<|eos|>`, ... with `special: true`. Like `BPETokenizer.encode`, they are
                 split out of the text *before* the regex runs.

Two details are the whole difficulty:

1. Printable bytes. A BPE vocab in JSON needs strings, but tokens are byte strings that are often not
   valid UTF-8 (half of "é"). GPT-2's trick: map each of the 256 bytes to a visible Unicode character —
   printable ASCII / Latin-1 bytes map to themselves, the 68 others (control chars, space...) to
   U+0100 upwards. So the space byte is "Ġ" and "Ġthe" is the token " the".

2. The regex dialect. We split with Python's `re`; `tokenizers` uses Oniguruma. `\\w`, `\\d`, `\\s` do not
   mean exactly the same thing in both (Python's `\\s` includes U+001C..U+001F, Oniguruma's doesn't;
   classes like `[^\\W\\d_]` need care), so `hf_split_pattern()` rewrites our pattern with explicit Unicode
   categories that are equal *by construction* to Python's classes: `[^\\W\\d_]` = `[\\p{L}\\p{Nl}\\p{No}]`,
   `\\d` = `\\p{Nd}`, `\\w` = `[\\p{L}\\p{N}_]`, and `\\s` = the explicit list of characters Python calls
   whitespace (tests check every code point). Combining marks (Arabic harakat, a decomposed accent) are
   not word characters in Python, so they land in the punctuation branch — on both sides.

If two different merges produced the same byte string (possible in byte-level BPE, but rare), the HF
vocab (a dict from string) could only hold one id for it; `hf_tokenizer_json` warns and counts them.
`load_hf_tokenizer()` reads a file written here back into a `BPETokenizer` (round-trip check).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

from .tokenizer import SPLIT_PATTERN, BPETokenizer, mark_runs, marks_split_pattern


# ------------------------------------------------------------------ bytes <-> printable characters
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible map from the 256 byte values to 256 printable Unicode characters."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)                 # printable: stays itself
        else:
            table[b] = chr(256 + n)           # control / space / soft hyphen...: shifted to U+0100+
            n += 1
    return table


BYTE_TO_CHAR = bytes_to_unicode()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}


def token_string(data: bytes) -> str:
    """How a token's bytes are spelled in tokenizer.json (b' the' -> 'Ġthe')."""
    return "".join(BYTE_TO_CHAR[b] for b in data)


def token_bytes(s: str) -> bytes:
    return bytes(CHAR_TO_BYTE[c] for c in s)


# ------------------------------------------------------------------ the pre-tokenisation regex
def _python_whitespace() -> str:
    """Python's `\\s` (str.isspace) as an explicit character class body, consecutive runs as ranges."""
    cps = [c for c in range(sys.maxunicode + 1) if chr(c).isspace()]
    runs, start = [], cps[0]
    for prev, cur in zip(cps, cps[1:] + [None]):
        if cur != prev + 1:
            runs.append((start, prev))
            start = cur
    return "".join(f"\\x{{{a:X}}}" if a == b else f"\\x{{{a:X}}}-\\x{{{b:X}}}" for a, b in runs)


def hf_split_pattern(pattern: str = SPLIT_PATTERN) -> str:
    """Our Python-`re` split pattern rewritten for Oniguruma with identical character classes.

    Supports `SPLIT_PATTERN` and `marks_split_pattern()`; for the latter the mark class is written
    out as the same explicit code point runs Python uses, so the two agree by construction."""
    letters = r"[\p{L}\p{Nl}\p{No}]"
    if pattern == SPLIT_PATTERN:
        word = letters + "+"                                         # ' ?[^\W\d_]+'
    elif pattern == marks_split_pattern():
        marks = "".join(f"\\x{{{a:X}}}" if a == b else f"\\x{{{a:X}}}-\\x{{{b:X}}}" for a, b in mark_runs())
        word = rf"{letters}(?:{letters}|[{marks}])*"                 # ' ?[^\W\d_](?:[^\W\d_]|[marks])*'
    else:
        raise NotImplementedError("only SPLIT_PATTERN and marks_split_pattern() have a checked translation")
    ws = _python_whitespace()
    return ("'(?:[sdmt]|ll|ve|re)"                    # contractions, unchanged
            rf"| ?{word}"                              # letter runs (+ marks after a letter, opt-in)
            r"| ?\p{Nd}{1,3}"                          # ' ?\d{1,3}'    : up to 3 digits
            rf"| ?[^{ws}\p{{L}}\p{{N}}]+"              # ' ?(?:[^\s\w]|_)+' : punctuation (and '_') runs
            rf"|[{ws}]+(?![^{ws}])"                    # '\s+(?!\S)'    : whitespace not before a word
            rf"|[{ws}]+")                              # '\s+'


# ------------------------------------------------------------------ tokenizer.json
def hf_tokenizer_json(tok: BPETokenizer) -> dict:
    """The `tokenizers` pipeline equivalent to `tok`, as a dict ready for json.dump."""
    vocab, dupes = {}, 0
    for i in sorted(tok.vocab):
        s = token_string(tok.vocab[i])
        if s in vocab:
            dupes += 1                        # same bytes reached by two different merge paths
            continue
        vocab[s] = i
    if dupes:
        warnings.warn(f"{dupes} token(s) share their bytes with an earlier token; the HF vocab keeps the first id, "
                      "so encodings that use the later id will differ (decoding is unaffected)")
    merges = [f"{token_string(tok.vocab[a])} {token_string(tok.vocab[b])}"
              for (a, b), _ in sorted(tok.merges.items(), key=lambda kv: kv[1])]
    added = [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True} for s, i in sorted(tok.special_tokens.items(), key=lambda kv: kv[1])]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": hf_split_pattern(tok.split_pattern)}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ]},
        "post_processor": None,               # we add no BOS automatically: the chat template writes it
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": False, "vocab": vocab, "merges": merges},
    }


def chat_template(tok: BPETokenizer) -> str | None:
    """Jinja version of `llm.finetune.format_chat`, so `apply_chat_template` builds the same prompt."""
    if not {"<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"} <= set(tok.special_tokens):
        return None
    return ("{{ '<|bos|>' }}"
            "{% for m in messages %}"
            "{% if m['role'] == 'user' %}{{ '<|user|>' + m['content'] }}"
            "{% else %}{{ '<|assistant|>' + m['content'] }}"
            "{% if m['role'] == 'assistant' %}{{ '<|eos|>' }}{% endif %}{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}")


def special_token_ids(tok: BPETokenizer) -> dict[str, int]:
    """bos / eos / pad ids for config.json and generation_config.json (only those that exist)."""
    names = {"bos": "<|bos|>", "eos": "<|eos|>", "pad": "<|pad|>"}
    return {f"{k}_token_id": tok.special_tokens[v] for k, v in names.items() if v in tok.special_tokens}


def save_hf_tokenizer(tok: BPETokenizer, out_dir: str | Path, model_max_length: int | None = None) -> None:
    """Write tokenizer.json + tokenizer_config.json + special_tokens_map.json for AutoTokenizer."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(hf_tokenizer_json(tok), ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    special = {k: v for k, v in {"bos_token": "<|bos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>"}.items()
               if v in tok.special_tokens}
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False,
              "add_bos_token": False, "add_eos_token": False, **special,
              "added_tokens_decoder": {str(i): {"content": s, "special": True, "normalized": False,
                                                "lstrip": False, "rstrip": False, "single_word": False}
                                       for s, i in tok.special_tokens.items()}}
    if model_max_length:
        config["model_max_length"] = model_max_length
    template = chat_template(tok)
    if template:
        config["chat_template"] = template
    (out / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps(special, indent=2) + "\n", encoding="utf-8")


def load_hf_tokenizer(path: str | Path) -> BPETokenizer:
    """Read a tokenizer.json written by `save_hf_tokenizer` back into our BPETokenizer.

    Only our layout is accepted: ids 0..255 are the raw bytes and merge k creates id 256 + k. (A
    foreign byte-level BPE like GPT-2's numbers its tokens differently.)
    """
    path = Path(path)
    data = json.loads((path / "tokenizer.json" if path.is_dir() else path).read_text(encoding="utf-8"))
    model = data["model"]
    vocab = model["vocab"]
    if any(vocab.get(BYTE_TO_CHAR[b]) != b for b in range(256)):
        raise ValueError("not an llm-from-scratch tokenizer: ids 0..255 are not the raw bytes")
    specials = [t["content"] for t in sorted(data.get("added_tokens", []), key=lambda t: t["id"])]
    split = "default"
    for pre in (data.get("pre_tokenizer") or {}).get("pretokenizers", []):
        if pre.get("type") == "Split" and pre["pattern"].get("Regex") == hf_split_pattern(marks_split_pattern()):
            split = "marks"                                   # exported with the opt-in marks pattern
    tok = BPETokenizer(special_tokens=specials, split_pattern=split)
    for k, m in enumerate(model["merges"]):
        a, b = m.split(" ") if isinstance(m, str) else m          # "a b" (classic) or ["a", "b"] (tokenizers >= 0.20)
        ia, ib = vocab[a], vocab[b]
        new_id = 256 + k
        merged = tok.vocab[ia] + tok.vocab[ib]
        got = vocab.get(token_string(merged))
        if got != new_id and tok.vocab.get(got) != merged:     # (an earlier id with the same bytes = a duplicate)
            raise ValueError(f"merge {k} ({a!r} + {b!r}) does not produce id {new_id}")
        tok.merges[(ia, ib)] = new_id
        tok.vocab[new_id] = merged
    tok.special_tokens = {t["content"]: t["id"] for t in data.get("added_tokens", [])}
    return tok
