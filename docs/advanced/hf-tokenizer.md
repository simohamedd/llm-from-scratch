# Advanced — our BPE as a Hugging Face `tokenizer.json` (`AutoTokenizer` loads the export)

**Code:** [`llm/hf_tokenizer.py`](../../llm/hf_tokenizer.py) (`hf_tokenizer_json`, `save_hf_tokenizer`, `load_hf_tokenizer`, `hf_split_pattern`, `bytes_to_unicode`, `chat_template`) · **Script:** [`scripts/export_hf.py`](../../scripts/export_hf.py) `--hf-tokenizer` · **Test:** `tests/test_32_hf_tokenizer.py` · **Builds on:** [Chapter 1 — the tokenizer](../01-tokenizer.md), [safetensors export](safetensors-export.md)
**Used by:** every model on the Hugging Face Hub ships a `tokenizer.json` (GPT-2, Llama 3, Qwen3, Mistral, DeepSeek-V3...); it is read by `transformers`, the Rust `tokenizers` library, vLLM, SGLang, TGI, and llama.cpp's GGUF converter

## The idea
The [safetensors export](safetensors-export.md) made our *weights* loadable by `transformers`, but a
model is only usable with the exact tokenizer it was trained with: one wrong id and the logits are
garbage. Hugging Face's format for that is `tokenizer.json`, a declarative description of a pipeline
that the Rust `tokenizers` library executes:

```
text ─ added_tokens split ─ normalizer ─ pre_tokenizer ─ model (BPE) ─ post_processor ─▶ ids
ids  ─ model vocab ─ decoder ─▶ text
```

Our Chapter 1 BPE maps onto it piece by piece, and once it is written, a user with nothing but
`transformers` can go from text to text:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("export/nano")
model = AutoModelForCausalLM.from_pretrained("export/nano")
out = model.generate(**tok("ROMEO:", return_tensors="pt"), max_new_tokens=64, do_sample=False)
print(tok.decode(out[0]))
```

## How it works
| our `BPETokenizer` | `tokenizer.json` |
|---|---|
| special tokens split out first | `added_tokens` with `"special": true, "normalized": false` |
| (no normalisation) | `"normalizer": null` |
| `SPLIT_PATTERN.findall(text)` | `Split` pre-tokenizer, `"behavior": "Isolated"`, regex rewritten for Oniguruma |
| chunks are UTF-8 bytes | `ByteLevel` pre-tokenizer, `"use_regex": false` (the split already happened) |
| `merges[(a, b)] = 256 + k` | `"merges"` in rank order k, `"vocab"` {printable string: id} |
| lowest-rank merge first | `BPE` model, `"ignore_merges": false` |
| `vocab[i]` bytes → UTF-8 | `ByteLevel` decoder |
| no BOS added by `encode` | `"post_processor": null`; the chat template writes `<|bos|>` |

**1. Bytes as printable strings.** JSON vocab keys must be strings, but BPE tokens are byte strings and
often not valid UTF-8 (the first byte of "é"). GPT-2's `bytes_to_unicode` maps each byte to a visible
character: the 188 printable ASCII / Latin-1 bytes stay themselves, the other 68 (control characters,
space, `\xa0`, soft hyphen) shift to U+0100 upwards. So the space byte is `Ġ`, newline is `Ċ`, our
token `b" the"` is spelled `"Ġthe"` and a merge is the line `"Ġ the"`. The table is a bijection, so
nothing is lost.

**2. The regex dialect — the actual difficulty.** We split with Python's `re`; `tokenizers` uses
Oniguruma. Pasting our pattern in unchanged *runs* — and silently splits some text differently,
because `\s`, `\w`, `\d` are defined differently:

| class | Python `re` (str) | Oniguruma | where they differ |
|---|---|---|---|
| `\s` | `str.isspace()` | Unicode White_Space | U+001C..U+001F (Python: whitespace) |
| `\w` | letters, all numbers, `_` | letters, **marks**, decimal digits, **connector punct.** | combining accents, Arabic harakat, `½ ² ³`, `‿` |

`hf_split_pattern()` rewrites every class with explicit Unicode categories that equal Python's by
construction — `[^\W\d_]` → `[\p{L}\p{Nl}\p{No}]`, `\d` → `\p{Nd}`, `[^\s\w]|_` → `[^WS\p{L}\p{N}]`,
`\s` → `[WS]` where WS is the explicit list of the 29 code points Python calls whitespace. Then
`\s+(?!\S)` becomes `[WS]+(?![^WS])`. The test suite checks every assigned BMP code point.

**3. Same merge semantics.** HF's BPE applies the lowest-rank pair present, leftmost first, until no
merge applies — the same as `_encode_chunk`. Llama 3's tokenizer sets `ignore_merges: true` (a chunk
that is itself a vocab entry is taken whole); we must not, since our training never guaranteed that
equals the merge result.

**4. Duplicate tokens.** In byte-level BPE two merge paths can reach the same bytes (`(ab, c)` and
`(a, bc)`). A JSON vocab can hold only one id per string, so `hf_tokenizer_json` warns and keeps the
first — decoding is unaffected, encoding would use the first id. None of our trained tokenizers
(Tiny Shakespeare at 512 and 2000) has one.

**5. Around the file.** `tokenizer_config.json` names the class, the bos / eos / pad tokens,
`model_max_length` and a Jinja `chat_template` identical to `llm.finetune.format_chat`, so
`apply_chat_template` builds the same prompt as our SFT. `save_pretrained(..., hf_tokenizer=True)`
also writes `bos/eos/pad_token_id` into `config.json` and `generation_config.json` so `generate`
stops at `<|eos|>`. Everything is opt-in; the default export is unchanged.

## Run it
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400
python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano --hf-tokenizer --check
```
Only `--check` needs the optional `transformers` + `tokenizers` packages (not course requirements);
the export itself is plain Python + JSON.

## Measured result
Nano model (0.80M params, 400 steps on Tiny Shakespeare, val ppl 18.34), vocab 512, `tokenizers`
0.23.3, `transformers` 5.27, CPU:

| check | result |
|---|---|
| `AutoTokenizer` class | `TokenizersBackend` (v5's name for the fast tokenizer), loads in 2.5 ms |
| validation text, 61,975 tokens: ids identical to ours | **yes** (and 3,536 / 3,536 lines encoded one by one) |
| `decode` identical | yes |
| `transformers`-only `generate("ROMEO:", 64 tokens, greedy)` | identical to our greedy decode (64/64), logits max \|Δ\| 8.6e-6 |
| encode time for the 62k tokens | ours 91 ms, Rust `tokenizers` 49 ms (whole corpus: 0.94 s vs 0.84 s) |

Pre-tokenizer split vs Python's `re`, every code point (`"x{c}x 1{c}1 {c}{c} "`), Python's Unicode 15.1:

| pattern in tokenizer.json | code points that split differently | of which assigned in Unicode 15.1 |
|---|---|---|
| our pattern pasted unchanged | 7,941 | 3,508 (1,985 Mn marks, 915 No, 452 Mc, 130 So, 9 Pc, 4 Cc...) |
| `hf_split_pattern()` | 4,382 | **0** (all are code points Python 3.13 does not know yet, Oniguruma does) |

Does a wrong split change the ids? Only where a merge would cross it. A 512-token BPE trained on
Shakespeare + Arabic with harakat + `½ ² ³` + decomposed French, encoding single words:

| text | items | wrong ids, `hf_split_pattern()` | wrong ids, naive pattern |
|---|---|---|---|
| Shakespeare lines | 3,183 | 0 | 0 |
| French words (NFD accents) | 19 | 0 | 0 |
| Arabic words with harakat | 8 | 0 | **2** |
| words with `½ ² ³ ¼` | 10 | 0 | **3** |

So on English the naive copy looks perfect and passes a casual test — and then is wrong on
diacritised Arabic. That is the classic way tokenizer ports break; the fix is to compare *splits*,
code point by code point, not just ids on English text.

## Exercises
1. Load a real `tokenizer.json` (GPT-2's) into our `BPETokenizer`: its ids are not "256 raw bytes, then
   merges", so build an id remap and check `encode` against `tokenizers` on a paragraph.
2. Add `NFC` normalisation (`"normalizer": {"type": "NFC"}`) and `unicodedata.normalize` in our
   encoder. How much does compression improve on decomposed French text?
3. Write a Jinja chat template for the tool-calling format in `llm/tools.py` (`<tools>`,
   `<tool_call>`, `tool` messages) and test it against `format_tool_chat`.
4. Make our trainer never create duplicate byte strings (skip a merge whose result already exists)
   and measure whether compression changes.
5. Turn on `ignore_merges: true` and count how many Shakespeare chunks encode differently. Why does
   Llama 3 want it?

## Further reading
- `tokenizers` — the pipeline and `tokenizer.json` format, https://github.com/huggingface/tokenizers
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) — byte-level BPE and `bytes_to_unicode`
- Oniguruma regex syntax (`\p{...}` properties), https://github.com/kkos/oniguruma
