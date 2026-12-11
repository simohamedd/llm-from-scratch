# Advanced — export to `safetensors` + a Hugging Face-style `config.json`

**Code:** [`llm/export.py`](../../llm/export.py) (`save_safetensors`, `load_safetensors`, `save_pretrained`, `load_pretrained`, `hf_config`, `interleaved_to_halves`) · **Script:** [`scripts/export_hf.py`](../../scripts/export_hf.py) · **Test:** `tests/test_31_export.py` · **Builds on:** [Chapter 2 — the Transformer](../02-transformer.md), [Chapter 3 — checkpoints](../03-pretraining.md)
**Used by:** every model on the Hugging Face Hub (Llama 3, Qwen3, Mistral, Gemma, DeepSeek-V3...), loaded by `transformers`, vLLM, SGLang, TGI, MLX, candle, and converted to GGUF by llama.cpp's `convert_hf_to_gguf.py`

## The idea
Our trainer saves `best.pt` with `torch.save`: a **pickle**. Only PyTorch can read it, the whole file
must be parsed to get one tensor, and unpickling an untrusted file can execute arbitrary code (that
is why `torch.load` now defaults to `weights_only=True`). The open-model world settled on a folder
of plain data instead:

```
export/nano/
  model.safetensors        raw tensors + a JSON index, nothing executable
  config.json              architecture under standard names (hidden_size, num_key_value_heads, ...)
  generation_config.json   default decoding settings
  llm_tokenizer.json       our BPE tokenizer (its own format)
  tokenizer.json, tokenizer_config.json   with --hf-tokenizer: for AutoTokenizer (see hf-tokenizer.md)
```

Any tool that understands the Llama architecture can then run our model without our code.

## How it works
**1. The safetensors format** is small enough to write by hand (`save_safetensors`, ~30 lines):

```
[ 8 bytes: N (little-endian u64) ][ N bytes: JSON header ][ tensor bytes, back to back ]

{"model.norm.weight": {"dtype": "F32", "shape": [128], "data_offsets": [0, 512]},
 ...,
 "__metadata__": {"format": "pt", "llm_from_scratch_config": "{...}"}}
```

Offsets are relative to the start of the data block; the header is padded with spaces so the data
starts 8-byte aligned. Because each tensor's position is in the header, a reader can `mmap` the file
and touch only the tensors it needs (that is how vLLM shards a 70B model across GPUs without reading
everything on every rank). Our reader (`load_safetensors`) also checks that the offsets tile the data
block exactly and that each byte count matches shape × dtype — a corrupt header fails loudly.
Two tensors that share memory (tied embedding / LM head) are refused: the format has no aliasing, so
the tied head is simply not stored and `"tie_word_embeddings": true` tells the loader to re-tie it.

**2. Renaming.** Our modules have short names; the Llama convention is fixed by `transformers`:

| ours | Hugging Face Llama |
|---|---|
| `tok_emb.weight` | `model.embed_tokens.weight` |
| `blocks.{i}.norm1.weight` | `model.layers.{i}.input_layernorm.weight` |
| `blocks.{i}.attn.wq / wk / wv / wo.weight` | `model.layers.{i}.self_attn.q_proj / k_proj / v_proj / o_proj.weight` |
| `blocks.{i}.attn.q_norm / k_norm.weight` | `model.layers.{i}.self_attn.q_norm / k_norm.weight` (Qwen3) |
| `blocks.{i}.norm2.weight` | `model.layers.{i}.post_attention_layernorm.weight` |
| `blocks.{i}.ffn.w_gate / w_up / w_down.weight` | `model.layers.{i}.mlp.gate_proj / up_proj / down_proj.weight` |
| `norm.weight`, `lm_head.weight` | `model.norm.weight`, `lm_head.weight` |

**3. The RoPE permutation — the one non-obvious step.** Our `apply_rope` rotates *interleaved*
pairs of each head, (x0, x1), (x2, x3), ... — like Meta's original Llama code. `transformers`
rotates *halves*: x_i is paired with x_{i+d/2} (`rotate_half`). Same rotation, different ordering of
the head's dimensions. Since q·k is a sum over dimensions, reordering the dimensions of q and k the
same way changes nothing — so we permute the **rows of W_q and W_k inside each head** (evens first,
then odds) and the HF model computes exactly our attention scores:

```python
def interleaved_to_halves(w, n_heads):          # (n_heads * head_dim, d_in)
    return w.reshape(n_heads, head_dim // 2, 2, -1).transpose(1, 2).reshape(w.shape)
```

This is the same `permute()` that Hugging Face's `convert_llama_weights_to_hf.py` applied to Meta's
release. W_v and W_o are not touched (no RoPE on values). With QK-norm the per-dimension norm weights
follow their dimensions; RMSNorm itself doesn't care about order. Forgetting the permutation does not
crash anything — it silently gives a worse model (see the table).

**4. config.json.** `hf_config()` writes `LlamaForCausalLM` (or `Qwen3ForCausalLM` when `qk_norm=True`:
Qwen3 = Llama + RMSNorm on each query/key head before RoPE). `intermediate_size` is read from the
actual SwiGLU weight (we round it to a multiple of 32), `rope_scaling` / `rope_parameters` carry linear
or YaRN scaling (both the v4 and v5 `transformers` spellings are written). Our exact `ModelConfig` is
also stored in the safetensors metadata, so `load_pretrained` rebuilds the identical model; for a
folder without it (a small Llama/Qwen3 from the Hub) the config is derived from config.json, including
`rms_norm_eps`.

**What can't be exported** as a HF Llama/Qwen3: MoE, MLA, soft-capping, sliding windows and static
NTK scaling — `transformers` would run those models differently, so `save_pretrained` raises instead
of writing a file that loads but computes something else. `save_safetensors(model.state_dict(), ...)`
still stores any model under our own names. MTP heads (DeepSeek-V3) are train-only and are dropped.

## Run it
```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400
python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano --check
python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano-bf16 --dtype bf16 --check
```

`--check` is optional and uses `transformers` only if it is installed (`pip install transformers`;
it is **not** a course requirement). Afterwards the folder works with standard tooling:

```python
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained("export/nano")      # LlamaForCausalLM
from llm.export import load_pretrained
ours = load_pretrained("export/nano")                          # back into our GPT
```

## Measured result
Nano preset (0.80M params, vocab 512, context 128), 400 steps on Tiny Shakespeare (val loss 2.845),
CPU. Logit differences are the max |Δ| over 4 × 128 random tokens; greedy = 64 tokens after
`ROMEO:` without a cache; perplexity on the whole validation split (every token scored once).

| export | file | max \|Δlogit\| our reload | max \|Δlogit\| `transformers` | greedy tokens equal (ours / HF) | val ppl |
|---|---:|---:|---:|---:|---:|
| original `best.pt` (pickle) | 3.23 MB | — | — | — | 17.149 |
| safetensors fp32 | 3.22 MB | **0** (bit-exact) | 9.5e-6 | 64/64 · 64/64 | 17.149 |
| safetensors fp16 | 1.61 MB | 5.8e-3 | 5.8e-3 | 64/64 · 64/64 | 17.149 |
| safetensors bf16 | 1.61 MB | 4.6e-2 | 4.6e-2 | 64/64 · 64/64 | 17.150 |
| fp32 **without** the RoPE permutation | 3.22 MB | — | — | — | **49.75** (HF) |

- `transformers`' `LlamaForCausalLM` reproduces our model to float rounding (9.5e-6 is a different
  order of summation in SDPA / RMSNorm), and greedy text is identical.
- fp16 / bf16 halve the file; perplexity moves in the 4th digit. bf16 has 8 mantissa bits vs fp16's
  11, hence the 8× larger logit error — still invisible in perplexity at this scale.
- Skipping the permutation loads without any warning and still produces English-looking text, but
  perplexity nearly triples (17.1 → 49.8): the classic silent conversion bug.
- Load time: our pure-Python `load_pretrained` 14–24 ms vs `torch.load` 4–5 ms for this 3 MB file
  (it reads the whole file and builds the model). `transformers.from_pretrained` takes 1.4–1.9 s,
  almost all of it import and model-construction overhead, not I/O. The mmap advantage of safetensors
  only shows on multi-GB files.

## Exercises
1. ~~Write HF's `tokenizer.json` for our byte-level BPE so `AutoTokenizer` works too.~~ Done in
   [`llm/hf_tokenizer.py`](../../llm/hf_tokenizer.py) — see [hf-tokenizer.md](hf-tokenizer.md).
2. Shard large models: split tensors across `model-00001-of-0000N.safetensors` files of ≤ N MB and
   write `model.safetensors.index.json` (`{"weight_map": {name: file}}`). Load it back.
3. Make `load_safetensors` lazy: `mmap` the file and only build a tensor when it is first accessed.
   Measure peak memory on the `small` preset.
4. Export the MoE model as `MixtralForCausalLM` (`block_sparse_moe.gate`, `experts.{e}.w1/w2/w3`) —
   check our router's normalisation matches Mixtral's before trusting it.
5. Download a small Llama-architecture model (e.g. SmolLM2-135M) and load it with `load_pretrained`.
   What breaks? (Hint: `head_dim`, `rms_norm_eps`, the tokenizer.)
6. Convert `export/nano` to GGUF with llama.cpp's `convert_hf_to_gguf.py` and run it with `llama-cli`.

## Further reading
- safetensors format spec — https://github.com/huggingface/safetensors
- `convert_llama_weights_to_hf.py` (the `permute` for Meta → HF RoPE layout) in `transformers`
- Su et al., *RoFormer* (2021) — RoPE; the two pairings are equivalent up to a permutation
