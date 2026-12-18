"""Advanced — export weights to `safetensors` + a Hugging Face-style `config.json`.

`torch.save` writes a pickle: only PyTorch can read it, and loading a pickle can run arbitrary code.
The open-model ecosystem (Hugging Face Hub, transformers, vLLM, llama.cpp's converters, MLX, TGI...)
instead exchanges a folder with two files:

    model.safetensors   the raw tensors, nothing executable
    config.json         the architecture hyper-parameters under standard names

safetensors format (written and read here from scratch, ~40 lines, no extra dependency):

    [ 8 bytes: N, little-endian u64 ][ N bytes: JSON header ][ raw tensor bytes ... ]

    header = {"model.norm.weight": {"dtype": "F32", "shape": [128], "data_offsets": [0, 512]},
              ...,
              "__metadata__": {"format": "pt"}}          # optional, str -> str only

Offsets are relative to the start of the data block, tensors are little-endian and contiguous, the
header is padded with spaces to a multiple of 8 bytes so every tensor starts aligned. A reader can
memory-map the file and slice out one tensor without parsing the rest — that is why it loads fast.

Making the folder loadable by `transformers` (LlamaForCausalLM / Qwen3ForCausalLM) needs two things:

  1. Renaming: our `blocks.3.attn.wq.weight` is Llama's `model.layers.3.self_attn.q_proj.weight`, etc.
     (`hf_name`). Tied embeddings: the head is not stored (safetensors forbids shared tensors).
  2. A RoPE layout permutation. We rotate interleaved pairs (dims 0&1, 2&3, ...) like Meta's original
     Llama code; Hugging Face's Llama rotates "halves" (dim i with dim i + d/2). Both are the same
     rotation applied to a different ordering of the head dims, so permuting the *rows* of W_q and
     W_k inside each head (evens first, then odds) turns one into the other with identical outputs.
     The same permutation is applied to the per-head QK-norm weights (RMSNorm doesn't care about
     order, only the weight has to follow its dim).

Our exact `ModelConfig` also goes into `__metadata__`, so `load_pretrained` rebuilds the same model.
Without it (a folder from elsewhere: SmolLM, TinyLlama...) the config is derived from config.json.

Supported for the HF format: the dense Llama architecture with GQA, optional QK-norm (-> Qwen3),
linear / YaRN RoPE scaling. Architectures transformers would run differently (MoE, MLA, soft-caps,
sliding windows, NTK-aware scaling) raise a clear error; `save_safetensors(model.state_dict(), ...)`
still stores any model with our own names. MTP heads are train-only and are dropped (with a note).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .config import ModelConfig

# ------------------------------------------------------------------ the safetensors file format
DTYPES = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
          torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
          torch.uint8: "U8", torch.bool: "BOOL"}
FROM_NAME = {v: k for k, v in DTYPES.items()}


def save_safetensors(tensors: dict[str, torch.Tensor], path: str | Path, metadata: dict[str, str] | None = None):
    """Write `tensors` to `path` in the safetensors format. Tensors sharing memory must be deduplicated first."""
    header, blobs, offset = {}, [], 0
    seen = {}
    for name in sorted(tensors):   # sorted names: deterministic files, like the reference implementation
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype not in DTYPES:
            raise TypeError(f"{name}: unsupported dtype {t.dtype}")
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape)) if t.numel() else None
        if key in seen:
            raise ValueError(f"{name} shares memory with {seen[key]} — store only one of them (e.g. tied embeddings)")
        if key:
            seen[key] = name
        data = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        header[name] = {"dtype": DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 8)        # pad so the data block starts 8-byte aligned
    with open(path, "wb") as f:
        f.write(len(head).to_bytes(8, "little"))
        f.write(head)
        for b in blobs:
            f.write(b)


def read_safetensors_header(path: str | Path) -> dict:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n))


def load_safetensors(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read a safetensors file -> (tensors, metadata). Checks that offsets tile the data block exactly."""
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    meta = header.pop("__metadata__", {}) or {}
    data = memoryview(raw)[8 + n:]
    tensors, end = {}, 0
    for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = info["data_offsets"]
        if a != end:
            raise ValueError(f"{name}: data_offsets {a} leave a gap or overlap (expected {end})")
        dtype, shape = FROM_NAME[info["dtype"]], info["shape"]
        expected = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        if b - a != expected:
            raise ValueError(f"{name}: {b - a} bytes for shape {shape} {info['dtype']} (expected {expected})")
        buf = bytearray(data[a:b])   # a writable copy, so the tensor owns its memory
        t = torch.frombuffer(buf, dtype=dtype) if buf else torch.empty(0, dtype=dtype)
        tensors[name] = t.reshape(shape)
        end = b
    if end != len(data):
        raise ValueError(f"{len(data) - end} trailing bytes after the last tensor")
    return tensors, meta


# ------------------------------------------------------------------ names and the RoPE permutation
LAYER_NAMES = {   # our name inside blocks.{i}.  ->  HF name inside model.layers.{i}.
    "norm1.weight": "input_layernorm.weight",
    "attn.wq.weight": "self_attn.q_proj.weight",
    "attn.wk.weight": "self_attn.k_proj.weight",
    "attn.wv.weight": "self_attn.v_proj.weight",
    "attn.wo.weight": "self_attn.o_proj.weight",
    "attn.q_norm.weight": "self_attn.q_norm.weight",
    "attn.k_norm.weight": "self_attn.k_norm.weight",
    "norm2.weight": "post_attention_layernorm.weight",
    "ffn.w_gate.weight": "mlp.gate_proj.weight",
    "ffn.w_up.weight": "mlp.up_proj.weight",
    "ffn.w_down.weight": "mlp.down_proj.weight",
}
TOP_NAMES = {"tok_emb.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
             "lm_head.weight": "lm_head.weight"}


def hf_name(name: str) -> str:
    """Our parameter name -> the Hugging Face Llama name."""
    if name in TOP_NAMES:
        return TOP_NAMES[name]
    _, i, rest = name.split(".", 2)            # "blocks", "3", "attn.wq.weight"
    return f"model.layers.{i}.{LAYER_NAMES[rest]}"


def our_name(name: str) -> str:
    """Inverse of hf_name."""
    inv_top = {v: k for k, v in TOP_NAMES.items()}
    if name in inv_top:
        return inv_top[name]
    inv = {v: k for k, v in LAYER_NAMES.items()}
    _, _, i, rest = name.split(".", 3)         # "model", "layers", "3", "self_attn.q_proj.weight"
    return f"blocks.{i}.{inv[rest]}"


def interleaved_to_halves(w: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Reorder the rows of each head from (x0, x1, x2, x3, ...) pairs to (x0, x2, ... | x1, x3, ...).

    Works on a (n_heads * head_dim, d_in) projection or a (head_dim,) norm weight (n_heads = 1).
    """
    shape = w.shape
    hd = shape[0] // n_heads
    return w.reshape(n_heads, hd // 2, 2, -1).transpose(1, 2).reshape(shape)


def halves_to_interleaved(w: torch.Tensor, n_heads: int) -> torch.Tensor:
    shape = w.shape
    hd = shape[0] // n_heads
    return w.reshape(n_heads, 2, hd // 2, -1).transpose(1, 2).reshape(shape)


def _permute(name: str, w: torch.Tensor, cfg: ModelConfig, fn) -> torch.Tensor:
    if name.endswith("attn.wq.weight"):
        return fn(w, cfg.n_heads)
    if name.endswith("attn.wk.weight"):
        return fn(w, cfg.n_kv_heads)
    if name.endswith(("attn.q_norm.weight", "attn.k_norm.weight")):
        return fn(w, 1)
    return w


# ------------------------------------------------------------------ config.json
def check_exportable(cfg: ModelConfig):
    """Raise if transformers' Llama / Qwen3 code would compute something different from our model."""
    problems = []
    if cfg.n_experts > 0:
        problems.append("Mixture of Experts (n_experts)")
    if cfg.mla_kv_rank > 0:
        problems.append("Multi-head Latent Attention (mla_kv_rank)")
    if cfg.attn_softcap > 0 or cfg.final_softcap > 0:
        problems.append("logit soft-capping")
    if cfg.sliding_window > 0:
        problems.append("sliding-window attention")
    if cfg.attn_gate:
        problems.append("gated attention (attn_gate)")
    if cfg.attn_sinks:
        problems.append("learned attention sinks (attn_sinks)")
    if cfg.deltanet_ratio > 0:
        problems.append("Gated DeltaNet layers (deltanet_ratio)")
    if cfg.dsa_topk > 0:
        problems.append("DeepSeek Sparse Attention (dsa_topk)")
    if cfg.rope_scaling == "ntk" and cfg.rope_factor != 1.0:
        problems.append("static NTK-aware RoPE scaling (HF only has the *dynamic* variant)")
    if problems:
        raise NotImplementedError("not representable as a Hugging Face Llama/Qwen3 checkpoint: "
                                  + ", ".join(problems) + ". Use save_safetensors(model.state_dict(), ...) instead.")


def hf_config(cfg: ModelConfig, intermediate_size: int, dtype: torch.dtype = torch.float32) -> dict:
    """A config.json that transformers (v4 and v5) understands for this model."""
    check_exportable(cfg)
    qwen3 = cfg.qk_norm   # Qwen3 = Llama + RMSNorm on each query / key head, before RoPE
    out = {
        "architectures": ["Qwen3ForCausalLM" if qwen3 else "LlamaForCausalLM"],
        "model_type": "qwen3" if qwen3 else "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.d_model,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": 1e-6,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_embeddings,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "initializer_range": 0.02,
        "use_cache": True,
        "torch_dtype": str(dtype).replace("torch.", ""),
    }
    if qwen3:
        out.update(use_sliding_window=False, sliding_window=None, max_window_layers=cfg.n_layers)
    rope = {"rope_type": "default", "rope_theta": cfg.rope_theta}
    if cfg.rope_scaling and cfg.rope_factor != 1.0:
        scaling = {"rope_type": cfg.rope_scaling, "factor": cfg.rope_factor}
        if cfg.rope_scaling == "yarn":   # linear scaling does not depend on the original length
            scaling.update(original_max_position_embeddings=cfg.rope_original_context or cfg.context_length,
                           beta_fast=32.0, beta_slow=1.0)
        out["rope_scaling"] = scaling              # transformers v4 name
        rope = {**scaling, "rope_theta": cfg.rope_theta}
    out["rope_parameters"] = rope                  # transformers v5 name
    return out


def config_from_hf(hf: dict) -> ModelConfig:
    """Build a ModelConfig from a Llama / Qwen3 config.json (for folders written by other tools)."""
    if hf.get("model_type") not in ("llama", "qwen3"):
        raise NotImplementedError(f"model_type {hf.get('model_type')!r}: only llama / qwen3 are supported")
    d, heads = hf["hidden_size"], hf["num_attention_heads"]
    if hf.get("head_dim", d // heads) != d // heads:
        raise NotImplementedError("head_dim != hidden_size / num_attention_heads is not supported")
    rope = hf.get("rope_parameters") or {}
    scaling = hf.get("rope_scaling") or (rope if rope.get("rope_type", "default") != "default" else {})
    kind = scaling.get("rope_type", scaling.get("type", "")) if scaling else ""
    if kind not in ("", "default", "linear", "yarn"):
        raise NotImplementedError(f"rope scaling {kind!r} is not supported")
    return ModelConfig(
        vocab_size=hf["vocab_size"], d_model=d, n_layers=hf["num_hidden_layers"], n_heads=heads,
        n_kv_heads=hf.get("num_key_value_heads", heads),
        ffn_mult=(hf["intermediate_size"] + 0.5) / d,   # int(ffn_mult * d) == intermediate_size
        context_length=hf.get("max_position_embeddings", 2048),
        rope_theta=hf.get("rope_theta", rope.get("rope_theta", 10000.0)),
        tie_embeddings=hf.get("tie_word_embeddings", True), qk_norm=hf.get("model_type") == "qwen3",
        rope_scaling="" if kind in ("", "default") else kind, rope_factor=float(scaling.get("factor", 1.0)),
        rope_original_context=int(scaling.get("original_max_position_embeddings", 0) or 0),
    )


# ------------------------------------------------------------------ save / load a model folder
def save_pretrained(model, out_dir: str | Path, dtype: torch.dtype = torch.float32, tokenizer=None,
                    hf_tokenizer: bool = False) -> dict:
    """Write model.safetensors + config.json (+ our tokenizer) to out_dir. Returns the config.json dict.

    hf_tokenizer=True (needs `tokenizer`) also writes tokenizer.json / tokenizer_config.json
    (`llm/hf_tokenizer.py`) and the bos / eos / pad ids into config.json + generation_config.json,
    so `AutoTokenizer.from_pretrained(out_dir)` and `model.generate` work on the folder.
    """
    cfg = model.cfg
    check_exportable(cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    tensors = {}
    for name, w in state.items():
        if name.startswith("mtp."):
            continue                                  # train-only heads; inference never uses them
        if name == "lm_head.weight" and cfg.tie_embeddings:
            continue                                  # same tensor as the embedding
        tensors[hf_name(name)] = _permute(name, w, cfg, interleaved_to_halves).to(dtype)
    intermediate = state["blocks.0.ffn.w_gate.weight"].shape[0] if cfg.n_experts == 0 else 0
    config = hf_config(cfg, intermediate, dtype)
    meta = {"format": "pt", "llm_from_scratch_config": json.dumps(cfg.to_dict())}
    generation = {"do_sample": False}
    if hf_tokenizer:
        if tokenizer is None:
            raise ValueError("hf_tokenizer=True needs the tokenizer")
        from .hf_tokenizer import save_hf_tokenizer, special_token_ids
        ids = special_token_ids(tokenizer)
        config.update(ids)
        generation.update(ids)
        save_hf_tokenizer(tokenizer, out, model_max_length=cfg.context_length)
    save_safetensors(tensors, out / "model.safetensors", meta)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "generation_config.json").write_text(json.dumps(generation, indent=2) + "\n")
    if tokenizer is not None:
        tokenizer.save(out / "llm_tokenizer.json")   # our own BPE format (tokenizer.json is HF's, see above)
    if cfg.mtp_depth > 0:
        print(f"note: dropped the {cfg.mtp_depth} multi-token-prediction head(s) — train-only, not needed to generate")
    return config


def load_pretrained(path: str | Path, dtype: torch.dtype = torch.float32):
    """Load a folder written by save_pretrained (or a small Llama / Qwen3 one from the Hub) into our GPT."""
    from .model import GPT, RMSNorm   # imported here: model.py does not depend on this module
    path = Path(path)
    tensors, meta = load_safetensors(path / "model.safetensors")
    hf = json.loads((path / "config.json").read_text())
    if "llm_from_scratch_config" in meta:
        cfg = ModelConfig(**json.loads(meta["llm_from_scratch_config"]))
    else:
        cfg = config_from_hf(hf)
    model = GPT(cfg)
    state = {}
    for name, w in tensors.items():
        ours = our_name(name)
        state[ours] = _permute(ours, w, cfg, halves_to_interleaved).to(dtype)
    if cfg.tie_embeddings:
        state.pop("lm_head.weight", None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not (m == "lm_head.weight" and cfg.tie_embeddings) and not m.startswith("mtp.")]
    if missing or unexpected:
        raise ValueError(f"weights do not match the config: missing {missing}, unexpected {unexpected}")
    eps = hf.get("rms_norm_eps", 1e-6)
    for m in model.modules():                         # e.g. SmolLM / TinyLlama use 1e-5
        if isinstance(m, RMSNorm):
            m.eps = eps
    return model.to(dtype)
