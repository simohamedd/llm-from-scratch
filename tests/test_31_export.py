import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import tiny_model, tiny_tok  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.export import (config_from_hf, halves_to_interleaved, hf_name, interleaved_to_halves,  # noqa: E402
                        load_pretrained, load_safetensors, our_name, read_safetensors_header, save_pretrained,
                        save_safetensors)
from llm.model import GPT, apply_rope  # noqa: E402


def _model(**kw):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=300, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, context_length=32, **kw)
    m = GPT(cfg).eval()
    with torch.no_grad():   # random norm weights too, so a wrong permutation of QK-norm would show
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


def test_safetensors_file_layout_and_roundtrip(tmp_path):
    tensors = {"b": torch.arange(6, dtype=torch.int32).reshape(2, 3), "a": torch.randn(3, dtype=torch.bfloat16),
               "c": torch.tensor([True, False]), "e": torch.zeros(0)}
    path = tmp_path / "x.safetensors"
    save_safetensors(tensors, path, {"k": "v"})
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    assert (8 + n) % 8 == 0                                   # data block is 8-byte aligned
    header = read_safetensors_header(path)
    assert header["__metadata__"] == {"k": "v"}
    assert header["a"] == {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}   # sorted, packed
    assert header["b"]["data_offsets"] == [6, 30] and header["b"]["dtype"] == "I32"
    back, meta = load_safetensors(path)
    assert meta == {"k": "v"} and set(back) == set(tensors)
    for k in tensors:
        assert back[k].dtype == tensors[k].dtype and torch.equal(back[k], tensors[k])
    # corrupt the header: a wrong size is detected instead of silently mis-reading
    bad = json.loads(raw[8:8 + n])
    bad["b"]["shape"] = [2, 4]
    head = json.dumps(bad).encode()
    (tmp_path / "bad.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + raw[8 + n:])
    with pytest.raises(ValueError):
        load_safetensors(tmp_path / "bad.safetensors")


def test_shared_tensors_are_refused(tmp_path):
    w = torch.randn(4, 4)
    with pytest.raises(ValueError, match="shares memory"):
        save_safetensors({"emb": w, "head": w}, tmp_path / "x.safetensors")


def test_matches_reference_safetensors_library(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    tensors = {"w": torch.randn(5, 7), "h": torch.randn(3, dtype=torch.float16), "i": torch.arange(4)}
    save_safetensors(tensors, tmp_path / "mine.safetensors", {"format": "pt"})
    ref = st.load_file(tmp_path / "mine.safetensors")               # our writer -> their reader
    assert all(torch.equal(ref[k], tensors[k]) for k in tensors)
    st.save_file(tensors, tmp_path / "ref.safetensors")
    back, _ = load_safetensors(tmp_path / "ref.safetensors")          # their writer -> our reader
    assert all(torch.equal(back[k], tensors[k]) for k in tensors)


def test_names_roundtrip_and_permutation_is_exact():
    m = _model(qk_norm=True)
    for name in m.state_dict():
        assert our_name(hf_name(name)) == name
    assert hf_name("blocks.1.attn.wq.weight") == "model.layers.1.self_attn.q_proj.weight"
    w = torch.randn(4 * 8, 32)
    assert torch.equal(halves_to_interleaved(interleaved_to_halves(w, 4), 4), w)
    # interleaved RoPE on the original rows == "rotate_half" RoPE on the permuted rows
    hd, T = 8, 5
    q = torch.randn(1, 1, T, hd)
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(T).float(), inv)
    ours = apply_rope(q, f.cos(), f.sin())
    qh = interleaved_to_halves(q.reshape(T, hd).T, 1).T                # same vector, halves layout
    cos, sin = torch.cat([f.cos()] * 2, -1), torch.cat([f.sin()] * 2, -1)
    rotate_half = torch.cat([-qh[:, hd // 2:], qh[:, :hd // 2]], -1)
    theirs = qh * cos + rotate_half * sin
    assert torch.allclose(interleaved_to_halves(ours.reshape(T, hd).T, 1).T, theirs, atol=1e-6)


@pytest.mark.parametrize("kw", [{}, {"qk_norm": True}, {"tie_embeddings": False},
                                {"rope_scaling": "yarn", "rope_factor": 4.0}])
def test_save_load_roundtrip_identical_logits(tmp_path, kw):
    m = _model(**kw)
    tok = tiny_tok()
    cfg = save_pretrained(m, tmp_path, tokenizer=tok)
    assert cfg["model_type"] == ("qwen3" if kw.get("qk_norm") else "llama")
    assert (tmp_path / "llm_tokenizer.json").exists()
    names = set(read_safetensors_header(tmp_path / "model.safetensors")) - {"__metadata__"}
    assert ("lm_head.weight" in names) == (not m.cfg.tie_embeddings)   # tied head is not stored twice
    m2 = load_pretrained(tmp_path).eval()
    assert m2.cfg == m.cfg
    x = torch.randint(0, 300, (2, 20))
    with torch.no_grad():
        assert torch.equal(m(x, all_logits=True)[0], m2(x, all_logits=True)[0])


def test_bf16_export_halves_the_file(tmp_path):
    m = _model()
    save_pretrained(m, tmp_path / "f32")
    save_pretrained(m, tmp_path / "bf16", dtype=torch.bfloat16)
    a, b = (tmp_path / "f32/model.safetensors").stat().st_size, (tmp_path / "bf16/model.safetensors").stat().st_size
    assert 0.49 < b / a < 0.55
    assert json.loads((tmp_path / "bf16/config.json").read_text())["torch_dtype"] == "bfloat16"
    m2 = load_pretrained(tmp_path / "bf16").float().eval()
    x = torch.randint(0, 300, (1, 16))
    with torch.no_grad():
        assert torch.allclose(m(x, all_logits=True)[0], m2(x, all_logits=True)[0], atol=0.05)


def test_unsupported_architectures_raise_but_mtp_is_dropped(tmp_path):
    with pytest.raises(NotImplementedError, match="Mixture of Experts"):
        save_pretrained(_model(n_experts=4), tmp_path / "moe")
    with pytest.raises(NotImplementedError, match="soft-capping"):
        save_pretrained(_model(final_softcap=30.0), tmp_path / "cap")
    m = _model(mtp_depth=1)
    save_pretrained(m, tmp_path / "mtp")
    names = set(read_safetensors_header(tmp_path / "mtp/model.safetensors"))
    assert not any("mtp" in n for n in names)
    m2 = load_pretrained(tmp_path / "mtp").eval()
    x = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        assert torch.equal(m(x, all_logits=True)[0], m2(x, all_logits=True)[0])


def test_config_from_hf_without_our_metadata(tmp_path):
    m = tiny_model(300).eval()
    save_pretrained(m, tmp_path)
    # simulate a folder written by another tool: drop our metadata, keep only config.json
    tensors, _ = load_safetensors(tmp_path / "model.safetensors")
    save_safetensors(tensors, tmp_path / "model.safetensors", {"format": "pt"})
    hf = json.loads((tmp_path / "config.json").read_text())
    hf["rms_norm_eps"] = 1e-5
    (tmp_path / "config.json").write_text(json.dumps(hf))
    cfg = config_from_hf(hf)
    assert int(cfg.ffn_mult * cfg.d_model) == hf["intermediate_size"]
    m2 = load_pretrained(tmp_path).eval()
    assert m2.norm.eps == 1e-5
    for b in m2.blocks:
        b.norm1.eps = b.norm2.eps = 1e-6
    m2.norm.eps = 1e-6
    x = torch.randint(0, 300, (1, 16))
    with torch.no_grad():
        assert torch.allclose(m(x, all_logits=True)[0], m2(x, all_logits=True)[0], atol=1e-5)


@pytest.mark.parametrize("kw", [{}, {"qk_norm": True}, {"rope_scaling": "yarn", "rope_factor": 2.0}])
def test_transformers_computes_the_same_logits(tmp_path, kw):
    transformers = pytest.importorskip("transformers")
    m = _model(**kw)
    save_pretrained(m, tmp_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert type(hf).__name__ == ("Qwen3ForCausalLM" if kw.get("qk_norm") else "LlamaForCausalLM")
    x = torch.randint(0, 300, (2, 48))   # longer than context_length: exercises the scaled RoPE too
    with torch.no_grad():
        assert torch.allclose(m(x, all_logits=True)[0], hf(x).logits, atol=1e-4)
