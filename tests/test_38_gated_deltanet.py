import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_tok  # noqa: E402
from llm.batching import batch_stream  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.export import check_exportable  # noqa: E402
from llm.gated_deltanet import (GatedDeltaNet, causal_conv, chunk_gated_delta_rule, is_deltanet_layer,  # noqa: E402
                                recurrent_gated_delta_rule, state_bytes)
from llm.model import GPT, Attention  # noqa: E402
from llm.prefix_cache import PrefixCache  # noqa: E402
from llm.speculative import truncate_cache  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def dn_model(vocab=64, n_layers=4, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=n_layers, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def rand_inputs(B=2, H=3, T=21, Dk=8, Dv=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, Dk, generator=g)
    k = F.normalize(torch.randn(B, H, T, Dk, generator=g), dim=-1)
    v = torch.randn(B, H, T, Dv, generator=g)
    logα = -torch.rand(B, H, T, generator=g) * 2         # α ∈ (e^-2, 1]
    beta = torch.rand(B, H, T, generator=g)
    return q, k, v, logα, beta


def test_defaults_unchanged_layout_and_refusals():
    base = dn_model()
    assert base.cfg.deltanet_ratio == 0 and all(isinstance(b.attn, Attention) for b in base.blocks)
    assert all(r is None for r in base.new_cache().rec)
    m = dn_model(deltanet_ratio=3)
    kinds = [type(b.attn).__name__ for b in m.blocks]
    assert kinds == ["GatedDeltaNet"] * 3 + ["Attention"]                # Qwen3-Next 3:1
    cfg = ModelConfig(n_layers=8, deltanet_ratio=1)
    assert [is_deltanet_layer(cfg, i) for i in range(8)] == [True, False] * 4
    assert not is_deltanet_layer(cfg, 8)                                 # MTP blocks stay attention
    # per layer: wqkv (3·d·d) + conv (3·d·K) + wab (2·d·H) + wz (d·d) + wo (d·d) + A_log, dt_bias (H) + norm (D)
    # vs attention wq, wo (d·d) + wk, wv (d·d/2): +2·d·d + 3·d·4 + 2·d·4 + 4 + 4 + 8 = 2704 per layer
    assert m.num_params() - base.num_params() == 3 * 2704
    with pytest.raises(NotImplementedError):
        check_exportable(ModelConfig(deltanet_ratio=3))


def test_delta_rule_math():
    """One step by hand: S = α(I − βkkᵀ)S0 + βkvᵀ, o = Sᵀq; β = 1 with ‖k‖ = 1 overwrites the value at k."""
    q, k, v, g, beta = rand_inputs(B=1, H=1, T=1, Dk=4, Dv=3)
    S0 = torch.randn(1, 1, 4, 3)
    o, S = recurrent_gated_delta_rule(q, k, v, g, beta, S0)
    kk, a, b = k[0, 0, 0], g[0, 0, 0].exp(), beta[0, 0, 0]
    ref = a * (torch.eye(4) - b * torch.outer(kk, kk)) @ S0[0, 0] + b * torch.outer(kk, v[0, 0, 0])
    torch.testing.assert_close(S[0, 0], ref)
    torch.testing.assert_close(o[0, 0, 0], ref.T @ q[0, 0, 0])
    _, S = recurrent_gated_delta_rule(q, k, v, torch.zeros_like(g), torch.ones_like(beta), S0)
    torch.testing.assert_close(S[0, 0].T @ kk, v[0, 0, 0])               # exact recall after one write


@pytest.mark.parametrize("chunk", [1, 4, 7, 64])
def test_chunked_equals_recurrent(chunk):
    q, k, v, g, beta = rand_inputs()
    S0 = torch.randn(2, 3, 8, 5)
    o_ref, S_ref = recurrent_gated_delta_rule(q, k, v, g, beta, S0)
    o, S = chunk_gated_delta_rule(q, k, v, g, beta, S0, chunk_size=chunk)
    torch.testing.assert_close(o, o_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(S, S_ref, atol=1e-4, rtol=1e-4)
    # splitting the sequence and carrying the state gives the same result
    o1, S1 = chunk_gated_delta_rule(q[:, :, :9], k[:, :, :9], v[:, :, :9], g[:, :, :9], beta[:, :, :9], S0, chunk)
    o2, S2 = chunk_gated_delta_rule(q[:, :, 9:], k[:, :, 9:], v[:, :, 9:], g[:, :, 9:], beta[:, :, 9:], S1, chunk)
    torch.testing.assert_close(torch.cat([o1, o2], 2), o_ref, atol=1e-4, rtol=1e-4)
    # gradients agree too
    qs = [t.clone().requires_grad_() for t in (q, k, v)]
    ref = [t.clone().requires_grad_() for t in (q, k, v)]
    chunk_gated_delta_rule(*qs, g, beta, S0, chunk)[0].square().sum().backward()
    recurrent_gated_delta_rule(*ref, g, beta, S0)[0].square().sum().backward()
    for a, b in zip(qs, ref):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-3, rtol=1e-3)


def test_causal_conv_streaming():
    torch.manual_seed(0)
    x, w = torch.randn(2, 10, 6), torch.randn(6, 1, 4)
    full, _ = causal_conv(x, w, None)
    ref = F.conv1d(F.pad(x.transpose(1, 2), (3, 0)), w, groups=6).transpose(1, 2)
    torch.testing.assert_close(full, ref)
    y1, buf = causal_conv(x[:, :3], w, None)
    steps = [y1]
    for i in range(3, 10):
        y, buf = causal_conv(x[:, i:i + 1], w, buf)
        steps.append(y)
    torch.testing.assert_close(torch.cat(steps, 1), full)


@pytest.mark.parametrize("extra", [{}, {"deltanet_conv": 2}, {"sliding_window": 4}, {"attn_gate": "headwise"}])
def test_cached_decoding_matches_full_forward(extra):
    m = dn_model(deltanet_ratio=1, **extra).eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = m.new_cache()
        m(x[:, :6], cache=cache)
        steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(6, 20)], 1)
    torch.testing.assert_close(steps, full[:, 6:20], atol=1e-4, rtol=1e-4)
    assert cache.length == 20 and cache.k[0] is None and cache.rec[0][1].shape == (2, 4, 8, 8)
    # the recurrent state stays the same size however long the sequence gets
    assert cache.rec[0][1].numel() == m.blocks[0].attn.n_heads * 8 * 8 * 2


def test_padded_batch_matches_single_rows():
    m = dn_model(deltanet_ratio=3).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    torch.manual_seed(0)
    batched = [r for r in batch_stream(m, prompts, max_new_tokens=6, temperature=0)]
    for b, p in enumerate(prompts):
        torch.manual_seed(0)
        single = [r[0] for r in batch_stream(m, [p], max_new_tokens=6, temperature=0)]
        assert [r[b] for r in batched] == single


def test_rollback_is_refused_and_prefix_cache_reuses_only_whole_entries():
    m = dn_model(deltanet_ratio=3).eval()
    cache = m.new_cache()
    with torch.no_grad():
        m(torch.randint(0, 64, (1, 8)), cache=cache)
    with pytest.raises(NotImplementedError):
        truncate_cache(cache, 5)
    pc = PrefixCache(m)
    assert pc.rolling
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        ref, _ = m(torch.tensor([[1, 2, 3, 4, 5, 6, 7]]))
        pc.prefill(ids)
        logits, _, reused = pc.prefill(torch.tensor([[1, 2, 3, 4, 5, 6, 7]]))
    assert reused == 6
    torch.testing.assert_close(logits[:, -1], ref[:, -1], atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        _, _, reused = pc.prefill(torch.tensor([[1, 2, 3, 9, 9]]))     # partial match: can't cut the state
    assert reused == 0


def test_state_bytes_constant_vs_kv_cache():
    m = dn_model(deltanet_ratio=3)
    short, long = state_bytes(m, 100), state_bytes(m, 10_000)
    assert short["recurrent"] == long["recurrent"] > 0 and short["attention_layers"] == 1
    assert long["kv_cache"] == 100 * short["kv_cache"]
    plain = state_bytes(dn_model(), 10_000)
    assert plain["recurrent"] == 0 and plain["kv_cache"] == 4 * long["kv_cache"]


def test_training_reduces_loss_and_gates_get_gradients(tmp_path):
    tok = tiny_tok()
    ds = TokenDataset(torch.tensor(tok.encode(TEXT * 3)), context_length=16)
    m = dn_model(vocab=tok.vocab_size, n_layers=2, deltanet_ratio=1)
    x, y = ds.batch("val", 4)
    _, loss0 = m(x, y)
    loss0.backward()
    dn = m.blocks[0].attn
    assert isinstance(dn, GatedDeltaNet)
    for p in (dn.A_log, dn.dt_bias, dn.conv.weight, dn.wab.weight, dn.wz.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    m.zero_grad()
    tc = TrainConfig(max_steps=30, batch_size=4, lr=3e-3, eval_every=10**9, warmup_steps=3, out_dir=str(tmp_path))
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    m.eval()
    with torch.no_grad():
        _, loss1 = m(x, y)
    assert loss1 < loss0 - 0.5
