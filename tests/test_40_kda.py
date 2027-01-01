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
from llm.gated_deltanet import GatedDeltaNet, chunk_gated_delta_rule, recurrent_gated_delta_rule, state_bytes  # noqa: E402
from llm.kda import KimiDeltaAttention, channel_decay_stats, chunk_kda  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.speculative import truncate_cache  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def kda_model(vocab=64, n_layers=4, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=n_layers, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def rand_inputs(B=2, H=3, T=21, Dk=8, Dv=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, Dk, generator=g)
    k = F.normalize(torch.randn(B, H, T, Dk, generator=g), dim=-1)
    v = torch.randn(B, H, T, Dv, generator=g)
    logα = -torch.rand(B, H, T, Dk, generator=g) * 2      # one decay per key channel, α ∈ (e^-2, 1]
    beta = torch.rand(B, H, T, generator=g)
    return q, k, v, logα, beta


def test_defaults_unchanged_layout_and_params():
    assert ModelConfig().deltanet_gate == "head"
    head = kda_model(deltanet_ratio=3)
    m = kda_model(deltanet_ratio=3, deltanet_gate="channel")
    assert [type(b.attn).__name__ for b in m.blocks] == ["KimiDeltaAttention"] * 3 + ["Attention"]
    assert all(type(b.attn) is GatedDeltaNet for b in head.blocks[:3])
    assert not hasattr(m.blocks[0].attn, "wab") and m.blocks[0].attn.dt_bias.shape == (32,)
    # per layer: − wab (2·d·H) − dt_bias (H) + wb (d·H) + f_down (d·D) + f_up (D·H·D) + dt_bias (H·D)
    #            = −256 − 4 + 128 + 256 + 256 + 32 = +412
    assert m.num_params() - head.num_params() == 3 * 412
    # same recurrent state size: the gate changes how S fades, not its shape
    assert state_bytes(m, 1000) == state_bytes(head, 1000)
    with pytest.raises(ValueError):
        kda_model(deltanet_ratio=1, deltanet_gate="row")


def test_channel_decay_math_one_step():
    """S = (I − βkkᵀ) Diag(α) S0 + βkvᵀ: each row of S fades at its own rate before the delta write."""
    q, k, v, g, beta = rand_inputs(B=1, H=1, T=1, Dk=4, Dv=3)
    S0 = torch.randn(1, 1, 4, 3)
    o, S = recurrent_gated_delta_rule(q, k, v, g, beta, S0)
    kk, a, b = k[0, 0, 0], g[0, 0, 0].exp(), beta[0, 0, 0]
    ref = (torch.eye(4) - b * torch.outer(kk, kk)) @ torch.diag(a) @ S0[0, 0] + b * torch.outer(kk, v[0, 0, 0])
    torch.testing.assert_close(S[0, 0], ref)
    torch.testing.assert_close(o[0, 0, 0], ref.T @ q[0, 0, 0])
    # with k = 0 (nothing written) channel c of the memory is scaled by α_c alone
    _, S = recurrent_gated_delta_rule(q, torch.zeros_like(k), v, g, beta, S0)
    torch.testing.assert_close(S[0, 0], a[:, None] * S0[0, 0])


@pytest.mark.parametrize("chunk", [1, 4, 7, 64])
def test_chunked_equals_recurrent(chunk):
    q, k, v, g, beta = rand_inputs()
    S0 = torch.randn(2, 3, 8, 5)
    o_ref, S_ref = recurrent_gated_delta_rule(q, k, v, g, beta, S0)
    o, S = chunk_kda(q, k, v, g, beta, S0, chunk_size=chunk)
    torch.testing.assert_close(o, o_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(S, S_ref, atol=1e-4, rtol=1e-4)
    o1, S1 = chunk_kda(q[:, :, :9], k[:, :, :9], v[:, :, :9], g[:, :, :9], beta[:, :, :9], S0, chunk)
    o2, _ = chunk_kda(q[:, :, 9:], k[:, :, 9:], v[:, :, 9:], g[:, :, 9:], beta[:, :, 9:], S1, chunk)
    torch.testing.assert_close(torch.cat([o1, o2], 2), o_ref, atol=1e-4, rtol=1e-4)
    # gradients agree too, including the gate's
    ins = [t.clone().requires_grad_() for t in (q, k, v, g)]
    ref = [t.clone().requires_grad_() for t in (q, k, v, g)]
    chunk_kda(*ins, beta, S0, chunk)[0].square().sum().backward()
    recurrent_gated_delta_rule(*ref, beta, S0)[0].square().sum().backward()
    for a, b in zip(ins, ref):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-3, rtol=1e-3)


def test_equal_channels_reduce_to_gated_deltanet():
    q, k, v, g, beta = rand_inputs()
    gh = g[..., 0]                                                       # one decay per head
    S0 = torch.randn(2, 3, 8, 5)
    o_h, S_h = chunk_gated_delta_rule(q, k, v, gh, beta, S0, chunk_size=8)
    o_c, S_c = chunk_kda(q, k, v, gh[..., None].expand_as(g), beta, S0, chunk_size=8)
    torch.testing.assert_close(o_c, o_h, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(S_c, S_h, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("extra", [{}, {"deltanet_conv": 2}, {"attn_gate": "headwise"}])
def test_cached_decoding_matches_full_forward(extra):
    m = kda_model(deltanet_ratio=1, deltanet_gate="channel", **extra).eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = m.new_cache()
        m(x[:, :6], cache=cache)
        steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(6, 20)], 1)
    torch.testing.assert_close(steps, full[:, 6:20], atol=1e-4, rtol=1e-4)
    assert cache.rec[0][1].shape == (2, 4, 8, 8)
    with pytest.raises(NotImplementedError):
        truncate_cache(cache, 5)


def test_padded_batch_matches_single_rows():
    m = kda_model(deltanet_ratio=3, deltanet_gate="channel").eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    torch.manual_seed(0)
    batched = [r for r in batch_stream(m, prompts, max_new_tokens=6, temperature=0)]
    for b, p in enumerate(prompts):
        torch.manual_seed(0)
        single = [r[0] for r in batch_stream(m, [p], max_new_tokens=6, temperature=0)]
        assert [r[b] for r in batched] == single


def test_training_reduces_loss_gate_gradients_and_stats(tmp_path):
    tok = tiny_tok()
    ds = TokenDataset(torch.tensor(tok.encode(TEXT * 3)), context_length=16)
    m = kda_model(vocab=tok.vocab_size, n_layers=2, deltanet_ratio=1, deltanet_gate="channel")
    x, y = ds.batch("val", 4)
    _, loss0 = m(x, y)
    loss0.backward()
    kda = m.blocks[0].attn
    assert isinstance(kda, KimiDeltaAttention)
    for p in (kda.A_log, kda.dt_bias, kda.f_down.weight, kda.f_up.weight, kda.wb.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    m.zero_grad()
    tc = TrainConfig(max_steps=30, batch_size=4, lr=3e-3, eval_every=10**9, warmup_steps=3, out_dir=str(tmp_path))
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    m.eval()
    with torch.no_grad():
        _, loss1 = m(x, y)
    assert loss1 < loss0 - 0.5
    stats = channel_decay_stats(m, x)
    assert [s["layer"] for s in stats] == [0]
    s = stats[0]
    assert 0 < s["mean_alpha"] < 1 and s["channel_spread"] > 0 and s["memory_slowest"] >= s["memory_fastest"] >= 1
