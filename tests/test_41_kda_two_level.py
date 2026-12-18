"""Two-level chunking for Kimi Delta Attention: same numbers as the flat kernel and the token loop."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import ModelConfig  # noqa: E402
from llm.gated_deltanet import recurrent_gated_delta_rule  # noqa: E402
from llm.kda import (_pairwise_explicit, _pairwise_two_level, chunk_kda,  # noqa: E402
                     chunk_kda_two_level)
from llm.model import GPT  # noqa: E402


def rand_inputs(B=2, H=3, T=45, Dk=8, Dv=5, decay=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, Dk, generator=g)
    k = F.normalize(torch.randn(B, H, T, Dk, generator=g), dim=-1)
    v = torch.randn(B, H, T, Dv, generator=g)
    logα = -torch.rand(B, H, T, Dk, generator=g) * decay
    beta = torch.rand(B, H, T, generator=g)
    return q, k, v, logα, beta


def kda_model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, context_length=48,
                           deltanet_ratio=1, deltanet_gate="channel", **kw))


def test_pairwise_blocks_equal_explicit():
    """The factored off-diagonal blocks give exactly the explicit (C × C × d_k) products."""
    q, k, _, g, _ = rand_inputs(T=32)
    G = g.reshape(2, 3, 2, 16, 8).cumsum(-2)
    q, k = q.reshape(2, 3, 2, 16, 8), k.reshape(2, 3, 2, 16, 8)
    kk_ref, qk_ref = _pairwise_explicit(q, k, G)
    for sub in (1, 4, 8, 16):
        kk, qk = _pairwise_two_level(q, k, G, sub)
        torch.testing.assert_close(kk, kk_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(qk, qk_ref, atol=1e-5, rtol=1e-5)
    assert (qk_ref.triu(1) == 0).all()                    # causal: nothing above the diagonal


@pytest.mark.parametrize("chunk,sub", [(64, 16), (16, 4), (20, 6), (7, 3), (1, 1), (128, 32)])
def test_two_level_equals_recurrent_and_flat(chunk, sub):
    q, k, v, g, beta = rand_inputs()
    S0 = torch.randn(2, 3, 8, 5)
    o_ref, S_ref = recurrent_gated_delta_rule(q, k, v, g, beta, S0)
    o, S = chunk_kda_two_level(q, k, v, g, beta, S0, chunk, sub)
    torch.testing.assert_close(o, o_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(S, S_ref, atol=1e-4, rtol=1e-4)
    o_flat, _ = chunk_kda(q, k, v, g, beta, S0, 16)
    torch.testing.assert_close(o, o_flat, atol=1e-4, rtol=1e-4)
    # a sequence split in two, carrying S, gives the same outputs
    o1, S1 = chunk_kda_two_level(q[:, :, :19], k[:, :, :19], v[:, :, :19], g[:, :, :19], beta[:, :, :19], S0, chunk, sub)
    o2, _ = chunk_kda_two_level(q[:, :, 19:], k[:, :, 19:], v[:, :, 19:], g[:, :, 19:], beta[:, :, 19:], S1, chunk, sub)
    torch.testing.assert_close(torch.cat([o1, o2], 2), o_ref, atol=1e-4, rtol=1e-4)


def test_gradients_match_recurrent():
    q, k, v, g, beta = rand_inputs(T=40)
    ins = [t.clone().requires_grad_() for t in (q, k, v, g)]
    ref = [t.clone().requires_grad_() for t in (q, k, v, g)]
    chunk_kda_two_level(*ins, beta, None, 32, 8)[0].square().sum().backward()
    recurrent_gated_delta_rule(*ref, beta)[0].square().sum().backward()
    for a, b in zip(ins, ref):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-3, rtol=1e-3)


def test_fast_decay_does_not_overflow():
    """α ≈ e⁻⁴⁰ per token in some channels: exp(−Γ) would overflow float32 within a 64-token chunk."""
    q, k, v, g, beta = rand_inputs(T=64, decay=40.0)
    o_ref, S_ref = recurrent_gated_delta_rule(q, k, v, g, beta)
    o, S = chunk_kda_two_level(q, k, v, g, beta, None, 64, 16)
    assert torch.isfinite(o).all() and torch.isfinite(S).all()
    torch.testing.assert_close(o, o_ref, atol=1e-4, rtol=1e-4)


def test_model_flag_same_outputs_same_params():
    assert ModelConfig().kda_chunk == "flat"
    flat, two = kda_model(), kda_model(kda_chunk="two_level")
    assert two.blocks[0].attn.chunk_size == 64 and flat.blocks[0].attn.chunk_size == 16
    assert two.num_params() == flat.num_params()
    two.load_state_dict(flat.state_dict())
    x = torch.randint(0, 64, (2, 48))
    with torch.no_grad():
        torch.testing.assert_close(two(x, all_logits=True)[0], flat(x, all_logits=True)[0], atol=1e-4, rtol=1e-4)
    # cached decoding still works with the two-level kernel (prefill in a big chunk, then one token at a time)
    two.eval()
    with torch.no_grad():
        full, _ = two(x, all_logits=True)
        cache = two.new_cache()
        two(x[:, :40], cache=cache)
        steps = torch.cat([two(x[:, i:i + 1], cache=cache)[0] for i in range(40, 48)], 1)
    torch.testing.assert_close(steps, full[:, 40:], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
        kda_model(kda_chunk="three_level")
