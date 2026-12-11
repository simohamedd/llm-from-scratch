import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_tok  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.export import check_exportable  # noqa: E402
from llm.gated_attention import (OutputGate, attention_probs, attention_sink_share,  # noqa: E402
                                 max_activation, mean_gate)
from llm.model import GPT  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def gated_model(vocab=64, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def test_defaults_unchanged_and_gate_parameter_counts():
    base = gated_model()
    assert base.cfg.attn_gate == "" and base.blocks[0].attn.gate is None
    d, H, D, L = 32, 4, 8, 2
    assert gated_model(attn_gate="elementwise").num_params() - base.num_params() == L * d * H * D
    assert gated_model(attn_gate="headwise").num_params() - base.num_params() == L * d * H
    with pytest.raises(ValueError):
        gated_model(attn_gate="bogus")
    with pytest.raises(NotImplementedError):
        gated_model(attn_gate="headwise", mla_kv_rank=16, mla_rope_dim=4)
    with pytest.raises(NotImplementedError):
        check_exportable(ModelConfig(attn_gate="elementwise"))


def test_gate_math_open_gate_is_identity_and_closed_gate_is_zero():
    torch.manual_seed(0)
    x, y = torch.randn(2, 5, 16), torch.randn(2, 4, 5, 8)
    for kind in ("headwise", "elementwise"):
        g = OutputGate(16, 4, 8, kind)
        out = g(x, y)
        assert out.shape == y.shape and g.last_gate.shape == (2, 4, 5, 8 if kind == "elementwise" else 1)
        # reference: sigmoid of a linear map, broadcast over each head's dims
        ref = torch.sigmoid(x @ g.w_gate.weight.T).view(2, 5, 4, -1).transpose(1, 2) * y
        torch.testing.assert_close(out, ref)
        torch.nn.init.constant_(g.w_gate.weight, 0.0)
        g.w_gate.weight.data[:, 0] = 1e4          # huge positive input on feature 0 -> gate ~1 or ~0
        xs = torch.zeros_like(x)
        xs[..., 0] = 1.0
        torch.testing.assert_close(g(xs, y), y)
        torch.testing.assert_close(g(-xs, y), torch.zeros_like(y))


@pytest.mark.parametrize("kind", ["headwise", "elementwise"])
def test_gated_model_kv_cache_and_softcap_paths_match_full_forward(kind):
    for extra in ({}, {"qk_norm": True, "attn_softcap": 5.0}, {"sliding_window": 4}):
        m = gated_model(attn_gate=kind, **extra).eval()
        x = torch.randint(0, 64, (2, 12))
        full, _ = m(x, all_logits=True)
        cache = m.new_cache()
        m(x[:, :5], cache=cache)
        steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(5, 12)], 1)
        torch.testing.assert_close(steps, full[:, 5:12], atol=1e-4, rtol=1e-4)


def test_attention_probs_rows_sum_to_one_and_match_sdpa_output():
    m = gated_model(attn_gate="elementwise", qk_norm=True).eval()
    x = torch.randint(0, 64, (2, 10))
    probs = attention_probs(m, x)
    assert len(probs) == 2 and probs[0].shape == (2, 4, 10, 10)
    torch.testing.assert_close(probs[0].sum(-1), torch.ones(2, 4, 10))
    assert (probs[0].triu(1) == 0).all()                        # causal
    # recompute layer-0 attention output with the probabilities and compare with the real forward
    a, captured = m.blocks[0].attn, {}
    h = a.register_forward_hook(lambda mod, args, out: captured.update(x=args[0], out=out))
    m(x)
    h.remove()
    v = a.wv(captured["x"]).view(2, 10, 2, 8).transpose(1, 2).repeat_interleave(2, dim=1)
    torch.testing.assert_close(a._out(captured["x"], probs[0] @ v), captured["out"], atol=1e-5, rtol=1e-4)
    sinks = attention_sink_share(m, x, skip=2)
    assert len(sinks) == 2 and all(0 < s < 1 for s in sinks)
    assert max_activation(m, x) > 0 and 0 < mean_gate(m) < 1


def test_gated_model_trains_and_gate_gets_gradients(tmp_path):
    t = tiny_tok()
    m = gated_model(t.vocab_size, attn_gate="elementwise")
    ds = TokenDataset(torch.tensor(t.encode(TEXT * 3)), context_length=32)
    x, y = ds.batch("val", 8)
    m(x, y)[1].backward()
    assert m.blocks[0].attn.gate.w_gate.weight.grad.abs().sum() > 0
    m.zero_grad()
    m.eval()
    before = m(x, y)[1].item()
    train(m, ds, TrainConfig(max_steps=60, batch_size=8, eval_every=1000, eval_iters=1,
                             warmup_steps=5, out_dir=str(tmp_path)), device="cpu", log=lambda *_: None)
    m.eval()
    assert m(x, y)[1].item() < before * 0.7
