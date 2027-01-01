import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_tok  # noqa: E402
from llm.attention_sinks import sink_gate, sink_logits, sink_mass, softmax_with_sink  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.export import check_exportable  # noqa: E402
from llm.gated_attention import attention_probs  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def sink_model(vocab=64, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def test_defaults_unchanged_parameter_count_and_refusals():
    base = sink_model()
    assert base.cfg.attn_sinks is False and base.blocks[0].attn.sinks is None
    m = sink_model(attn_sinks=True)
    assert m.num_params() - base.num_params() == 2 * 4                    # n_layers × n_heads scalars
    assert all((s == 0).all() for s in sink_logits(m))                    # init = "softmax + 1"
    # the trunk's other weights are initialised identically with and without sinks
    sd, sd0 = m.state_dict(), base.state_dict()
    assert all(torch.equal(sd[k], sd0[k]) for k in sd0)
    with pytest.raises(NotImplementedError):
        sink_model(attn_sinks=True, mla_kv_rank=16, mla_rope_dim=4)
    with pytest.raises(NotImplementedError):
        check_exportable(ModelConfig(attn_sinks=True))


def test_softmax_with_sink_math():
    torch.manual_seed(0)
    scores, s = torch.randn(2, 3, 5, 7), torch.randn(3)
    p = softmax_with_sink(scores, s)
    # reference: exp(score) / (exp(s_h) + Σ exp(score))
    e = scores.exp()
    torch.testing.assert_close(p, e / (e.sum(-1, keepdim=True) + s.exp().view(1, 3, 1, 1)))
    assert (p.sum(-1) < 1).all()
    torch.testing.assert_close(softmax_with_sink(scores, None), F.softmax(scores, -1))
    # s = 0 is "softmax + 1"; a very negative sink is the plain softmax
    torch.testing.assert_close(softmax_with_sink(scores, torch.zeros(3)), e / (1 + e.sum(-1, keepdim=True)))
    torch.testing.assert_close(softmax_with_sink(scores, torch.full((3,), -1e4)), F.softmax(scores, -1))
    # a fully masked row reads nothing instead of producing NaN
    masked = torch.full((1, 3, 1, 4), float("-inf"))
    assert torch.equal(softmax_with_sink(masked, s), torch.zeros(1, 3, 1, 4))


def test_sink_equals_headwise_gate_on_plain_attention():
    """y_sink = y_plain · sigmoid(logsumexp(scores) − s): a sink is a head-wise gate with a fixed input."""
    torch.manual_seed(0)
    scores, v, s = torch.randn(2, 3, 5, 7) * 3, torch.randn(2, 3, 7, 4), torch.randn(3) * 2
    y_sink = softmax_with_sink(scores, s) @ v
    y_plain = F.softmax(scores, -1) @ v
    torch.testing.assert_close(y_sink, y_plain * sink_gate(scores, s), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("extra", [{}, {"qk_norm": True, "attn_softcap": 5.0}, {"sliding_window": 4},
                                   {"attn_gate": "headwise"}])
def test_kv_cache_decoding_matches_full_forward(extra):
    m = sink_model(attn_sinks=True, **extra).eval()
    with torch.no_grad():
        for b in m.blocks:                                  # non-trivial sinks so the test means something
            b.attn.sinks.logits.copy_(torch.tensor([-2.0, 0.0, 1.0, 3.0]))
    x = torch.randint(0, 64, (2, 12))
    full, _ = m(x, all_logits=True)
    cache = m.new_cache()
    m(x[:, :5], cache=cache)
    steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(5, 12)], 1)
    torch.testing.assert_close(steps, full[:, 5:12], atol=1e-4, rtol=1e-4)


def test_zero_init_sinks_without_effect_when_very_negative_and_probs_reproduce_output():
    plain, m = sink_model().eval(), sink_model(attn_sinks=True).eval()
    x = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        for b in m.blocks:
            b.attn.sinks.logits.fill_(-1e4)               # sink never chosen -> exactly the plain model
    torch.testing.assert_close(m(x, all_logits=True)[0], plain(x, all_logits=True)[0], atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        for b in m.blocks:
            b.attn.sinks.logits.fill_(2.0)
    probs = attention_probs(m, x)
    assert (probs[0].sum(-1) < 1).all() and (probs[0].triu(1) == 0).all()
    a, captured = m.blocks[0].attn, {}
    h = a.register_forward_hook(lambda mod, args, out: captured.update(x=args[0], out=out))
    m(x)
    h.remove()
    v = a.wv(captured["x"]).view(2, 10, 2, 8).transpose(1, 2).repeat_interleave(2, dim=1)
    torch.testing.assert_close(a._out(captured["x"], probs[0] @ v), captured["out"], atol=1e-5, rtol=1e-4)
    mass = sink_mass(m, x, skip=2)
    assert len(mass) == 2 and all(0 < s < 1 for s in mass)
    # with sink logit 2 vs ~0 scores: the first query (one key) gives e²/(e²+e^score) to the sink
    assert probs[0][:, :, 0, 0].max() < 1 / (1 + math.exp(2.0) * 0.5)


def test_trains_and_sinks_get_gradients(tmp_path):
    t = tiny_tok()
    m = sink_model(t.vocab_size, attn_sinks=True)
    ds = TokenDataset(torch.tensor(t.encode(TEXT * 3)), context_length=32)
    x, y = ds.batch("val", 8)
    m(x, y)[1].backward()
    assert m.blocks[0].attn.sinks.logits.grad.abs().sum() > 0
    m.zero_grad()
    m.eval()
    before = m(x, y)[1].item()
    train(m, ds, TrainConfig(max_steps=60, batch_size=8, eval_every=1000, eval_iters=1,
                             warmup_steps=5, out_dir=str(tmp_path)), device="cpu", log=lambda *_: None)
    m.eval()
    assert m(x, y)[1].item() < before * 0.7
    assert any((s != 0).any() for s in sink_logits(m))
