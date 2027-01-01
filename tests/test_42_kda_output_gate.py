"""Kimi Linear's low-rank sigmoid output gate for KDA layers (llm/kda.py, ModelConfig.kda_out_gate)."""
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
from llm.gated_deltanet import GatedDeltaNet, state_bytes  # noqa: E402
from llm.kda import KimiDeltaAttention  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def kda_model(vocab=64, n_layers=4, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=n_layers, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


KDA = {"deltanet_ratio": 3, "deltanet_gate": "channel"}


def test_default_unchanged_layout_and_params():
    assert ModelConfig().kda_out_gate == "silu"
    silu, sig, low = (kda_model(**KDA, kda_out_gate=g) for g in ("silu", "sigmoid", "lowrank_sigmoid"))
    default = kda_model(**KDA)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(default(x)[0], silu(x)[0], rtol=0, atol=0)
    layer = low.blocks[0].attn
    assert not hasattr(layer, "wz") and layer.g_down.weight.shape == (8, 32) and layer.g_up.weight.shape == (32, 8)
    assert torch.equal(layer.g_up.bias, torch.zeros(32))                 # sigmoid(0) = ½ at init
    assert type(low.blocks[3].attn).__name__ == "Attention"              # attention layers untouched
    # per KDA layer: − wz (d·H·D) + g_down (d·D) + g_up (D·H·D) + bias (H·D) = −1024 + 256 + 256 + 32 = −480
    assert low.num_params() - silu.num_params() == 3 * -480
    assert sig.num_params() == silu.num_params()
    assert state_bytes(low, 1000) == state_bytes(silu, 1000)            # the gate does not touch the state
    with pytest.raises(ValueError):
        kda_model(**KDA, kda_out_gate="relu")


def test_gate_bias_init_sets_how_open_the_gate_starts():
    assert ModelConfig().kda_out_gate_bias == 0.0
    x = torch.randn(2, 9, 32)
    for b0, expected in ((0.0, 0.5), (-3.0, torch.sigmoid(torch.tensor(-3.0)).item())):
        m = kda_model(**KDA, kda_out_gate="lowrank_sigmoid", kda_out_gate_bias=b0)
        layer = m.blocks[0].attn
        assert torch.equal(layer.g_up.bias, torch.full((32,), b0))
        with torch.no_grad():
            gate = layer.output_gate(x)
        assert abs(gate.mean().item() - expected) < 0.01                 # weights ~0.02: the bias dominates at init
    # the bias init only changes the bias: every other initial weight is the same
    a = kda_model(**KDA, kda_out_gate="lowrank_sigmoid").state_dict()
    b = kda_model(**KDA, kda_out_gate="lowrank_sigmoid", kda_out_gate_bias=-3.0).state_dict()
    assert [k for k in a if not torch.equal(a[k], b[k])] == [f"blocks.{i}.attn.g_up.bias" for i in range(3)]


def test_base_output_gate_is_silu():
    """The refactor into GatedDeltaNet.output_gate keeps the inherited SiLU gate exactly."""
    m = kda_model(deltanet_ratio=3)
    layer = m.blocks[0].attn
    assert type(layer) is GatedDeltaNet
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(layer.output_gate(x), F.silu(layer.wz(x)), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["sigmoid", "lowrank_sigmoid"])
def test_sigmoid_gates_stay_in_unit_interval(kind):
    layer = kda_model(**KDA, kda_out_gate=kind).blocks[0].attn
    with torch.no_grad():
        for p in layer.parameters():                                     # push the pre-activations far out
            p.mul_(30)
        gate = layer.output_gate(torch.randn(2, 7, 32) * 5)
    assert gate.shape == (2, 7, 32)
    assert gate.min() >= 0 and gate.max() <= 1
    silu = kda_model(**KDA).blocks[0].attn                               # SiLU goes negative and past 1
    with torch.no_grad():
        silu.wz.weight.mul_(100)
        g = silu.output_gate(torch.randn(2, 7, 32))
    assert g.min() < 0 and g.max() > 1


def test_low_rank_gate_is_a_factored_full_rank_sigmoid_gate():
    """With W_z = W_up · W_down and a zero bias, the two sigmoid gates compute the same model."""
    low = kda_model(**KDA, kda_out_gate="lowrank_sigmoid").eval()
    sig = kda_model(**KDA, kda_out_gate="sigmoid").eval()
    state = {k: v for k, v in low.state_dict().items() if ".g_down." not in k and ".g_up." not in k}
    for i in range(3):
        a = low.blocks[i].attn
        state[f"blocks.{i}.attn.wz.weight"] = a.g_up.weight @ a.g_down.weight
    sig.load_state_dict(state)
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        torch.testing.assert_close(sig(x, all_logits=True)[0], low(x, all_logits=True)[0], atol=1e-5, rtol=1e-5)
        low.blocks[0].attn.g_up.bias.fill_(1.0)                          # the bias is a real extra degree of freedom
        assert not torch.allclose(sig(x)[0], low(x)[0], atol=1e-4)


@pytest.mark.parametrize("kind", ["sigmoid", "lowrank_sigmoid"])
def test_cached_decoding_and_padded_batches(kind):
    m = kda_model(**KDA, kda_out_gate=kind).eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = m.new_cache()
        m(x[:, :6], cache=cache)
        steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(6, 20)], 1)
    torch.testing.assert_close(steps, full[:, 6:20], atol=1e-4, rtol=1e-4)
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    batched = list(batch_stream(m, prompts, max_new_tokens=6, temperature=0))
    for b, p in enumerate(prompts):
        single = [r[0] for r in batch_stream(m, [p], max_new_tokens=6, temperature=0)]
        assert [r[b] for r in batched] == single


def test_training_and_gradients_reach_the_gate(tmp_path):
    tok = tiny_tok()
    ds = TokenDataset(torch.tensor(tok.encode(TEXT * 3)), context_length=16)
    m = kda_model(vocab=tok.vocab_size, n_layers=2, deltanet_ratio=1, deltanet_gate="channel",
                  kda_out_gate="lowrank_sigmoid")
    x, y = ds.batch("val", 4)
    _, loss0 = m(x, y)
    loss0.backward()
    layer = m.blocks[0].attn
    assert isinstance(layer, KimiDeltaAttention)
    for p in (layer.g_down.weight, layer.g_up.weight, layer.g_up.bias):
        assert p.grad is not None and p.grad.abs().sum() > 0
    m.zero_grad()
    tc = TrainConfig(max_steps=30, batch_size=4, lr=3e-3, eval_every=10**9, warmup_steps=3, out_dir=str(tmp_path))
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    m.eval()
    with torch.no_grad():
        _, loss1 = m(x, y)
    assert loss1 < loss0 - 0.5
    # a checkpoint round-trip through the config dict rebuilds the same layer type
    m2 = GPT(ModelConfig(**m.cfg.to_dict()))
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(m2(x, y)[1], loss1)
