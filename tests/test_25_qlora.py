import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import tiny_model, tiny_tok  # noqa: E402
from llm.finetune import sft  # noqa: E402
from llm.lora import LoRALinear  # noqa: E402
from llm.qlora import (NF4_CODE, NF4Linear, apply_qlora, dequantize_nf4, dequantize_scales,  # noqa: E402
                       memory_report, merge_qlora, nf4_codebook, quantize_nf4, quantize_scales)
from llm.quantize import Int4Linear, Int8Linear, bits_per_weight, quantize_groups_int4, dequantize_groups_int4  # noqa: E402


def test_nf4_codebook_derived_from_normal_quantiles():
    torch.testing.assert_close(nf4_codebook(), NF4_CODE, atol=1e-6, rtol=0)
    assert NF4_CODE[0] == -1 and NF4_CODE[-1] == 1 and (NF4_CODE == 0).sum() == 1
    assert (NF4_CODE.diff() > 0).all()


def test_nf4_roundtrip_hits_nearest_level():
    torch.manual_seed(0)
    w = torch.randn(8, 100)                              # 100 = one full block of 64 + a padded one
    packed, absmax = quantize_nf4(w, block_size=64)
    assert packed.dtype == torch.uint8 and packed.shape == (8, 64) and absmax.shape == (8, 2)
    w_hat = dequantize_nf4(packed, absmax, 100, 64)
    assert w_hat.shape == w.shape
    # each weight is reconstructed at the nearest codebook level of its block
    blocks = torch.nn.functional.pad(w, (0, 28)).view(8, 2, 64) / absmax.unsqueeze(-1)
    nearest = NF4_CODE[(blocks.unsqueeze(-1) - NF4_CODE).abs().argmin(-1)] * absmax.unsqueeze(-1)
    torch.testing.assert_close(w_hat, nearest.view(8, -1)[:, :100])
    # the block maximum is exact (code ±1) and zeros stay zero
    w[0, :64] = 0.0
    packed, absmax = quantize_nf4(w, 64)
    w_hat = dequantize_nf4(packed, absmax, 100, 64)
    assert (w_hat[0, :64] == 0).all()
    i = w[1, :64].abs().argmax()
    assert torch.isclose(w_hat[1, i], w[1, i])


def test_nf4_beats_uniform_int4_on_gaussian_weights():
    torch.manual_seed(0)
    w = torch.randn(256, 512)
    nf4 = dequantize_nf4(*quantize_nf4(w, 64), 512, 64)
    # same budget as NF4 (absmax scale, symmetric): int4 levels spaced evenly in [-max, max]
    p, s, o = quantize_groups_int4(w, 64, symmetric=True)
    q4 = dequantize_groups_int4(p, s, o, 512, 64)
    err_nf4, err_q4 = (w - nf4).pow(2).mean(), (w - q4).pow(2).mean()
    assert err_nf4 < err_q4


def test_double_quant_scales_close_and_smaller():
    torch.manual_seed(0)
    absmax = torch.rand(40, 9) * 2 + 0.5                 # 360 scales -> 2 blocks of 256
    q, s2, mean = quantize_scales(absmax, 256)
    assert q.dtype == torch.int8 and q.shape == absmax.shape and s2.shape == (2,)
    back = dequantize_scales(q, s2, mean, 256)
    assert (back - absmax).abs().max() <= s2.max() / 2 + 1e-6
    lin = nn.Linear(512, 64, bias=False)
    plain, dq = NF4Linear(lin, 64), NF4Linear(lin, 64, double_quant=True)
    m1, m2 = nn.Sequential(plain), nn.Sequential(dq)
    assert bits_per_weight(m1) == pytest.approx(4.5)
    assert bits_per_weight(m2) < 4.2                     # 4 + 8/64 + 32/(64*256) + mean ≈ 4.13
    assert (plain.weight - dq.weight).abs().max() < 0.01 * lin.weight.abs().max()


def test_nf4_linear_close_to_fp32_and_handles_bias():
    torch.manual_seed(0)
    lin = nn.Linear(96, 40)
    q = NF4Linear(lin, 32)
    x = torch.randn(3, 96)
    rel = (q(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.15
    assert not q.bias.requires_grad
    sd = q.state_dict()
    q2 = NF4Linear(nn.Linear(96, 40), 32)
    q2.load_state_dict(sd)
    torch.testing.assert_close(q2(x), q(x))


@pytest.mark.parametrize("quant,cls", [("nf4", NF4Linear), ("int4", Int4Linear), ("int8", Int8Linear)])
def test_apply_qlora_structure_and_identity_at_init(quant, cls):
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    x = torch.randint(0, t.vocab_size, (2, 10))
    apply_qlora(m, quant=quant, r=4, block_size=16, double_quant=(quant == "nf4"))
    wrapped = [mod for mod in m.modules() if isinstance(mod, LoRALinear)]
    assert len(wrapped) == 2 * 7                          # 7 linear layers per block, 2 blocks
    assert all(isinstance(w.base, cls) for w in wrapped)
    assert isinstance(m.lm_head, nn.Linear)               # output head kept full precision
    assert not any(isinstance(mod, nn.Linear) and mod is not m.lm_head for mod in m.modules())
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    # B = 0 at init -> the model is exactly the quantized base (same quantization, no adapters)
    plain = apply_qlora(tiny_model(t.vocab_size), quant=quant, targets=(), block_size=16,
                        double_quant=(quant == "nf4"))
    torch.testing.assert_close(m(x)[0], plain(x)[0])
    q = copy.deepcopy(m)
    for mod in q.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_B.data.normal_()
    assert not torch.allclose(q(x)[0], m(x)[0])


def test_qlora_trains_only_adapters_and_quantized_weights_untouched():
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    apply_qlora(m, quant="nf4", r=4, block_size=16)
    frozen = {k: v.clone() for k, v in m.state_dict().items() if "lora_" not in k}
    ex = [{"prompt": "hi", "response": "hello there"}, {"prompt": "bye", "response": "see you"}]
    sft(m, t, ex, steps=5, batch_size=2, log=lambda *_: None)
    for k, v in m.state_dict().items():
        if "lora_" not in k:
            assert torch.equal(v, frozen[k]), k
    assert any(mod.lora_B.abs().sum() > 0 for mod in m.modules() if isinstance(mod, LoRALinear))


def test_qlora_reduces_loss_and_tracks_fp32_lora():
    from llm.lora import apply_lora
    from llm.qlora import ALL_LINEAR
    t = tiny_tok()
    torch.manual_seed(1)
    d = torch.randint(0, t.vocab_size, (4, 17))
    x, y = d[:, :-1].contiguous(), d[:, 1:].contiguous()
    curves = {}
    for kind in ("lora", "qlora"):
        m = tiny_model(t.vocab_size)
        if kind == "lora":
            apply_lora(m, targets=ALL_LINEAR, r=8)
        else:
            apply_qlora(m, quant="nf4", r=8, block_size=16)
        torch.manual_seed(0)                              # same LoRA A init in both arms
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                nn.init.normal_(mod.lora_A, std=0.1)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        losses = []
        for _ in range(40):
            loss = m(x, y)[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curves[kind] = losses
    assert curves["qlora"][-1] < 0.95 * curves["qlora"][0]
    assert abs(curves["qlora"][-1] - curves["lora"][-1]) < 0.05


@pytest.mark.parametrize("quant", ["nf4", "int4", "int8"])
def test_merge_qlora_exact_in_fp32_and_close_requantized(quant):
    torch.manual_seed(0)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    apply_qlora(m, quant=quant, r=4, block_size=16)
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_B.data.normal_(std=0.02)
    x = torch.randint(0, t.vocab_size, (2, 10))
    before = m(x)[0]
    merged = merge_qlora(copy.deepcopy(m))
    assert not any(isinstance(mod, LoRALinear) for mod in merged.modules())
    torch.testing.assert_close(merged(x)[0], before, atol=1e-4, rtol=1e-4)
    assert all(p.requires_grad for p in merged.parameters())
    rq = merge_qlora(copy.deepcopy(m), requantize=quant, block_size=16)
    assert any(isinstance(mod, (NF4Linear, Int4Linear, Int8Linear)) for mod in rq.modules())
    rel = (rq(x)[0] - before).norm() / before.norm()
    assert rel < 0.1


def test_memory_report_shrinks_frozen_part():
    t = tiny_tok()
    fp = tiny_model(t.vocab_size)
    from llm.lora import apply_lora
    from llm.qlora import ALL_LINEAR
    apply_lora(fp, targets=ALL_LINEAR, r=4)
    q = apply_qlora(tiny_model(t.vocab_size), quant="nf4", r=4, block_size=16)
    a, b = memory_report(fp), memory_report(q)
    assert a["trainable_mb"] == pytest.approx(b["trainable_mb"])
    assert b["frozen_mb"] < a["frozen_mb"]
    assert b["adam_state_mb"] == pytest.approx(2 * b["trainable_mb"])


def test_bad_quant_and_block_size():
    t = tiny_tok()
    with pytest.raises(ValueError):
        apply_qlora(tiny_model(t.vocab_size), quant="fp8")
    with pytest.raises(ValueError):
        quantize_nf4(torch.randn(4, 8), block_size=3)
