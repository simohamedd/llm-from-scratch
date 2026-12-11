"""QLoRA — LoRA adapters on top of a frozen, quantized base model (Dettmers et al., 2023).

LoRA already freezes the base weights and trains only the small ``B @ A`` update. QLoRA's
observation: a frozen weight is never updated, so it does not need to be stored in high precision
either. Store it in 4 bits, dequantize on the fly in every forward / backward pass, and keep only
the adapters (and their optimizer state) in full precision:

    y = dequant(W_4bit) @ x  +  (alpha / r) * B @ (A @ x)        gradients flow to A and B only

The paper adds three ideas, two of which are implemented here from scratch:

1. **NF4 (4-bit NormalFloat)**. Pretrained weights are roughly normally distributed, so instead of
   16 *evenly spaced* levels (int4) use 16 levels at the *quantiles* of N(0, 1), rescaled to
   [-1, 1]. Each level is then hit about equally often — an information-theoretically better use of
   4 bits for bell-shaped data. One absmax scale per block of 64 weights maps each block into [-1, 1].
2. **Double quantization**. A fp32 absmax per 64 weights costs 32 / 64 = 0.5 bits per weight.
   Quantize those scales too: subtract their mean and store them as int8 with one fp32 scale per
   256 of them -> 8 / 64 + 32 / (64 * 256) ≈ 0.127 bits per weight (the paper uses FP8; int8 here).
3. Paged optimizers (moving optimizer state to CPU RAM on memory spikes) — a CUDA memory-management
   trick, not a modelling idea, so it is left out.

Use: ``apply_qlora(model, quant="nf4")`` then train with ``sft()`` / ``dpo()`` / ``grpo()`` as usual,
and ``merge_qlora(model)`` to fold the adapters into a plain fp32 model (or re-quantize it).
See docs/advanced/qlora.md.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import LoRALinear
from .quantize import Int4Linear, Int8Linear, pack_int4, unpack_int4

# The 16 NF4 levels exactly as used by bitsandbytes / QLoRA (asymmetric: 8 positive, 7 negative, 0).
NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])


def nf4_codebook(offset: float = 0.9677083) -> torch.Tensor:
    """Derive the NF4 levels from normal quantiles (reproduces ``NF4_CODE``).

    Positive half: 8 quantiles of N(0, 1) evenly spaced in probability from ``offset`` down to 0.5;
    negative half: 7 of them. Joined with an exact 0 and divided by the largest, giving 16 values in
    [-1, 1] with 0 represented exactly (important: padding and zero weights stay zero). ``offset`` is
    the paper's choice that keeps the extreme quantiles finite (``ndtri(1) = inf``).
    """
    def quantiles(n):
        p = torch.linspace(offset, 0.5, n, dtype=torch.float64)[:-1]
        return torch.special.ndtri(p)
    v = torch.cat([quantiles(9), torch.zeros(1, dtype=torch.float64), -quantiles(8)])
    v = v.sort().values
    return (v / v.abs().max()).float()


def _to_blocks(w: torch.Tensor, block_size: int):
    """(out, in) -> (out, n_blocks, block_size), zero-padding ``in`` to a multiple of block_size."""
    if block_size < 2 or block_size % 2:
        raise ValueError("block_size must be an even number >= 2")
    pad = (-w.shape[1]) % block_size
    return F.pad(w.float(), (0, pad)).view(w.shape[0], -1, block_size)


def quantize_nf4(w: torch.Tensor, block_size: int = 64):
    """Blockwise NF4: returns ``(packed uint8 (out, in_padded / 2), absmax fp32 (out, n_blocks))``."""
    blocks = _to_blocks(w, block_size)
    absmax = blocks.abs().amax(dim=-1, keepdim=True)
    absmax = torch.where(absmax == 0, torch.ones_like(absmax), absmax)   # all-zero block: any scale
    x = blocks / absmax                                                  # now in [-1, 1]
    # nearest level: the codebook is sorted, so compare against the midpoints between levels
    mids = (NF4_CODE[1:] + NF4_CODE[:-1]) / 2
    q = torch.bucketize(x, mids)                                         # 0..15
    return pack_int4(q.view(w.shape[0], -1)), absmax.squeeze(-1)


def dequantize_nf4(packed, absmax, in_features: int, block_size: int) -> torch.Tensor:
    out_f = packed.shape[0]
    q = unpack_int4(packed).long().view(out_f, -1, block_size)
    w = NF4_CODE.to(absmax.device)[q] * absmax.float().unsqueeze(-1)
    return w.view(out_f, -1)[:, :in_features]


def quantize_scales(absmax: torch.Tensor, block_size: int = 256):
    """Double quantization: fp32 scales -> int8 codes + one fp32 scale per ``block_size`` scales.

    Scales are all positive, so they are centred first (``mean`` subtracted) to use the signed range.
    Returns ``(q int8 like absmax, scale2 fp32 (n_blocks,), mean fp32 scalar)``.
    """
    flat = absmax.flatten().float()
    mean = flat.mean()
    pad = (-flat.numel()) % block_size
    c = F.pad(flat - mean, (0, pad)).view(-1, block_size)
    s2 = (c.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
    q = torch.clamp(torch.round(c / s2), -127, 127).to(torch.int8)
    return q.flatten()[:flat.numel()].view_as(absmax), s2.squeeze(-1), mean


def dequantize_scales(q, scale2, mean, block_size: int = 256) -> torch.Tensor:
    flat = q.flatten().float()
    pad = (-flat.numel()) % block_size
    c = F.pad(flat, (0, pad)).view(-1, block_size) * scale2.unsqueeze(-1)
    return (c.flatten()[:flat.numel()] + mean).view_as(q)


class NF4Linear(nn.Module):
    """Frozen ``nn.Linear`` stored as blockwise NF4 (optionally with double-quantized scales)."""

    def __init__(self, linear: nn.Linear, block_size: int = 64, double_quant: bool = False,
                 scale_block_size: int = 256):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.block_size, self.double_quant, self.scale_block_size = block_size, double_quant, scale_block_size
        packed, absmax = quantize_nf4(linear.weight.data, block_size)
        self.register_buffer("w_packed", packed)
        if double_quant:
            q, s2, mean = quantize_scales(absmax, scale_block_size)
            self.register_buffer("absmax_q", q)
            self.register_buffer("absmax_scale", s2)
            self.register_buffer("absmax_mean", mean)
        else:
            self.register_buffer("absmax", absmax)
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad = False

    def scales(self) -> torch.Tensor:
        if self.double_quant:
            return dequantize_scales(self.absmax_q, self.absmax_scale, self.absmax_mean, self.scale_block_size)
        return self.absmax

    def dequantize(self, dtype=torch.float32) -> torch.Tensor:
        return dequantize_nf4(self.w_packed, self.scales(), self.in_features, self.block_size).to(dtype)

    @property
    def weight(self) -> torch.Tensor:
        """Read-only dequantized weight (for code that reads ``.weight`` directly)."""
        return self.dequantize()

    def storage_tensors(self):
        """Everything stored for this layer's weight — used by ``bits_per_weight``."""
        if self.double_quant:
            return (self.w_packed, self.absmax_q, self.absmax_scale, self.absmax_mean)
        return (self.w_packed, self.absmax)

    def forward(self, x):
        # The dequantized weight is a temporary built from buffers: no gradient is computed for it,
        # but autograd keeps it for backward (to get dL/dx). bitsandbytes instead re-dequantizes
        # inside backward, so only the 4-bit copy is ever kept — same maths, less memory.
        return F.linear(x, self.dequantize(x.dtype), self.bias)

    def extra_repr(self) -> str:
        dq = ", double_quant" if self.double_quant else ""
        return f"in={self.in_features}, out={self.out_features}, block_size={self.block_size}, NF4{dq}"


QUANTIZED = (NF4Linear, Int4Linear, Int8Linear)
ALL_LINEAR = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")


def _quantize_linear(linear: nn.Linear, quant: str, block_size: int, double_quant: bool) -> nn.Module:
    if quant == "nf4":
        return NF4Linear(linear, block_size, double_quant)
    if quant == "int4":
        return Int4Linear(linear, block_size, symmetric=True)
    if quant == "int8":
        return Int8Linear(linear)
    raise ValueError(f"unknown quant {quant!r}: use 'nf4', 'int4' or 'int8'")


def apply_qlora(model: nn.Module, quant: str = "nf4", targets=ALL_LINEAR, r: int = 8, alpha: int = 16,
                block_size: int = 64, double_quant: bool = True, skip=("lm_head", "router")) -> nn.Module:
    """Quantize every ``nn.Linear`` (except ``skip``) and put a LoRA adapter on those in ``targets``.

    ``quant``: "nf4" (QLoRA), "int4" (Q4_0 groups of ``block_size``) or "int8" (per-row).
    Everything that is not an adapter is frozen, exactly as in ``apply_lora``. The QLoRA paper puts
    adapters on *all* linear layers (default here): with a lossy base, the adapters also have to
    absorb the quantization error, and attention-only adapters fall short of full fine-tuning.
    """
    for p in model.parameters():
        p.requires_grad = False
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name not in skip:
                q = _quantize_linear(child, quant, block_size, double_quant)
                setattr(module, name, LoRALinear(q, r, alpha) if name in targets else q)
    return model


@torch.no_grad()
def merge_qlora(model: nn.Module, requantize: str | None = None, block_size: int = 64,
                double_quant: bool = True) -> nn.Module:
    """Fold every adapter into its base: ``W = dequant(W_q) + (alpha / r) * B @ A``.

    By default the result is a plain fp32 ``nn.Linear`` (bigger, but the adapter exactly preserved).
    ``requantize="nf4" | "int4" | "int8"`` quantizes the merged weight again for deployment — this
    adds a second rounding, so the outputs move slightly (measured in docs/advanced/qlora.md).
    Quantized layers without an adapter are left untouched. All parameters become trainable again.
    """
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                w = base.dequantize() if isinstance(base, QUANTIZED) else base.weight.data.float()
                w = w + (child.lora_B @ child.lora_A) * child.scale
                lin = nn.Linear(child.lora_A.shape[1], child.lora_B.shape[0], bias=base.bias is not None)
                lin.weight.data.copy_(w)
                if base.bias is not None:
                    lin.bias.data.copy_(base.bias.data)
                lin.to(child.lora_A.device)
                setattr(module, name, _quantize_linear(lin, requantize, block_size, double_quant)
                        if requantize else lin)
    for p in model.parameters():
        p.requires_grad = True
    return model


def memory_report(model: nn.Module) -> dict:
    """Bytes held by frozen tensors vs trainable ones, plus AdamW state (2 fp32 moments per trainable).

    Counts parameters and buffers once each (tied weights are shared). This is the *static* training
    footprint — activations come on top and do not depend on how the base is stored.
    """
    seen, frozen, trainable = set(), 0, 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        nbytes = t.numel() * t.element_size()
        if isinstance(t, nn.Parameter) and t.requires_grad:
            trainable += nbytes
        else:
            frozen += nbytes
    return {"frozen_mb": frozen / 1e6, "trainable_mb": trainable / 1e6, "adam_state_mb": 2 * trainable / 1e6,
            "total_mb": (frozen + 3 * trainable) / 1e6}
