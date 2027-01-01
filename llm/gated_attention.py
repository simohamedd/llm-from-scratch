"""Advanced — gated attention: a sigmoid gate on the attention output (Qwen3-Next).

Plain attention ends with a *linear* chain: softmax(q·kᵀ)·v, then the output projection W_o. The
value projection and W_o are two matrices back to back, so per head the path from the hidden state
to the block output is low-rank and purely linear in v. Qiu et al., "Gated Attention for Large
Language Models: Non-linearity, Sparsity, and Attention-Sink-Free" (Qwen team, NeurIPS 2025 best
paper) tried gates in many places and found one simple winner — a query-dependent sigmoid gate on
the output of scaled-dot-product attention (their position "G1"), before W_o:

    y_h   = softmax(q_h·k_hᵀ / √d) · v_h                 (B, H, T, D)  per head h
    g_h   = sigmoid(x · W_g,h)                            gate computed from the *same* normed input x
    out   = W_o · concat_h( g_h ⊙ y_h )

Two flavours (cfg.attn_gate):
  * "elementwise" — one gate per head *dimension*: W_g is d_model × (H·D), as big as W_q.
                    This is what Qwen3-Next ships.
  * "headwise"    — one scalar gate per head: W_g is d_model × H, almost free. The paper finds it
                    nearly as good.

Why it helps, per the paper:
  1. Non-linearity — the gate breaks the W_v·W_o low-rank linear chain.
  2. Sparsity — trained gates sit mostly near 0, so each token only lets through the heads it
     needs. A head that has nothing to add can output ~0 *by closing its gate*, instead of
     parking its softmax mass on the first token (the "attention sink", Xiao et al. 2023) whose
     value vector is ~0. With the gate, the sink — and the huge "massive activations" in the
     residual stream that come with it — largely disappear, which also makes training more stable
     at large learning rates and long context easier to extend.

The gate costs nothing in the KV cache (it depends only on the current token). Opt-in through
ModelConfig(attn_gate="elementwise" | "headwise"); the default "" is the plain Chapter 2 model.
attention_probs / attention_sink_share / max_activation measure the sink effect on a trained model.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GATE_KINDS = ("", "headwise", "elementwise")


class OutputGate(nn.Module):
    """g = sigmoid(x·W_g), multiplied into the per-head attention output before W_o."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, kind: str = "elementwise"):
        super().__init__()
        if kind not in ("headwise", "elementwise"):
            raise ValueError(f"unknown attn_gate {kind!r} (use 'headwise' or 'elementwise')")
        self.kind, self.n_heads, self.head_dim = kind, n_heads, head_dim
        self.w_gate = nn.Linear(d_model, n_heads * (head_dim if kind == "elementwise" else 1), bias=False)
        self.last_gate: torch.Tensor | None = None   # (B, H, T, D or 1), detached — for inspection

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: block input (B, T, d_model); y: attention output (B, H, T, D) -> gated y, same shape."""
        B, T, _ = x.shape
        g = torch.sigmoid(self.w_gate(x)).view(B, T, self.n_heads, -1).transpose(1, 2)   # (B, H, T, D|1)
        self.last_gate = g.detach()
        return y * g.type_as(y)


def make_gate(cfg) -> OutputGate | None:
    """The gate for one attention layer, or None when cfg.attn_gate is off."""
    if cfg.attn_gate not in GATE_KINDS:
        raise ValueError(f"unknown attn_gate {cfg.attn_gate!r} (use one of {GATE_KINDS})")
    if not cfg.attn_gate:
        return None
    return OutputGate(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.attn_gate)


# ------------------------------------------------------------------ measuring the attention sink
@torch.no_grad()
def attention_probs(model, idx: torch.Tensor) -> list[torch.Tensor]:
    """Softmax attention weights of every layer, (B, H, T, T) each, for a full causal forward.

    Recomputes q and k from each Attention layer's input (captured with forward hooks), exactly as
    Attention.forward does (QK-norm, RoPE, GQA, soft-cap, learned sinks); full causal attention only.
    With attn_sinks the rows sum to less than 1 (the rest went to the sink).
    """
    from .model import apply_rope   # imported here: model.py imports this module
    from .mla import MLAttention
    from .sparse_attention import softmax_attention_blocks
    from .stability import softcap
    from .attention_sinks import softmax_with_sink
    inputs: list[torch.Tensor] = []
    blocks = softmax_attention_blocks(model)     # Attention and MLAttention layers (not DeltaNet)
    hooks = [b.attn.register_forward_hook(lambda m, a, out: inputs.append(a[0])) for b in blocks]
    try:
        was_training = model.training
        model.eval()
        model(idx)
        model.train(was_training)
    finally:
        for h in hooks:
            h.remove()
    T = idx.shape[1]
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    probs = []
    for block, x in zip(blocks, inputs):
        a = block.attn
        B = x.shape[0]
        if isinstance(a, MLAttention):            # latent-space logits, same numbers as the naive q·k
            probs.append(F.softmax(a.dense_logits(x, cos, sin).float().masked_fill(~causal, float("-inf")), -1))
            continue
        q = a.wq(x).view(B, T, a.n_heads, a.hd).transpose(1, 2)
        k = a.wk(x).view(B, T, a.n_kv, a.hd).transpose(1, 2)
        if a.q_norm is not None:
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(a.n_heads // a.n_kv, dim=1)
        scores = softcap(q @ k.transpose(-2, -1) / math.sqrt(a.hd), a.cfg.attn_softcap)
        sinks = a.sinks() if getattr(a, "sinks", None) is not None else None   # gpt-oss sinks, attention_sinks.py
        probs.append(softmax_with_sink(scores.masked_fill(~causal, float("-inf")), sinks))
    return probs


def attention_sink_share(model, idx: torch.Tensor, skip: int = 8) -> list[float]:
    """Per layer: mean attention weight on the *first* token, over heads and over queries >= skip.

    Uniform attention would put 1/(i+1) on token 0 for query i; an attention-sink layer puts far
    more (often > 0.5) there regardless of content. Early queries are skipped because they have
    few tokens to choose from anyway.
    """
    return [p[:, :, skip:, 0].mean().item() for p in attention_probs(model, idx)]


@torch.no_grad()
def max_activation(model, idx: torch.Tensor) -> float:
    """Largest |value| in the residual stream (output of any block) — 'massive activations'."""
    peak = []
    hooks = [b.register_forward_hook(lambda m, a, out: peak.append(out.abs().max().item())) for b in model.blocks]
    try:
        was_training = model.training
        model.eval()
        model(idx)
        model.train(was_training)
    finally:
        for h in hooks:
            h.remove()
    return max(peak)


def mean_gate(model) -> float:
    """Average gate value from the last forward (needs cfg.attn_gate); low = sparse gating."""
    gates = [b.attn.gate.last_gate.mean().item() for b in model.blocks
             if getattr(b.attn, "gate", None) is not None and b.attn.gate.last_gate is not None]
    return sum(gates) / len(gates) if gates else float("nan")
