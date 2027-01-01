"""Advanced — learned attention-sink logits per head (gpt-oss).

Softmax attention must spend all of its probability mass somewhere: every row of softmax(q·kᵀ)
sums to 1. A head that has nothing useful to read for the current token still has to look at
*some* token. Trained LLMs solve this by dumping the mass on the first token, whose value vector
they learn to keep ~0 — the "attention sink" (Xiao et al., StreamingLLM, 2023). It works, but it
ties the model to that one token (drop it from a sliding window and quality collapses) and it comes
with huge "massive activations" in the residual stream.

gpt-oss (OpenAI, 2025) builds the escape hatch into the softmax instead. Each head h gets one
learned scalar s_h — a virtual key that every query can attend to, with no value (it contributes
zero to the output):

    p_ij = exp(score_ij) / ( exp(s_h) + Σ_j' exp(score_ij') )        (sink column dropped afterwards)
    y_i  = Σ_j p_ij · v_j                                             rows of p now sum to < 1

In code: append s_h as an extra column of the score matrix, softmax, throw that column away.
With s_h = 0 for every head this is exactly Evan Miller's "softmax + 1" ("Attention is off by one",
2023); learning s_h lets each head choose how easily it switches off. The cost is H scalars per
layer and nothing in the KV cache.

The same thing seen as a gate. Write lse_i = log Σ_j exp(score_ij) for the plain softmax. Then

    y_sink_i = y_plain_i · Z / (Z + e^s) = y_plain_i · sigmoid(lse_i − s_h)

so a learned sink is a *head-wise output gate* (compare gated_attention.py) whose input is fixed:
the head closes exactly when none of its keys match the query well (low lse). The Qwen gate is
computed from the hidden state instead and is free to close for any reason. The tests check this
identity; the experiment compares the two.

Opt-in through ModelConfig(attn_sinks=True); attention then runs through the hand-written path in
stability.py (SDPA has no slot for an extra column). The default is the plain Chapter 2 model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinkLogits(nn.Module):
    """One learnable sink logit per query head, initialised to 0 (= 'softmax + 1')."""

    def __init__(self, n_heads: int, init: float = 0.0):
        super().__init__()
        self.logits = nn.Parameter(torch.full((n_heads,), float(init)))

    def forward(self) -> torch.Tensor:
        return self.logits


def make_sinks(cfg) -> SinkLogits | None:
    """The sink logits for one attention layer, or None when cfg.attn_sinks is off."""
    return SinkLogits(cfg.n_heads) if cfg.attn_sinks else None


def softmax_with_sink(scores: torch.Tensor, sinks: torch.Tensor | None) -> torch.Tensor:
    """softmax over the last dim of `scores` (B, H, T, S) with one extra virtual key per head.

    sinks: (H,) logits, or None for the plain softmax. Returns (B, H, T, S) in float32; with sinks
    every row sums to 1 − p_sink < 1. Rows that are entirely -inf (fully masked) put all their mass
    on the sink and read nothing — they never become NaN.
    """
    scores = scores.float()
    if sinks is None:
        return F.softmax(scores, dim=-1)
    B, H, T, _ = scores.shape
    col = sinks.float().view(1, H, 1, 1).expand(B, H, T, 1)
    return F.softmax(torch.cat([scores, col], dim=-1), dim=-1)[..., :-1]


def sink_gate(scores: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """sigmoid(logsumexp(scores) − s_h), (B, H, T, 1): the factor a sink multiplies the plain output by."""
    lse = torch.logsumexp(scores.float(), dim=-1, keepdim=True)
    return torch.sigmoid(lse - sinks.float().view(1, -1, 1, 1))


# ------------------------------------------------------------------ inspecting a trained model
def sink_logits(model) -> list[torch.Tensor]:
    """The learned s_h of every layer, (H,) each (empty list when the model has no sinks)."""
    return [b.attn.sinks.logits.detach().clone() for b in model.blocks
            if getattr(b.attn, "sinks", None) is not None]


@torch.no_grad()
def sink_mass(model, idx: torch.Tensor, skip: int = 8) -> list[float]:
    """Per layer: mean probability a query gives to the learned sink (1 − row sum), queries >= skip.

    0 = the head always reads its keys fully; near 1 = the head is mostly switched off.
    """
    from .gated_attention import attention_probs   # imported here: gated_attention imports model.py
    return [(1 - p[:, :, skip:].sum(-1)).mean().item() for p in attention_probs(model, idx)]
