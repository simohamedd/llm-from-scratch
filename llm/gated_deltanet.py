"""Gated DeltaNet — linear attention with a constant-size recurrent state (Qwen3-Next, Kimi Linear).

Softmax attention keeps every past key and value: the KV cache grows with the sequence and each
new token reads all of it. *Linear attention* instead squeezes the past into one fixed matrix per
head, S (d_k × d_v), a little "fast-weight memory": writing a token adds k vᵀ to S, reading with a
query is Sᵀq. Memory and per-token cost no longer depend on how long the sequence is.

Plain linear attention only ever *adds* to S, so old associations pile up and blur. Two fixes,
combined in Gated DeltaNet (Yang, Kautz & Hatamizadeh, ICLR 2025):

  * the delta rule (DeltaNet): before writing v at key k, look up what S already stores there
    (Sᵀk) and write only the correction, with a learned step size β ∈ (0, 1):
        S ← S + β k (v − Sᵀk)ᵀ          — one step of online least squares on ‖Sᵀk − v‖²
  * a gate α ∈ (0, 1) (Mamba-2 style decay) that lets a head forget everything quickly:
        S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ,        o_t = S_tᵀ q_t

Running that recurrence token by token is exact but sequential (`recurrent_gated_delta_rule`).
For training, `chunk_gated_delta_rule` processes chunks of C tokens at once: inside a chunk the
corrections u_t = β_t (v_t − α_t S_{t−1}ᵀ k_t) solve a small unit-lower-triangular system
(I + A) U = β V − (β γ ⊙ K) S_0, where γ_t is the cumulative decay inside the chunk and
A[t, j] = β_t (γ_t / γ_j) k_t·k_j for j < t; then S only has to be carried from chunk to chunk.
Both functions give the same numbers — the tests check it.

Around the core, the layer follows Qwen3-Next: q, k, v come from one projection, go through a short
causal depthwise convolution (kernel 4) and SiLU, q and k are L2-normalised (keeps the delta-rule
update stable: ‖k‖ = 1 so (I − βkkᵀ) never amplifies), α = exp(−exp(A_log) · softplus(a + dt_bias)),
β = sigmoid(b), and the output goes through a per-head RMSNorm gated by SiLU(z) before W_o.
No RoPE: the order of tokens is already in the recurrence.

Hybrid stack (ModelConfig.deltanet_ratio = N): N Gated DeltaNet layers, then one ordinary
attention layer, repeated — Qwen3-Next and Kimi Linear use 3:1. The attention layers keep exact
long-range recall; the linear layers make most of the stack O(1) memory per token at inference.

At inference the layer's "cache" is (last kernel−1 conv inputs, S): a fixed size, unlike a KV cache.
It can't be cut back to an earlier position (speculative-decoding rollback, prefix-cache cuts):
those raise instead of silently giving wrong answers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMSNorm


def is_deltanet_layer(cfg, layer_idx: int) -> bool:
    """Layer layout for deltanet_ratio = N: every (N+1)-th layer is full attention, the rest Gated DeltaNet."""
    n = cfg.deltanet_ratio
    return n > 0 and layer_idx < cfg.n_layers and (layer_idx + 1) % (n + 1) != 0


def recurrent_gated_delta_rule(q, k, v, g, beta, state=None):
    """Token-by-token reference. q, k: (B, H, T, Dk); v: (B, H, T, Dv); g = log α, beta: (B, H, T).

    g may also be (B, H, T, Dk): one decay per key channel (Kimi Delta Attention, see kda.py).
    Returns (o: (B, H, T, Dv), final state S: (B, H, Dk, Dv)).
    """
    B, H, T, Dk = k.shape
    S = q.new_zeros(B, H, Dk, v.shape[-1]) if state is None else state
    outs = []
    for t in range(T):
        a = g[:, :, t].exp()
        S = S * (a[..., None, None] if a.dim() == 2 else a[..., None])         # forget: α S (or Diag(α) S)
        kt = k[:, :, t]
        u = beta[:, :, t, None] * (v[:, :, t] - torch.einsum("bhk,bhkv->bhv", kt, S))   # β (v − Sᵀk)
        S = S + kt[..., :, None] * u[..., None, :]                              # write the correction
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))               # read: Sᵀq
    return torch.stack(outs, dim=2), S


def chunk_gated_delta_rule(q, k, v, g, beta, state=None, chunk_size: int = 64):
    """The same recurrence, C tokens at a time (parallel inside a chunk, sequential across chunks)."""
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    C = min(chunk_size, T)
    pad = (-T) % C                         # padded steps have k = 0, β = 0, log α = 0: S is unchanged
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    n = (T + pad) // C
    q, k, v = (t.reshape(B, H, n, C, -1) for t in (q, k, v))
    g, beta = g.reshape(B, H, n, C), beta.reshape(B, H, n, C)

    G = g.cumsum(-1)                                                   # log γ_t inside each chunk
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    decay = (G[..., :, None] - G[..., None, :]).masked_fill(~causal, float("-inf")).exp()   # γ_t/γ_j, j ≤ t
    A = (beta[..., :, None] * (k @ k.transpose(-1, -2)) * decay).tril(-1)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    rhs = torch.cat([beta[..., None] * v, (beta * G.exp())[..., None] * k], dim=-1)
    sol = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    U0, W = sol[..., :Dv], sol[..., Dv:]                               # U = U0 − W S_0
    qk = (q @ k.transpose(-1, -2)) * decay                             # intra-chunk "attention"
    to_end = (G[..., -1:] - G).exp()                                   # γ_C / γ_j

    S = q.new_zeros(B, H, Dk, Dv) if state is None else state
    outs = []
    for i in range(n):
        u = U0[:, :, i] - W[:, :, i] @ S                               # corrections given the incoming S
        outs.append((q[:, :, i] * G[:, :, i, :, None].exp()) @ S + qk[:, :, i] @ u)
        S = S * G[:, :, i, -1, None, None].exp() + (k[:, :, i] * to_end[:, :, i, :, None]).transpose(-1, -2) @ u
    o = torch.cat(outs, dim=2)[:, :, :T]
    return o, S


def causal_conv(x: torch.Tensor, weight: torch.Tensor, buf: torch.Tensor | None):
    """Depthwise causal conv over time. x: (B, T, Ch); weight: (Ch, 1, K); buf: previous K−1 inputs.

    Returns (y: (B, T, Ch), new buffer of the last K−1 inputs) so decoding can continue token by token.
    """
    K = weight.shape[-1]
    if buf is None:
        buf = x.new_zeros(x.shape[0], K - 1, x.shape[2])
    xx = torch.cat([buf, x], dim=1)
    y = F.conv1d(xx.transpose(1, 2), weight, groups=x.shape[2]).transpose(1, 2)
    return y, xx[:, xx.shape[1] - (K - 1):]


class GatedDeltaNet(nn.Module):
    """Drop-in replacement for the Attention module: same forward(x, cos, sin, cache) signature."""

    window = 0                                 # KVCache bookkeeping: not a sliding-window layer
    chunk_size = 64
    delta_rule = staticmethod(chunk_gated_delta_rule)   # the chunked kernel (kda.py swaps in a per-channel one)

    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        H, D = cfg.n_heads, cfg.head_dim
        self.n_heads, self.hd = H, D
        self.wqkv = nn.Linear(cfg.d_model, 3 * H * D, bias=False)
        self.conv = nn.Conv1d(3 * H * D, 3 * H * D, kernel_size=cfg.deltanet_conv, groups=3 * H * D, bias=False)
        self.wab = nn.Linear(cfg.d_model, 2 * H, bias=False)      # a → decay α, b → step size β
        self.wz = nn.Linear(cfg.d_model, H * D, bias=False)       # output gate
        # deterministic Mamba-2 style init (no RNG use: other layers' weights stay the same):
        # decay rates A ∈ [1, 16], time steps dt ∈ [1e-3, 1e-1] spread over the heads
        self.A_log = nn.Parameter(torch.linspace(1.0, 16.0, H).log())
        dt = torch.exp(torch.linspace(math.log(1e-3), math.log(1e-1), H))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        self.out_norm = RMSNorm(D)
        self.wo = nn.Linear(H * D, cfg.d_model, bias=False)

    def gates(self, x):
        """(log α, β), each (B, H, T): log α = −exp(A_log)·softplus(a + dt_bias) ≤ 0, β = sigmoid(b)."""
        a, b = self.wab(x).float().chunk(2, dim=-1)
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        return g.transpose(1, 2), b.sigmoid().transpose(1, 2)

    def forward(self, x, cos=None, sin=None, cache=None):
        B, T, _ = x.shape
        H, D = self.n_heads, self.hd
        conv_buf, S = None, None
        valid = None
        if cache is not None:
            entry = cache.rec[self.layer_idx]
            if entry is not None:
                conv_buf, S, seen = entry
                if seen != cache.seen[self.layer_idx]:
                    raise NotImplementedError("a Gated DeltaNet state can't be rolled back to an earlier position")
            if cache.key_valid is not None:   # left-padded batch: pads must not touch the state
                valid = cache.key_valid[:, -T:].to(x.dtype)
        qkv = self.wqkv(x)
        if valid is not None:                 # zero input = what the causal conv sees before the sequence
            qkv = qkv * valid[..., None]
        qkv, conv_buf = causal_conv(qkv, self.conv.weight, conv_buf)
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in F.silu(qkv).split(H * D, dim=-1))
        q = F.normalize(q.float(), dim=-1) / math.sqrt(D)
        k = F.normalize(k.float(), dim=-1)
        g, beta = self.gates(x)
        if valid is not None:                 # pad step: α = 1, β = 0 → S unchanged
            m = valid[:, None, :].float()
            g, beta = g * (m if g.dim() == 3 else m[..., None]), beta * m
        o, S = self.delta_rule(q, k, v.float(), g, beta, S, self.chunk_size)
        if cache is not None:
            cache.seen[self.layer_idx] += T
            cache.rec[self.layer_idx] = (conv_buf, S, cache.seen[self.layer_idx])
        o = o.transpose(1, 2).type_as(x)                                    # (B, T, H, D)
        o = self.out_norm(o) * self.output_gate(x).view(B, T, H, D)        # gated RMSNorm per head
        return self.wo(o.reshape(B, T, H * D))

    def output_gate(self, x):
        """Gate on the normalised output, (B, T, H·D): SiLU(W_z x) (Qwen3-Next). kda.py can swap in a low-rank sigmoid."""
        return F.silu(self.wz(x))


def state_bytes(model, seq_len: int, batch: int = 1, bytes_per: int = 4) -> dict:
    """Inference memory for a sequence of seq_len tokens: GQA KV cache vs recurrent state (+ conv buffer)."""
    cfg = model.cfg
    kv = attn = rec = 0
    for i, b in enumerate(model.blocks):
        if isinstance(b.attn, GatedDeltaNet):
            rec += batch * (cfg.n_heads * cfg.head_dim * cfg.head_dim
                            + (cfg.deltanet_conv - 1) * 3 * cfg.n_heads * cfg.head_dim) * bytes_per
        else:
            attn += 1
            w = b.attn.window
            kept = seq_len if w == 0 else min(seq_len, w - 1)
            kv += batch * 2 * cfg.n_kv_heads * cfg.head_dim * kept * bytes_per
    return {"kv_cache": kv, "recurrent": rec, "total": kv + rec, "attention_layers": attn}
