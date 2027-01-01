"""Kimi Delta Attention (KDA) — Gated DeltaNet with a decay gate per key channel (Kimi Linear, 2025).

Gated DeltaNet (gated_deltanet.py) forgets with one scalar per head and token:

    S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ,            α_t ∈ (0, 1)

so every row of the d_k × d_v memory S fades at the same speed. Kimi Delta Attention (Moonshot AI,
"Kimi Linear: An Expressive, Efficient Attention Architecture", Oct 2025) gives each key channel its
own forget rate, a vector α_t ∈ (0, 1)^d_k:

    S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ,       o_t = S_tᵀ q_t

Row c of S is what the head stored along key direction c, so some channels can keep facts for a
long time while others are scratch space that is wiped every few tokens — a finer-grained version of
what the head-wise gate does (the same move as Mamba-1's per-channel Δ vs Mamba-2's scalar one).
With α_t equal in every channel the two layers are identical; the tests check it.

The gate is computed from x by a low-rank projection (d_model → head_dim → H·d_k, as in Kimi Linear)
and squashed exactly like Gated DeltaNet's: log α = −exp(A_log[h]) · softplus(f(x) + dt_bias[h, c]).

Chunked form. With the cumulative in-chunk decay now a vector, Γ_t = Σ_{s≤t} log α_s ∈ ℝ^d_k, the
scalar factors γ_t / γ_j of the head-wise version become per-channel weights inside the dot products:

    A[t, j]  = β_t Σ_c k_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j < t)   — the triangular system
    QK[t, j] =     Σ_c q_t,c k_j,c exp(Γ_t,c − Γ_j,c)     (j ≤ t)   — intra-chunk "attention"

and the state update multiplies S row-wise by exp(Γ_C). `chunk_kda` builds the (C × C × d_k) decay
tensor explicitly: simple, exact and stable (every exponent is ≤ 0), at C·d_k floats per token
instead of C — so it uses 16-token chunks (the sub-chunk size of the fused kernels in
flash-linear-attention) instead of 64. Factoring exp(Γ_t − Γ_j) = exp(Γ_t)·exp(−Γ_j) into two
matmuls would be faster but exp(−Γ_j) overflows once a fast channel has decayed a lot.
The recurrent reference is `recurrent_gated_delta_rule`, which accepts a per-channel g.

Two-level chunks (`chunk_kda_two_level`, opt in with ModelConfig(kda_chunk="two_level")) get 64-token
chunks back without the overflow: split each chunk into 16-token sub-chunks. Inside a sub-chunk the
pairwise decay is built explicitly as above. For j in an earlier sub-chunk that ends at position s,

    exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s) · exp(Γ_s − Γ_j)        both factors ≤ 1 (j ≤ s < t)

so that block of A and QK is an ordinary matmul of (k_t or q_t) ⊙ exp(Γ_t − Γ_s) with k_j ⊙ exp(Γ_s − Γ_j).
Same numbers, a quarter of the sequential chunk steps, bigger matmuls.

Opt in with ModelConfig(deltanet_ratio=N, deltanet_gate="channel"); Kimi Linear uses a 3:1 stack.
Everything else (short conv, L2-normed q/k, β, gated RMSNorm output, recurrent-state cache, padded
batches) is inherited from GatedDeltaNet, so the comparison isolates the gate.

Output gate. Gated DeltaNet multiplies the per-head RMSNorm'd output by SiLU(W_z x), a full-rank
d_model → H·d_v projection. Kimi Linear replaces it with a low-rank sigmoid gate:

    o = W_o( RMSNorm(o_head) ⊙ sigmoid(W_up W_down x + b) )        W_down: d_model → d_v, W_up: d_v → H·d_v

The sigmoid keeps every gate in (0, 1) — a pure "how much of this channel passes" switch, the same
choice as gated attention (gated_attention.py) — where SiLU can also flip signs and grow without
bound. The rank-d_v bottleneck makes it cheaper: 2·d·d_v + H·d_v parameters instead of d·H·d_v
(about half at H = 4). Opt in with ModelConfig(kda_out_gate="lowrank_sigmoid"); "sigmoid" keeps the
full-rank projection and only swaps the activation, so the two changes can be measured apart.
ModelConfig(kda_out_gate_bias=b0) sets the gate's initial bias: at the default 0 every gate starts half
open, which trained clearly worse here; at −3 (gates ≈ 0.05 open, near where SiLU of a small input
starts) it matched the SiLU gate with fewer parameters — see docs/advanced/kda-output-gate.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gated_deltanet import GatedDeltaNet


def _split_chunks(q, k, v, g, beta, C):
    """Pad T to a multiple of C (k = 0, β = 0, log α = 0 → S unchanged) and reshape to (B, H, n, C, ·)."""
    T = k.shape[2]
    pad = (-T) % C
    if pad:
        q, k, v, g = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, g))
        beta = F.pad(beta, (0, pad))
    n = (T + pad) // C
    q, k, v, g = (t.reshape(*t.shape[:2], n, C, -1) for t in (q, k, v, g))
    return q, k, v, g, beta.reshape(*beta.shape[:2], n, C)


def _pairwise_explicit(q, k, G):
    """Σ_c [k_t, q_t]_c · k_j,c · exp(Γ_t,c − Γ_j,c) for j ≤ t (0 above the diagonal) → (kk, qk), each (..., C, C).

    Builds the (C × C × d_k) decay tensor: every exponent is ≤ 0, so it never overflows.
    """
    C = k.shape[-2]
    causal = torch.ones(C, C, dtype=torch.bool, device=k.device).tril()
    diff = G[..., :, None, :] - G[..., None, :, :]                      # Γ_t − Γ_j: (..., C, C, Dk)
    decay = diff.masked_fill(~causal[..., None], float("-inf")).exp()   # per channel, j ≤ t
    kd = k[..., None, :, :] * decay                                     # k_j,c · exp(Γ_t,c − Γ_j,c)
    # both dot products at once: Σ_c [k_t, q_t]_c · kd[t, j, c] → (..., C, C, 2)
    return (kd @ torch.stack([k, q], dim=-1)).unbind(-1)


def _pairwise_two_level(q, k, G, sub: int):
    """Same result as `_pairwise_explicit`, with the explicit decay tensor only inside sub-chunks of `sub` tokens.

    For t in sub-chunk a and j in an earlier sub-chunk b that ends at position s:
    exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s) · exp(Γ_s − Γ_j), both ≤ 1, so the (a, b) block is a plain matmul.
    """
    *lead, C, Dk = k.shape
    m = C // sub
    qs, ks, Gs = (t.reshape(*lead, m, sub, Dk) for t in (q, k, G))
    kk_d, qk_d = _pairwise_explicit(qs, ks, Gs)                         # diagonal blocks: (..., m, sub, sub)
    Gb = Gs[..., -1, :]                                                 # Γ_s at the end of each sub-chunk: (..., m, Dk)
    right = ks * (Gb[..., None, :] - Gs).exp()                          # k_j ⊙ exp(Γ_s − Γ_j), block b: (..., m, sub, Dk)
    a, b = torch.tril_indices(m, m, -1, device=k.device)                # the m(m−1)/2 block pairs with a > b
    left = (Gs[..., a, :, :] - Gb[..., b, None, :]).exp()               # exp(Γ_t − Γ_s) ≤ 1: (..., P, sub, Dk)
    out = []
    for x, diag in ((ks, kk_d), (qs, qk_d)):
        full = x.new_zeros(*lead, m, m, sub, sub)
        full[..., a, b, :, :] = (x[..., a, :, :] * left) @ right[..., b, :, :].transpose(-1, -2)
        full[..., range(m), range(m), :, :] = diag
        out.append(full.transpose(-3, -2).reshape(*lead, C, C))       # rows a·sub + i, columns b·sub + j
    return out


def _scan_chunks(q, k, v, G, beta, kk, qk, state):
    """Given the in-chunk products, solve each chunk's triangular system and carry S across chunks."""
    B, H, n, C, Dk = k.shape
    Dv = v.shape[-1]
    A = (beta[..., :, None] * kk).tril(-1)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    rhs = torch.cat([beta[..., None] * v, beta[..., None] * k * G.exp()], dim=-1)
    sol = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    U0, W = sol[..., :Dv], sol[..., Dv:]                                # U = U0 − W S_0
    # qk[t, j] (j ≤ t) is the intra-chunk "attention"
    to_end = (G[..., -1:, :] - G).exp()                                 # γ_C / γ_j per channel

    S = q.new_zeros(B, H, Dk, Dv) if state is None else state
    outs = []
    for i in range(n):
        u = U0[:, :, i] - W[:, :, i] @ S                                # corrections given the incoming S
        outs.append((q[:, :, i] * G[:, :, i].exp()) @ S + qk[:, :, i] @ u)
        S = S * G[:, :, i, -1, :, None].exp() + (k[:, :, i] * to_end[:, :, i]).transpose(-1, -2) @ u
    return torch.cat(outs, dim=2), S


def chunk_kda(q, k, v, g, beta, state=None, chunk_size: int = 16):
    """Delta rule with per-channel decay, C tokens at a time. g = log α: (B, H, T, Dk); beta: (B, H, T).

    Returns (o: (B, H, T, Dv), final state S: (B, H, Dk, Dv)) — the same numbers as the token loop.
    """
    T = k.shape[2]
    q, k, v, g, beta = _split_chunks(q, k, v, g, beta, min(chunk_size, T))
    G = g.cumsum(-2)                                                    # Γ_t: (B, H, n, C, Dk)
    kk, qk = _pairwise_explicit(q, k, G)
    o, S = _scan_chunks(q, k, v, G, beta, kk, qk, state)
    return o[:, :, :T], S


def chunk_kda_two_level(q, k, v, g, beta, state=None, chunk_size: int = 64, sub_chunk: int = 16):
    """`chunk_kda` with big chunks: explicit decay inside `sub_chunk`-token sub-chunks, factored between them.

    Same arguments and results as `chunk_kda`; the chunk is rounded up to a multiple of the sub-chunk.
    """
    T = k.shape[2]
    sub = min(sub_chunk, chunk_size, T)
    C = -(-min(chunk_size, T) // sub) * sub
    q, k, v, g, beta = _split_chunks(q, k, v, g, beta, C)
    G = g.cumsum(-2)
    kk, qk = _pairwise_two_level(q, k, G, sub)
    o, S = _scan_chunks(q, k, v, G, beta, kk, qk, state)
    return o[:, :, :T], S


class KimiDeltaAttention(GatedDeltaNet):
    """Gated DeltaNet layer whose decay gate has one value per (head, key channel)."""

    delta_rule = staticmethod(chunk_kda)
    chunk_size = 16          # the pairwise decay tensor costs C·d_k per token: keep chunks small
    # (cfg.kda_chunk="two_level" swaps in chunk_kda_two_level with 64-token chunks, see __init__)

    def __init__(self, cfg, layer_idx: int):
        super().__init__(cfg, layer_idx)
        H, D = cfg.n_heads, cfg.head_dim
        del self.wab                                                # replaced by a β projection + a channel gate
        self.wb = nn.Linear(cfg.d_model, H, bias=False)             # b → step size β
        self.f_down = nn.Linear(cfg.d_model, D, bias=False)         # low-rank decay projection (rank = head_dim)
        self.f_up = nn.Linear(D, H * D, bias=False)
        # same deterministic spread of time steps over heads as GatedDeltaNet, repeated over channels
        dt = torch.exp(torch.linspace(math.log(1e-3), math.log(1e-1), H)).repeat_interleave(D)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus, (H·D,)
        kernel = getattr(cfg, "kda_chunk", "flat")
        if kernel not in ("flat", "two_level"):
            raise ValueError(f"kda_chunk must be 'flat' or 'two_level', got {kernel!r}")
        if kernel == "two_level":                                   # same numbers, 64-token chunks
            self.delta_rule, self.chunk_size = chunk_kda_two_level, 64
        self.out_gate_kind = getattr(cfg, "kda_out_gate", "silu")
        if self.out_gate_kind not in ("silu", "sigmoid", "lowrank_sigmoid"):
            raise ValueError(f"kda_out_gate must be 'silu', 'sigmoid' or 'lowrank_sigmoid', got {self.out_gate_kind!r}")
        if self.out_gate_kind == "lowrank_sigmoid":                 # Kimi Linear: rank-D sigmoid gate with a bias
            del self.wz
            self.g_down = nn.Linear(cfg.d_model, D, bias=False)
            self.g_up = nn.Linear(D, H * D, bias=True)
            # bias b0 = cfg.kda_out_gate_bias: sigmoid(0) = ½ opens every channel halfway at init; −3 starts them
            # almost shut (≈ 0.05), close to where SiLU(W_z x) starts — that turned out to matter (docs/advanced)
            nn.init.constant_(self.g_up.bias, getattr(cfg, "kda_out_gate_bias", 0.0))

    def output_gate(self, x):
        """(B, T, H·D) gate on the normalised output: SiLU(W_z x), sigmoid(W_z x) or sigmoid(W_up W_down x + b)."""
        if self.out_gate_kind == "lowrank_sigmoid":
            return self.g_up(self.g_down(x)).sigmoid()
        if self.out_gate_kind == "sigmoid":
            return self.wz(x).sigmoid()
        return super().output_gate(x)

    def gates(self, x):
        """(log α: (B, H, T, D), β: (B, H, T)); log α = −exp(A_log[h])·softplus(f(x) + dt_bias[h, c])."""
        B, T, _ = x.shape
        H, D = self.n_heads, self.hd
        f = self.f_up(self.f_down(x)).float() + self.dt_bias.float()
        g = -self.A_log.float().exp()[:, None] * F.softplus(f.view(B, T, H, D))   # (B, T, H, D)
        return g.transpose(1, 2), self.wb(x).float().sigmoid().transpose(1, 2)


@torch.no_grad()
def channel_decay_stats(model, idx: torch.Tensor) -> list[dict]:
    """Per KDA layer: how differently the channels of a head forget on this input.

    For each layer: mean α, and the mean over heads/tokens of the spread across channels
    (max α − min α within a head) — 0 would mean the per-channel gate collapsed to a head-wise one.
    Also the "memory length" 1/(1 − α) of the slowest and fastest channel, averaged over tokens.
    """
    model.eval()
    rows = []
    hidden = {}

    def hook(i):
        def fn(mod, args):
            hidden[i] = args[0]
        return fn

    handles = [b.attn.register_forward_pre_hook(hook(i)) for i, b in enumerate(model.blocks)
               if isinstance(b.attn, KimiDeltaAttention)]
    model(idx)
    for h in handles:
        h.remove()
    for i, x in sorted(hidden.items()):
        a = model.blocks[i].attn.gates(x)[0].exp()                          # (B, H, T, D)
        life = 1 / (1 - a).clamp_min(1e-6)
        rows.append({"layer": i, "mean_alpha": a.mean().item(),
                     "channel_spread": (a.amax(-1) - a.amin(-1)).mean().item(),
                     "memory_slowest": life.amax(-1).mean().item(), "memory_fastest": life.amin(-1).mean().item()})
    return rows
