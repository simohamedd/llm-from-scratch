"""Advanced — Multi-head Latent Attention (MLA), the attention of DeepSeek-V2 / V3 / R1.

During generation the KV cache, not the weights, is what eats memory: standard attention stores
2 · n_kv_heads · head_dim numbers per token per layer. GQA shrinks that by sharing K/V heads.
MLA shrinks it further by caching a small *latent* vector instead of the keys and values:

    c_kv   = RMSNorm(W_dkv · x)              (d_c numbers,  d_c << 2 · n_heads · head_dim)
    k_h    = W_uk[h] · c_kv                  per-head keys,   reconstructed ("up-projected")
    v_h    = W_uv[h] · c_kv                  per-head values, reconstructed

Only c_kv goes into the cache. Every head still gets its *own* keys and values (unlike GQA/MQA,
where heads literally share them) — they are just constrained to a d_c-dimensional subspace.

Decoupled RoPE. RoPE rotates keys by position, and a rotation can't be pulled through W_uk (see
"absorption" below), so MLA splits each query/key into two parts:

    q_h = [ q_nope_h  ;  RoPE(q_rope_h) ]        k_h = [ W_uk[h] · c_kv  ;  RoPE(k_rope) ]
          head_dim        rope_dim                       head_dim             rope_dim

k_rope = W_kr · x is a single small vector *shared by all heads* (like MQA) and it is cached too.
Cache per token per layer: d_c + rope_dim numbers. DeepSeek-V3: 512 + 64 = 576, versus
2 · 128 heads · 128 = 32768 for plain multi-head attention (57x smaller).

Weight absorption (inference trick). For the content part of the score,

    q_nope_h · k_h = q_nope_h · (W_uk[h] c_kv) = (W_uk[h]ᵀ q_nope_h) · c_kv

so the query can be moved into latent space once and dotted with the cached latents directly —
the per-head keys are never materialised. Likewise Σ_j a_j v_j = W_uv[h] · (Σ_j a_j c_kv_j), so
values are up-projected *after* the attention-weighted sum. This is what `absorb=True` does; it
gives exactly the same output as the naive path (tested), it just never builds full K/V.

Query compression (DeepSeek-V2/V3). The queries get a low-rank bottleneck too:

    c_q = RMSNorm(W_dq · x)        q = [q_nope ; q_rope] = W_uq · c_q        (d_q = mla_q_rank)

It saves parameters and training activations, not cache (queries are never cached). DeepSeek-V3
uses d_q = 1536 for d_model = 7168. Opt-in: mla_q_rank > 0; 0 keeps the full-rank query matrix wq.

Precomputed absorbed weights (decoding speed). Absorption still runs two extra einsums per step
(W_uk on the query, W_uv on the output). Both are products of fixed matrices, so for inference
they can be multiplied out once:

    W_qlat[h] = W_uk[h]ᵀ · W_qnope[h]     input (x or c_q)  -> latent query   (one matmul)
    W_ov[h]   = W_o[:, h] · W_uv[h]       latent output o_lat -> d_model       (one matmul)

`GPT.merge_mla_weights()` builds them (non-persistent buffers, so .to(device) moves them and
checkpoints don't store them); calling `.train()` drops them again because the weights will change.
Whether merging is cheaper depends on shapes: W_qlat has H·d_c·d_in entries versus
H·head_dim·(d_in + d_c) unmerged, so it pays when d_c ≲ head_dim (and costs more when d_c ≫ head_dim,
which is why real kernels sometimes keep W_uk separate).

DeepSeek Sparse Attention on top (DeepSeek-V3.2, docs/advanced/dsa-mla.md). With dsa_topk = k a
lightning indexer scores the cached tokens and `_select` keeps the top-k: in training / prefill as a
mask, and when decoding one token by *gathering* the k chosen latents c_kv (and rotary keys) out of
the cache, so the absorbed attention reads k · (d_c + d_r) numbers per layer instead of S · (d_c + d_r).

Separate K / V latents (a diagnostic, docs/advanced/mla-split-kv.md). DeepSeek's keys and values
read the same latent. With mla_split_kv=True they get one each, normalised separately:

    c = [ RMSNorm(W_dk x) ; RMSNorm(W_dv x) ]      (2 · d_c numbers cached)
    k_nope_h = W_uk[h] · c[:d_c]                    v_h = W_uv[h] · c[d_c:]

It is built as one 2·d_c latent whose up-projection has the two off-diagonal blocks fixed at zero
(`_ukv_weight`), so the cache, absorption, merged weights and DSA gathering all work unchanged.
mla_up_std sets the init std of W_uk / W_uv (0 = the usual 0.02; e.g. 1/sqrt(d_c)).

Gated content logits (a diagnostic, docs/advanced/mla-nope-gate.md). With mla_nope_gate=True each head
multiplies its content (no-RoPE) query by a learned scalar g_h, initialised at 0:

    score_h = g_h · (q_nope_h · k_nope_h) + q_rope_h · k_rope

so the layer starts as pure rotary-key attention (the latent feeds only the values) and the
position-free content logits are blended in only as fast as training finds them useful. Because
g_h scales q_nope_h it is exact on every path (naive, absorbed, merged — where it is folded into
W_qlat — and the DSA indexer's KL target). It adds H parameters per layer and nothing to the cache.
mla_nope_gate_frozen=True keeps g_h a buffer fixed at 0 instead (no content logits for the whole run,
the latent reaches the logits nowhere; a diagnostic, docs/advanced/mla-key-side.md).

Annealed value skip (a training scaffold, docs/advanced/mla-value-skip.md). On MQAR, values read
through the latent never let the induction head form, while values from x do. With mla_v_skip=True
every MLA layer adds a direct value path from its input, scaled by a buffer alpha:

    v_h = W_uv[h] · c_kv  +  alpha · W_vx[h] · x

alpha starts at 1 and the trainer anneals it to 0 (TrainConfig.mla_v_skip_hold / _decay, `v_skip_at`,
`set_v_skip`). At alpha = 0 the layer is exactly plain MLA again — only c_kv and k_rope are cached,
and absorption / merged weights / DSA gathering are unchanged. While alpha > 0 the skip needs the
values of x for every key, which the latent cache does not hold, so cached decoding, the absorbed
path and merge_weights refuse it (the skip is for training only). W_vx is built after the trunk is
initialised, so the trunk starts from the same weights as plain MLA.

Where the latent values start (a diagnostic, docs/advanced/mla-uv-zero.md). Two opt-in ways to keep
W_uv · c_kv out of the scaffold's values at the start, so they begin as pure skip:

    mla_uv_init="zero"   W_uv (the value rows of w_ukv) initialised at 0; it still gets a gradient
                         (dL/dv · c_kvᵀ) from step 1 and grows as training finds it useful
    mla_uv_ramp=True     v_h = (1 - alpha) · W_uv[h] · c_kv + alpha · W_vx[h] · x  — the latent values
                         are handed in exactly as the skip is annealed out (needs mla_v_skip)

Both leave the cache and every inference path unchanged: zeroing is only an init, and the ramp is
1 once alpha reaches 0, where the layer is plain MLA.

Opt-in: ModelConfig(mla_kv_rank=d_c, mla_rope_dim=d_r, mla_q_rank=d_q, mla_split_kv, mla_up_std, mla_nope_gate, mla_nope_gate_frozen,
mla_v_skip, mla_uv_init, mla_uv_ramp). mla_kv_rank = 0 (default)
keeps the GQA attention of Chapter 2. Works with the KV cache, sliding windows and attention soft-capping.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .model import KVCache, RMSNorm, apply_rope
from .batching import padded_attention_mask
from .sliding_window import attention_mask, layer_window
from .stability import softcap, softcapped_attention


def kv_cache_numbers_per_token(cfg: ModelConfig) -> int:
    """How many numbers one token occupies in the KV cache of ONE layer."""
    if cfg.mla_kv_rank > 0:
        return (2 if cfg.mla_split_kv else 1) * cfg.mla_kv_rank + cfg.mla_rope_dim
    return 2 * cfg.n_kv_heads * cfg.head_dim


class MLAttention(nn.Module):
    """Drop-in replacement for model.Attention that caches a compressed latent instead of K/V."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        assert cfg.mla_rope_dim % 2 == 0 and cfg.mla_rope_dim > 0, "mla_rope_dim must be even"
        assert not cfg.qk_norm, "qk_norm is not supported together with MLA"
        self.cfg, self.layer_idx = cfg, layer_idx
        self.H, self.hd = cfg.n_heads, cfg.head_dim
        self.split = cfg.mla_split_kv
        # self.dc = width of the cached latent: d_c, or [c_k ; c_v] = 2 · d_c with separate K / V latents
        self.dc, self.dr = (2 if self.split else 1) * cfg.mla_kv_rank, cfg.mla_rope_dim
        self.dq = cfg.mla_q_rank
        # queries: content part (head_dim) + rotary part (rope_dim) for every head
        if self.dq > 0:   # low-rank query: x -> c_q (d_q) -> RMSNorm -> per-head queries
            self.w_dq = nn.Linear(cfg.d_model, self.dq, bias=False)
            self.q_norm = RMSNorm(self.dq)
            self.w_uq = nn.Linear(self.dq, self.H * (self.hd + self.dr), bias=False)
        else:
            self.wq = nn.Linear(cfg.d_model, self.H * (self.hd + self.dr), bias=False)
        # down-projection: latent c_kv (d_c) and the shared rotary key k_rope (d_r) in one matmul
        self.w_dkv = nn.Linear(cfg.d_model, self.dc + self.dr, bias=False)
        self.kv_norm = RMSNorm(cfg.mla_kv_rank)
        self.v_norm = RMSNorm(cfg.mla_kv_rank) if self.split else None   # own gain for the value latent
        # up-projection: latent -> per-head [k_nope ; v]
        self.w_ukv = nn.Linear(self.dc, self.H * 2 * self.hd, bias=False)
        if self.split:   # keys read only c_k (first half), values only c_v (second half)
            half = cfg.mla_kv_rank
            mask = torch.zeros(self.H, 2 * self.hd, self.dc)
            mask[:, :self.hd, :half] = 1
            mask[:, self.hd:, half:] = 1
            self.register_buffer("ukv_mask", mask.view(self.H * 2 * self.hd, self.dc), persistent=False)
        self.wo = nn.Linear(self.H * self.hd, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        self.window = layer_window(cfg.sliding_window, cfg.global_every, layer_idx)
        self.scale = 1.0 / math.sqrt(self.hd + self.dr)
        # learned per-head scale on the content logits, starting at 0 (None = off, DeepSeek's MLA)
        if cfg.mla_nope_gate_frozen and not cfg.mla_nope_gate:
            raise ValueError("mla_nope_gate_frozen freezes the content gate: it needs mla_nope_gate=True")
        if cfg.mla_nope_gate_frozen:   # fixed at 0: scores = q_rope · k_rope only (same state_dict key)
            self.register_buffer("nope_gate", torch.zeros(self.H))
        else:
            self.nope_gate = nn.Parameter(torch.zeros(self.H)) if cfg.mla_nope_gate else None
        # precomputed absorbed weights for decoding (None until merge_weights() is called)
        for name in ("w_qlat", "w_qrope", "w_ov"):
            self.register_buffer(name, None, persistent=False)
        # DeepSeek Sparse Attention: a lightning indexer, attached by GPT after the trunk is initialised
        self.indexer = None
        # annealed value skip: W_vx is attached by GPT after the trunk is initialised (None = off)
        self.w_vx = None
        if cfg.mla_v_skip:
            self.register_buffer("v_skip", torch.ones(()))
        if cfg.mla_uv_ramp and not cfg.mla_v_skip:
            raise ValueError("mla_uv_ramp scales the latent values by (1 - alpha): it needs mla_v_skip=True")
        if cfg.mla_uv_init not in ("", "zero"):
            raise ValueError(f"mla_uv_init must be '' or 'zero' (got {cfg.mla_uv_init!r})")
        self.uv_ramp = cfg.mla_uv_ramp

    @property
    def v_skip_on(self) -> bool:
        """True while the value skip still contributes (alpha > 0)."""
        return self.w_vx is not None and float(self.v_skip) != 0.0

    def latent_v_scale(self) -> torch.Tensor | None:
        """Factor on the latent values W_uv c: (1 - alpha) under mla_uv_ramp while the skip is on, else None (= 1)."""
        return (1.0 - self.v_skip) if self.uv_ramp and self.v_skip_on else None

    def _check_no_skip(self, what: str):
        if self.v_skip_on:
            raise RuntimeError(f"{what} needs plain MLA values: anneal the value skip to 0 first "
                               f"(alpha = {float(self.v_skip):.3g}; set_v_skip(model, 0.0))")

    @property
    def q_proj(self) -> nn.Module:
        """The matrix producing [q_nope ; q_rope] from the query input."""
        return self.w_uq if self.dq > 0 else self.wq

    def query_input(self, x):
        """x itself, or the normalised low-rank query latent c_q under query compression."""
        return self.q_norm(self.w_dq(x)) if self.dq > 0 else x

    def latent(self, x):
        """x -> (normalised cached latent (B, 1, T, d_c), un-rotated shared rope key (B, T, d_r))."""
        c_kv, k_rope = self.w_dkv(x).split([self.dc, self.dr], dim=-1)
        if self.split:
            c_k, c_v = c_kv.chunk(2, dim=-1)
            c_kv = torch.cat([self.kv_norm(c_k), self.v_norm(c_v)], dim=-1)
        else:
            c_kv = self.kv_norm(c_kv)
        return c_kv.unsqueeze(1), k_rope

    def _ukv_weight(self) -> torch.Tensor:
        """W_ukv (H·2·head_dim, d_c); with separate K / V latents the cross blocks are masked to zero."""
        w = self.w_ukv.weight
        return w * self.ukv_mask if self.split else w

    def gate_nope(self, q_nope: torch.Tensor) -> torch.Tensor:
        """q_nope (B, H, T, head_dim) scaled by the per-head content gate g_h (unchanged when the gate is off)."""
        return q_nope if self.nope_gate is None else q_nope * self.nope_gate.view(1, -1, 1, 1).to(q_nope.dtype)

    @property
    def merged(self) -> bool:
        return self.w_ov is not None

    @torch.no_grad()
    def merge_weights(self):
        """Multiply out W_uk into the query and W_uv into the output projection (inference only)."""
        for name, mod in (("q_proj", self.q_proj), ("w_ukv", self.w_ukv), ("wo", self.wo)):
            if not isinstance(mod, nn.Linear):
                raise TypeError(f"{name} is a {type(mod).__name__}; merge LoRA / dequantize before merging MLA weights")
        self._check_no_skip("merge_weights")
        H, hd, dr, dc = self.H, self.hd, self.dr, self.dc
        wq = self.q_proj.weight.view(H, hd + dr, -1)
        w_qnope, w_qrope = wq[:, :hd], wq[:, hd:]                    # (H, hd, d_in), (H, dr, d_in)
        w = self._ukv_weight().view(H, 2 * hd, dc)
        w_uk, w_uv = w[:, :hd], w[:, hd:]                            # (H, hd, d_c) each
        wo = self.wo.weight.view(-1, H, hd)                          # (d_model, H, hd)
        if self.nope_gate is not None:                               # fold g_h into the content query
            w_qnope = w_qnope * self.nope_gate.view(H, 1, 1)
        self.w_qlat = torch.einsum("hdc,hdi->hci", w_uk, w_qnope).reshape(H * dc, -1)
        self.w_qrope = w_qrope.reshape(H * dr, -1).clone()
        self.w_ov = torch.einsum("mhd,hdc->mhc", wo, w_uv).reshape(wo.shape[0], H * dc)
        return self

    def unmerge_weights(self):
        self.w_qlat = self.w_qrope = self.w_ov = None
        return self

    def train(self, mode: bool = True):
        if mode:                # the weights are about to change: precomputed products go stale
            self.unmerge_weights()
        return super().train(mode)

    def forward(self, x, cos, sin, cache: KVCache | None = None, absorb: bool | None = None):
        B, T, _ = x.shape
        qin = self.query_input(x)
        c_kv, k_rope = self.latent(x)                                # (B, 1, T, d_c), (B, T, d_r)
        k_rope = apply_rope(k_rope.unsqueeze(1), cos, sin)           # (B, 1, T, d_r), shared by heads
        if cache is not None:   # the cache stores the latent and the rotary key, nothing else
            c_kv, k_rope = cache.update(self.layer_idx, c_kv, k_rope)
        # left-padded batch: causal/window mask AND "key is not a pad" (None otherwise)
        pad_mask = padded_attention_mask(T, c_kv.shape[2], self.window, cache, device=x.device)
        if self.indexer is not None:   # DSA: only the indexer's top-k latents (gathered when decoding)
            c_kv, k_rope, pad_mask = self._select(x, qin, c_kv, k_rope, cos, sin, cache, pad_mask)
        if absorb is None:      # default: absorbed weights for generation, naive path for training
            absorb = cache is not None and not self.training
        if self.v_skip_on and (cache is not None or absorb):   # the skip reads x of every key
            self._check_no_skip("cached decoding / the absorbed path")
        if absorb and self.merged:   # fastest path: two fused matmuls, no per-head einsums
            q_lat = F.linear(qin, self.w_qlat).view(B, T, self.H, self.dc).transpose(1, 2)
            q_rope = F.linear(qin, self.w_qrope).view(B, T, self.H, self.dr).transpose(1, 2)
            o_lat = self._latent_attention(q_lat, apply_rope(q_rope, cos, sin), c_kv, k_rope, pad_mask)
            return F.linear(o_lat.transpose(1, 2).reshape(B, T, -1), self.w_ov)
        q = self.q_proj(qin).view(B, T, self.H, self.hd + self.dr).transpose(1, 2)
        q_nope, q_rope = q.split([self.hd, self.dr], dim=-1)
        q_nope, q_rope = self.gate_nope(q_nope), apply_rope(q_rope, cos, sin)
        if absorb:
            y = self._absorbed(q_nope, q_rope, c_kv, k_rope, pad_mask)
        elif self.v_skip_on:    # training scaffold: values + alpha · W_vx x (docstring above)
            v_extra = (self.v_skip * self.w_vx(x)).view(B, T, self.H, self.hd).transpose(1, 2)
            y = self._naive(q_nope, q_rope, c_kv, k_rope, cache, pad_mask, v_extra=v_extra,
                            v_scale=self.latent_v_scale())
        else:
            y = self._naive(q_nope, q_rope, c_kv, k_rope, cache, pad_mask)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))

    def latent_logits(self, qin, c_kv, k_rope, cos, sin) -> torch.Tensor:
        """Main attention logits (B, H, T, S) computed in latent space: (q_lat·c + q_rope·k_rope)·scale.

        Same numbers as the naive q·k (absorption is exact), soft-capped like the real attention.
        """
        B, T = qin.shape[:2]
        q = self.q_proj(qin).view(B, T, self.H, self.hd + self.dr).transpose(1, 2)
        q_nope, q_rope = q.split([self.hd, self.dr], dim=-1)
        q_nope = self.gate_nope(q_nope)
        w_uk = self._ukv_weight().view(self.H, 2 * self.hd, self.dc)[:, :self.hd]
        q_lat = torch.einsum("bhtd,hdc->bhtc", q_nope, w_uk)
        s = q_lat @ c_kv.transpose(-2, -1) + apply_rope(q_rope, cos, sin) @ k_rope.transpose(-2, -1)
        return softcap(s * self.scale, self.cfg.attn_softcap)

    def dense_logits(self, x, cos, sin) -> torch.Tensor:
        """Unmasked logits (B, H, T, T) of a cache-less forward of x (for probes, gated_attention.attention_probs)."""
        c_kv, k_rope = self.latent(x)
        k_rope = apply_rope(k_rope.unsqueeze(1), cos, sin)
        return self.latent_logits(self.query_input(x), c_kv, k_rope, cos, sin)

    def _select(self, x, qin, c_kv, k_rope, cos, sin, cache, pad_mask):
        """DeepSeek Sparse Attention: which cached latents this step's queries may read.

        Returns (c_kv, k_rope, mask). Training / prefill: all latents + the top-k mask (B, 1, T, S).
        Decoding one token: only the k selected latents and rotary keys, gathered from the cache,
        + a (B, 1, 1, k) mask (False where a row had fewer than k real keys, e.g. padding).
        Also sets the indexer's KL distillation loss in training (sparse_attention.indexer_kl).
        """
        from .sparse_attention import explore_mask, indexer_kl_from_logits, topk_indices, topk_mask
        ix = self.indexer
        B, T = x.shape[:2]
        S = c_kv.shape[2]
        base = pad_mask if pad_mask is not None else attention_mask(T, S, device=x.device)[None, None]
        scores = ix(x.detach(), cos, sin, cache)                    # detached: trains only via L_I
        allowed = base[:, 0].expand(B, T, S)
        sel = topk_mask(scores, allowed, ix.topk) if ix.sparse else allowed
        if self.training and ix.sparse and ix.explore > 0:          # exploration (sparse_attention.py)
            sel = explore_mask(sel, allowed, ix.explore)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                logits = self.latent_logits(qin.detach(), c_kv.detach(), k_rope.detach(), cos, sin)
            ix.loss = indexer_kl_from_logits(logits, scores, allowed if ix.kl_all else sel)
        if T == 1 and ix.sparse and ix.topk < S:
            idx = topk_indices(scores, allowed, ix.topk)[:, 0]                      # (B, k)
            ok = allowed[:, 0].gather(1, idx)                                       # (B, k)

            def gather(t):                                                          # (B, 1, S, d) -> (B, 1, k, d)
                return t.gather(2, idx[:, None, :, None].expand(B, 1, idx.shape[1], t.shape[-1]))
            return gather(c_kv), gather(k_rope), ok[:, None, None, :]
        return c_kv, k_rope, sel[:, None]

    def _naive(self, q_nope, q_rope, c_kv, k_rope, cache, pad_mask=None, v_extra=None, v_scale=None):
        """Up-project the latents into full per-head keys/values, then ordinary attention.

        v_extra (B, H, S, head_dim), if given, is added to the values (the annealed value skip);
        v_scale, if given, multiplies the latent values first (mla_uv_ramp: 1 - alpha)."""
        B, _, T, _ = q_nope.shape
        S = c_kv.shape[2]
        c = c_kv.squeeze(1)
        kv = F.linear(c, self._ukv_weight()) if self.split else self.w_ukv(c)
        kv = kv.view(B, S, self.H, 2 * self.hd).transpose(1, 2)
        k_nope, v = kv.split([self.hd, self.hd], dim=-1)
        if v_scale is not None:
            v = v * v_scale.to(v.dtype)
        if v_extra is not None:
            v = v + v_extra
        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(-1, self.H, -1, -1)], dim=-1)
        drop = self.dropout if self.training else 0.0
        if self.cfg.attn_softcap > 0:
            return softcapped_attention(q, k, v, self.cfg.attn_softcap, dropout_p=drop, window=self.window,
                                        mask=pad_mask)
        is_causal = T > 1 and (cache is None or cache.length == T) and self.window == 0
        mask = None if is_causal or (T == 1 and self.window == 0) else attention_mask(T, S, self.window, q.device)
        if pad_mask is not None:
            is_causal, mask = False, pad_mask
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, dropout_p=drop)

    def _absorbed(self, q_nope, q_rope, c_kv, k_rope, pad_mask=None):
        """Attention computed directly against the cached latents (no full K/V is ever built)."""
        w = self._ukv_weight().view(self.H, 2 * self.hd, self.dc)
        w_uk, w_uv = w[:, :self.hd], w[:, self.hd:]                  # (H, head_dim, d_c) each
        q_lat = torch.einsum("bhtd,hdc->bhtc", q_nope, w_uk)        # query moved into latent space
        o_lat = self._latent_attention(q_lat, q_rope, c_kv, k_rope, pad_mask)
        return torch.einsum("bhtc,hdc->bhtd", o_lat, w_uv)          # up-project once, afterwards

    def _latent_attention(self, q_lat, q_rope, c_kv, k_rope, pad_mask=None):
        """softmax(q_lat·c + q_rope·k_rope) · c  — attention in latent space, returns (B, H, T, d_c)."""
        T, S = q_lat.shape[2], c_kv.shape[2]
        scores = (q_lat @ c_kv.transpose(-2, -1) + q_rope @ k_rope.transpose(-2, -1)) * self.scale
        scores = softcap(scores, self.cfg.attn_softcap)
        allowed = pad_mask if pad_mask is not None else attention_mask(T, S, self.window, q_lat.device)
        scores = scores.masked_fill(~allowed, float("-inf"))
        att = F.softmax(scores.float(), dim=-1).type_as(q_lat)      # (B, H, T, S)
        return att @ c_kv                                            # weighted sum of latents


def v_skip_at(step: int, hold: int, decay: int) -> float:
    """Value-skip schedule: alpha = 1 for the first `hold` steps, then linear down to 0 over `decay` steps."""
    if step < hold:
        return 1.0
    if decay <= 0:
        return 0.0
    return max(0.0, 1.0 - (step - hold) / decay)


def set_v_skip(model, alpha: float) -> int:
    """Set alpha of every MLA layer that has a value skip; returns how many layers were set."""
    n = 0
    for m in model.modules():
        if isinstance(m, MLAttention) and m.w_vx is not None:
            m.v_skip.fill_(alpha)
            n += 1
    return n
