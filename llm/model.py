"""Chapter 2 — A modern decoder-only Transformer (Llama-style) from scratch.

Components, each a small class you can read top to bottom:
  * RMSNorm                 — cheaper LayerNorm used by Llama, Mistral, Qwen...
  * Rotary embeddings (RoPE) — relative position information baked into Q/K
  * Grouped-Query Attention — fewer K/V heads than Q heads -> smaller KV cache
  * SwiGLU feed-forward     — gated MLP used by nearly every 2024+ open model
  * KV cache                — makes generation O(n) instead of O(n^2)
  * optional Mixture of Experts FFN (cfg.n_experts > 0, see moe.py), with optional
    shared experts and aux-loss-free bias balancing (DeepSeek-V3)
  * optional QK-norm and logit soft-capping for training stability (see stability.py)
  * optional sliding-window attention + rolling KV cache (see sliding_window.py)
  * optional Multi-head Latent Attention — compressed KV cache (cfg.mla_kv_rank > 0, see mla.py)
  * optional RoPE scaling (linear / NTK / YaRN) for longer context (cfg.rope_scaling, see rope_scaling.py)
  * optional gradient checkpointing — recompute activations in backward (cfg.grad_checkpoint, see checkpointing.py)
  * optional multi-token prediction heads — extra training loss on tokens 2..D+1 ahead (cfg.mtp_depth, see mtp.py)
  * optional key-padding mask for batched generation of left-padded prompts (cache.key_valid, see batching.py)
  * optional sigmoid output gate on attention (cfg.attn_gate, Qwen3-Next, see gated_attention.py)
  * optional learned attention-sink logit per head (cfg.attn_sinks, gpt-oss, see attention_sinks.py)
  * optional Gated DeltaNet linear-attention layers in a hybrid N:1 stack (cfg.deltanet_ratio, Qwen3-Next,
    see gated_deltanet.py) — a constant-size recurrent state instead of a growing KV cache;
    cfg.deltanet_gate="channel" gives them a per-channel decay gate (Kimi Delta Attention, see kda.py)
  * optional DeepSeek Sparse Attention — a lightning indexer picks the top-k keys per query
    (cfg.dsa_topk, DeepSeek-V3.2, see sparse_attention.py)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_sinks import make_sinks
from .checkpointing import checkpoint, should_checkpoint
from .config import ModelConfig
from .gated_attention import make_gate
from .batching import padded_attention_mask
from .moe import MoEFFN, expert_hidden
from .rope_scaling import rope_tables
from .sliding_window import attention_mask, layer_window
from .sparse_attention import make_indexer, sparse_attention
from .stability import softcap, softcapped_attention


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).type_as(x) * self.weight


def rope_frequencies(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)            # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D). Rotate each (even, odd) pair of dims by a position-dependent angle.
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class KVCache:
    """Stores past keys/values per layer so each new token only computes itself.

    windows (optional, one int per layer): a layer with window w > 0 keeps only its last w - 1
    keys/values — a rolling buffer (Mistral). That is all a sliding-window layer can ever look at
    again, so its memory stays constant however long generation runs. `length` still counts every
    token seen, because RoPE needs absolute positions.
    """

    def __init__(self, n_layers: int, windows: list[int] | None = None):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers
        self.windows = windows or [0] * n_layers
        self.seen = [0] * n_layers
        # Gated DeltaNet layers only: (conv buffer, state S, tokens seen) instead of K/V (see gated_deltanet.py)
        self.rec: list[tuple | None] = [None] * n_layers
        # DeepSeek Sparse Attention only: the lightning indexer's keys, (B, 1, seen, d) (see sparse_attention.py)
        self.index_k: list[torch.Tensor | None] = [None] * n_layers
        # batched generation only: (B, seen) bool, False = padding key. None = no padding (see batching.py)
        self.key_valid: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return self.seen[0]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        self.seen[layer] += k.shape[2]
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        # return everything for this step's attention, but only *store* what future tokens need
        w = self.windows[layer]
        keep = k.shape[2] if w == 0 else min(w - 1, k.shape[2])
        self.k[layer], self.v[layer] = k[:, :, k.shape[2] - keep:], v[:, :, v.shape[2] - keep:]
        return k, v


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.cfg, self.layer_idx = cfg, layer_idx
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
        self.wo = nn.Linear(self.n_heads * self.hd, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        # sliding-window attention: 0 = full causal attention for this layer
        self.window = layer_window(cfg.sliding_window, cfg.global_every, layer_idx)
        # QK-norm: one RMSNorm (over head_dim) shared by all query heads, one for all key heads
        self.q_norm = RMSNorm(self.hd) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.hd) if cfg.qk_norm else None
        # gated attention: sigmoid(x·W_g) ⊙ attention output, before wo (None = off)
        self.gate = make_gate(cfg)
        # learned attention sinks: one extra softmax logit per head with no value (None = off)
        self.sinks = make_sinks(cfg)
        # DeepSeek Sparse Attention: a lightning indexer, attached by GPT after the trunk is initialised
        self.indexer = None

    def forward(self, x, cos, sin, cache: KVCache | None = None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if self.q_norm is not None:   # normalise before RoPE so positions are encoded afterwards
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)
        # GQA: each K/V head is shared by n_heads / n_kv query heads
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        # left-padded batch: causal/window mask AND "key is not a pad" (None otherwise)
        pad_mask = padded_attention_mask(T, k.shape[2], self.window, cache, device=x.device)
        if self.indexer is not None:    # DeepSeek Sparse Attention: only the indexer's top-k keys
            base = pad_mask if pad_mask is not None else attention_mask(T, k.shape[2], device=x.device)[None, None]
            return self._out(x, sparse_attention(self, x, q, k, v, cos, sin, cache, base))
        if self.cfg.attn_softcap > 0 or self.sinks is not None:   # hand-written attention (SDPA can't
            y = softcapped_attention(q, k, v, self.cfg.attn_softcap, window=self.window,   # soft-cap or add a sink)
                                     dropout_p=self.dropout if self.training else 0.0, mask=pad_mask,
                                     sinks=None if self.sinks is None else self.sinks())
            return self._out(x, y)
        # causal mask is only needed when processing more than one new token
        is_causal = T > 1 and (cache is None or cache.length == T)
        mask = None
        if pad_mask is not None:
            is_causal, mask = False, pad_mask
        elif self.window > 0:           # sliding window: explicit banded mask (also for T == 1)
            is_causal = False
            mask = attention_mask(T, k.shape[2], self.window, device=x.device)
        elif T > 1 and not is_causal:   # prefill on top of an existing cache
            mask = attention_mask(T, k.shape[2], device=x.device)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self._out(x, y)

    def _out(self, x, y):
        """(optional gate) -> merge heads -> output projection. y: (B, H, T, D)."""
        if self.gate is not None:
            y = self.gate(x, y)
        B, _, T, _ = y.shape
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.d_model)
        hidden = 32 * math.ceil(hidden / 32)   # round for hardware efficiency
        self.w_gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        from .gated_deltanet import GatedDeltaNet, is_deltanet_layer   # imported here: it builds on this module
        if is_deltanet_layer(cfg, layer_idx):
            if cfg.deltanet_gate not in ("head", "channel"):
                raise ValueError(f"deltanet_gate must be 'head' or 'channel', got {cfg.deltanet_gate!r}")
            if cfg.deltanet_gate == "channel":
                from .kda import KimiDeltaAttention   # per-channel decay gate (Kimi Linear)
                self.attn = KimiDeltaAttention(cfg, layer_idx)
            else:
                self.attn = GatedDeltaNet(cfg, layer_idx)
        elif cfg.mla_kv_rank > 0:
            if cfg.attn_gate:
                raise NotImplementedError("attn_gate is not implemented for MLA (it would block the absorbed W_o)")
            if cfg.attn_sinks:
                raise NotImplementedError("attn_sinks is not implemented for MLA")
            from .mla import MLAttention   # imported here: mla.py builds on this module
            self.attn = MLAttention(cfg, layer_idx)
        else:
            self.attn = Attention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.d_model)
        if cfg.n_experts > 0:
            hidden = expert_hidden(cfg.d_model, cfg.ffn_mult, cfg.n_experts, cfg.moe_top_k, cfg.moe_shared_experts)
            self.ffn = MoEFFN(cfg.d_model, hidden, cfg.n_experts, cfg.moe_top_k, n_shared=cfg.moe_shared_experts,
                              balance=cfg.moe_balance, bias_rate=cfg.moe_bias_rate)
        else:
            self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)   # pre-norm residual
        x = x + self.ffn(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self._build_rope()
        self.apply(self._init_weights)
        # GPT-2 trick: scale residual projections by 1/sqrt(2 * n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if cfg.mla_kv_rank > 0 and cfg.mla_up_std > 0:   # MLA: a different scale for W_uk / W_uv (llm/mla.py)
            for name, p in self.named_parameters():
                if name.endswith("attn.w_ukv.weight"):
                    nn.init.normal_(p, mean=0.0, std=cfg.mla_up_std)
        if cfg.mla_kv_rank > 0 and cfg.mla_uv_init == "zero":   # MLA: values start without W_uv c (llm/mla.py)
            with torch.no_grad():   # no RNG used: every other weight starts exactly as without it
                for b in self.blocks:
                    if hasattr(b.attn, "w_ukv"):
                        at = b.attn
                        at.w_ukv.weight.view(at.H, 2 * at.hd, at.dc)[:, at.hd:].zero_()
        # multi-token prediction heads, built *after* the trunk is initialised so the trunk's
        # initial weights are identical with and without MTP (a fair comparison)
        self.mtp = None
        self.last_mtp_losses: list[torch.Tensor] = []   # per-depth MTP losses (detached) of the last training forward
        if cfg.mtp_depth > 0:
            from .mtp import MultiTokenPrediction   # imported here: mtp.py builds on this module
            self.mtp = MultiTokenPrediction(cfg)
            self.mtp.apply(self._init_weights)
            for name, p in self.mtp.named_parameters():
                if name.endswith(("wo.weight", "w_down.weight")):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        # DeepSeek Sparse Attention: one lightning indexer per attention layer, also built last so
        # the trunk starts from the same weights as the dense model
        self.last_index_loss: torch.Tensor | None = None
        if cfg.dsa_topk > 0:
            if cfg.sliding_window > 0 or cfg.grad_checkpoint:
                raise NotImplementedError("dsa_topk is not implemented with sliding_window or grad_checkpoint")
            if cfg.mla_kv_rank > 0 and cfg.head_dim < cfg.mla_rope_dim:
                raise ValueError("DSA on MLA needs head_dim >= mla_rope_dim (the indexer rotates mla_rope_dim dims)")
            if cfg.dsa_kl_target not in ("selected", "all") or cfg.dsa_explore < 0:
                raise ValueError(f"dsa_kl_target must be 'selected' or 'all' (got {cfg.dsa_kl_target!r}), "
                                 f"dsa_explore >= 0 (got {cfg.dsa_explore})")
            from .sparse_attention import softmax_attention_blocks   # Attention and MLAttention layers
            for b in softmax_attention_blocks(self):
                b.attn.indexer = make_indexer(cfg, b.attn.layer_idx)
                b.attn.indexer.apply(self._init_weights)
        # MLA annealed value skip (llm/mla.py): W_vx built last of all, so every other weight starts
        # exactly as in plain MLA
        if cfg.mla_kv_rank > 0 and cfg.mla_v_skip:
            for b in self.blocks:
                if hasattr(b.attn, "w_vx") and hasattr(b.attn, "v_skip"):
                    b.attn.w_vx = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False).to(
                        b.attn.w_dkv.weight.device)
                    self._init_weights(b.attn.w_vx)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _build_rope(self, max_len: int | None = None):
        cfg = self.cfg
        max_len = max(max_len or 0, cfg.context_length * 2, cfg.max_seq_len)
        cos, sin = rope_tables(cfg.rope_dim, max_len, cfg.rope_theta, cfg.rope_scaling, cfg.rope_factor,
                               cfg.rope_original_context or cfg.context_length)
        device = self.rope_cos.device if hasattr(self, "rope_cos") else None
        self.register_buffer("rope_cos", cos.to(device), persistent=False)
        self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def set_rope_scaling(self, kind: str, factor: float = 1.0, original_len: int | None = None,
                         max_len: int | None = None):
        """Switch RoPE scaling on a (trained) model, e.g. set_rope_scaling("yarn", 4) for 4× context.

        original_len defaults to the length RoPE was trained at (cfg.context_length). kind "" keeps
        plain RoPE; max_len only enlarges the table (to test plain RoPE past its training length).
        """
        cfg = self.cfg
        cfg.rope_original_context = original_len or cfg.rope_original_context or cfg.context_length
        cfg.rope_scaling, cfg.rope_factor = kind, float(factor)
        self._build_rope(max_len)
        return self

    def merge_mla_weights(self):
        """Inference only: precompute MLA's absorbed matrices (W_uk·W_q, W_o·W_uv) in every layer.

        Switches the model to eval mode; calling .train() drops the merged copies again.
        """
        from .mla import MLAttention
        self.eval()
        for b in self.blocks:
            if isinstance(b.attn, MLAttention):
                b.attn.merge_weights()
        return self

    def num_params(self, include_mtp: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if not include_mtp and self.mtp is not None:
            n -= sum(p.numel() for p in self.mtp.parameters())   # embedding / head are shared, not counted twice
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: KVCache | None = None, all_logits: bool = False):
        B, T = idx.shape
        start = cache.length if cache is not None else 0
        assert start + T <= self.rope_cos.shape[0], "sequence longer than RoPE table"
        cos, sin = self.rope_cos[start:start + T], self.rope_sin[start:start + T]
        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            if should_checkpoint(self, i, cache):   # drop activations now, recompute them in backward
                x = checkpoint(block, x, cos, sin)
            else:
                x = block(x, cos, sin, cache)
        h = x                                    # trunk output before the final norm (input to MTP)
        x = self.norm(x)
        if targets is None:
            if all_logits:
                return self.logits(x), None
            return self.logits(x[:, -1:, :]), None    # only the last position is needed
        logits = self.logits(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        if self.mtp is not None and self.training:   # train-only: eval loss stays the plain next-token loss
            mtp = self.mtp.losses(h, idx, targets, self.tok_emb, self.logits, cos, sin)
            self.last_mtp_losses = [m.detach() for m in mtp]
            if mtp:
                loss = loss + self.cfg.mtp_weight * torch.stack(mtp).mean()
        if self.cfg.n_experts > 0 and self.training:
            loss = loss + self.cfg.moe_aux_weight * self.moe_aux_loss()
        if self.cfg.dsa_topk > 0 and self.training:   # indexer distillation (trains only the indexers)
            kls = [b.attn.indexer.loss for b in self.blocks
                   if getattr(b.attn, "indexer", None) is not None and b.attn.indexer.loss is not None]
            if kls:
                kl = torch.stack(kls).mean()
                self.last_index_loss = kl.detach()
                loss = loss + self.cfg.dsa_index_weight * kl
        return logits, loss

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Vocabulary logits, optionally soft-capped (Gemma 2 uses final_softcap=30)."""
        return softcap(self.lm_head(x), self.cfg.final_softcap)

    def new_cache(self) -> KVCache:
        """A KV cache that trims sliding-window layers to a rolling buffer."""
        return KVCache(self.cfg.n_layers, [b.attn.window for b in self.blocks])

    def moe_aux_loss(self) -> torch.Tensor:
        """Mean load-balancing loss over MoE layers (from the most recent forward)."""
        blocks = list(self.blocks)
        if self.mtp is not None and self.training:   # MTP blocks only run in training
            blocks += [m.block for m in self.mtp.depths]
        losses = [b.ffn.aux_loss for b in blocks if isinstance(b.ffn, MoEFFN)]
        return torch.stack(losses).mean() if losses else torch.tensor(0.0)

    def configure_optimizer(self, lr: float, weight_decay: float = 0.1, betas=(0.9, 0.95), optimizer: str = "adamw",
                            lr_mults: dict[str, float] | None = None):
        """AdamW (or Muon) param groups. lr_mults: optional {name fragment: multiplier} — every parameter whose
        name contains a fragment (first match wins) gets its own group with "lr_mult", which the trainer
        multiplies into the scheduled lr, e.g. {"w_dkv": 3, "w_ukv": 3} trains MLA's latent projections 3×
        faster (docs/advanced/mla-vs-gqa-seeds.md). None / {} = the usual two groups, unchanged."""
        if optimizer == "muon":  # Muon on hidden matrices, AdamW on the rest. See llm/muon.py
            if lr_mults:
                raise ValueError("lr_mults is only supported with optimizer='adamw'")
            from .muon import Muon, muon_param_groups
            return Muon(muon_param_groups(self, weight_decay), lr=lr, betas=betas)
        if optimizer != "adamw":
            raise ValueError(f"unknown optimizer {optimizer!r} (use 'adamw' or 'muon')")
        # no weight decay on norms / 1-D params (standard practice)
        if not lr_mults:
            decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
            no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
            groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
            return torch.optim.AdamW(groups, lr=lr, betas=betas)
        by_key: dict[tuple[bool, float], list] = {}
        matched = set()
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            frag = next((f for f in lr_mults if f in name), None)
            if frag is not None:
                matched.add(frag)
            by_key.setdefault((p.dim() >= 2, float(lr_mults[frag]) if frag else 1.0), []).append(p)
        if missing := set(lr_mults) - matched:
            raise ValueError(f"lr_mults fragments match no parameter: {sorted(missing)}")
        groups = [{"params": ps, "weight_decay": weight_decay if dec else 0.0, "lr_mult": m}
                  for (dec, m), ps in by_key.items()]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)
