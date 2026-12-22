"""Advanced — DeepSeek Sparse Attention: a lightning indexer picks the top-k keys (DeepSeek-V3.2).

Full causal attention costs O(L²): every query reads every earlier key. At 128K tokens that is the
whole bill. DeepSeek-V3.2 (2025) keeps the attention layer exactly as it was and puts a tiny,
cheap scorer in front of it — the *lightning indexer* — that decides which k earlier tokens each
query is allowed to read (DeepSeek-V3.2: k = 2048 out of up to 128K).

The indexer is a miniature multi-query attention with ReLU instead of softmax:

    I_t,s = Σ_j  w_t,j · ReLU( q_t,j · k_s )          j = 1 .. H_I index heads (V3.2: 64)

  * q_t,j : one small query per index head, from the token's hidden state
  * k_s   : ONE key per token, shared by all index heads (so the indexer cache is tiny)
  * w_t,j : a per-token weight for each index head, also from the hidden state

Then query t attends only to S_t = top-k_s I_t,s (causal keys only). The main attention is
unchanged — it just gets a mask (or, when decoding one token, a gathered set of k keys, which is
where the compute is actually saved: O(k) instead of O(L) per token for the expensive part).

Training the indexer. top-k is not differentiable, so the language-model loss can't teach the
indexer anything. DeepSeek trains it by distillation instead: make the indexer's distribution
softmax(I_t,·) match where the main attention *actually* looks — the attention probabilities summed
over heads and renormalised — with a KL loss:

    L_I = Σ_t KL( p_t,S_t  ||  softmax(I_t,S_t) )

The indexer's input is detached (it never pushes gradients into the trunk) and the target is
detached (the main attention is not pulled towards the indexer): the LM loss trains the model,
L_I trains the indexer, and the two only meet through the top-k selection. DeepSeek first runs a
short *dense warm-up* (full attention while the indexer learns to imitate it), then switches to
sparse — TrainConfig(dsa_dense_steps=N) does that here.

Honest note on speed: for training and prefill this file applies the selection as a boolean mask on
ordinary dense attention, so it computes as much as dense attention (a real speed-up needs a kernel
that only loads the selected keys, like DeepSeek's FlashMLA sparse kernel). Single-token decoding
does gather just the k selected keys. The point here is the *mechanism* and what it costs in quality.

The blind spot of that loss (docs/advanced/dsa-explore.md). The KL target only covers keys the
indexer *already* picked. If a key it never picks matters, nothing ever tells it so: on a recall task
where the answer sits 100 tokens back, DSA sparse from step 0 never finds it. Two opt-in fixes that
let the indexer discover keys on its own, without a dense warm-up:

  * ModelConfig(dsa_explore=n): during training each query also reads n random causal keys it did not
    pick (epsilon-greedy for attention). The main attention can now see them, and because they are
    part of the selection they enter the KL target — a useful random key gets attention mass and
    the indexer is pulled towards it. Evaluation / generation use the plain top-k.
  * ModelConfig(dsa_kl_target="all"): the attention stays sparse, but the indexer is distilled
    against what the main attention *would* do on all keys (the dense softmax of the same q·k).
    Costs one dense score matrix per layer in training — the thing DSA wanted to avoid at 128K.

Exploration only has to *start* the lookup (docs/advanced/dsa-explore-schedule.md): with
TrainConfig(dsa_explore_anneal=N) the number of random keys decays linearly from dsa_explore to 0 over
the first N steps (`explore_at`), so later steps read only the top-k. `stored_pair_probe` in
llm/recall.py checks whether the indexer actually picks the key a recall query needs.

DSA on top of MLA (DeepSeek-V3.2's actual pairing, docs/advanced/dsa-mla.md). V3.2 is V3 with an
indexer in front of Multi-head Latent Attention: the cache holds one latent c_kv (+ shared rotary key)
per token, the indexer picks k of them, and the absorbed attention reads only those k latents. With
ModelConfig(mla_kv_rank > 0, dsa_topk = k) every MLAttention layer gets an indexer too
(MLAttention._select); the index heads rotate only their first mla_rope_dim dims (partial RoPE, as in
V3.2's indexer), and the KL target is the latent-space attention logits q_lat·c + q_rope·k_rope.

Opt-in through ModelConfig(dsa_topk=k > 0); default (0) is the plain Chapter 2 model.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightningIndexer(nn.Module):
    """Scores every (query, earlier key) pair cheaply; the top-k keys per query are attended to.

    Index heads use head_dim-sized queries / keys so they share the model's RoPE tables.
    """

    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads, self.dim, self.topk = cfg.dsa_index_heads, cfg.head_dim, cfg.dsa_topk
        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.dim, bias=False)   # H_I small queries
        self.wk = nn.Linear(cfg.d_model, self.dim, bias=False)                  # one shared key (MQA)
        self.k_norm = nn.LayerNorm(self.dim)                                    # DeepSeek normalises k
        self.w = nn.Linear(cfg.d_model, self.n_heads, bias=False)               # per-token head weights
        self.explore = cfg.dsa_explore        # random extra keys per query while training
        self.kl_all = cfg.dsa_kl_target == "all"  # distil against the dense attention on all keys
        self.sparse = True                    # False = dense warm-up: attend to everything, still learn
        self.loss: torch.Tensor | None = None  # KL distillation loss of the last training forward

    def forward(self, x: torch.Tensor, cos, sin, cache=None) -> torch.Tensor:
        """Index scores I (B, T, S) of the T new queries against all S keys (cache included)."""
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.dim).transpose(1, 2)       # (B, H_I, T, d)
        k = self.k_norm(self.wk(x)).unsqueeze(1)                                # (B, 1, T, d)
        q, k = partial_rope(q, cos, sin), partial_rope(k, cos, sin)
        if cache is not None:                 # the indexer has its own (tiny) cache: one d-vector/token
            prev = cache.index_k[self.layer_idx]
            k = k if prev is None else torch.cat([prev, k], dim=2)
            cache.index_k[self.layer_idx] = k
        s = F.relu(q @ k.transpose(-2, -1)) / math.sqrt(self.dim)               # (B, H_I, T, S)
        w = self.w(x) / math.sqrt(self.n_heads)                                 # (B, T, H_I)
        return torch.einsum("bhts,bth->bts", s, w)


def partial_rope(x: torch.Tensor, cos, sin) -> torch.Tensor:
    """RoPE on the first 2·cos.shape[-1] dims of x, the rest unrotated (all of x if the tables cover it).

    Under MLA the RoPE tables only cover mla_rope_dim dims; DeepSeek-V3.2's indexer likewise rotates
    only part of each index head.
    """
    from .model import apply_rope
    r = 2 * cos.shape[-1]
    if r >= x.shape[-1]:
        return apply_rope(x, cos, sin)
    return torch.cat([apply_rope(x[..., :r], cos, sin), x[..., r:]], dim=-1)


def make_indexer(cfg, layer_idx: int) -> LightningIndexer | None:
    return LightningIndexer(cfg, layer_idx) if cfg.dsa_topk > 0 else None


def topk_indices(scores: torch.Tensor, allowed: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (..., k) of the k highest-scoring allowed keys; ties go to the most recent key.

    ReLU makes exact ties common (many scores are exactly 0). torch.topk breaks them arbitrarily,
    which could make a full forward and token-by-token decoding pick different keys; a stable sort
    over the reversed key axis makes the choice deterministic and the same for both.
    """
    masked = scores.masked_fill(~allowed, float("-inf")).flip(-1)
    order = torch.sort(masked, dim=-1, descending=True, stable=True).indices[..., :k]
    return scores.shape[-1] - 1 - order


def topk_mask(scores: torch.Tensor, allowed: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask of the k highest-scoring allowed keys per query (all allowed keys if fewer).

    scores: (B, T, S); allowed: (B, T, S) bool (causal / padding). Returns (B, T, S) bool.
    """
    if k >= scores.shape[-1]:
        return allowed
    sel = torch.zeros_like(allowed).scatter_(-1, topk_indices(scores, allowed, k), True)
    return sel & allowed                  # rows with < k allowed keys: drop the -inf picks


def explore_mask(sel: torch.Tensor, allowed: torch.Tensor, n: int,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """`sel` plus n random allowed keys per query that `sel` did not already contain.

    Uniform over the unselected causal keys (fewer if there are fewer). sel / allowed: (B, T, S) bool.
    """
    if n <= 0:
        return sel
    free = allowed & ~sel
    r = torch.rand(sel.shape, generator=generator, device=sel.device if generator is None else "cpu")
    return sel | topk_mask(r.to(sel.device), free, n)


def indexer_kl(q: torch.Tensor, k: torch.Tensor, scores: torch.Tensor, sel: torch.Tensor,
               cap: float = 0.0) -> torch.Tensor:
    """KL( main attention, summed over heads, on the selected keys || softmax(index scores) ).

    q: (B, H, T, D), k: (B, H, S, D) of the main attention (GQA already expanded); scores: (B, T, S)
    index scores; sel: (B, T, S) keys the main attention used. The target carries no gradient.
    """
    from .stability import softcap
    with torch.no_grad():
        att = softcap((q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1]), cap)
    return indexer_kl_from_logits(att, scores, sel)


def indexer_kl_from_logits(att: torch.Tensor, scores: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """`indexer_kl` given the main attention's (scaled, soft-capped) logits att: (B, H, T, S).

    MLA computes its logits in latent space (q_lat·c_kv + q_rope·k_rope), so it calls this directly.
    """
    with torch.no_grad():
        p = F.softmax(att.float().masked_fill(~sel[:, None], float("-inf")), dim=-1).sum(1)   # (B, T, S)
        p = p / p.sum(-1, keepdim=True)
    logq = F.log_softmax(scores.float().masked_fill(~sel, float("-inf")), dim=-1)
    kl = torch.where(p > 0, p * (p.clamp_min(1e-30).log() - logq), torch.zeros_like(p))
    return kl.sum(-1).mean()


def sparse_attention(attn, x, q, k, v, cos, sin, cache, base: torch.Tensor) -> torch.Tensor:
    """The main attention of `attn` restricted to the indexer's top-k keys. Returns (B, H, T, D).

    q: (B, H, T, D), k/v: (B, H, S, D) — RoPE applied, cache updated, GQA expanded.
    base: (B or 1, 1, T, S) bool, the usual causal (& padding) mask.
    """
    from .stability import softcapped_attention
    ix = attn.indexer
    B, H, T, _ = q.shape
    S = k.shape[2]
    scores = ix(x.detach(), cos, sin, cache)                            # detached: trains only via L_I
    allowed = base[:, 0].expand(B, T, S)
    sel = topk_mask(scores, allowed, ix.topk) if ix.sparse else allowed
    cap, sinks = attn.cfg.attn_softcap, None if attn.sinks is None else attn.sinks()
    if attn.training and ix.sparse and ix.explore > 0:   # exploration: read a few keys the indexer did not pick
        sel = explore_mask(sel, allowed, ix.explore)
    if attn.training and torch.is_grad_enabled():
        ix.loss = indexer_kl(q.detach(), k.detach(), scores, allowed if ix.kl_all else sel, cap)
    if T == 1 and ix.sparse and ix.topk < S:
        # decoding: really load only the k selected keys / values
        kk = min(ix.topk, S)
        idx = topk_indices(scores, allowed, kk)[:, 0]                                     # (B, kk)
        ok = allowed[:, 0].gather(1, idx)                                                 # (B, kk)
        gidx = idx[:, None, :, None].expand(B, H, kk, q.shape[-1])
        return softcapped_attention(q, k.gather(2, gidx), v.gather(2, gidx), cap,
                                    mask=ok[:, None, None, :], sinks=sinks)
    if cap > 0 or sinks is not None:
        return softcapped_attention(q, k, v, cap, mask=sel[:, None], sinks=sinks,
                                    dropout_p=attn.dropout if attn.training else 0.0)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=sel[:, None],
                                          dropout_p=attn.dropout if attn.training else 0.0)


# ------------------------------------------------------------------ model-level helpers
def indexers(model) -> list[LightningIndexer]:
    return [b.attn.indexer for b in model.blocks if getattr(b.attn, "indexer", None) is not None]


def softmax_attention_blocks(model) -> list:
    """The blocks whose attention is softmax attention (Attention or MLAttention), not DeltaNet."""
    from .mla import MLAttention
    from .model import Attention
    return [b for b in model.blocks if isinstance(b.attn, (Attention, MLAttention))]


def explore_at(step: int, start: int, anneal_steps: int) -> int:
    """Exploration keys at `step`: `start` decayed linearly to 0 over `anneal_steps` (0 = no decay).

    explore_at(0, 32, 500) = 32, explore_at(250, 32, 500) = 16, explore_at(>=500, 32, 500) = 0.
    Average over a T-step run: start * min(N, T) / (2T) keys (+ the rounding), vs `start` without decay.
    """
    if anneal_steps <= 0:
        return start
    return max(0, round(start * (1 - step / anneal_steps)))


def set_explore(model, n: int):
    """Set the number of random exploration keys of every indexer (training only, see explore_mask)."""
    for ix in indexers(model):
        ix.explore = n
    return model


def set_sparse(model, enabled: bool):
    """Switch every indexer between sparse top-k attention and the dense warm-up."""
    for ix in indexers(model):
        ix.sparse = enabled
    return model


@torch.no_grad()
def selection_recall(model, idx: torch.Tensor, skip: int | None = None) -> dict[str, list[float]]:
    """How much of the *dense* attention mass the top-k selection keeps, per layer.

    For each attention layer with an indexer: run full dense attention, and measure the share of its
    probability mass (summed over heads / H) that falls on the k keys picked by
      * "indexer" — the lightning indexer
      * "recent"  — the k most recent keys (a sliding window of size k)
      * "random"  — k random causal keys
    1.0 = the selection loses nothing. Only queries that have more than k keys to choose from count
    (positions >= k, or >= `skip`).
    """
    from .gated_attention import attention_probs
    probs = attention_probs(model, idx)                                  # dense, (B, H, T, T) per layer
    inputs = _attention_inputs(model, idx)
    B, T = idx.shape
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()[None].expand(B, T, T)
    g = torch.Generator().manual_seed(0)
    out = {"indexer": [], "recent": [], "random": []}
    attn_blocks = softmax_attention_blocks(model)
    for block, x, p in zip(attn_blocks, inputs, probs):
        ix = block.attn.indexer
        if ix is None:
            continue
        k = ix.topk
        start = max(k, skip or 0)
        mass = p.float().sum(1) / p.shape[1]                              # (B, T, T)
        sels = {
            "indexer": topk_mask(ix(x, cos, sin), causal, k),
            "recent": topk_mask(torch.arange(T, dtype=torch.float).expand(B, T, T).clone(), causal, k),
            "random": topk_mask(torch.rand(B, T, T, generator=g), causal, k),
        }
        for name, sel in sels.items():
            out[name].append((mass * sel)[:, start:].sum(-1).mean().item())
    return out


def _attention_inputs(model, idx: torch.Tensor) -> list[torch.Tensor]:
    """The input hidden states of every softmax-attention layer for an eval forward of idx."""
    inputs = []
    hooks = [b.attn.register_forward_hook(lambda m, a, out: inputs.append(a[0]))
             for b in softmax_attention_blocks(model)]
    try:
        was = model.training
        model.eval()
        model(idx)
        model.train(was)
    finally:
        for h in hooks:
            h.remove()
    return inputs


@torch.no_grad()
def indexer_masks(model, idx: torch.Tensor) -> list[torch.Tensor]:
    """The top-k keys each indexer picks for idx (eval: no exploration), one (B, T, T) bool per DSA layer."""
    B, T = idx.shape
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()[None].expand(B, T, T)
    attn_blocks = softmax_attention_blocks(model)
    return [topk_mask(b.attn.indexer(x, cos, sin), causal, b.attn.indexer.topk)
            for b, x in zip(attn_blocks, _attention_inputs(model, idx)) if b.attn.indexer is not None]
