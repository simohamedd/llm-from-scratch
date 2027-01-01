r"""Prefix caching — reuse the KV cache of a prompt prefix the server has already seen.

A chat server sees the same tokens over and over: every request of a conversation starts with
the same system prompt and the same earlier turns, and many users share one system prompt.
Prefilling those tokens again is pure waste — the keys and values of position i depend only on
tokens 0..i, so if two prompts share their first L tokens they share the first L entries of
every layer's KV cache *exactly*.

The idea (vLLM "automatic prefix caching", SGLang "RadixAttention", the "cached input tokens"
discount of the OpenAI / Anthropic / Gemini APIs):

    request 1:  [bos][system prompt ....][user: hi]            -> prefill all, remember the cache
    request 2:  [bos][system prompt ....][user: what is 2+2?]
                \_______ longest common prefix L ______/
                reuse layers' K/V[:L], prefill only the last  len - L  tokens

Here an entry is (prompt token ids, a snapshot of the KV cache right after its prefill). A new
prompt is compared token by token with every entry; the entry with the longest common prefix is
cut down to that prefix and handed to the model, which prefills only the remaining tokens on top
(the same "prefill on top of an existing cache" path speculative decoding uses). Matching on
token ids — not on strings — sidesteps BPE merges across the prefix boundary: whatever tokens
match, match.

Why a snapshot is cheap: `KVCache.update` never writes into a stored tensor, it concatenates and
*reassigns*. So a snapshot only copies the per-layer lists, the tensors are shared, and a
generation that keeps extending its own cache can't corrupt the stored entry.

Rules that keep it exact:
  * at least one prompt token is always prefilled (we need its logits to sample the first token);
  * full-attention layers can be cut to any shorter prefix (K/V[:L]);
  * a sliding-window layer keeps only a rolling buffer of its last w - 1 keys, so the positions a
    shorter prefix would need may already be gone. Models with sliding-window layers therefore
    reuse an entry only when the *whole* entry is a prefix of the new prompt (L == len(entry)).

Eviction is least-recently-used with `max_entries` entries. Production systems store K/V in
fixed-size blocks (vLLM: 16 tokens, hashed) or a radix tree (SGLang) so that entries share
memory and lookups are O(prompt); a linear scan over a handful of entries is plenty here.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

from .model import GPT, KVCache


@dataclass
class PrefixCacheStats:
    lookups: int = 0
    hits: int = 0               # lookups that reused at least one token
    reused_tokens: int = 0      # prompt tokens served from the cache
    prefilled_tokens: int = 0   # prompt tokens the model actually had to run

    @property
    def hit_rate(self) -> float:
        total = self.reused_tokens + self.prefilled_tokens
        return self.reused_tokens / total if total else 0.0


def snapshot(cache: KVCache) -> KVCache:
    """A copy of the cache's bookkeeping that shares the (never mutated in place) K/V tensors."""
    snap = KVCache(len(cache.k), list(cache.windows))
    snap.k, snap.v, snap.seen = list(cache.k), list(cache.v), list(cache.seen)
    snap.rec = list(cache.rec)             # Gated DeltaNet states are replaced, never mutated in place
    snap.index_k = list(cache.index_k)     # DeepSeek Sparse Attention indexer keys (replaced, never mutated)
    return snap


def common_prefix_len(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def cut_cache(cache: KVCache, length: int) -> KVCache:
    """A fresh cache holding only the first `length` positions (full-attention layers only)."""
    out = snapshot(cache)
    for layer in range(len(out.k)):
        assert out.rec[layer] is None or length == out.seen[layer], "can't cut a recurrent (DeltaNet) state"
        if out.k[layer] is not None:
            assert out.windows[layer] == 0 or length == out.seen[layer], "can't cut a rolling buffer"
            out.k[layer] = out.k[layer][:, :, :length]
            out.v[layer] = out.v[layer][:, :, :length]
        if out.index_k[layer] is not None:
            out.index_k[layer] = out.index_k[layer][:, :, :length]
        out.seen[layer] = length
    return out


class PrefixCache:
    """LRU store of prompt KV caches for one model. Thread-safe (the server runs requests in threads)."""

    def __init__(self, model: GPT, max_entries: int = 8, min_reuse: int = 1):
        self.model, self.max_entries, self.min_reuse = model, max_entries, min_reuse
        self.entries: OrderedDict[tuple[int, ...], KVCache] = OrderedDict()
        self.stats = PrefixCacheStats()
        self.lock = threading.Lock()
        self.local = threading.local()   # .last_reused: tokens reused by this thread's latest prefill
        self.rolling = (any(w > 0 for w in model.new_cache().windows)   # any sliding-window layer
                        or getattr(model.cfg, "deltanet_ratio", 0) > 0)  # or recurrent DeltaNet state?

    def lookup(self, ids: list[int]) -> tuple[KVCache, int]:
        """Return (cache, n): a cache already holding ids[:n]; the caller prefills ids[n:] on top."""
        best_key, best = None, 0
        with self.lock:
            self.stats.lookups += 1
            for key in self.entries:
                n = min(common_prefix_len(key, ids), len(ids) - 1)   # keep >= 1 token to prefill
                if self.rolling and n != len(key):                 # rolling buffers: whole entry or nothing
                    continue
                if n > best:
                    best_key, best = key, n
            if best_key is None or best < self.min_reuse:
                self.stats.prefilled_tokens += len(ids)
                return self.model.new_cache(), 0
            self.entries.move_to_end(best_key)
            cache = cut_cache(self.entries[best_key], best)
            self.stats.hits += 1
            self.stats.reused_tokens += best
            self.stats.prefilled_tokens += len(ids) - best
            return cache, best

    def insert(self, ids: list[int], cache: KVCache):
        """Remember the cache of a freshly prefilled prompt `ids` (call before decoding extends it)."""
        assert cache.length == len(ids), "cache must hold exactly the prompt"
        if cache.key_valid is not None or not ids:   # padded batches are not cached
            return
        key = tuple(ids)
        with self.lock:
            self.entries[key] = snapshot(cache)
            self.entries.move_to_end(key)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)

    def prefill(self, idx):
        """Prefill a (1, T) prompt, reusing and then updating the store. Returns (logits, cache, n_reused)."""
        assert idx.shape[0] == 1, "prefix caching is for batch-1 requests"
        ids = idx[0].tolist()
        cache, n = self.lookup(ids)
        logits, _ = self.model(idx[:, n:], cache=cache)
        self.insert(ids, cache)
        self.local.last_reused = n
        return logits, cache, n

    def clear(self):
        with self.lock:
            self.entries.clear()

    def cached_tokens(self) -> int:
        return sum(len(k) for k in self.entries)
