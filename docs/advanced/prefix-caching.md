# Advanced — Prefix caching for repeated system prompts

Code: [`llm/prefix_cache.py`](../../llm/prefix_cache.py) · server flag: `python -m llm.serve --prefix-cache 8` ·
benchmark: [`scripts/bench_prefix_cache.py`](../../scripts/bench_prefix_cache.py) ·
tests: [`tests/test_23_prefix_cache.py`](../../tests/test_23_prefix_cache.py)

## The idea

A chat server keeps receiving the same tokens. Every request of a conversation re-sends the whole history,
and thousands of users share one system prompt. Prefilling those tokens again is wasted work, because the
key/value vectors at position *i* depend only on tokens `0..i`:

```
request 1:  <|bos|><|user|>You are the Chorus of an old play ...  Who are you?<|assistant|>
request 2:  <|bos|><|user|>You are the Chorus of an old play ...  What news?<|assistant|>
            \___________ longest common prefix: L tokens __________/
```

If two prompts share their first `L` tokens, they share the first `L` entries of every layer's KV cache
*exactly*. So keep the caches of recent prompts, and for a new prompt reuse the longest matching prefix and
prefill only the rest. This is vLLM's *automatic prefix caching*, SGLang's *RadixAttention*, and the reason the
OpenAI / Anthropic / Gemini APIs bill "cached input tokens" at a discount.

## How it works

`PrefixCache(model, max_entries=8)` is an LRU dictionary `prompt token ids → KV-cache snapshot`.

1. **Lookup.** Compare the new prompt token-by-token with every entry; take the longest common prefix `L`,
   capped at `len(prompt) - 1` because at least one token must still go through the model to produce the logits
   for the first sampled token.
2. **Cut.** Copy the entry and slice every layer's K/V to `[:L]` (`cut_cache`).
3. **Prefill the suffix.** `model(prompt[L:], cache=cache)` — the same "prefill on top of an existing cache"
   path that speculative decoding's verification uses (RoPE positions start at `cache.length`, the attention mask
   is the offset causal mask).
4. **Insert.** Store a snapshot of the cache right after prefill, *before* decoding extends it.

Two details make this cheap and correct:

* **Snapshots share tensors.** `KVCache.update` never writes into a stored tensor; it concatenates and *reassigns*
  the per-layer entry. So a snapshot only copies the lists (`k`, `v`, `seen`) — no K/V memory is duplicated, and a
  generation that keeps growing its own cache can't corrupt the stored entry (tested).
* **Match on token ids, not strings.** BPE may merge characters across the boundary between the system prompt and
  the user message; comparing ids means whatever tokens match, match — no special boundary handling.

**Sliding-window layers** keep a rolling buffer of only their last `w − 1` keys, so the positions a *shorter*
prefix would need may already have been dropped. A model with any sliding-window layer therefore reuses an entry
only when the *whole* entry is a prefix of the new prompt (multi-turn chat, where each request extends the last,
still hits; two different questions after the same system prompt do not).

Usage:

```python
from llm.prefix_cache import PrefixCache
from llm.generate import stream

pc = PrefixCache(model, max_entries=8)
for prompt_ids in requests:
    out = list(stream(model, torch.tensor([prompt_ids]), 100, prefix_cache=pc))
print(pc.stats.hit_rate)        # fraction of prompt tokens served from the cache
```

In the server (`build_app(model, tok, prefix_cache=8)` / `--prefix-cache 8`) every response's `usage` gets the
OpenAI-style `prompt_tokens_details.cached_tokens`, and `/health` reports entries, hits and the token hit rate.
The store is guarded by a lock because FastAPI runs sync endpoints in a thread pool. Default is `0` = off, so the
server behaves exactly as before.

## Run it

```bash
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/train.py --preset nano --steps 400
python scripts/bench_prefix_cache.py --ckpt checkpoints/best.pt --system-tokens 80
python -m llm.serve --prefix-cache 8        # then curl /health after a few requests
```

## Measured result

Tiny Shakespeare, vocab 512, CPU (2 threads), greedy, 16 new tokens per request, fastest of 3 runs.
Workloads: 16 requests = one system prompt + 16 different short questions; and one multi-turn chat that re-sends
its whole history every turn (answers generated for real). nano = 400 steps (val 2.848); micro = the best
checkpoint (step 200, val 2.888) of a 400-step run that hit the session's time limit.

| model (ctx) | workload | prompt tokens prefilled (off → on) | saved | mean TTFT (off → on) | end-to-end | same text |
|---|---|---|---|---|---|---|
| nano 0.8 M (128) | shared system prompt, 88–94 tok | 1440 → 204 | 85.8 % | 3.43 → 2.29 ms (**1.50×**) | 1.05× | 16/16 |
| nano 0.8 M (128) | multi-turn, 4 turns, 33–110 tok | 283 → 110 | 61.1 % | 3.04 → 2.18 ms (1.40×) | 1.04× | 4/4 |
| micro 4.6 M (256) | shared system prompt, 208–214 tok | 3360 → 324 | 90.4 % | 18.77 → 5.75 ms (**3.26×**) | 1.27× | 16/16 |
| micro 4.6 M (256) | multi-turn, 7 turns, 71–224 tok | 1029 → 224 | 78.2 % | 13.31 → 6.50 ms (2.05×) | 1.24× | 7/7 |

What this says honestly:

* The token savings are the real, scale-free number: 78–90 % of prompt tokens never reach the model.
* Time-to-first-token improves 1.4–3.3×, more for the bigger model and longer prompts — prefill cost grows with
  model size × prompt length, while the fixed per-call overhead (Python, one decode step, sampling) doesn't shrink.
  For nano that overhead dominates, so the gain is small.
* End-to-end only improves 1.04–1.27× here because 16 decode steps cost more than one prefill at this size. With
  long prompts and short answers (RAG, classification, agents re-sending tool transcripts) prefill dominates and the
  win approaches the token saving.
* Output is token-for-token identical (greedy), as it must be.

## Limits

* Batch-1 only (the `batch_stream` path does not use it).
* Prompts longer than the context window are left-truncated before lookup, which shifts the prefix: no reuse.
* Memory: each entry keeps its full KV cache alive; `max_entries` bounds it by count, not by bytes.
* Linear scan over entries — fine for 8, not for 10 000. Real servers use fixed-size hashed blocks (vLLM,
  16 tokens per block, so entries *share* memory) or a radix tree (SGLang).

## Exercises

1. Change eviction to a token budget (`max_tokens`) instead of an entry count.
2. Replace the linear scan with a trie over token ids and measure lookup time with 1 000 entries.
3. Implement block-level caching: split K/V into 16-token blocks keyed by `hash(prefix up to this block)`, so two
   entries with the same system prompt share the same block tensors.
4. Add `/v1/cache/warm` to the server that prefills a system prompt ahead of the first request.
5. Use prefix caching inside `batch_stream`: what goes wrong with left padding, and how would right-aligned
   prefixes fix it?

## Which real systems use it

* **vLLM** — automatic prefix caching (hashed 16-token KV blocks, LRU eviction), on by default since v1.
* **SGLang** — RadixAttention: a radix tree over token ids shares KV across requests.
* **llama.cpp server** — `cache_prompt` reuses the slot's KV cache for the matching prefix.
* **TensorRT-LLM**, **TGI** — KV-cache reuse / prefix caching.
* **APIs** — OpenAI prompt caching (automatic, ≥ 1024 tokens), Anthropic prompt caching (`cache_control`),
  Gemini context caching: cached input tokens are billed at a fraction of the normal price.
