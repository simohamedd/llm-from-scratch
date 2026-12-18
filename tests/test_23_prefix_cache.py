import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import tiny_model, tiny_tok  # noqa: E402,F401
from llm.config import ModelConfig  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.prefix_cache import PrefixCache, common_prefix_len, cut_cache, snapshot  # noqa: E402

VOCAB = 64
SYSTEM = [1, 7, 7, 3, 9, 12, 30, 31, 32, 5, 5, 8]          # shared "system prompt"
PROMPTS = [SYSTEM + [40, 41], SYSTEM + [50, 2, 3, 4], SYSTEM + [40, 41, 42], SYSTEM[:6] + [60], [9, 9]]

CONFIGS = [
    {},
    {"sliding_window": 4, "global_every": 2},
    {"sliding_window": 3},
    {"attn_softcap": 20.0, "final_softcap": 15.0},
    {"qk_norm": True},
    {"mla_kv_rank": 16, "mla_rope_dim": 4},
    {"mla_kv_rank": 16, "mla_rope_dim": 4, "mla_q_rank": 12},
    {"n_experts": 4, "moe_top_k": 2, "moe_shared_experts": 1},
    {"rope_scaling": "yarn", "rope_factor": 2.0},
]


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    base = dict(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, context_length=32)
    return GPT(ModelConfig(**{**base, **kw})).double().eval()


def _gen(model, p, n=8, **kw):
    return list(stream(model, torch.tensor([p]), n, temperature=0, repetition_penalty=1.0, **kw))


def test_common_prefix_len():
    assert common_prefix_len((1, 2, 3), [1, 2, 4]) == 2
    assert common_prefix_len((), [1]) == 0
    assert common_prefix_len((1, 2), [1, 2, 3]) == 2


@pytest.mark.parametrize("kw", CONFIGS)
def test_cached_prefill_logits_match_full_prefill(kw):
    model = _model(**kw)
    pc = PrefixCache(model)
    for p in PROMPTS:
        x = torch.tensor([p])
        ref, _ = model(x, cache=model.new_cache())
        logits, cache, n = pc.prefill(x)
        assert cache.length == len(p)
        # MLA may switch between its naive and absorbed (eval) paths: equal up to float64 rounding
        torch.testing.assert_close(logits, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kw", CONFIGS)
def test_generation_with_prefix_cache_is_identical(kw):
    model = _model(**kw)
    pc = PrefixCache(model)
    for p in PROMPTS + PROMPTS:   # second pass: every prompt hits an exact earlier entry
        assert _gen(model, p, prefix_cache=pc) == _gen(model, p)
    assert pc.stats.hits > 0


def test_reuse_counts_and_at_least_one_token_prefilled():
    model = _model()
    pc = PrefixCache(model)
    _, _, n = pc.prefill(torch.tensor([PROMPTS[0]]))
    assert n == 0                                            # cold start
    _, _, n = pc.prefill(torch.tensor([PROMPTS[1]]))
    assert n == len(SYSTEM)                                  # shared system prompt reused
    _, _, n = pc.prefill(torch.tensor([PROMPTS[0]]))
    assert n == len(PROMPTS[0]) - 1                          # same prompt: all but the last token
    _, _, n = pc.prefill(torch.tensor([PROMPTS[2]]))
    assert n == len(PROMPTS[0])                              # extends an earlier prompt
    st = pc.stats
    assert st.lookups == 4 and st.hits == 3
    assert st.reused_tokens + st.prefilled_tokens == sum(len(PROMPTS[i]) for i in (0, 1, 0, 2))
    assert 0 < st.hit_rate < 1


def test_sliding_window_only_reuses_whole_entries():
    model = _model(sliding_window=3)                         # every layer is a rolling buffer
    pc = PrefixCache(model)
    pc.prefill(torch.tensor([PROMPTS[0]]))
    _, _, n = pc.prefill(torch.tensor([PROMPTS[1]]))         # partial overlap: can't cut a rolling buffer
    assert n == 0
    _, _, n = pc.prefill(torch.tensor([PROMPTS[2]]))         # PROMPTS[0] is a whole prefix of it
    assert n == len(PROMPTS[0])
    with pytest.raises(AssertionError):
        cut_cache(pc.entries[tuple(PROMPTS[2])], 3)


def test_stored_entry_is_not_corrupted_by_decoding():
    model = _model()
    pc = PrefixCache(model)
    p = PROMPTS[0]
    _gen(model, p, n=10, prefix_cache=pc)                    # decoding extends its own cache
    entry = pc.entries[tuple(p)]
    assert entry.length == len(p) and all(k.shape[2] == len(p) for k in entry.k)
    ref = model.new_cache()
    model(torch.tensor([p]), cache=ref)
    for a, b in zip(entry.k + entry.v, ref.k + ref.v):
        torch.testing.assert_close(a, b)


def test_snapshot_shares_tensors_but_not_lists():
    model = _model()
    cache = model.new_cache()
    model(torch.tensor([[1, 2, 3]]), cache=cache)
    snap = snapshot(cache)
    assert snap.k[0] is cache.k[0] and snap.k is not cache.k
    model(torch.tensor([[4]]), cache=cache)
    assert snap.length == 3 and snap.k[0].shape[2] == 3 and cache.length == 4


def test_lru_eviction():
    model = _model()
    pc = PrefixCache(model, max_entries=2)
    for p in ([1, 2, 3], [4, 5, 6], [1, 2, 3, 7]):          # third hits the first -> it becomes most recent
        pc.prefill(torch.tensor([p]))
    assert list(pc.entries) == [(1, 2, 3), (1, 2, 3, 7)]
    assert pc.cached_tokens() == 7
    pc.clear()
    assert not pc.entries


def test_min_reuse_threshold():
    model = _model()
    pc = PrefixCache(model, min_reuse=4)
    pc.prefill(torch.tensor([[1, 2, 3, 9]]))
    assert pc.prefill(torch.tensor([[1, 2, 3, 8]]))[2] == 0  # 3 shared tokens < 4: not worth it
    assert pc.prefill(torch.tensor([[1, 2, 3, 9, 8]]))[2] == 4


def test_sampled_generation_same_with_seed():
    model = _model()
    pc = PrefixCache(model)
    _gen(model, PROMPTS[0], prefix_cache=pc)
    torch.manual_seed(3)
    a = list(stream(model, torch.tensor([PROMPTS[1]]), 10, temperature=1.0, prefix_cache=pc))
    torch.manual_seed(3)
    b = list(stream(model, torch.tensor([PROMPTS[1]]), 10, temperature=1.0))
    assert a == b


def test_thread_safety():
    model = _model()
    pc = PrefixCache(model, max_entries=4)
    expected = {i: _gen(model, SYSTEM + [i + 20], 4) for i in range(6)}
    out, errors = {}, []

    def work(i):
        try:
            out[i] = _gen(model, SYSTEM + [i + 20], 4, prefix_cache=pc)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and out == expected and len(pc.entries) == 4


def test_server_prefix_cache_reports_cached_tokens():
    from fastapi.testclient import TestClient

    from llm.serve import build_app
    t = tiny_tok()
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=t.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                            context_length=128))   # long enough that the prompt isn't truncated
    system = {"role": "system", "content": "You are a quick brown fox. Always answer about the lazy dog."}
    off = TestClient(build_app(model, t))
    on = TestClient(build_app(model, t, prefix_cache=4))
    body = lambda q: {"messages": [system, {"role": "user", "content": q}], "max_tokens": 6, "temperature": 0}  # noqa: E731
    r1 = on.post("/v1/chat/completions", json=body("hi")).json()
    r2 = on.post("/v1/chat/completions", json=body("hello there")).json()
    assert r1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 10
    ref = off.post("/v1/chat/completions", json=body("hello there")).json()
    assert ref["choices"][0]["message"] == r2["choices"][0]["message"]
    assert "prompt_tokens_details" not in ref["usage"] and "prefix_cache" not in off.get("/health").json()
    h = on.get("/health").json()["prefix_cache"]
    assert h["lookups"] == 2 and h["hits"] == 1 and h["entries"] == 2
    r = on.post("/v1/chat/completions", json={**body("hi"), "stream": True})
    assert r.text.strip().endswith("data: [DONE]")
