import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_tok  # noqa: E402
from llm.batching import batch_stream  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.export import check_exportable  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.prefix_cache import cut_cache  # noqa: E402
from llm.sparse_attention import (LightningIndexer, indexer_kl, indexers, selection_recall,  # noqa: E402
                                  set_sparse, topk_mask)
from llm.speculative import truncate_cache  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def dsa_model(vocab=64, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def test_default_unchanged_same_trunk_and_refusals():
    base = dsa_model()
    assert base.cfg.dsa_topk == 0 and base.blocks[0].attn.indexer is None and indexers(base) == []
    m = dsa_model(dsa_topk=4, dsa_index_heads=2)
    ix = m.blocks[0].attn.indexer
    assert isinstance(ix, LightningIndexer) and len(indexers(m)) == 2
    d, hd = 32, 8
    per_layer = d * 2 * hd + d * hd + 2 * hd + d * 2                     # wq, shared wk, LayerNorm, head weights
    assert m.num_params() - base.num_params() == 2 * per_layer
    # indexers are built after the trunk: the trunk starts from exactly the dense model's weights
    sd, sd0 = m.state_dict(), base.state_dict()
    assert all(torch.equal(sd[k], sd0[k]) for k in sd0)
    for bad in (dict(sliding_window=8), dict(mla_kv_rank=16, mla_rope_dim=4), dict(grad_checkpoint=True)):
        with pytest.raises(NotImplementedError):
            dsa_model(dsa_topk=4, **bad)
    with pytest.raises(NotImplementedError):
        check_exportable(ModelConfig(dsa_topk=4))


def test_topk_mask_is_causal_exact_and_prefers_recent_on_ties():
    torch.manual_seed(0)
    T = 9
    causal = torch.ones(T, T, dtype=torch.bool).tril()[None].expand(2, T, T)
    scores = torch.randn(2, T, T)
    sel = topk_mask(scores, causal, 3)
    assert not (sel & ~causal).any()                                     # never a future key
    assert torch.equal(sel.sum(-1), torch.clamp(torch.arange(1, T + 1), max=3).expand(2, T))
    for b in range(2):
        for t in range(T):
            top = set(scores[b, t, :t + 1].topk(min(3, t + 1)).indices.tolist())
            assert set(sel[b, t].nonzero().flatten().tolist()) == top
    # ties (e.g. ReLU zeros everywhere) go to the most recent keys: a sliding window
    tie = topk_mask(torch.zeros(1, T, T), causal[:1], 3)
    window = causal[:1] & (torch.arange(T)[:, None] - torch.arange(T)[None] < 3)
    assert torch.equal(tie, window)
    assert torch.equal(topk_mask(scores, causal, T), causal)              # k >= S: dense


def test_indexer_score_formula_by_hand():
    cfg = ModelConfig(d_model=32, n_heads=4, n_kv_heads=2, dsa_topk=4, dsa_index_heads=3)
    torch.manual_seed(0)
    ix = LightningIndexer(cfg, 0)
    x = torch.randn(2, 5, 32)
    cos, sin = torch.ones(5, 4), torch.zeros(5, 4)                       # RoPE = identity
    I = ix(x, cos, sin)
    q = ix.wq(x).view(2, 5, 3, 8)
    k = ix.k_norm(ix.wk(x))
    w = ix.w(x)
    ref = torch.zeros(2, 5, 5)
    for b in range(2):
        for t in range(5):
            for s in range(5):
                ref[b, t, s] = sum(w[b, t, j] / math.sqrt(3) * F.relu(q[b, t, j] @ k[b, s]) / math.sqrt(8)
                                   for j in range(3))
    torch.testing.assert_close(I, ref, atol=1e-5, rtol=1e-5)


def test_k_at_least_context_is_exactly_dense():
    base, m = dsa_model().eval(), dsa_model(dsa_topk=32).eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        torch.testing.assert_close(m(x, all_logits=True)[0], base(x, all_logits=True)[0], atol=1e-5, rtol=1e-5)
        small = dsa_model(dsa_topk=2).eval()
        assert not torch.allclose(small(x, all_logits=True)[0], base(x, all_logits=True)[0], atol=1e-3)
        set_sparse(small, False)                                          # dense warm-up mode = dense model
        torch.testing.assert_close(small(x, all_logits=True)[0], base(x, all_logits=True)[0], atol=1e-5, rtol=1e-5)


def test_sparse_equals_attention_over_the_selected_keys_only():
    """The layer's output = softmax over the selected keys alone (reference written out by hand)."""
    m = dsa_model(dsa_topk=3).eval()
    a = m.blocks[0].attn
    x = torch.randn(1, 10, 32)
    cos, sin = m.rope_cos[:10], m.rope_sin[:10]
    with torch.no_grad():
        y = a(x, cos, sin)
        from llm.model import apply_rope
        q = apply_rope(a.wq(x).view(1, 10, 4, 8).transpose(1, 2), cos, sin)
        k = apply_rope(a.wk(x).view(1, 10, 2, 8).transpose(1, 2), cos, sin).repeat_interleave(2, 1)
        v = a.wv(x).view(1, 10, 2, 8).transpose(1, 2).repeat_interleave(2, 1)
        sel = topk_mask(a.indexer(x, cos, sin), torch.ones(10, 10, dtype=torch.bool).tril()[None], 3)
        out = torch.zeros(1, 4, 10, 8)
        for t in range(10):
            keys = sel[0, t].nonzero().flatten()
            p = F.softmax(torch.einsum("hd,hsd->hs", q[0, :, t], k[0, :, keys]) / math.sqrt(8), -1)  # (H, |S_t|)
            out[0, :, t] = torch.einsum("hs,hsd->hd", p, v[0, :, keys])
        ref = a.wo(out.transpose(1, 2).reshape(1, 10, 32))
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [{}, {"attn_softcap": 20.0}, {"attn_sinks": True}, {"attn_gate": "headwise"}])
def test_cached_decoding_gathers_k_keys_and_matches_full_forward(kw):
    m = dsa_model(dsa_topk=4, **kw).eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = m.new_cache()
        m(x[:, :6], cache=cache)
        steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(6, 20)], 1)
    torch.testing.assert_close(steps, full[:, 6:20], atol=1e-4, rtol=1e-4)
    assert cache.index_k[0].shape == (2, 1, 20, 8)                       # one d-vector per token, all heads
    # rolling back (speculative decoding) and cutting (prefix cache) also trim the indexer keys
    assert cut_cache(cache, 7).index_k[0].shape[2] == 7
    truncate_cache(cache, 9)
    assert cache.index_k[1].shape[2] == 9


def test_padded_batch_equals_single_rows():
    m = dsa_model(dsa_topk=3).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    batched = list(batch_stream(m, prompts, max_new_tokens=6, temperature=0))
    for b, p in enumerate(prompts):
        single = [r[0] for r in batch_stream(m, [p], max_new_tokens=6, temperature=0)]
        assert [r[b] for r in batched] == single


def test_indexer_kl_is_zero_when_indexer_matches_attention():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    sel = torch.ones(6, 6, dtype=torch.bool).tril()[None]
    p = F.softmax((q @ k.transpose(-2, -1) / 2).masked_fill(~sel[:, None], float("-inf")), -1).sum(1) / 2
    perfect = p.clamp_min(1e-30).log()                                    # log of the target itself
    assert indexer_kl(q, k, perfect, sel).abs() < 1e-5
    assert indexer_kl(q, k, torch.randn(1, 6, 6), sel) > 0.01


def test_training_only_the_indexer_learns_from_the_kl_loss(tmp_path):
    tok = tiny_tok()
    ds = TokenDataset(torch.tensor(tok.encode(TEXT * 3)), context_length=16)
    m = dsa_model(vocab=tok.vocab_size, dsa_topk=4)
    x, y = ds.batch("val", 4)
    m.train()
    m(x, y)                                                              # populate the KL losses
    kl = torch.stack([ix.loss for ix in indexers(m)]).mean()
    m.zero_grad()
    kl.backward()                                                        # the KL alone touches only indexers
    for name, p in m.named_parameters():
        got = p.grad is not None and p.grad.abs().sum() > 0
        if ".indexer." not in name:
            assert not got, name                                          # trunk untouched by L_I
        elif name.endswith(("wq.weight", "wk.weight", "w.weight")):
            assert got, name
    m.zero_grad()
    _, lm = dsa_model(vocab=tok.vocab_size, dsa_topk=4).eval()(x, y)
    m.eval()
    with torch.no_grad():
        before = selection_recall(m, x)
    tc = TrainConfig(max_steps=40, batch_size=4, lr=3e-3, eval_every=10**9, warmup_steps=3, out_dir=str(tmp_path),
                     dsa_dense_steps=10)
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    assert all(ix.sparse for ix in indexers(m))                           # switched to sparse after warm-up
    assert m.last_index_loss is not None
    m.eval()
    with torch.no_grad():
        _, loss1 = m(x, y)
        after = selection_recall(m, x)
    assert loss1 < lm - 0.5
    assert set(after) == {"indexer", "recent", "random"} and len(after["indexer"]) == 2
    assert all(0 <= r <= 1 for v in after.values() for r in v)
    assert sum(after["indexer"]) > sum(before["indexer"])                 # the indexer learned where attention looks
    # a checkpoint round-trip through the config dict rebuilds the indexers
    m2 = GPT(ModelConfig(**m.cfg.to_dict()))
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(m2(x, y)[1], loss1)
