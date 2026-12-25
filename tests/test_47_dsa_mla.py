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
from llm.gated_attention import attention_probs  # noqa: E402
from llm.mla import MLAttention  # noqa: E402
from llm.model import GPT, apply_rope  # noqa: E402
from llm.prefix_cache import cut_cache  # noqa: E402
from llm.recall import stored_pair_probe  # noqa: E402
from llm.sparse_attention import (LightningIndexer, indexer_kl, indexers, partial_rope,  # noqa: E402
                                  selection_recall, set_sparse, topk_mask)
from llm.speculative import truncate_cache  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

MLA = dict(mla_kv_rank=16, mla_rope_dim=4)


def mla_model(vocab=64, **kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **MLA, **kw))


def test_indexer_on_every_mla_layer_same_trunk_and_partial_rope():
    base, m = mla_model(), mla_model(dsa_topk=4, dsa_index_heads=2)
    assert all(isinstance(b.attn, MLAttention) and isinstance(b.attn.indexer, LightningIndexer) for b in m.blocks)
    assert base.blocks[0].attn.indexer is None and len(indexers(m)) == 2
    sd, sd0 = m.state_dict(), base.state_dict()
    assert all(torch.equal(sd[k], sd0[k]) for k in sd0)                 # trunk = plain MLA model's weights
    with pytest.raises(ValueError):                                     # indexer dims must cover the RoPE dims
        GPT(ModelConfig(d_model=32, n_heads=4, mla_kv_rank=16, mla_rope_dim=16, dsa_topk=4))
    # partial RoPE: only the first 2 * cos.shape[-1] dims rotate, the rest pass through unchanged
    x = torch.randn(1, 2, 5, 8)
    cos, sin = m.rope_cos[:5], m.rope_sin[:5]                           # MLA tables: rope_dim 4 -> (5, 2)
    y = partial_rope(x, cos, sin)
    torch.testing.assert_close(y[..., :4], apply_rope(x[..., :4], cos, sin))
    assert torch.equal(y[..., 4:], x[..., 4:])
    full_cos, full_sin = torch.randn(5, 4), torch.randn(5, 4)
    torch.testing.assert_close(partial_rope(x, full_cos, full_sin), apply_rope(x, full_cos, full_sin))


def test_k_at_least_context_and_dense_warmup_equal_plain_mla():
    base = mla_model().eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        ref = base(x, all_logits=True)[0]
        torch.testing.assert_close(mla_model(dsa_topk=32).eval()(x, all_logits=True)[0], ref, atol=1e-5, rtol=1e-5)
        small = mla_model(dsa_topk=2).eval()
        assert not torch.allclose(small(x, all_logits=True)[0], ref, atol=1e-3)
        set_sparse(small, False)
        torch.testing.assert_close(small(x, all_logits=True)[0], ref, atol=1e-5, rtol=1e-5)


def test_layer_equals_latent_attention_over_selected_latents_by_hand():
    m = mla_model(dsa_topk=3).eval()
    a = m.blocks[0].attn
    x = torch.randn(1, 10, 32)
    cos, sin = m.rope_cos[:10], m.rope_sin[:10]
    with torch.no_grad():
        y = a(x, cos, sin)
        logits = a.dense_logits(x, cos, sin)                            # (1, H, T, T) latent-space logits
        c = a.kv_norm(a.w_dkv(x)[..., :16])                             # (1, T, d_c)
        w = a.w_ukv.weight.view(4, 16, 16)
        sel = topk_mask(a.indexer(x, cos, sin), torch.ones(10, 10, dtype=torch.bool).tril()[None], 3)
        out = torch.zeros(1, 4, 10, 8)
        for t in range(10):
            keys = sel[0, t].nonzero().flatten()
            p = F.softmax(logits[0, :, t, keys], -1)                    # (H, |S_t|)
            o_lat = p @ c[0, keys]                                      # (H, d_c): weighted sum of latents
            out[0, :, t] = torch.einsum("hc,hdc->hd", o_lat, w[:, 8:])
        ref = a.wo(out.transpose(1, 2).reshape(1, 10, 32))
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kw", [{}, {"attn_softcap": 20.0}, {"mla_q_rank": 12}])
@pytest.mark.parametrize("merged", [False, True])
def test_decoding_gathers_k_latents_and_matches_full_forward(kw, merged):
    m = mla_model(dsa_topk=4, **kw).eval()
    x = torch.randint(0, 64, (2, 20))
    seen = []
    orig = MLAttention._latent_attention

    def spy(self, q_lat, q_rope, c_kv, k_rope, pad_mask=None):
        seen.append(c_kv.shape[2])
        return orig(self, q_lat, q_rope, c_kv, k_rope, pad_mask)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        if merged:
            m.merge_mla_weights()
        cache = m.new_cache()
        m(x[:, :6], cache=cache)
        MLAttention._latent_attention = spy
        try:
            steps = torch.cat([m(x[:, i:i + 1], cache=cache)[0] for i in range(6, 20)], 1)
        finally:
            MLAttention._latent_attention = orig
    torch.testing.assert_close(steps, full[:, 6:20], atol=1e-4, rtol=1e-4)
    assert seen and set(seen) == {4}                                     # absorbed attention read 4 latents, not 7..20
    assert cache.k[0].shape == (2, 1, 20, 16) and cache.index_k[0].shape == (2, 1, 20, 8)   # cache keeps them all
    assert cut_cache(cache, 7).index_k[0].shape[2] == 7 and cut_cache(cache, 7).k[0].shape[2] == 7
    truncate_cache(cache, 9)
    assert cache.index_k[1].shape[2] == 9


def test_padded_batch_equals_single_rows():
    m = mla_model(dsa_topk=3).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    batched = list(batch_stream(m, prompts, max_new_tokens=6, temperature=0))
    for b, p in enumerate(prompts):
        single = [r[0] for r in batch_stream(m, [p], max_new_tokens=6, temperature=0)]
        assert [r[b] for r in batched] == single


def test_latent_logits_match_naive_qk_and_kl_matches_indexer_kl():
    m = mla_model(dsa_topk=4).eval()
    a = m.blocks[1].attn
    x = torch.randn(2, 9, 32)
    cos, sin = m.rope_cos[:9], m.rope_sin[:9]
    with torch.no_grad():
        q = a.wq(x).view(2, 9, 4, 12).transpose(1, 2)
        q = torch.cat([q[..., :8], apply_rope(q[..., 8:], cos, sin)], -1)
        c, kr = a.w_dkv(x).split([16, 4], -1)
        kv = a.w_ukv(a.kv_norm(c)).view(2, 9, 4, 16).transpose(1, 2)
        k = torch.cat([kv[..., :8], apply_rope(kr.unsqueeze(1), cos, sin).expand(-1, 4, -1, -1)], -1)
        torch.testing.assert_close(a.dense_logits(x, cos, sin), q @ k.transpose(-2, -1) / math.sqrt(12),
                                   atol=1e-5, rtol=1e-5)
    # the training forward's KL = indexer_kl on the naive q, k over the selected keys
    m.train()
    a(x, cos, sin)
    with torch.no_grad():
        scores = a.indexer(x, cos, sin)
        sel = topk_mask(scores, torch.ones(9, 9, dtype=torch.bool).tril()[None].expand(2, 9, 9), 4)
        torch.testing.assert_close(a.indexer.loss, indexer_kl(q, k, scores, sel), atol=1e-5, rtol=1e-5)
    # attention_probs / selection_recall now see MLA layers too
    probs = attention_probs(m, torch.randint(0, 64, (2, 9)))
    assert len(probs) == 2 and torch.allclose(probs[0].sum(-1), torch.ones(2, 4, 9))


def test_training_mla_dsa_only_indexer_learns_from_kl_and_explores(tmp_path):
    tok = tiny_tok()
    ds = TokenDataset(torch.tensor(tok.encode(TEXT * 3)), context_length=16)
    m = mla_model(vocab=tok.vocab_size, dsa_topk=4, dsa_explore=4)
    x, y = ds.batch("val", 4)
    m.train()
    m(x, y)
    kl = torch.stack([ix.loss for ix in indexers(m)]).mean()
    m.zero_grad()
    kl.backward()
    for name, p in m.named_parameters():
        got = p.grad is not None and p.grad.abs().sum() > 0
        if ".indexer." not in name:
            assert not got, name                                          # the MLA trunk is untouched by L_I
        elif name.endswith(("wq.weight", "wk.weight", "w.weight")):
            assert got, name
    m.zero_grad()
    with torch.no_grad():
        _, lm0 = m.eval()(x, y)
        before = selection_recall(m, x)["indexer"]
    tc = TrainConfig(max_steps=40, batch_size=4, lr=3e-3, eval_every=10**9, warmup_steps=3, out_dir=str(tmp_path),
                     dsa_explore_anneal=20)
    train(m, ds, tc, device="cpu", log=lambda *_: None)
    assert all(ix.explore == 0 for ix in indexers(m))                   # exploration annealed away
    m.eval()
    with torch.no_grad():
        _, lm1 = m(x, y)
        after = selection_recall(m, x)["indexer"]
    assert lm1 < lm0 - 0.5 and sum(after) > sum(before)
    probe = stored_pair_probe(m, 32, 4, n_batches=1, batch_size=4, n_keys=8, n_values=8)
    assert set(probe) == {"hit", "dense_mass", "kept_mass"} and len(probe["hit"]) == 2
