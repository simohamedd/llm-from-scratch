"""DSA without a dense warm-up: exploration keys and an all-keys KL target (docs/advanced/dsa-explore.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.sparse_attention import explore_mask, indexer_kl, indexers, set_sparse, topk_mask  # noqa: E402


def dsa_model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def same_weights(a, b):
    b.load_state_dict(a.state_dict())
    return b


def test_defaults_round_trip_and_refusals():
    cfg = dsa_model(dsa_topk=4).cfg
    assert cfg.dsa_explore == 0 and cfg.dsa_kl_target == "selected"
    ix = indexers(dsa_model(dsa_topk=4, dsa_explore=3, dsa_kl_target="all"))[0]
    assert ix.explore == 3 and ix.kl_all
    c = dsa_model(dsa_topk=4, dsa_explore=2, dsa_kl_target="all").cfg
    assert ModelConfig(**c.to_dict()) == c
    with pytest.raises(ValueError):
        dsa_model(dsa_topk=4, dsa_kl_target="dense")
    with pytest.raises(ValueError):
        dsa_model(dsa_topk=4, dsa_explore=-1)


def test_explore_mask_adds_n_new_causal_keys_per_query():
    T, k, n = 12, 3, 2
    allowed = torch.ones(T, T, dtype=torch.bool).tril()[None].expand(2, T, T)
    sel = topk_mask(torch.randn(2, T, T), allowed, k)
    g = torch.Generator().manual_seed(0)
    out = explore_mask(sel, allowed, n, generator=g)
    assert (out & sel).equal(sel) and not (out & ~allowed).any()          # keeps the top-k, stays causal
    n_allowed = allowed.sum(-1)
    expected = torch.clamp(n_allowed, max=k) + torch.clamp(n_allowed - k, min=0, max=n)
    assert out.sum(-1).equal(expected)                                     # exactly n extra where there is room
    other = explore_mask(sel, allowed, n, generator=torch.Generator().manual_seed(1))
    assert not other.equal(out)                                            # random, not a fixed pattern
    assert explore_mask(sel, allowed, 0).equal(sel)


def test_exploration_is_training_only_and_full_exploration_is_dense():
    x, y = torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))
    plain = dsa_model(dsa_topk=3)
    explore = same_weights(plain, dsa_model(dsa_topk=3, dsa_explore=4))
    full = same_weights(plain, dsa_model(dsa_topk=3, dsa_explore=16))     # explores every key there is
    dense = set_sparse(same_weights(plain, dsa_model(dsa_topk=3)), False)
    with torch.no_grad():
        for m in (plain, explore, full):
            m.eval()
        ref, _ = plain(x, all_logits=True)
        torch.testing.assert_close(explore(x, all_logits=True)[0], ref)   # eval / generation: plain top-k
        torch.testing.assert_close(full(x, all_logits=True)[0], ref)
        for m in (plain, explore, full, dense):
            m.train()
        lm = {name: m(x, y)[1] for name, m in [("plain", plain), ("explore", explore), ("full", full),
                                                ("dense", dense)]}
    assert not torch.isclose(lm["explore"], lm["plain"])                  # training reads extra keys
    # exploring every free key = dense attention, and its KL target is the dense one
    torch.testing.assert_close(lm["full"], lm["dense"])


def test_explored_keys_and_kl_all_teach_the_indexer_about_unpicked_keys():
    torch.manual_seed(0)
    T = 8
    q, k = torch.randn(1, 2, T, 4), torch.randn(1, 2, T, 4)
    allowed = torch.ones(T, T, dtype=torch.bool).tril()[None]
    scores = torch.randn(1, T, T, requires_grad=True)
    sel = topk_mask(scores.detach(), allowed, 2)
    unpicked = allowed & ~sel

    def grad_on(target):
        scores.grad = None
        indexer_kl(q, k, scores, target).backward()
        return scores.grad

    assert grad_on(sel)[unpicked].abs().max() == 0                       # DeepSeek's loss: blind to unpicked keys
    assert grad_on(allowed)[unpicked].abs().min() > 0                    # all-keys target sees every one of them
    explored = explore_mask(sel, allowed, 1, generator=torch.Generator().manual_seed(0))
    new = explored & ~sel
    assert new.any() and (grad_on(explored)[new].abs() > 0).all()        # explored keys enter the target


def test_kl_all_keeps_sparse_attention_but_distils_dense():
    x, y = torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))
    plain = dsa_model(dsa_topk=3).train()
    kl_all = same_weights(plain, dsa_model(dsa_topk=3, dsa_kl_target="all")).train()
    dense = set_sparse(same_weights(plain, dsa_model(dsa_topk=3)), False).train()
    # the attention is still sparse: same logits as plain DSA, not as the dense model
    torch.testing.assert_close(kl_all(x, all_logits=True)[0], plain(x, all_logits=True)[0])
    assert not torch.allclose(kl_all(x, all_logits=True)[0], dense(x, all_logits=True)[0])
    plain(x, y), kl_all(x, y), dense(x, y)
    # layer 0 sees the same input in all three, so its KL target is exactly the dense warm-up's
    l0 = lambda m: indexers(m)[0].loss  # noqa: E731
    torch.testing.assert_close(l0(kl_all), l0(dense))
    assert not torch.isclose(l0(kl_all), l0(plain))


def test_variant_names():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_variant("dsa16-explore4") == {"dsa_topk": 16, "_warm": 0, "dsa_explore": 4}
    assert mod.parse_variant("dsa16-klall") == {"dsa_topk": 16, "_warm": 0, "dsa_kl_target": "all"}
    assert mod.parse_variant("dsa8-warm100-explore2-klall") == {"dsa_topk": 8, "_warm": 100, "dsa_explore": 2,
                                                                 "dsa_kl_target": "all"}
    assert mod.parse_variant("dsa16") == {"dsa_topk": 16, "_warm": 0}
