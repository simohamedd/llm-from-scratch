"""Long-range recall with a fixed key budget: sliding window vs DeepSeek Sparse Attention (docs/advanced/dsa-recall.md)."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import mqar_batch, mqar_vocab_size, query_distances, recall_accuracy, recall_by_distance  # noqa: E402

TASK = dict(n_keys=8, n_values=8, n_noise=4)


def load_script():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=mqar_vocab_size(**TASK), d_model=32, n_layers=2, n_heads=2, n_kv_heads=1,
                           context_length=64, **kw)).eval()


def test_query_distances_point_at_the_stored_key():
    g = torch.Generator().manual_seed(0)
    x, y = mqar_batch(8, 48, n_pairs=5, generator=g, **TASK)
    d = query_distances(x, y, 5)
    assert torch.equal(d >= 0, y != -100) and (d[d < 0] == -1).all()
    for b, t in (y != -100).nonzero().tolist():
        src = t - d[b, t].item()
        assert 0 <= src < 10 and src % 2 == 0                         # a key slot among the stored pairs
        assert x[b, src] == x[b, t] and x[b, src + 1] == y[b, t]       # same key, and its value is the target


def test_recall_by_distance_buckets_add_up_to_recall_accuracy():
    m = model()
    by = recall_by_distance(m, 48, 5, (8, 16, 32), n_batches=2, batch_size=8, **TASK)
    assert list(by) == ["<8", "8-15", "16-31", ">=32"]
    acc = recall_accuracy(m, 48, 5, n_batches=2, batch_size=8, **TASK)
    n = sum(c for _, c in by.values())
    assert n == 2 * 8 * 5                                              # every query lands in exactly one bucket
    mean = sum(a * c for a, c in by.values() if c > 0) / n
    assert math.isclose(mean, acc, abs_tol=1e-6)
    assert all(math.isnan(a) for a, c in by.values() if c == 0)
    # bucket edges are inclusive on the left: a distance of exactly 8 goes to "8-15"
    edges = torch.tensor([8, 16, 32])
    assert torch.bucketize(torch.tensor([7, 8, 15, 16, 32]), edges, right=True).tolist() == [0, 1, 1, 2, 3]


def _far_change(m, t, far):
    """Max change of the logits at position t when every token before position `far` is replaced."""
    torch.manual_seed(1)
    x = torch.randint(mqar_vocab_size(**TASK), (1, 64))
    x2 = x.clone()
    x2[0, :far] = (x[0, :far] + 1) % mqar_vocab_size(**TASK)
    with torch.no_grad():
        return (m(x, all_logits=True)[0][0, t] - m(x2, all_logits=True)[0][0, t]).abs().max().item()


def test_window_is_blind_far_back_but_topk_is_not():
    """Same key budget (4 keys per query), very different reach.

    A 2-layer window-4 model sees at most 2·(4−1) = 6 tokens back from position 60; a key written at position
    < 54 cannot change its output at all, which is why it fails MQAR once the pairs are further away. DSA with
    the same k reads whichever 4 keys its indexer scores highest, at any distance.
    """
    assert _far_change(model(sliding_window=4), 60, 54) == 0.0
    assert _far_change(model(sliding_window=4), 60, 55) > 0.0      # ... while position 54 is within reach
    assert _far_change(model(dsa_topk=4, dsa_index_heads=2), 60, 54) > 1e-4


def test_parse_variant_names():
    s = load_script()
    assert s.parse_variant("attention") == {"deltanet_ratio": 0, "deltanet_gate": "head", "_warm": 0}
    assert s.parse_variant("kda") == {"deltanet_ratio": 99, "deltanet_gate": "channel", "_warm": 0}
    assert s.parse_variant("window16") == {"sliding_window": 16, "_warm": 0}
    assert s.parse_variant("dsa16") == {"dsa_topk": 16, "_warm": 0}
    assert s.parse_variant("dsa16-warm300") == {"dsa_topk": 16, "_warm": 300}
    for bad in ("window", "dsa", "dsa16-warm", "dsax", "attn"):
        with pytest.raises(Exception):
            s.parse_variant(bad)
    # every parsed variant builds a model
    for kind in ("window16", "dsa16-warm300"):
        over = s.parse_variant(kind)
        over.pop("_warm")
        GPT(ModelConfig(vocab_size=20, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, context_length=32, **over))
