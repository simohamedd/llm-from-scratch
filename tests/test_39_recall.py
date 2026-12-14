import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import (MQARDataset, ensure_length, lm_loss_by_length, mqar_batch, mqar_vocab_size,  # noqa: E402
                        recall_accuracy)
from llm.trainer import TrainConfig, train  # noqa: E402

TASK = dict(n_keys=8, n_values=8, n_noise=4)
STEPS = 1400


def small_model(vocab, ratio=0, T=32):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab, d_model=32, n_layers=4, n_heads=2, n_kv_heads=1, context_length=T,
                           deltanet_ratio=ratio))


def test_mqar_layout_and_targets():
    g = torch.Generator().manual_seed(0)
    x, y = mqar_batch(16, 40, n_pairs=5, generator=g, **TASK)
    assert x.shape == y.shape == (16, 40) and x.max() < mqar_vocab_size(**TASK)
    for b in range(16):
        keys, vals = x[b, 0:10:2], x[b, 1:10:2]
        assert ((keys >= 4) & (keys < 12)).all() and ((vals >= 12) & (vals < 20)).all()
        assert len(set(keys.tolist())) == 5                          # distinct keys
        table = dict(zip(keys.tolist(), vals.tolist()))
        pos = (y[b] != -100).nonzero().flatten()
        assert len(pos) == 5 and (pos >= 10).all()                    # n_queries queries, all after the pairs
        for p in pos.tolist():
            assert table[x[b, p].item()] == y[b, p].item() == x[b, p + 1].item()   # the target is the stored value
        rest = torch.ones(40, dtype=torch.bool)
        rest[:10] = False
        rest[pos], rest[pos + 1] = False, False
        assert (x[b][rest] < 4).all()                                 # everything else is noise
    with pytest.raises(AssertionError):
        mqar_batch(1, 12, n_pairs=5, **TASK)                          # no room for the queries


def test_dataset_reproducible_and_split():
    a, b = MQARDataset(32, 4, seed=1, **TASK), MQARDataset(32, 4, seed=1, **TASK)
    xa, ya = a.batch("train", 4)
    xb, yb = b.batch("train", 4)
    assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert not torch.equal(a.batch("val", 4)[0], xa)
    assert a.vocab_size == 20


def test_accuracy_and_lengths_past_training():
    vocab = mqar_vocab_size(**TASK)
    for ratio in (0, 3):
        m = small_model(vocab, ratio).train()
        acc = recall_accuracy(m, 32, 4, n_batches=1, batch_size=4, **TASK)
        assert 0.0 <= acc <= 1.0 and m.training                       # mode restored
        # 4x the training length: the RoPE table grows instead of asserting
        acc_long = recall_accuracy(m, 160, 4, n_batches=1, batch_size=2, **TASK)
        assert 0.0 <= acc_long <= 1.0 and m.rope_cos.shape[0] >= 160
    ids = torch.randint(vocab, (500,))
    losses = lm_loss_by_length(small_model(vocab, 3), ids, [32, 96], n_windows=4, batch_size=2)
    assert set(losses) == {32, 96} and all(0 < v < 10 for v in losses.values())


def test_ensure_length_keeps_short_positions():
    m = small_model(20).eval()
    x = torch.randint(20, (1, 32))
    before = m(x, all_logits=True)[0]
    ensure_length(m, 300)
    assert m.rope_cos.shape[0] >= 300 and m.cfg.rope_scaling == ""
    assert torch.allclose(m(x, all_logits=True)[0], before, atol=1e-6)    # plain RoPE: same positions, same output


def test_oracle_lookup_scores_one():
    """An 'oracle' model that copies the value stored after the most recent earlier copy of the key scores 100 %."""
    class Oracle(torch.nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.vocab = vocab
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.rope_cos = torch.zeros(10**4, 1)
            self.cfg = ModelConfig()

        def forward(self, x, targets=None, all_logits=False):
            B, T = x.shape
            out = torch.zeros(B, T, self.vocab)
            for b in range(B):
                for t in range(T):
                    prev = (x[b, :t] == x[b, t]).nonzero().flatten()
                    nxt = x[b, prev[0] + 1] if len(prev) else 0
                    out[b, t, nxt] = 1.0
            return out, None

    assert recall_accuracy(Oracle(mqar_vocab_size(**TASK)), 40, 5, n_batches=1, batch_size=4, **TASK) == 1.0


def test_attention_learns_recall(tmp_path):
    """A 2-layer attention model learns 4-pair MQAR (an induction head) on CPU in a few hundred steps.

    Guessing among the 4 stored values scores ~0.25, so > 0.6 means real lookups.
    """
    task = dict(n_keys=8, n_values=8, n_noise=4)
    ds = MQARDataset(24, 4, seed=0, **task)
    torch.manual_seed(0)
    m = GPT(ModelConfig(vocab_size=ds.vocab_size, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, context_length=24))
    train(m, ds, TrainConfig(max_steps=STEPS, batch_size=32, lr=1e-3, min_lr_ratio=1.0, warmup_steps=20,
                             weight_decay=0.0, eval_every=10**9, eval_iters=1, out_dir=str(tmp_path)),
          device="cpu", log=lambda *a: None)
    assert recall_accuracy(m, 24, 4, n_batches=2, batch_size=64, **task) > 0.6
