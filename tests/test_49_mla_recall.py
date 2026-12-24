"""Why plain MLA does not learn MQAR: the previous-token probe and the MLA sweep variants
(docs/advanced/mla-recall.md)."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.config import ModelConfig  # noqa: E402
from llm.gated_attention import attention_probs  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import MQARDataset, ProbeLogger, mqar_batch, previous_token_mass  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

TASK = dict(n_keys=16, n_values=16, n_noise=4)
VOCAB = 4 + 16 + 16


def model(**kw):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                           context_length=32, **kw))


def script():
    spec = importlib.util.spec_from_file_location("recall_experiment", ROOT / "scripts" / "recall_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_previous_token_mass_by_hand():
    """Per layer: mean weight on t-1 over the value tokens t of the batch, best head — GQA and MLA."""
    for m in (model(), model(mla_kv_rank=16, mla_rope_dim=8)):
        got = previous_token_mass(m, 32, 4, n_batches=1, batch_size=4, **TASK)
        x, _ = mqar_batch(4, 32, 4, generator=torch.Generator().manual_seed(123), **TASK)
        vals = [(b, t) for b in range(4) for t in range(1, 32) if x[b, t] >= 4 + 16]   # value tokens
        assert len(vals) >= 4 * 8                                    # 4 stored + 4 queried values per row
        want = []
        for p in attention_probs(m, x):
            per_head = [sum(p[b, h, t, t - 1].item() for b, t in vals) / len(vals) for h in range(p.shape[1])]
            want.append(max(per_head))
        assert len(got) == 2
        assert all(abs(g - w) < 1e-5 for g, w in zip(got, want))


def test_uniform_attention_gives_the_harmonic_baseline():
    """Zero queries -> uniform causal attention -> value token t puts 1/(t+1) on t-1, for GQA and for MLA."""
    x, _ = mqar_batch(2, 32, 4, generator=torch.Generator().manual_seed(123), **TASK)
    ts = [t for b in range(2) for t in range(1, 32) if x[b, t] >= 4 + 16]
    expected = sum(1 / (t + 1) for t in ts) / len(ts)
    for m in (model(), model(mla_kv_rank=16, mla_rope_dim=8)):
        with torch.no_grad():
            for block in m.blocks:
                block.attn.wq.weight.zero_()
        got = previous_token_mass(m, 32, 4, batch_size=2, **TASK)
        assert all(abs(g - expected) < 1e-5 for g in got)


def test_a_previous_token_head_scores_near_one():
    """A pure previous-token attention pattern (patched into attention_probs, which the probe reads) gives 1."""
    import llm.gated_attention as ga
    m = model()
    T = 32
    prev = torch.zeros(T, T)
    prev[0, 0] = 1.0
    prev[torch.arange(1, T), torch.arange(T - 1)] = 1.0
    orig = ga.attention_probs
    try:
        ga.attention_probs = lambda mod, idx: [prev.expand(idx.shape[0], 4, T, T)] * 2
        assert previous_token_mass(m, T, 4, batch_size=2, **TASK) == [1.0, 1.0]
    finally:
        ga.attention_probs = orig


def test_probe_logger_prev_token_rows(tmp_path):
    ds = MQARDataset(32, 4, seed=0, **TASK)
    tc = TrainConfig(max_steps=4, batch_size=2, eval_every=10**9, eval_iters=1, warmup_steps=1, out_dir=str(tmp_path))
    logger = ProbeLogger(32, 4, every=2, batch_size=4, prev_token=True, **TASK)
    m = model(mla_kv_rank=16, mla_rope_dim=8)
    train(m, ds, tc, device="cpu", log=lambda *_: None, on_step=logger)
    assert set(logger.history[0]) == {"step", "explore", "accuracy", "dense_mass", "prev_mass"}
    assert all(len(r["prev_mass"]) == 2 and all(0 <= v <= 1 + 1e-6 for v in r["prev_mass"]) for r in logger.history)
    # the probe runs under fork_rng: same weights with or without it
    plain = model(mla_kv_rank=16, mla_rope_dim=8)
    train(plain, MQARDataset(32, 4, seed=0, **TASK), tc, device="cpu", log=lambda *_: None)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), plain.state_dict().values()))


def test_mla_variant_names():
    parse = script().parse_variant
    assert parse("mla32") == {"deltanet_ratio": 0, "deltanet_gate": "head", "_warm": 0,
                              "mla_kv_rank": 32, "mla_rope_dim": 16}
    assert parse("mla32r32")["mla_rope_dim"] == 32 and parse("mla128r8")["mla_kv_rank"] == 128
    over = parse("mla64r32-dsa16-explore16-anneal1000")
    assert (over["mla_kv_rank"], over["mla_rope_dim"], over["dsa_topk"], over["_anneal"]) == (64, 32, 16, 1000)


def ablation_script():
    spec = importlib.util.spec_from_file_location("mla_recall_ablation", ROOT / "scripts" / "mla_recall_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mla_model(rope=8):
    return model(mla_kv_rank=16, mla_rope_dim=rope)


def test_ablation_names():
    import pytest
    abl = ablation_script()
    assert abl.parse("nonope+vx") == {"nonope", "vx"}
    for bad in ("", "nope", "vx+magic"):
        with pytest.raises(SystemExit):
            abl.parse(bad)


def test_ablations_take_the_latent_out_and_restore():
    """nonope: the output ignores the latent's key rows; vx: ignores its value rows; both: ignores w_ukv.
    The patch is undone afterwards (default MLA output unchanged)."""
    abl = ablation_script()
    x = torch.randint(VOCAB, (2, 16))

    def out(m):
        o = m(x)
        return o[0] if isinstance(o, tuple) else o

    before = out(mla_model())

    hd = 8                                                             # d_model 32 / 4 heads
    for parts, rows in (({"nonope"}, "k"), ({"vx"}, "v"), ({"nonope", "vx"}, "kv")):
        restore = abl.patch(parts)
        try:
            m = mla_model()
            m.train()
            ref = out(m)
            with torch.no_grad():
                for b in m.blocks:
                    w = b.attn.w_ukv.weight.view(4, 2 * hd, -1)        # per head: [k_nope rows ; v rows]
                    if "k" in rows:
                        w[:, :hd] += 1.0
                    if "v" in rows:
                        w[:, hd:] += 1.0
            assert torch.allclose(out(m), ref, atol=1e-5)
        finally:
            restore()
    assert torch.allclose(out(mla_model()), before)


def test_scale_ablation_matches_hand_written_attention():
    abl = ablation_script()
    restore = abl.patch({"scale"})
    try:
        a = mla_model().blocks[0].attn
        q_nope, q_rope = torch.randn(1, 4, 6, 8), torch.randn(1, 4, 6, 8)
        c_kv, k_rope = torch.randn(1, 1, 6, 16), torch.randn(1, 1, 6, 8)
        a._abl_x = torch.randn(1, 6, 32)
        got = a._naive(q_nope, q_rope, c_kv, k_rope, None)
        k_nope, v = a.w_ukv(c_kv.squeeze(1)).view(1, 6, 4, 16).transpose(1, 2).split([8, 8], dim=-1)
        s = (q_nope @ k_nope.transpose(-1, -2) + q_rope @ k_rope.transpose(-1, -2)) / 8 ** 0.5   # 1/sqrt(d_r)
        s = s.masked_fill(~torch.ones(6, 6, dtype=torch.bool).tril(), float("-inf"))
        assert torch.allclose(got, s.softmax(-1) @ v, atol=1e-5)
    finally:
        restore()
