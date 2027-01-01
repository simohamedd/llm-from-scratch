import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import TEXT, tiny_model, tiny_tok  # noqa: E402
from llm.evaluate import (cloze_tasks, exact_match, first_line, first_word, last_word_tasks,  # noqa: E402
                          multiple_choice, normalize_answer, option_logprobs, perplexity, strided_windows,
                          token_bytes)
from llm.finetune import sft  # noqa: E402
from llm.grpo import accuracy, addition_prompt  # noqa: E402

STORY = ("The quick brown fox jumps over the lazy dog. " * 8).strip()


def memorised_model():
    """A tiny model trained until it recites STORY: greedy continuation must be exact."""
    torch.manual_seed(0)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    ids = torch.tensor(t.encode(STORY))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    T = m.cfg.context_length
    for step in range(200):
        starts = torch.randint(len(ids) - T - 1, (8,))
        x = torch.stack([ids[s:s + T] for s in starts])
        y = torch.stack([ids[s + 1:s + 1 + T] for s in starts])
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval(), t


@pytest.fixture(scope="module")
def memorised():
    return memorised_model()


@pytest.mark.parametrize("n,ctx,stride", [(10, 4, 4), (11, 4, 2), (40, 16, 5), (5, 16, 16), (33, 8, 1)])
def test_strided_windows_score_every_target_once(n, ctx, stride):
    scored = []
    for b, e, k in strided_windows(n, ctx, stride):
        assert 0 < e - b <= ctx and 0 < k <= e - b
        scored += list(range(e - k + 1, e + 1))           # target positions of this window
    assert scored == list(range(1, n))


def test_perplexity_non_overlapping_matches_manual():
    m, T = tiny_model(64), 8
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (3 * T + 1,))
    r = perplexity(m, ids, context_length=T)
    x, y = ids[:-1].view(3, T), ids[1:].view(3, T)
    logits, _ = m(x, all_logits=True)
    ref = F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)).item()
    assert r["tokens"] == 3 * T
    assert r["loss"] == pytest.approx(ref, abs=1e-5)
    assert r["ppl"] == pytest.approx(math.exp(ref), rel=1e-5)
    assert r["bits_per_token"] == pytest.approx(ref / math.log(2), rel=1e-6)


def test_stride_one_gives_every_token_full_context():
    """Brute force: target t is predicted from the last min(t, T) tokens before it."""
    m, T = tiny_model(64), 8
    torch.manual_seed(2)
    ids = torch.randint(0, 64, (30,))
    nll = 0.0
    for t in range(1, len(ids)):
        logits, _ = m(ids[max(0, t - T):t][None], all_logits=True)
        nll -= logits[0, -1].log_softmax(-1)[ids[t]].item()
    r = perplexity(m, ids, context_length=T, stride=1, batch_size=5)
    assert r["tokens"] == len(ids) - 1
    assert r["loss"] == pytest.approx(nll / (len(ids) - 1), abs=1e-5)


def test_batch_size_and_short_last_window_do_not_change_result():
    m = tiny_model(64)
    torch.manual_seed(3)
    ids = torch.randint(0, 64, (77,))
    a = perplexity(m, ids, context_length=16, stride=6, batch_size=1)
    b = perplexity(m, ids, context_length=16, stride=6, batch_size=7)
    assert a["tokens"] == b["tokens"] == 76
    assert a["loss"] == pytest.approx(b["loss"], abs=1e-5)


def test_bits_per_byte_and_untrained_baseline():
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    ids = torch.tensor(t.encode(TEXT))
    r = perplexity(m, ids, tokenizer=t)
    nbytes = token_bytes(t, ids[1:].tolist())
    assert nbytes == len(t.decode(ids[1:].tolist()).encode())
    assert r["bits_per_byte"] == pytest.approx(r["bits_per_token"] * r["tokens"] / nbytes, rel=1e-6)
    assert abs(r["loss"] - math.log(t.vocab_size)) < 0.5          # random init ≈ uniform over the vocab


def test_memorised_text_has_low_perplexity(memorised):
    m, t = memorised
    r = perplexity(m, torch.tensor(t.encode(STORY)), tokenizer=t)
    assert r["ppl"] < 1.5 and r["bits_per_byte"] < 0.2


def test_normalize_and_extract():
    assert normalize_answer("  The  Dog! ") == normalize_answer("the dog") == "the dog"
    assert first_word(" lazy dog.") == "lazy" and first_word("...") == ""
    assert first_line(" 46\n12+3=") == "46"


def test_last_word_tasks_are_prefixes_of_the_text():
    items = last_word_tasks(STORY, 10, context_chars=30)
    assert len(items) == 10
    for prompt, word in items:
        assert len(prompt) == 30 and word.isalpha() and len(word) >= 3
        assert (prompt + " " + word) in STORY
    assert items == last_word_tasks(STORY, 10, context_chars=30)              # deterministic for a seed


def test_exact_match_on_memorised_text(memorised):
    m, t = memorised
    items = last_word_tasks(STORY, 12, context_chars=40)
    r = exact_match(m, t, [p for p, _ in items], [w for _, w in items], extract=first_word, max_new_tokens=4)
    assert r["accuracy"] == 1.0 and r["n"] == 12
    assert [normalize_answer(p) for p in r["predictions"]] == [w.lower() for _, w in items]
    wrong = exact_match(m, t, [p for p, _ in items], ["zebra"] * 12, extract=first_word, max_new_tokens=4)
    assert wrong["accuracy"] == 0.0


def test_exact_match_chat_mode_agrees_with_grpo_accuracy():
    torch.manual_seed(0)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    pairs = [(12, 34), (50, 25), (99, 11)]
    sft(m, t, [{"prompt": addition_prompt(a, b), "response": str(a + b)} for a, b in pairs],
        steps=150, batch_size=3, lr=3e-3, log=lambda *_: None)
    qs = [addition_prompt(a, b) for a, b in pairs]
    r = exact_match(m, t, qs, [str(a + b) for a, b in pairs], chat=True, max_new_tokens=6)
    assert r["accuracy"] == accuracy(m, t, qs) == 1.0


def test_option_logprobs_match_a_full_forward():
    t = tiny_tok()
    m = tiny_model(t.vocab_size).eval()
    ctx, opts = "The quick brown", [" fox", " lazy dog", " ox"]
    lp = option_logprobs(m, t, ctx, opts)
    for o, got in zip(opts, lp):
        c, oi = t.encode(ctx), t.encode(o)
        seq = torch.tensor(c + oi)
        logits, _ = m(seq[None, :-1], all_logits=True)
        ref = logits[0].log_softmax(-1)[len(c) - 1:].gather(-1, seq[len(c):, None]).sum()
        assert got.item() == pytest.approx(ref.item(), abs=1e-4)


def test_cloze_tasks_and_multiple_choice(memorised):
    items = cloze_tasks(STORY, 10, context_chars=40)
    assert len(items) == 10
    for ctx, opts, gold in items:
        assert len(opts) == 4 and len({o.lower() for o in opts}) == 4 and all(o.startswith(" ") for o in opts)
        assert (ctx + opts[gold]) in STORY
    golds = [g for *_, g in items]
    assert len(set(golds)) > 1                                                # gold is shuffled
    m, t = memorised
    r = multiple_choice(m, t, items)
    assert r["acc"] == 1.0 and r["acc_norm"] == 1.0 and r["n"] == 10


def test_length_normalisation_can_flip_the_choice(monkeypatch):
    """acc_norm divides by option bytes: a long option with a lower total log-prob can still win."""
    import llm.evaluate as ev
    monkeypatch.setattr(ev, "option_logprobs", lambda *_: torch.tensor([-3.0, -5.0]))   # short one wins in total
    items = [("ctx", [" a", " abcdefghi"], 1)]                                           # 2 vs 10 bytes
    r = ev.multiple_choice(None, None, items)
    assert r["acc"] == 0.0 and r["acc_norm"] == 1.0
