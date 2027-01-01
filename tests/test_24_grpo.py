import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import tiny_model, tiny_tok  # noqa: E402
from llm.finetune import _pad_batch, sft  # noqa: E402
from llm.grpo import (accuracy, addition_problems, addition_prompt, addition_reward, encode_prompt,  # noqa: E402
                      group_advantages, grpo, grpo_loss, token_logprobs)
from llm.lora import apply_lora  # noqa: E402

quiet = lambda *_: None  # noqa: E731


def vowel_reward(prompt, completion):
    """A dense toy reward a random tiny model can climb: share of characters that are 'o'."""
    return completion.count("o") / max(len(completion), 1)


def test_addition_reward_and_problems():
    assert addition_reward("<|user|>23+45=<|assistant|>", "68") == 1.0
    assert addition_reward("23+45=", " 68 ") == 1.0
    assert addition_reward("23+45=", "69") == 0.0
    assert addition_reward("23+45=", "68 and more") == 0.0
    assert addition_reward("hello", "68") == 0.0
    pairs = addition_problems(50, seed=3)
    assert len(set(pairs)) == 50 and all(10 <= a <= 99 and 10 <= b <= 99 for a, b in pairs)
    assert addition_problems(50, seed=3) == pairs
    assert addition_prompt(7, 12) == "7+12="


def test_group_advantages():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 3.0]])
    a = group_advantages(r).view(3, 4)
    torch.testing.assert_close(a.mean(1), torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(a[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-3, rtol=0)
    assert torch.all(a[1] == 0)                                   # flat group: no signal
    raw = group_advantages(r, scale=False).view(3, 4)             # Dr. GRPO: mean only
    torch.testing.assert_close(raw[2], torch.tensor([-0.75, -0.75, -0.75, 2.25]))


def test_token_logprobs_masks_prompt_and_padding():
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    pad = t.token_id("<|pad|>")
    rows = [([1, 2, 3, 4, 5], [-100, -100, 3, 4, 5]), ([6, 7, 8], [-100, 7, 8])]
    x, y = _pad_batch(rows, pad)
    logp, mask = token_logprobs(m, x, y)
    assert mask.tolist() == [[False, True, True, True], [True, True, False, False]]
    full = torch.log_softmax(m(x, all_logits=True)[0], -1)
    assert torch.isclose(logp[0, 1], full[0, 1, 3]) and torch.isclose(logp[1, 0], full[1, 0, 7])
    assert torch.all(logp[~mask] == 0)


def test_grpo_loss_is_reinforce_on_first_step():
    torch.manual_seed(0)
    logp = torch.randn(3, 5).clamp(max=-0.1).requires_grad_()
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[2, 3:] = False
    adv = torch.tensor([1.0, -1.0, 0.0])
    loss, stats = grpo_loss(logp, logp.detach(), adv, mask, beta=0.0)
    loss.backward()
    # ρ = 1 → d loss / d logp = -A / |o| / N : push up positive-advantage tokens, down negative ones
    n_tok = mask.sum(1, keepdim=True).float()
    torch.testing.assert_close(logp.grad, -adv[:, None] / n_tok / 3 * mask)
    assert stats["kl"] == 0.0 and stats["clip_frac"] == 0.0


def test_grpo_loss_clipping_and_kl():
    logp = torch.full((1, 4), -1.0, requires_grad=True)
    old = torch.full((1, 4), -1.5)                                # ρ = e^0.5 ≈ 1.65 > 1.2
    mask = torch.ones(1, 4, dtype=torch.bool)
    loss, stats = grpo_loss(logp, old, torch.tensor([1.0]), mask, beta=0.0, clip_eps=0.2)
    loss.backward()
    assert torch.all(logp.grad == 0) and stats["clip_frac"] == 1.0   # clipped: no further push
    # KL penalty: zero at the reference, positive away from it, gradient pulls back toward it
    lp = torch.full((1, 4), -1.0, requires_grad=True)
    _, s0 = grpo_loss(lp, lp.detach(), torch.zeros(1), mask, ref_logp=lp.detach().clone(), beta=0.1)
    assert abs(s0["kl"]) < 1e-7
    loss, s1 = grpo_loss(lp, lp.detach(), torch.zeros(1), mask, ref_logp=torch.full((1, 4), -2.0), beta=0.1)
    loss.backward()
    assert s1["kl"] > 0 and torch.all(lp.grad > 0)                # gradient descent lowers logp toward ref


def test_loss_types():
    logp = -torch.rand(2, 6)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    adv = torch.tensor([1.0, 1.0])
    old = logp + 0.0
    vals = {lt: grpo_loss(logp, old, adv, mask, beta=0.0, loss_type=lt)[0].item() for lt in ("grpo", "token", "dr_grpo")}
    assert vals["grpo"] == pytest.approx(-1.0) and vals["token"] == pytest.approx(-1.0)
    assert vals["dr_grpo"] == pytest.approx(-8 / 12)
    with pytest.raises(ValueError):
        grpo_loss(logp, old, adv, mask, loss_type="nope")


def test_grpo_raises_a_dense_reward():
    torch.manual_seed(0)
    import random
    random.seed(0)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    hist = grpo(m, t, ["hi", "yo"], vowel_reward, steps=40, prompts_per_step=2, group_size=8, max_new_tokens=6,
                lr=1e-2, beta=0.0, log=quiet)
    assert len(hist) == 40 and {"reward", "kl", "loss", "flat_groups", "clip_frac"} <= set(hist[0])
    first = sum(h["reward"] for h in hist[:5]) / 5
    last = sum(h["reward"] for h in hist[-5:]) / 5
    assert last > first + 0.3                                   # ~0.03 → 0.6-0.98 with these seeds


def test_grpo_kl_reference_and_iterations():
    torch.manual_seed(1)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    hist = grpo(m, t, ["hi"], vowel_reward, steps=3, prompts_per_step=1, group_size=4, max_new_tokens=4,
                lr=1e-2, beta=0.1, num_iterations=3, loss_type="token", log=quiet)
    assert all(h["kl"] >= 0 for h in hist) and hist[-1]["kl"] > 0   # moved away from the frozen reference
    assert any(not torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert not m.training


def test_grpo_with_lora_only_trains_adapters():
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    apply_lora(m, r=4)
    frozen = {n: p.clone() for n, p in m.named_parameters() if not p.requires_grad}
    grpo(m, t, ["hi"], vowel_reward, steps=2, prompts_per_step=1, group_size=4, max_new_tokens=4, lr=1e-2, log=quiet)
    assert all(torch.equal(p, frozen[n]) for n, p in m.named_parameters() if not p.requires_grad)


def test_accuracy_on_memorised_additions():
    torch.manual_seed(0)
    t = tiny_tok()
    m = tiny_model(t.vocab_size)
    pairs = [(12, 34), (50, 25), (99, 11)]
    sft(m, t, [{"prompt": addition_prompt(a, b), "response": str(a + b)} for a, b in pairs],
        steps=150, batch_size=3, lr=3e-3, log=quiet)
    qs = [addition_prompt(a, b) for a, b in pairs]
    assert accuracy(m, t, qs) == 1.0
    assert accuracy(m, t, qs, reward_fn=lambda p, c: 0.0) == 0.0
    assert encode_prompt(t, "1+1=")[-1] == t.token_id("<|assistant|>")
