"""Advanced — GRPO: reinforcement learning with verifiable rewards (DeepSeek-R1 style).

SFT copies answers someone wrote. DPO needs pairs a human ranked. For tasks where a program can
*check* the answer — arithmetic, unit tests, a math final answer — we can skip both and let the
model learn from its own attempts:

    for each prompt:   sample G completions from the current policy          (a "group")
                       score each with the checker:  r_1 … r_G  (1 = right, 0 = wrong)
                       advantage  A_i = (r_i − mean(r)) / (std(r) + ε)       (group-relative)
    loss = − mean over completion tokens of  min(ρ·A, clip(ρ, 1−ε_c, 1+ε_c)·A)  +  β · KL(π ‖ π_ref)
           with ρ = π_θ(token) / π_old(token)

That is Group Relative Policy Optimization (Shao et al. 2024, DeepSeekMath; used for DeepSeek-R1).
Compared to PPO it drops the value network: the *group mean* is the baseline. A completion only
gets pushed up if it beat its siblings for the same prompt, so

  * a group where every answer is right (or every answer is wrong) has A = 0 everywhere and
    teaches nothing — the useful prompts are the ones the model gets right *sometimes*;
  * the reward never has to be differentiable: it is a Python function.

Pieces (each a small function you can test on its own):

  group_advantages   (P, G) rewards → (P·G,) advantages; `scale=False` skips the std division
                     (Dr. GRPO, Liu et al. 2025: dividing by std over-weights near-solved prompts)
  token_logprobs     log π(token) for every completion token, prompt and padding masked out
  grpo_loss          clipped surrogate + k3 KL estimator  exp(ref − logp) − (ref − logp) − 1
                     (unbiased, always ≥ 0); three ways to average over tokens:
                       "grpo"    mean per sequence, then over sequences (original paper)
                       "token"   mean over all tokens of the batch (DAPO: long answers not diluted)
                       "dr_grpo" sum / (N · max_len), a constant (Dr. GRPO: no length bias)
  grpo               the training loop: sample groups with `batch_generate_ids`, score, update

The ratio ρ only matters when the same samples are reused for several gradient steps
(`num_iterations` > 1, PPO-style): on the first step π_old = π_θ, so ρ = 1 and the loss
gradient is exactly the REINFORCE gradient with a group baseline. Sampling uses temperature 1
and no top-k / top-p, so the samples really come from π_θ (what the log-probs assume).

The toy task: 2-digit addition, "23+45=" → "68", reward = exact match. `addition_reward` parses
the question out of the prompt, so the training set needs no answers at all.

Opt-in: nothing in the model, `sft()` or `dpo()` changes.
"""
from __future__ import annotations

import copy
import random
import re
from typing import Callable

import torch

from .batching import batch_generate_ids
from .finetune import _pad_batch, format_chat


# ----------------------------------------------------------------- the toy task
def addition_problems(n: int, seed: int = 0, lo: int = 10, hi: int = 99) -> list[tuple[int, int]]:
    """n distinct (a, b) pairs with lo <= a, b <= hi."""
    pairs = [(a, b) for a in range(lo, hi + 1) for b in range(lo, hi + 1)]
    random.Random(seed).shuffle(pairs)
    return pairs[:n]


def addition_prompt(a: int, b: int) -> str:
    return f"{a}+{b}="


def addition_reward(prompt: str, completion: str) -> float:
    """1.0 if the completion is exactly the sum asked for in the prompt, else 0.0."""
    m = re.search(r"(\d+)\+(\d+)=", prompt)
    if m is None:
        return 0.0
    return 1.0 if completion.strip() == str(int(m[1]) + int(m[2])) else 0.0


def encode_prompt(tokenizer, prompt: str) -> list[int]:
    """User turn + `<|assistant|>`: the model's completion starts right after it."""
    return tokenizer.encode(format_chat([{"role": "user", "content": prompt}], add_generation_prompt=True))


@torch.no_grad()
def accuracy(model, tokenizer, prompts: list[str], reward_fn: Callable = addition_reward,
             max_new_tokens: int = 6, batch_size: int = 256) -> float:
    """Mean reward of the greedy answer (= exact-match accuracy for a 0/1 reward)."""
    eos, pad = tokenizer.token_id("<|eos|>"), tokenizer.token_id("<|pad|>")
    total = 0.0
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        outs = batch_generate_ids(model, [encode_prompt(tokenizer, p) for p in chunk], max_new_tokens=max_new_tokens,
                                  temperature=0.0, repetition_penalty=1.0, stop_ids={eos}, pad_id=pad)
        total += sum(reward_fn(p, tokenizer.decode(o)) for p, o in zip(chunk, outs))
    return total / max(len(prompts), 1)


# ----------------------------------------------------------------- GRPO pieces
def group_advantages(rewards: torch.Tensor, scale: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """(P, G) rewards → (P·G,) advantages: subtract the group mean, optionally divide by its std."""
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    if scale:
        adv = adv / (rewards.std(dim=1, unbiased=False, keepdim=True) + eps)
    return adv.reshape(-1)


def token_logprobs(model, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """log π(y_t | x_≤t) for every position, 0 where y == -100. Returns (logp, mask), both (N, T)."""
    logits, _ = model(x, all_logits=True)
    mask = y != -100
    logp = torch.log_softmax(logits.float(), -1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp * mask, mask


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
              ref_logp: torch.Tensor | None = None, beta: float = 0.04, clip_eps: float = 0.2,
              loss_type: str = "grpo") -> tuple[torch.Tensor, dict]:
    """Clipped policy-gradient loss with a KL penalty to the reference model.

    logp, old_logp, ref_logp, mask: (N, T) per completion token; adv: (N,) one value per completion.
    """
    m = mask.float()
    ratio = torch.exp(logp - old_logp)
    A = adv[:, None]
    surrogate = torch.min(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    per_token = -surrogate
    kl = torch.zeros_like(logp)
    if ref_logp is not None and beta > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1                        # k3 estimator of KL(π_θ ‖ π_ref), ≥ 0
        per_token = per_token + beta * kl
    if loss_type == "grpo":
        loss = ((per_token * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    elif loss_type == "token":
        loss = (per_token * m).sum() / m.sum().clamp(min=1)
    elif loss_type == "dr_grpo":
        loss = (per_token * m).sum() / (m.shape[0] * m.shape[1])
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")
    n = m.sum().clamp(min=1)
    clipped = ((ratio - 1).abs() > clip_eps).float()
    stats = {"kl": ((kl * m).sum() / n).item(), "clip_frac": ((clipped * m).sum() / n).item()}
    return loss, stats


def grpo(model, tokenizer, prompts: list[str], reward_fn: Callable[[str, str], float] = addition_reward,
         steps: int = 100, prompts_per_step: int = 8, group_size: int = 8, max_new_tokens: int = 6,
         lr: float = 1e-4, beta: float = 0.04, clip_eps: float = 0.2, num_iterations: int = 1,
         scale_rewards: bool = True, loss_type: str = "grpo", temperature: float = 1.0,
         device: str = "cpu", log=print, log_every: int = 10) -> list[dict]:
    """Train `model` in place with GRPO on `prompts` (text). Returns one stats dict per step.

    reward_fn(prompt, completion_text) -> float. The reference model for the KL term is a frozen
    copy of `model` as it was when `grpo()` was called (skipped when beta == 0).
    """
    model.to(device)
    ref = None
    if beta > 0:
        ref = copy.deepcopy(model).eval()
        for p in ref.parameters():
            p.requires_grad = False
    eos, pad = tokenizer.token_id("<|eos|>"), tokenizer.token_id("<|pad|>")
    ctx = model.cfg.context_length
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    history = []
    for step in range(steps):
        # 1. sample a group of G completions for each prompt (from the current policy)
        batch = random.sample(prompts, min(prompts_per_step, len(prompts)))
        p_ids = [encode_prompt(tokenizer, p) for p in batch]
        rep = [ids for ids in p_ids for _ in range(group_size)]
        outs = batch_generate_ids(model, rep, max_new_tokens=max_new_tokens, temperature=temperature,
                                  top_k=None, top_p=None, repetition_penalty=1.0, stop_ids={eos}, pad_id=pad)
        # 2. score them; a completion that stopped by itself gets its <|eos|> back so stopping is learned too
        rewards, rows = [], []
        for i, out in enumerate(outs):
            rewards.append(reward_fn(batch[i // group_size], tokenizer.decode(out)))
            comp = out + [eos] if len(out) < max_new_tokens else out
            ids, labels = rep[i] + comp, [-100] * len(rep[i]) + comp
            rows.append((ids[: ctx + 1], labels[: ctx + 1]))
        r = torch.tensor(rewards, dtype=torch.float32).view(len(batch), group_size)
        adv = group_advantages(r, scale=scale_rewards).to(device)
        x, y = _pad_batch(rows, pad)
        x, y = x.to(device), y.to(device)
        ref_logp = None
        if ref is not None:
            with torch.no_grad():
                ref_logp, _ = token_logprobs(ref, x, y)
        # 3. a few gradient steps on the same samples (ρ = 1 on the first one)
        model.train()
        old_logp = None
        for _ in range(num_iterations):
            logp, mask = token_logprobs(model, x, y)
            if old_logp is None:
                old_logp = logp.detach()                 # π_old = the policy that sampled
            loss, stats = grpo_loss(logp, old_logp, adv, mask, ref_logp, beta, clip_eps, loss_type)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {"step": step, "loss": loss.item(), "reward": r.mean().item(),
               "flat_groups": (r.std(1) == 0).float().mean().item(), **stats}
        history.append(rec)
        if step % log_every == 0 or step == steps - 1:
            log(f"grpo step {step:4d} | reward {rec['reward']:.3f} | flat groups {rec['flat_groups']:.2f} "
                f"| kl {rec['kl']:.4f} | loss {rec['loss']:.4f}")
    model.eval()
    return history
