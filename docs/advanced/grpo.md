# Advanced — GRPO: reinforcement learning with verifiable rewards

Code: [`llm/grpo.py`](../../llm/grpo.py) · experiment: [`scripts/grpo_addition.py`](../../scripts/grpo_addition.py) ·
tests: [`tests/test_24_grpo.py`](../../tests/test_24_grpo.py)

## The idea

[Chapter 5](../05-finetuning.md) teaches the model with answers someone wrote (SFT) or with pairs someone
ranked (DPO). For many tasks a *program* can check the answer instead: is the sum right, do the unit tests pass,
does the final number match? Then the model can learn from its own attempts:

```
prompt "23+45="  ──sample G=8──►  "68" "68" "58" "68" "6" "78" "68" "68"
reward (exact match)               1    1    0    1    0   0    1    1      mean 0.625, std 0.48
advantage (r − mean) / std        +.77 +.77 −1.3 +.77 −1.3 −1.3 +.77 +.77
```

Raise the log-probability of every token of the above-average answers, lower the below-average ones. That is
**Group Relative Policy Optimization** (Shao et al. 2024, *DeepSeekMath*), the RL step behind DeepSeek-R1's
reasoning. Unlike PPO it needs no value network: the *group mean* of the other answers to the same prompt is the
baseline. Unlike RLHF it needs no learned reward model: the reward is a Python function.

Two consequences you can see in the logs:

- a group where every answer is right, or every answer is wrong, has advantage 0 everywhere and teaches
  nothing (`flat groups` in the log). The useful prompts are the ones the model solves *sometimes* — which is
  why GRPO starts from an SFT model, not from random weights;
- the reward never has to be differentiable, and the training set needs only questions.

## How it works

One `grpo()` step:

1. pick `prompts_per_step` prompts, repeat each `group_size` times and sample with
   [`batch_generate_ids`](batched-generation.md) at temperature 1, no top-k / top-p (the samples must really come
   from π<sub>θ</sub>, which is what the log-probs assume). A completion that stopped by itself gets its `<|eos|>`
   back, so *when to stop* is learned too.
2. score each completion with `reward_fn(prompt, text)` → rewards `(P, G)` → `group_advantages()`.
3. right-pad `prompt + completion` rows (same `_pad_batch` as SFT, prompt masked with −100) and take the
   per-token log-probs `token_logprobs()` of the policy, plus of the frozen reference model if `beta > 0`.
4. `grpo_loss()` and an AdamW step (repeated `num_iterations` times on the same samples):

```
ρ_t       = π_θ(o_t) / π_old(o_t)
surrogate = min(ρ_t · A, clip(ρ_t, 1 − ε, 1 + ε) · A)                                  ε = 0.2
KL_t      = exp(ref_t − logp_t) − (ref_t − logp_t) − 1        (k3 estimator: unbiased, ≥ 0)
loss      = mean over tokens of ( −surrogate + β · KL_t )                               β = 0.04
```

On the first iteration π<sub>old</sub> = π<sub>θ</sub>, so ρ = 1 and the gradient is exactly REINFORCE with a
group baseline (`test_grpo_loss_is_reinforce_on_first_step` checks this number by number). The clip only
matters when samples are reused (`num_iterations > 1`): once a token's ratio leaves `[0.8, 1.2]` in the
direction of its advantage, its gradient is zero (`clip_frac` in the stats).

Options for the variants people argue about:

| flag | meaning | from |
|---|---|---|
| `loss_type="grpo"` | mean over each completion's tokens, then over completions | DeepSeekMath |
| `loss_type="token"` | mean over all tokens of the batch — long answers are not down-weighted | DAPO (ByteDance, 2025) |
| `loss_type="dr_grpo"` | sum / (N · max_len), a constant — no length bias at all | Dr. GRPO (Liu et al. 2025) |
| `scale_rewards=False` | subtract the group mean, don't divide by std | Dr. GRPO |
| `beta=0` | no reference model, no KL term (saves a forward pass) | DAPO, many R1 reproductions |

## Run it

```bash
python scripts/grpo_addition.py                  # SFT warm-up 400 steps, then 200 more of each arm (~1 min CPU)
python scripts/grpo_addition.py --steps 600 --eval-every 100
python scripts/grpo_addition.py --beta 0 --no-scale --loss-type dr_grpo
```

```python
from llm.grpo import grpo, addition_reward
history = grpo(model, tok, ["23+45=", "17+80=", ...], addition_reward, steps=200, group_size=8, lr=1e-4)
```

Any `reward_fn(prompt, completion) -> float` works — e.g. 1.0 if the completion parses as JSON.

## Measured result

Setup: byte-level tokenizer (every digit one token), a 0.77 M-parameter model (d=128, 4 layers, context 32)
trained from scratch, 6,000 training pairs `a+b=` with a, b in 10…99, a disjoint test set of 500. A short SFT
warm-up, then from the *same checkpoint* two arms with the same step count: more SFT (batch 32, lr 1e-4, on the
gold answers) vs GRPO (16 prompts × 8 samples, lr 1e-4, β = 0.04, only the questions + the checker). Metric:
greedy exact-match accuracy on the test set. CPU, 2 threads, seed 0 unless stated.

Test accuracy after N extra steps (warm-up 400 SFT steps → 0.186):

| extra steps | 0 | 50 | 100 | 150 | 200 | time for 200 |
|---|---|---|---|---|---|---|
| SFT only | 0.186 | 0.504 | 0.622 | 0.706 | **0.782** | 7 s |
| SFT + GRPO | 0.186 | 0.456 | 0.480 | 0.504 | 0.516 | 34 s |
| GRPO, β = 0 | 0.186 | 0.448 | 0.504 | 0.572 | 0.530 | 27 s |
| GRPO, Dr. GRPO (no std, `dr_grpo`) | 0.186 | 0.444 | 0.470 | 0.556 | 0.590 | 33 s |
| GRPO, `token` (DAPO) | 0.186 | 0.468 | 0.502 | 0.534 | 0.550 | 34 s |
| GRPO, G = 16 × 8 prompts | 0.186 | 0.392 | 0.400 | 0.516 | 0.500 | 34 s |

Longer and other starting points:

| run | SFT only | SFT + GRPO |
|---|---|---|
| warm-up 400, +600 steps | 0.896 | 0.714 (sampled reward 0.15 → 0.56, flat groups 0.39 → 0.15) |
| warm-up 600 (0.744), +200 steps | 0.978 | 0.942 |
| warm-up 400, seed 1 (0.408), +200 steps | 0.948 | 0.758 |
| lr 3e-4, warm-up 400, +200 steps | 0.786 | 0.460 (KL 0.22) |

What this says, honestly:

- **GRPO works**: from questions and a checker alone, test accuracy goes 0.19 → 0.52 in 200 steps and
  0.19 → 0.71 in 600, and the sampled reward of the training groups climbs steadily. Nothing told it the answers.
- **But on this task SFT on the gold answers is clearly better** per step (0.78 vs 0.52) and ~5× cheaper per step
  (GRPO generates 128 samples and runs 2 forward passes per step). With the answer to every training question
  available, a dense cross-entropy signal on the right tokens beats a 0/1 reward on sampled ones. GRPO earns its
  keep where you *can't* write the target — a long reasoning chain whose only checkable part is the final
  answer, code that must pass tests — which a 0.8 M model can't do.
- Variants are within the noise here: Dr. GRPO came out best (0.59) but its loss is ~4× smaller in scale
  (divides by the padded length, ~11 tokens, instead of the ~3 completion tokens), so it is partly just a different effective learning rate. Dropping the KL term
  changed little. A higher learning rate (3e-4) was worse and drifted further from the reference (KL 0.22).
- Single runs, ±0.05 between evaluations is common — treat differences below that as noise.

## Exercises

1. Plot `history["flat_groups"]` against the step. Why does it fall and then rise again as the model improves?
   Add DAPO's *dynamic sampling*: drop flat groups and resample until the batch is full.
2. Give the model a scratchpad: SFT on `"23+45=" → "3+5=8,2+4=6|68"` and reward only the part after `|`.
   Does GRPO now beat SFT-on-the-final-answer-only?
3. Add a format reward (+0.1 when the completion is digits only) next to the correctness reward, like R1's
   format reward. What happens if it is too large?
4. Set `num_iterations=4` and watch `clip_frac`. At what learning rate does clipping start doing real work?
5. Run `grpo()` on top of `apply_lora(model, r=8)` (the tests check that only adapters move). How does accuracy
   compare at the same step count?
6. Replace the frozen reference with an exponential moving average of the policy, and compare the final KL.

## Which real models use it

- **DeepSeekMath** (introduced GRPO) and **DeepSeek-R1 / R1-Zero** — rule-based accuracy + format rewards,
  R1-Zero with no SFT at all.
- **Qwen2.5-Math**, **Qwen3** (reasoning RL stage), many open R1 reproductions (Open-R1, TinyZero, SimpleRL)
  built on TRL's `GRPOTrainer`.
- Variants: **DAPO** (token-level loss, clip-higher, dynamic sampling), **Dr. GRPO** (no std / length
  normalisation), **GSPO** (Qwen3, sequence-level ratio) — all small changes to `grpo_loss`.
