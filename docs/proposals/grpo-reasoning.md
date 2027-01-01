# Proposal — GRPO for reasoning

**Chapter:** 05-finetuning · **Inspired by:** DeepSeek-R1, TRL `GRPOTrainer`

Group Relative Policy Optimization: sample G answers per prompt, score each with a *verifiable*
reward (e.g. is the arithmetic correct?), and use `(reward − group mean) / group std` as the
advantage. No value network, no learned reward model.

## Plan
- [x] toy task: 2-digit addition, reward = exact match (`addition_reward`)
- [x] `grpo()` — in its own module `llm/grpo.py` (re-uses `_pad_batch` / `format_chat` from `llm/finetune.py`): group sampling, normalised advantages, clipped ratio, KL to reference
- [x] accuracy vs steps, compared with SFT-only — table in [`docs/advanced/grpo.md`](../advanced/grpo.md)
