"""GRPO on 2-digit addition: a short SFT warm-up, then SFT-only vs SFT + GRPO from the same checkpoint.

    python scripts/grpo_addition.py                      # defaults: ~1 min on a laptop CPU (the doc table)
    python scripts/grpo_addition.py --warmup 400 --steps 600 --beta 0 --eval-every 100

The tokenizer is byte-level (no merges), so every digit is one token. Train / test problems are
disjoint pairs (a, b). GRPO gets only the *questions*; the reward function checks the answers.
"""
import argparse
import copy
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import ModelConfig  # noqa: E402
from llm.finetune import sft  # noqa: E402
from llm.grpo import accuracy, addition_problems, addition_prompt, grpo  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=400, help="SFT steps before the comparison")
    ap.add_argument("--steps", type=int, default=200, help="extra steps for each arm")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--loss-type", default="grpo")
    ap.add_argument("--no-scale", action="store_true", help="Dr. GRPO: don't divide advantages by std")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)                         # bytes only: one token per digit
    pairs = addition_problems(a.n_train + a.n_test, seed=a.seed)
    train, test = pairs[: a.n_train], pairs[a.n_train:]
    sft_data = [{"prompt": addition_prompt(x, y), "response": str(x + y)} for x, y in train]
    train_q = [addition_prompt(x, y) for x, y in train]
    test_q = [addition_prompt(x, y) for x, y in test]

    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, context_length=32)
    model = GPT(cfg)
    print(f"model {model.num_params() / 1e6:.2f}M params | train {len(train)} | test {len(test)}")
    quiet = lambda *_: None  # noqa: E731
    t0 = time.time()
    sft(model, tok, sft_data, steps=a.warmup, batch_size=32, lr=1e-3, log=quiet)
    base = accuracy(model, tok, test_q)
    print(f"after {a.warmup} SFT warm-up steps: test accuracy {base:.3f} ({time.time() - t0:.0f}s)")

    def run(name, fn):
        m = copy.deepcopy(model)
        curve, t = [(0, base)], time.time()
        done = 0
        while done < a.steps:
            k = min(a.eval_every, a.steps - done)
            fn(m, k)
            done += k
            curve.append((done, accuracy(m, tok, test_q)))
        print(f"{name:12s} " + " ".join(f"{s}:{acc:.3f}" for s, acc in curve) + f"  ({time.time() - t:.0f}s)")
        return curve, m

    sft_curve, _ = run("SFT only", lambda m, k: sft(m, tok, sft_data, steps=k, batch_size=32, lr=a.lr, log=quiet))
    hist = []
    grpo_curve, m = run("SFT + GRPO", lambda m, k: hist.extend(grpo(
        m, tok, train_q, steps=k, prompts_per_step=a.prompts_per_step, group_size=a.group, lr=a.lr,
        beta=a.beta, scale_rewards=not a.no_scale, loss_type=a.loss_type, log=quiet)))
    r = [h["reward"] for h in hist]
    f = [h["flat_groups"] for h in hist]
    print(f"GRPO sampled reward: first 10 steps {sum(r[:10]) / 10:.3f} -> last 10 {sum(r[-10:]) / 10:.3f} | "
          f"flat groups {sum(f[:10]) / 10:.2f} -> {sum(f[-10:]) / 10:.2f} | final kl {hist[-1]['kl']:.4f}")
    print(f"final test accuracy: SFT only {sft_curve[-1][1]:.3f} | SFT + GRPO {grpo_curve[-1][1]:.3f}")


if __name__ == "__main__":
    main()
