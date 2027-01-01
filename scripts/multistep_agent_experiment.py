"""Does putting tool errors in the SFT data teach a nano agent to recover from them?

    python scripts/multistep_agent_experiment.py                 # defaults: the table in docs/advanced/multistep-agent.md
    python scripts/multistep_agent_experiment.py --steps 300 --n-test 30   # quick smoke run
    python scripts/multistep_agent_experiment.py --train-on-mistakes       # ablation: don't mask the wrong calls

Two arms, same init, same steps, same problems (1-step "What is 47*38?" + 2-step "What is (47+12)*38?"):

  clean      perfect trajectories only
  recovery   the same, but --error-frac of them get ONE injected failure followed by the recovery
             (environment error -> retry the same call; wrong tool name / wrong argument names -> the
             corrected call; the wrong call itself is loss-masked)

Each arm is evaluated with the agent loop (`run_agent`) on held-out 2-step problems under three
conditions: clean tools, flaky tools (every call fails with prob --p-fail), and corrupted calls (with
prob --p-fail the model's call is replaced by a typical mistake, at most once per episode).
Byte tokenizer (one token per digit); a 2-step trajectory with a retry is ~400 tokens -> context 512.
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
from llm.model import GPT  # noqa: E402
from llm.multistep import (agent_dataset, chained_answer, chained_problems, chained_question,  # noqa: E402
                           corrupting_chat_fn, flaky_tools)
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.tools import (arithmetic_answer, arithmetic_problems, arithmetic_question, calculator_tools,  # noqa: E402
                       chat_with_tools, run_agent, sft_conversations)


def evaluate(model, tok, tools, problems, condition, p_fail, seed):
    chat_fn = lambda m, t: chat_with_tools(model, tok, m, t, max_new_tokens=80)  # noqa: E731
    if condition == "flaky":
        tools = flaky_tools(tools, p_fail, seed)
    elif condition == "corrupt":
        chat_fn = corrupting_chat_fn(chat_fn, p_fail, seed)
    ok, hit, rec, turns, gave_up = 0, 0, 0, 0, 0
    by_errors = {}                                     # tool errors in the episode -> [episodes, correct]
    for p in problems:
        q = chained_question(*p) if len(p) == 5 else arithmetic_question(*p)
        true = chained_answer(*p) if len(p) == 5 else arithmetic_answer(*p)
        r = run_agent(chat_fn, [{"role": "user", "content": q}], tools, max_turns=8, max_consecutive_errors=3)
        good = (r.answer or "").strip() == str(true)
        ok += good
        hit += r.tool_errors > 0
        rec += r.tool_errors > 0 and good
        turns += r.turns
        gave_up += r.answer is None
        b = by_errors.setdefault(min(r.tool_errors, 2), [0, 0])
        b[0] += 1
        b[1] += good
    n = len(problems)
    return {"acc": 100 * ok / n, "hit": hit, "recovered": rec, "turns": turns / n, "no_answer": gave_up,
            "by_errors": by_errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--n-single", type=int, default=3000)
    ap.add_argument("--n-chained", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=150, help="held-out 2-step problems")
    ap.add_argument("--error-frac", type=float, default=0.3)
    ap.add_argument("--p-fail", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="clean,recovery", help="comma-separated subset of clean,recovery")
    ap.add_argument("--train-on-mistakes", action="store_true", help="ablation: also train on the wrong calls")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)
    tools = calculator_tools()
    single = arithmetic_problems(a.n_single, seed=a.seed)
    allc = chained_problems(a.n_chained + a.n_test, seed=a.seed)
    chained, test = allc[: a.n_chained], allc[a.n_chained:]
    test_single = arithmetic_problems(a.n_single + 60, seed=a.seed)[a.n_single:]

    arms = {"clean": agent_dataset(single, chained, tools, 0.0, seed=a.seed),
            "recovery": agent_dataset(single, chained, tools, a.error_frac, seed=a.seed)}
    if a.train_on_mistakes:
        for c in arms["recovery"]:
            for m in c["messages"]:
                m.pop("train", None)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, context_length=512)
    init = GPT(cfg)
    print(f"model {init.num_params() / 1e6:.2f}M | train {len(single)} 1-step + {len(chained)} 2-step "
          f"(recovery arm: {a.error_frac:.0%} with one injected error) | test {len(test)} 2-step + "
          f"{len(test_single)} 1-step | {a.steps} steps | p_fail {a.p_fail}")
    quiet = lambda *_: None  # noqa: E731
    for arm in a.arms.split(","):
        data = arms[arm]
        m = copy.deepcopy(init)
        torch.manual_seed(a.seed)
        random.seed(a.seed)                                # same batch order whichever arms run
        t0 = time.time()
        sft_conversations(m, tok, data, steps=a.steps, batch_size=a.batch_size, lr=a.lr, log=quiet)
        m.eval()
        print(f"\n[{arm}] trained in {time.time() - t0:.0f}s")
        s = evaluate(m, tok, tools, test_single, "clean", a.p_fail, a.seed)
        print(f"  1-step clean     acc {s['acc']:5.1f}%")
        for cond in ("clean", "flaky", "corrupt"):
            t0 = time.time()
            s = evaluate(m, tok, tools, test, cond, a.p_fail, a.seed)
            print(f"  2-step {cond:8s}  acc {s['acc']:5.1f}% | episodes with an error {s['hit']:3d} | "
                  f"recovered {s['recovered']:3d} | mean turns {s['turns']:.2f} | no answer {s['no_answer']} "
                  f"| {time.time() - t0:.0f}s")
            if s["hit"]:
                print("           correct by tool errors in the episode: " + " | ".join(
                    f"{k if k < 2 else '2+'}: {c}/{n}" for k, (n, c) in sorted(s["by_errors"].items())))
        if arm == "recovery":
            r = run_agent(corrupting_chat_fn(lambda mm, t: chat_with_tools(m, tok, mm, t, max_new_tokens=80), 1.0),
                          [{"role": "user", "content": "What is (73+58)*12?"}], tools, max_turns=8)
            print("\nexample (first call corrupted):", " -> ".join(r.trace), f"(true {(73 + 58) * 12})")


if __name__ == "__main__":
    main()
