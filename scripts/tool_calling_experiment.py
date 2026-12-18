"""Does a nano model get better at arithmetic when it can call a calculator?

    python scripts/tool_calling_experiment.py               # defaults: the table in docs/advanced/tool-calling.md
    python scripts/tool_calling_experiment.py --steps 400 --n-test 60   # quick smoke run
    python scripts/tool_calling_experiment.py --out checkpoints/tools.pt  # also save the tools model,
    python -m llm.serve --ckpt checkpoints/tools.pt --tokenizer checkpoints/tools_tokenizer.json
    python scripts/agent.py "What is 47*38?"                             # ... and drive it over HTTP

Two arms, same init, same SFT steps, same data mix (2-digit add / sub / mul + "Repeat: word" chit-chat):

  direct   the assistant answers "What is 47*38?" with "1786" from its weights
  tools    the assistant writes <tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call>,
           reads <tool_response>1786</tool_response>, then answers; chit-chat is answered without a call

The tools arm is evaluated end to end through the OpenAI-compatible server (`llm.serve`, in-process
via FastAPI's TestClient) and the agent loop `run_agent`, exactly as an external client would use it.
Tokenizer: bytes only (one token per digit), so a full trajectory is ~170 tokens — too long for the
128-token Tiny Shakespeare nano preset, hence a fresh nano-sized model with context 256.
"""
import argparse
import copy
import random
import string
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, save_checkpoint  # noqa: E402
from llm.tools import (arithmetic_answer, arithmetic_problems, arithmetic_question, calculator_tools,  # noqa: E402
                       chat_with_tools, chitchat_trajectory, direct_trajectory, http_chat_fn, run_agent,
                       sft_conversations, tool_schema, tool_trajectory)


def random_words(n, seed):
    rng = random.Random(seed)
    return ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 7))) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--n-train", type=int, default=9000)
    ap.add_argument("--n-test", type=int, default=300, help="arithmetic test problems (split evenly by op)")
    ap.add_argument("--n-chat", type=int, default=60, help="chit-chat test prompts")
    ap.add_argument("--chat-frac", type=float, default=0.2, help="share of chit-chat in the training mix")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save the tools-arm model here (+ <stem>_tokenizer.json)")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)                     # bytes only: one token per digit
    tools = calculator_tools()
    schemas = [tool_schema(t) for t in tools]
    probs = arithmetic_problems(a.n_train + 3 * a.n_test, seed=a.seed)
    train, rest = probs[: a.n_train], probs[a.n_train:]
    test = []
    for op in ("add", "sub", "mul"):                       # balanced test set, disjoint from train
        test += [p for p in rest if p[0] == op][: a.n_test // 3]
    words = random_words(a.n_train + a.n_chat, seed=a.seed + 1)
    train_words, test_words = words[: a.n_train], words[a.n_train:]
    n_chat = int(a.chat_frac * len(train) / (1 - a.chat_frac))
    chat = [chitchat_trajectory(w) for w in train_words[:n_chat]]

    data = {
        "direct": [{"messages": direct_trajectory(*p)} for p in train] + [{"messages": c} for c in chat],
        "tools": [{"messages": tool_trajectory(*p, schemas), "tools": schemas} for p in train]
                 + [{"messages": c, "tools": schemas} for c in chat],
    }
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, context_length=256)
    init = GPT(cfg)
    print(f"model {init.num_params() / 1e6:.2f}M | train {len(train)} arithmetic + {n_chat} chit-chat | "
          f"test {len(test)} arithmetic + {len(test_words)} chit-chat | {a.steps} steps")
    quiet = lambda *_: None  # noqa: E731

    results = {}
    for arm in ("direct", "tools"):
        m = copy.deepcopy(init)
        torch.manual_seed(a.seed)
        t0 = time.time()
        sft_conversations(m, tok, data[arm], steps=a.steps, batch_size=a.batch_size, lr=a.lr, log=quiet)
        train_s = time.time() - t0
        m.eval()
        acc, stats = defaultdict(list), defaultdict(int)
        t0 = time.time()
        if arm == "direct":
            for op, x, y in test:
                msg = chat_with_tools(m, tok, [{"role": "user", "content": arithmetic_question(op, x, y)}], None,
                                      max_new_tokens=8)
                acc[op].append(msg["content"].strip() == str(arithmetic_answer(op, x, y)))
            for w in test_words:
                msg = chat_with_tools(m, tok, [{"role": "user", "content": f"Repeat: {w}"}], None, max_new_tokens=12)
                acc["chat"].append(msg["content"].strip() == w)
        else:
            from fastapi.testclient import TestClient

            from llm.serve import build_app
            client = TestClient(build_app(m, tok))
            chat_fn = http_chat_fn(client, temperature=0.0, repetition_penalty=1.0, max_tokens=96)
            for op, x, y in test:
                r = run_agent(chat_fn, [{"role": "user", "content": arithmetic_question(op, x, y)}], tools)
                acc[op].append((r.answer or "").strip() == str(arithmetic_answer(op, x, y)))
                first = r.messages[1].get("tool_calls") or []
                stats["called"] += bool(first)
                f = first[0]["function"] if first else {}
                stats["right_call"] += bool(first) and f["name"] == op and f["arguments"] == f'{{"a":{x},"b":{y}}}'
                stats["tool_errors"] += r.tool_errors
                stats["turns"] += r.turns
                stats["no_answer"] += r.answer is None
                if r.answer is not None and acc[op][-1] is False:
                    stats["echo_wrong"] += r.tool_calls > 0 and r.messages[-2].get("content") != r.answer.strip()
            for w in test_words:
                r = run_agent(chat_fn, [{"role": "user", "content": f"Repeat: {w}"}], tools)
                acc["chat"].append((r.answer or "").strip() == w)
                stats["chat_called"] += r.tool_calls > 0
        eval_s = time.time() - t0
        results[arm] = (acc, stats)
        row = " | ".join(f"{k} {100 * sum(v) / len(v):.1f}%" for k, v in acc.items())
        arith = [v for k, vs in acc.items() if k != "chat" for v in vs]
        print(f"{arm:7s} arithmetic {100 * sum(arith) / len(arith):.1f}% | {row} | train {train_s:.0f}s eval {eval_s:.0f}s")
        if arm == "tools":
            n = len(test)
            print(f"        called a tool {100 * stats['called'] / n:.1f}% | exact right call {100 * stats['right_call'] / n:.1f}% "
                  f"| tool errors {stats['tool_errors']} | mean turns {stats['turns'] / n:.2f} | ran out of turns "
                  f"{stats['no_answer']} | wrong final echo {stats['echo_wrong']} | chit-chat that called a tool "
                  f"{stats['chat_called']}/{len(test_words)}")

    if a.out:
        out = Path(a.out)
        save_checkpoint(out, m, cfg, TrainConfig(), a.steps, float("nan"))
        tok.save(out.with_name(out.stem + "_tokenizer.json"))
        print(f"saved {out} and {out.with_name(out.stem + '_tokenizer.json')}")

    # one transcript to show what happens
    m_msgs = run_agent(chat_fn, [{"role": "user", "content": "What is 73*58?"}], tools)
    print("\nexample:", " -> ".join(m_msgs.trace), f"(true {73 * 58})")


if __name__ == "__main__":
    main()
