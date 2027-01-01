"""Same agent, same model — tools in-process vs tools behind an MCP server. What changes?

    python scripts/tool_calling_experiment.py --out checkpoints/tools.pt     # train the tool-calling model once
    python scripts/mcp_experiment.py --ckpt checkpoints/tools.pt             # the table in docs/advanced/mcp.md

Three ways to run the held-out 2-digit add / sub / mul questions of `tool_calling_experiment.py`:

  local        run_agent + chat_with_tools, the calculator functions imported from llm/tools.py
  mcp          the same, but the tools come from `python -m llm.mcp --calculator` (a subprocess, JSON-RPC on stdio)
  http+mcp     the model behind the OpenAI-compatible server (llm.serve, in-process TestClient) and the tools
               behind MCP — the full stack `scripts/agent.py --mcp ...` uses

It reports accuracy, whether every transcript is identical to the local one, and the cost of a tool call
(in-process function vs a stdio round trip) next to the cost of one model turn.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.mcp import mcp_tools  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.tools import (arithmetic_answer, arithmetic_problems, arithmetic_question, calculator_tools,  # noqa: E402
                       chat_with_tools, http_chat_fn, run_agent, tool_schema)
from llm.trainer import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/tools.pt")
    ap.add_argument("--tokenizer", default=None, help="default: <ckpt stem>_tokenizer.json")
    ap.add_argument("--n-train", type=int, default=9000, help="must match the training run (test split)")
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench-calls", type=int, default=2000)
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    tok = BPETokenizer.load(a.tokenizer or ckpt.with_name(ckpt.stem + "_tokenizer.json"))
    model = load_checkpoint(ckpt).eval()

    probs = arithmetic_problems(a.n_train + 3 * a.n_test, seed=a.seed)    # same split as the training script
    rest, test = probs[a.n_train:], []
    for op in ("add", "sub", "mul"):
        test += [p for p in rest if p[0] == op][: a.n_test // 3]

    remote, clients = mcp_tools([[sys.executable, "-m", "llm.mcp", "--calculator"]])
    try:
        local_fn = lambda m, t: chat_with_tools(model, tok, m, t)  # noqa: E731
        from fastapi.testclient import TestClient

        from llm.serve import build_app
        http_fn = http_chat_fn(TestClient(build_app(model, tok)), temperature=0.0, repetition_penalty=1.0,
                               max_tokens=96)
        arms = {"local": (local_fn, calculator_tools()), "mcp": (local_fn, remote), "http+mcp": (http_fn, remote)}
        transcripts = {}
        for name, (fn, tools) in arms.items():
            t0, ok, calls, errs, runs = time.time(), 0, 0, 0, []
            for op, x, y in test:
                r = run_agent(fn, [{"role": "user", "content": arithmetic_question(op, x, y)}], tools)
                ok += (r.answer or "").strip() == str(arithmetic_answer(op, x, y))
                calls, errs = calls + r.tool_calls, errs + r.tool_errors
                runs.append(r.trace)
            dt = time.time() - t0
            transcripts[name] = runs
            same = sum(t == ref for t, ref in zip(runs, transcripts["local"]))
            print(f"{name:9s} accuracy {100 * ok / len(test):5.1f}% | tool calls {calls} | tool errors {errs} | "
                  f"traces identical to local {same}/{len(test)} | {1000 * dt / len(test):.1f} ms / question")

        # what one tool call costs, in isolation
        mul_local = calculator_tools()[2]
        mul_remote = {t.name: t for t in remote}["mul"]
        for name, f in (("in-process call", mul_local), ("MCP stdio call", mul_remote)):
            t0 = time.perf_counter()
            for i in range(a.bench_calls):
                f(a=i, b=7)
            print(f"{name:16s} {1e6 * (time.perf_counter() - t0) / a.bench_calls:8.1f} µs / call")
        msgs = [{"role": "user", "content": arithmetic_question(*test[0])}]
        t0 = time.perf_counter()
        schemas = [tool_schema(t) for t in remote]
        for _ in range(20):
            local_fn(msgs, schemas)
        print(f"{'one model turn':16s} {1e6 * (time.perf_counter() - t0) / 20:8.1f} µs (greedy, until <|eos|>)")
    finally:
        for c in clients:
            c.close()


if __name__ == "__main__":
    main()
