"""A tool-calling agent over any OpenAI-compatible chat API — your server or a hosted one.

    python -m llm.serve --ckpt checkpoints/tools.pt --tokenizer checkpoints/tools_tokenizer.json   # terminal 1
    python scripts/agent.py "What is 47*38?"                                                         # terminal 2
    python scripts/agent.py                                   # interactive
    python scripts/agent.py --base-url https://api.openai.com --model gpt-4o-mini --api-key $OPENAI_API_KEY
    python scripts/agent.py --mcp "python -m llm.mcp --calculator" "What is 47*38?"   # tools from an MCP server

The tools are the three calculator functions from `llm/tools.py`; add your own with `Tool("name", fn)`,
or take them from one or more MCP servers (`--mcp CMD`, repeatable; see `llm/mcp.py`).
Each step of the loop is printed: the calls the model makes, what the tools return, the answer.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.mcp import mcp_tools  # noqa: E402
from llm.tools import calculator_tools, http_chat_fn, run_agent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="tiny-llm")
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--mcp", action="append", default=[], metavar="CMD",
                    help="launch an MCP server with this command and use its tools (repeatable)")
    a = ap.parse_args()
    import httpx
    client = httpx.Client(base_url=a.base_url, headers={"Authorization": f"Bearer {a.api_key}"}, timeout=120)
    extra = {"repetition_penalty": 1.0} if a.model == "tiny-llm" else {}   # non-standard field: ours only
    chat_fn = http_chat_fn(client, model=a.model, temperature=a.temperature, max_tokens=96, **extra)
    clients = []
    if a.mcp:
        tools, clients = mcp_tools(a.mcp)
        print(f"MCP tools: {', '.join(t.name for t in tools)}")
    else:
        tools = calculator_tools()

    def ask(q):
        r = run_agent(chat_fn, [{"role": "user", "content": q}], tools, max_turns=a.max_turns)
        for line in r.trace:
            print("  ", line)
        print(r.answer if r.answer is not None else f"(no answer after {r.turns} turns)")

    try:
        if a.question:
            ask(a.question)
            return
        while True:
            try:
                q = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                ask(q)
    finally:
        for c in clients:
            c.close()


if __name__ == "__main__":
    main()
