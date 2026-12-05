"""Chapter 7d — Multi-step agents: chained tool calls and learning to recover from tool errors.

`llm/tools.py` taught a model ONE call per question: ask -> call -> read -> answer. Real agent work
is a *chain* where each step depends on the last result, and real tools fail:

    What is (47+12)*38?
    <tool_call>{"name":"add","arguments":{"a":47,"b":12}}</tool_call>    step 1
    <tool_response>59</tool_response>
    <tool_call>{"name":"mul","arguments":{"a":59,"b":38}}</tool_call>    step 2 copies 59 from the result
    <tool_response>2242</tool_response>
    2242

Two kinds of failure appear in the middle of such a chain:

  environment errors   the tool itself fails (timeout, rate limit, 503). The right move is to retry
                       the *same* call.        error: ToolUnavailable: service busy, retry
  the model's mistakes a wrong tool name or wrong argument names. The right move is to read the
                       error and issue a *corrected* call.
                                               error: unknown tool 'times'
                                               error: TypeError: ...unexpected keyword argument 'x'

A model trained only on perfect trajectories has never seen an `error:` in a tool response, so it
does whatever its weights happen to do (usually: answers with garbage). The fix used for real
agents (Toolformer-style data, AgentTuning, the error-recovery traces in Llama 3 / Qwen tool SFT,
SWE-agent trajectories) is simply to put failures in the SFT data, followed by the recovery:

    inject_error(...)   insert one failure + the recovery into a clean trajectory. The error text is
                        produced by the real `execute_call`, so training and deployment see the same
                        strings.
    LOSS MASKING        a deliberately wrong call is marked `"train": False` (see
                        `tools.conversation_segments`): the model reads it in the context but is never
                        trained to *produce* it — only the correction is learned. For an environment
                        error the first call was correct, so it stays trained.

Evaluation harness (deterministic, seeded):

    flaky_tools(tools, p)          every call fails with probability p (environment errors)
    corrupting_chat_fn(chat_fn, p) with probability p the model's call is replaced by a typical
                                   mistake (simulates the model's own errors, at most once per episode)

Everything here is opt-in: nothing in the default code path changes.
"""
from __future__ import annotations

import json
import random
from typing import Callable

from .tools import ARITH_OPS, Tool, execute_call, tool_trajectory

ERROR_KINDS = ("transient", "bad_name", "bad_args")
WRONG_NAMES = {"add": "plus", "sub": "minus", "mul": "times"}   # plausible names the model might invent


class ToolUnavailable(RuntimeError):
    """An environment failure: the tool is fine, the call was fine, just try again."""


# ----------------------------------------------------------------- the chained task
def chained_problems(n: int, seed: int = 0, lo: int = 10, hi: int = 99,
                     exclude: set | None = None) -> list[tuple[str, int, int, str, int]]:
    """n distinct (op1, a, b, op2, c) meaning (a op1 b) op2 c, with lo <= a, b, c <= hi."""
    rng, seen, out = random.Random(seed), set(exclude or ()), []
    ops = list(ARITH_OPS)
    while len(out) < n:
        p = (rng.choice(ops), rng.randint(lo, hi), rng.randint(lo, hi), rng.choice(ops), rng.randint(lo, hi))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def chained_question(op1: str, a: int, b: int, op2: str, c: int) -> str:
    return f"What is ({a}{ARITH_OPS[op1][0]}{b}){ARITH_OPS[op2][0]}{c}?"


def chained_answer(op1: str, a: int, b: int, op2: str, c: int) -> int:
    return ARITH_OPS[op2][1](ARITH_OPS[op1][1](a, b), c)


def _call(name: str, args: dict, i: int) -> dict:
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))}}


def chained_trajectory(op1: str, a: int, b: int, op2: str, c: int) -> list[dict]:
    """user -> call op1(a, b) -> r1 -> call op2(r1, c) -> r2 -> answer r2. Step 2 depends on step 1."""
    r1 = ARITH_OPS[op1][1](a, b)
    r2 = ARITH_OPS[op2][1](r1, c)
    return [{"role": "user", "content": chained_question(op1, a, b, op2, c)},
            {"role": "assistant", "content": None, "tool_calls": [_call(op1, {"a": a, "b": b}, 0)]},
            {"role": "tool", "tool_call_id": "call_0", "content": str(r1)},
            {"role": "assistant", "content": None, "tool_calls": [_call(op2, {"a": r1, "b": c}, 1)]},
            {"role": "tool", "tool_call_id": "call_1", "content": str(r2)},
            {"role": "assistant", "content": str(r2)}]


# ----------------------------------------------------------------- failures and recoveries
def mistake_call(call: dict, kind: str) -> dict:
    """A typical small-model mistake on `call`: an invented tool name or the wrong argument names."""
    f = call["function"]
    args = json.loads(f["arguments"])
    if kind == "bad_name":
        return {**call, "function": {"name": WRONG_NAMES.get(f["name"], f["name"] + "_"), "arguments": f["arguments"]}}
    if kind == "bad_args":
        renamed = dict(zip(("x", "y", "z"), args.values()))
        return {**call, "function": {"name": f["name"], "arguments": json.dumps(renamed, separators=(",", ":"))}}
    raise ValueError(f"not a model mistake: {kind!r}")


def _always_down(tool: Tool) -> Tool:
    def down(**_):
        raise ToolUnavailable("service busy, retry")
    return Tool(tool.name, down, tool.description, tool.parameters)


def inject_error(messages: list[dict], tools: list[Tool], kind: str, rng: random.Random) -> list[dict]:
    """Insert one failure + recovery before a random tool-calling assistant turn of a clean trajectory.

        ... <assistant> call            ->   ... <assistant> call or mistake   (mistake: "train": False)
                                                 <tool> error: ...             (text from execute_call)
                                                 <assistant> call               (the recovery, trained)
    """
    steps = [i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls")]
    i = rng.choice(steps)
    good = messages[i]["tool_calls"][0]
    registry = {t.name: t for t in tools}
    if kind == "transient":
        attempt, train = good, True                    # the call was right; the world failed
        err, _ = execute_call(attempt, {k: _always_down(t) for k, t in registry.items()})
    else:
        attempt, train = mistake_call(good, kind), False   # seen, never learned
        err, ok = execute_call(attempt, registry)
        assert not ok, "a mistake must fail"
    attempt = {**attempt, "id": good["id"] + "_err"}
    failed = [{"role": "assistant", "content": None, "tool_calls": [attempt], "train": train},
              {"role": "tool", "tool_call_id": attempt["id"], "content": err}]
    return messages[:i] + failed + messages[i:]


def agent_dataset(single: list[tuple], chained: list[tuple], tools: list[Tool], error_frac: float = 0.0,
                  kinds: tuple[str, ...] = ERROR_KINDS, seed: int = 0) -> list[dict]:
    """SFT conversations: one-step and two-step trajectories; `error_frac` of them get one injected
    failure (kinds cycled evenly) followed by the recovery. error_frac=0 -> the clean baseline."""
    rng = random.Random(seed)
    from .tools import tool_schema
    schemas = [tool_schema(t) for t in tools]
    convs = [tool_trajectory(*p, schemas) for p in single] + [chained_trajectory(*p) for p in chained]
    rng.shuffle(convs)
    n_err = round(error_frac * len(convs))
    for j in range(n_err):
        convs[j] = inject_error(convs[j], tools, kinds[j % len(kinds)], rng)
    rng.shuffle(convs)
    return [{"messages": c, "tools": schemas} for c in convs]


# ----------------------------------------------------------------- evaluation harness
def flaky_tools(tools: list[Tool], p: float, seed: int = 0) -> list[Tool]:
    """Wrap tools so every call fails with probability p (one shared, seeded RNG -> reproducible)."""
    rng = random.Random(seed)

    def wrap(t: Tool) -> Tool:
        def fn(**kw):
            if rng.random() < p:
                raise ToolUnavailable("service busy, retry")
            return t.fn(**kw)
        return Tool(t.name, fn, t.description, t.parameters)
    return [wrap(t) for t in tools]


def corrupting_chat_fn(chat_fn: Callable, p: float, seed: int = 0,
                       kinds: tuple[str, ...] = ("bad_name", "bad_args")) -> Callable:
    """Wrap a chat_fn: with probability p the model's first tool call in a turn is replaced by a
    mistake — at most once per episode (only while no tool error is in the transcript yet), so the
    question measured is "does the model recover from ONE mistake?"."""
    rng = random.Random(seed)

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        msg = chat_fn(messages, tools)
        calls = msg.get("tool_calls") or []
        clean_so_far = not any(m["role"] == "tool" and str(m.get("content", "")).startswith("error:") for m in messages)
        if calls and clean_so_far and rng.random() < p:
            msg = {**msg, "tool_calls": [mistake_call(calls[0], rng.choice(kinds))] + calls[1:]}
        return msg
    return chat
