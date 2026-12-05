"""Chapter 7b — Tool calling (function calling) and a minimal agent loop.

A language model can only produce text. "Tool use" is a *convention* on top of that text:

    1. the prompt lists the tools the model may call                 <tools>add(a,b) mul(a,b)</tools>
    2. instead of answering, the model writes a structured call      <tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call>
    3. YOUR code parses it, runs the real function, and feeds the result back as a new turn
                                                                     <tool_response>1786</tool_response>
    4. the model reads the result and answers (or calls another tool)  -> "1786"

Steps 2-4 repeated until the model answers without a call is the classic agent loop
(ReAct, Yao et al. 2022: think -> act -> observe -> repeat). Hosted APIs (OpenAI, Anthropic) and open
models (Qwen, Llama 3.1, Hermes, Mistral) all work this way; they differ only in the exact tags and
in whether the call is wrapped in special tokens. We use the Hermes / Qwen2.5 text tags
`<tool_call>…</tool_call>` and `<tool_response>…</tool_response>` so no new special tokens (and no
new tokenizer) are needed: the model learns the tags from SFT like any other text.

Pieces:

  Tool / tool_schema     a Python function + its OpenAI "function" JSON schema
  render_tools           the compact tool list put at the start of the prompt
  format_tool_chat       chat template with system / user / assistant(+tool_calls) / tool roles
  parse_tool_calls       generated text -> (content, OpenAI-style tool_calls, parse errors)
  encode_conversation    token ids + labels where ONLY the assistant's turns are trained on
  sft_conversations      SFT on multi-turn tool trajectories (the model learns when and how to call)
  chat_with_tools        one assistant turn from a local model: generate, parse
  run_agent              the loop: ask -> execute every call -> append results -> ask again
  http_chat_fn           plug `run_agent` into any OpenAI-compatible server (ours: `llm.serve`)

The server (`llm/serve.py`) uses `format_tool_chat` + `parse_tool_calls` when a request carries
`tools` or tool messages, and returns `message.tool_calls` with `finish_reason: "tool_calls"` exactly
like the OpenAI API, so the same agent code drives our tiny model or a hosted one.

Opt-in: requests without tools render with the original `format_chat`; nothing else changes.
"""
from __future__ import annotations

import inspect
import json
import random
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .finetune import _pad_batch

CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
RESP_OPEN, RESP_CLOSE = "<tool_response>", "</tool_response>"
TOOL_CALL_RE = re.compile(re.escape(CALL_OPEN) + r"(.*?)" + re.escape(CALL_CLOSE), re.DOTALL)


# ----------------------------------------------------------------- tools and schemas
@dataclass
class Tool:
    """A callable the model may use. `parameters` is a JSON schema; inferred from the signature if None."""
    name: str
    fn: Callable[..., Any]
    description: str = ""
    parameters: dict | None = None

    def __post_init__(self):
        if self.parameters is None:
            types = {int: "integer", float: "number", bool: "boolean", "int": "integer", "float": "number",
                     "bool": "boolean"}       # strings: annotations under `from __future__ import annotations`
            props = {}
            for p in inspect.signature(self.fn).parameters.values():
                props[p.name] = {"type": types.get(p.annotation, "string")}
            self.parameters = {"type": "object", "properties": props, "required": list(props)}
        if not self.description:
            self.description = (inspect.getdoc(self.fn) or "").split("\n")[0]

    def __call__(self, **kwargs):
        return self.fn(**kwargs)


def tool_schema(tool: Tool) -> dict:
    """OpenAI `tools=[...]` entry for one tool."""
    return {"type": "function",
            "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters}}


def render_tools(tools: list[dict], descriptions: bool = False) -> str:
    """OpenAI tool schemas -> one compact line: `<tools>add(a,b) mul(a,b)</tools>`.

    Real templates dump the full JSON schemas (hundreds of tokens per tool); a 128-token nano model
    can't afford that, so by default only names and parameter names are shown."""
    parts = []
    for t in tools:
        f = t.get("function", t)
        args = ",".join(f.get("parameters", {}).get("properties", {}))
        desc = f": {f['description']}" if descriptions and f.get("description") else ""
        parts.append(f"{f['name']}({args}){desc}")
    return "<tools>" + (" ; " if descriptions else " ").join(parts) + "</tools>"


def _call_text(call: dict) -> str:
    """One OpenAI tool_call -> `<tool_call>{"name":..,"arguments":{..}}</tool_call>` (compact JSON)."""
    f = call.get("function", call)
    args = f.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    body = json.dumps({"name": f["name"], "arguments": args}, separators=(",", ":"))
    return f"{CALL_OPEN}{body}{CALL_CLOSE}"


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list)):
        return json.dumps(content, separators=(",", ":"))
    return str(content)


# ----------------------------------------------------------------- chat template
def conversation_segments(messages: list[dict], tools: list[dict] | None = None,
                          add_generation_prompt: bool = False) -> list[tuple[str, bool]]:
    """The tool chat template as (text, is_assistant_output) pieces; their concatenation is the prompt.

        <|bos|>[<tools>…</tools>][system text]
        <|user|>question
        <|assistant|>[text]<tool_call>{…}</tool_call>…<|eos|>      <- trained on (True)
        <|user|><tool_response>result</tool_response>               <- a `tool` message
        <|assistant|>final answer<|eos|>                            <- trained on (True)

    Tool results go back in a user turn (Qwen2.5 does the same) because the tokenizer has no
    `<|tool|>` token; consecutive tool messages share one user turn. Every boundary is a special
    token, so encoding the pieces separately gives exactly the ids of the whole string.

    An assistant message with `"train": False` is rendered as usual but marked not-trained: a
    deliberately wrong call in an error-recovery trajectory (`llm/multistep.py`) must be *seen* in
    the context, never *learned*."""
    head = "<|bos|>"
    if tools:
        head += render_tools(tools)
    segs: list[tuple[str, bool]] = []
    prev_tool = False
    for m in messages:
        role, text = m["role"], _content_text(m.get("content"))
        if role == "system":
            head += text
            continue
        if role == "tool":
            resp = f"{RESP_OPEN}{text}{RESP_CLOSE}"
            segs.append((resp if prev_tool else "<|user|>" + resp, False))
            prev_tool = True
            continue
        prev_tool = False
        if role == "user":
            segs.append(("<|user|>" + text, False))
        elif role == "assistant":
            out = text + "".join(_call_text(c) for c in (m.get("tool_calls") or []))
            segs.append(("<|assistant|>", False))
            segs.append((out + "<|eos|>", m.get("train", True)))
        else:
            raise ValueError(f"unknown role {role!r}")
    if add_generation_prompt:
        segs.append(("<|assistant|>", False))
    return [(head, False)] + segs


def format_tool_chat(messages: list[dict], tools: list[dict] | None = None,
                     add_generation_prompt: bool = False) -> str:
    """Render a conversation with tools (see `conversation_segments`)."""
    return "".join(t for t, _ in conversation_segments(messages, tools, add_generation_prompt))


# ----------------------------------------------------------------- parsing the model's output
def parse_tool_calls(text: str) -> tuple[str, list[dict], list[str]]:
    """Generated text -> (remaining content, OpenAI-style tool_calls, errors).

    Each `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` becomes
    {"id": "call_…", "type": "function", "function": {"name": ..., "arguments": "<json string>"}}
    (OpenAI sends arguments as a *string*). Malformed calls are reported in `errors` and dropped, so a
    small model's broken JSON becomes a normal text answer instead of crashing the server. An opening
    tag that never closes (generation hit max_tokens) is also an error."""
    calls, errors = [], []
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict):
                raise TypeError("name must be a string and arguments an object")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            errors.append(f"bad tool call {raw!r}: {e}")
            continue
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))}})
    content = TOOL_CALL_RE.sub("", text)
    if CALL_OPEN in content:
        errors.append("unterminated <tool_call>")
        content = content[: content.index(CALL_OPEN)]
    return content.strip(), calls, errors


# ----------------------------------------------------------------- SFT on tool trajectories
def encode_conversation(tokenizer, messages: list[dict], tools: list[dict] | None = None,
                        max_len: int | None = None) -> tuple[list[int], list[int]]:
    """ids and labels (-100 = not trained) for a whole multi-turn trajectory.

    Only assistant outputs are learned: the calls it makes and the answers it gives. The tool
    results are *inputs* — the model must read them, never predict them (it can't know 47*38)."""
    ids, labels = [], []
    for text, train in conversation_segments(messages, tools):
        t = tokenizer.encode(text)
        ids += t
        labels += t if train else [-100] * len(t)
    if max_len is not None:
        ids, labels = ids[: max_len + 1], labels[: max_len + 1]
    return ids, labels


def sft_conversations(model, tokenizer, conversations: list[dict], steps: int = 200, batch_size: int = 16,
                      lr: float = 1e-3, device: str = "cpu", log=print):
    """SFT on [{"messages": [...], "tools": [...] (optional)}, ...] — the multi-turn sibling of `finetune.sft`."""
    model.to(device).train()
    T = model.cfg.context_length
    full = [encode_conversation(tokenizer, c["messages"], c.get("tools")) for c in conversations]
    rows = [(ids[: T + 1], labels[: T + 1]) for ids, labels in full]
    cut = sum(len(ids) > T + 1 for ids, _ in full)
    if cut:   # the end of a trajectory (the retry, the final answer) silently never gets trained
        log(f"tool-sft warning: {cut}/{len(rows)} conversations are longer than context_length={T} and truncated")
    pad = tokenizer.token_id("<|pad|>")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for step in range(steps):
        x, y = _pad_batch(random.sample(rows, min(batch_size, len(rows))), pad)
        _, loss = model(x.to(device), y.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"tool-sft step {step:4d} | loss {loss.item():.4f}")
    return model


# ----------------------------------------------------------------- one turn, the loop
@torch.no_grad()
def chat_with_tools(model, tokenizer, messages: list[dict], tools: list[dict] | None = None,
                    max_new_tokens: int = 96, temperature: float = 0.0, top_p: float | None = 0.95,
                    repetition_penalty: float = 1.0) -> dict:
    """Generate one assistant message from a local model: {"role", "content", "tool_calls", "errors", ...}.

    Defaults are greedy and without repetition penalty: penalising repeats corrupts JSON and copied
    numbers ("47" -> "4" after a "4" was already used)."""
    from .generate import stream
    device = next(model.parameters()).device
    prompt = format_tool_chat(messages, tools, add_generation_prompt=True)
    x = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = list(stream(model, x, max_new_tokens, temperature, None, top_p, repetition_penalty,
                      stop_ids={tokenizer.token_id("<|eos|>")}))
    text = tokenizer.decode(out)
    content, calls, errors = parse_tool_calls(text) if tools else (text, [], [])
    return {"role": "assistant", "content": content if (content or not calls) else None,
            "tool_calls": calls or None, "errors": errors, "prompt_tokens": x.shape[1],
            "completion_tokens": len(out), "raw": text}


@dataclass
class AgentResult:
    answer: str | None                       # final text, or None if max_turns ran out
    messages: list[dict]                     # the full transcript (user, assistant, tool, …)
    tool_calls: int = 0                      # calls executed
    tool_errors: int = 0                     # unknown tool / bad arguments / exceptions
    turns: int = 0                           # model calls made
    trace: list[str] = field(default_factory=list)


def execute_call(call: dict, tools: dict[str, Tool]) -> tuple[str, bool]:
    """Run one OpenAI-style tool call. Returns (result text, ok). Errors become text for the model."""
    f = call["function"]
    tool = tools.get(f["name"])
    if tool is None:
        return f"error: unknown tool {f['name']!r}", False
    try:
        args = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
        return _content_text(tool(**args)), True
    except Exception as e:  # noqa: BLE001 — anything the tool raises is reported back to the model
        # a remote tool (llm/mcp.py) already formatted its error: show it as-is, like a local one
        msg = getattr(e, "tool_message", None) or f"{type(e).__name__}: {e}"
        return f"error: {msg}", False


def run_agent(chat_fn: Callable[[list[dict], list[dict]], dict], messages: list[dict], tools: list[Tool],
              max_turns: int = 4, max_consecutive_errors: int | None = None) -> AgentResult:
    """The agent loop. `chat_fn(messages, tool_schemas) -> assistant message` is a local model
    (`lambda m, t: chat_with_tools(model, tok, m, t)`) or any OpenAI-compatible server (`http_chat_fn`).

        repeat up to max_turns:
            msg = chat_fn(messages)                 # think
            no tool_calls?  -> msg.content is the answer, stop
            for each call: result = run it         # act
            messages += [msg, tool results]          # observe

    max_consecutive_errors (opt-in): give up (answer None) once that many tool calls in a row have
    failed — a guard against a model stuck retrying the same broken call until max_turns.
    """
    registry = {t.name: t for t in tools}
    schemas = [tool_schema(t) for t in tools]
    msgs = list(messages)
    res = AgentResult(None, msgs)
    streak = 0
    for _ in range(max_turns):
        msg = chat_fn(msgs, schemas)
        res.turns += 1
        calls = msg.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": msg.get("content"), **({"tool_calls": calls} if calls else {})})
        if not calls:
            res.answer = msg.get("content") or ""
            res.trace.append(f"answer: {res.answer!r}")
            return res
        for call in calls:
            out, ok = execute_call(call, registry)
            res.tool_calls += 1
            res.tool_errors += not ok
            res.trace.append(f"{call['function']['name']}({call['function']['arguments']}) -> {out}")
            msgs.append({"role": "tool", "tool_call_id": call["id"], "content": out})
            streak = 0 if ok else streak + 1
        if max_consecutive_errors is not None and streak >= max_consecutive_errors:
            res.trace.append(f"gave up after {streak} consecutive tool errors")
            return res
    return res


def http_chat_fn(client, model: str = "tiny-llm", path: str = "/v1/chat/completions", **params):
    """Adapter: an httpx-style client (`httpx.Client(base_url=...)`, FastAPI's TestClient) -> chat_fn.

    `params` go into every request (temperature, max_tokens, repetition_penalty, ...)."""
    def chat(messages: list[dict], tools: list[dict]) -> dict:
        r = client.post(path, json={"model": model, "messages": messages, "tools": tools, **params})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]
    return chat


# ----------------------------------------------------------------- the toy task (used by the experiment + tests)
def calculator_tools() -> list[Tool]:
    """Three exact integer tools. A nano model is bad at arithmetic but good at copying digits."""
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    def sub(a: int, b: int) -> int:
        """Subtract b from a."""
        return a - b

    def mul(a: int, b: int) -> int:
        """Multiply two integers."""
        return a * b
    return [Tool("add", add), Tool("sub", sub), Tool("mul", mul)]


ARITH_OPS = {"add": ("+", lambda a, b: a + b), "sub": ("-", lambda a, b: a - b), "mul": ("*", lambda a, b: a * b)}


def arithmetic_problems(n: int, seed: int = 0, lo: int = 10, hi: int = 99) -> list[tuple[str, int, int]]:
    """n distinct (op, a, b) with op in add / sub / mul and lo <= a, b <= hi."""
    probs = [(op, a, b) for op in ARITH_OPS for a in range(lo, hi + 1) for b in range(lo, hi + 1)]
    random.Random(seed).shuffle(probs)
    return probs[:n]


def arithmetic_question(op: str, a: int, b: int) -> str:
    return f"What is {a}{ARITH_OPS[op][0]}{b}?"


def arithmetic_answer(op: str, a: int, b: int) -> int:
    return ARITH_OPS[op][1](a, b)


def tool_trajectory(op: str, a: int, b: int, tools: list[dict] | None) -> list[dict]:
    """user question -> assistant calls the tool -> tool result -> assistant states it."""
    ans = arithmetic_answer(op, a, b)
    call = {"id": "call_0", "type": "function",
            "function": {"name": op, "arguments": json.dumps({"a": a, "b": b})}}
    return [{"role": "user", "content": arithmetic_question(op, a, b)},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "content": str(ans)},
            {"role": "assistant", "content": str(ans)}]


def direct_trajectory(op: str, a: int, b: int) -> list[dict]:
    """The no-tools baseline: answer the question from the weights."""
    return [{"role": "user", "content": arithmetic_question(op, a, b)},
            {"role": "assistant", "content": str(arithmetic_answer(op, a, b))}]


def chitchat_trajectory(word: str) -> list[dict]:
    """A request that needs no tool: the model must learn *when* to call, not only how."""
    return [{"role": "user", "content": f"Repeat: {word}"}, {"role": "assistant", "content": word}]
