import json

import torch

from helpers import tiny_model, tiny_tok


def calc_schemas():
    from llm.tools import calculator_tools, tool_schema
    return [tool_schema(t) for t in calculator_tools()]


def test_tokenizer_keeps_underscores():
    tok = tiny_tok()
    for s in ["tool_call", "__init__ _x_", '<tool_call>{"snake_case":1}</tool_call>', "a _ b__"]:
        assert tok.decode(tok.encode(s)) == s


def test_tool_schema_from_signature():
    from llm.tools import Tool, tool_schema

    def area(width: float, height: float, unit: str = "m") -> str:
        """Area of a rectangle.

        More text."""
        return f"{width * height}{unit}"
    s = tool_schema(Tool("area", area))
    f = s["function"]
    assert s["type"] == "function" and f["description"] == "Area of a rectangle."
    assert f["parameters"]["properties"] == {"width": {"type": "number"}, "height": {"type": "number"},
                                             "unit": {"type": "string"}}
    assert Tool("area", area)(width=2, height=3) == "6m"


def test_template_layout_and_encoding_matches_whole_string():
    from llm.tools import encode_conversation, format_tool_chat, render_tools, tool_trajectory
    tok, tools = tiny_tok(), calc_schemas()
    assert render_tools(tools) == "<tools>add(a,b) sub(a,b) mul(a,b)</tools>"
    msgs = tool_trajectory("mul", 47, 38, tools)
    text = format_tool_chat(msgs, tools)
    assert text == ('<|bos|><tools>add(a,b) sub(a,b) mul(a,b)</tools><|user|>What is 47*38?<|assistant|>'
                    '<tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call><|eos|>'
                    '<|user|><tool_response>1786</tool_response><|assistant|>1786<|eos|>')
    ids, labels = encode_conversation(tok, msgs, tools)
    assert ids == tok.encode(text)                       # piecewise encoding = whole-string encoding
    trained = tok.decode([i for i, l in zip(ids, labels) if l != -100])
    # only the assistant's call and answer are learned, never the prompt or the tool result
    assert trained == '<tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call><|eos|>1786<|eos|>'
    # generation prompt + consecutive tool results share one user turn + system text after the tool list
    two = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"},
           {"role": "assistant", "content": "", "tool_calls": [
               {"function": {"name": "add", "arguments": '{"a":1,"b":2}'}},
               {"function": {"name": "mul", "arguments": {"a": 3, "b": 4}}}]},
           {"role": "tool", "content": "3"}, {"role": "tool", "content": 12}]
    out = format_tool_chat(two, tools, add_generation_prompt=True)
    assert out.startswith("<|bos|><tools>") and "</tools>Be brief.<|user|>q" in out
    assert out.endswith("<|user|><tool_response>3</tool_response><tool_response>12</tool_response><|assistant|>")
    assert out.count("<tool_call>") == 2


def test_parse_tool_calls():
    from llm.tools import parse_tool_calls
    text = ('Let me compute. <tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>'
            '<tool_call>{"name":"mul","arguments":"{\\"a\\":3,\\"b\\":4}"}</tool_call>'
            '<tool_call>{not json}</tool_call><tool_call>{"arguments":{}}</tool_call>')
    content, calls, errors = parse_tool_calls(text)
    assert content == "Let me compute."
    assert [c["function"]["name"] for c in calls] == ["add", "mul"]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert all(c["type"] == "function" and c["id"].startswith("call_") for c in calls)
    assert len({c["id"] for c in calls}) == 2 and len(errors) == 2
    content, calls, errors = parse_tool_calls('The answer is 5. <tool_call>{"name":"ad')
    assert content == "The answer is 5." and calls == [] and errors == ["unterminated <tool_call>"]
    assert parse_tool_calls("plain answer") == ("plain answer", [], [])


def test_agent_loop_with_scripted_model():
    """The loop logic on its own: a fake chat_fn that plays a two-step plan, plus error handling."""
    from llm.tools import calculator_tools, execute_call, run_agent
    tools = calculator_tools()
    seen = []

    def call(name, **args):
        return {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def scripted(messages, schemas):
        seen.append([m["role"] for m in messages])
        assert [s["function"]["name"] for s in schemas] == ["add", "sub", "mul"]
        n_tool = sum(m["role"] == "tool" for m in messages)
        if n_tool == 0:
            return {"role": "assistant", "content": None, "tool_calls": [call("mul", a=6, b=7), call("nope")]}
        if n_tool == 2:
            return {"role": "assistant", "content": None, "tool_calls": [call("add", a=int(messages[-2]["content"]), b=1)]}
        return {"role": "assistant", "content": f"It is {messages[-1]['content']}"}

    r = run_agent(scripted, [{"role": "user", "content": "6*7+1?"}], tools)
    assert r.answer == "It is 43"
    assert r.turns == 3 and r.tool_calls == 3 and r.tool_errors == 1     # the unknown tool
    tool_msgs = [m for m in r.messages if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == "42" and tool_msgs[1]["content"].startswith("error: unknown tool")
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_mul", "call_nope", "call_add"]
    assert seen == [["user"], ["user", "assistant", "tool", "tool"], ["user", "assistant", "tool", "tool", "assistant", "tool"]]
    # a tool that raises becomes an error message for the model, not a crash
    out, ok = execute_call(call("add", a="x", b=1), {t.name: t for t in tools})
    assert not ok and out.startswith("error: TypeError")
    out, ok = execute_call({"function": {"name": "add", "arguments": "{oops"}}, {t.name: t for t in tools})
    assert not ok and out.startswith("error: JSONDecodeError")
    # max_turns stops a model that never answers
    forever = lambda m, s: {"role": "assistant", "content": None, "tool_calls": [call("add", a=1, b=1)]}  # noqa: E731
    r = run_agent(forever, [{"role": "user", "content": "loop"}], tools, max_turns=3)
    assert r.answer is None and r.turns == 3 and r.tool_calls == 3


def test_server_returns_tool_calls_and_accepts_tool_messages():
    """The OpenAI wire format, with a model whose generation we control (it always writes a call)."""
    from fastapi.testclient import TestClient

    from llm.serve import build_app
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size).eval()
    target = tok.encode('<tool_call>{"name":"add","arguments":{"a":2,"b":3}}</tool_call>') + [tok.token_id("<|eos|>")]
    prompts = []

    def forced_forward(idx, targets=None, cache=None, **kw):       # emit `target`, one token per call
        if cache is not None:
            cache.length += idx.shape[1]
        prompts.append(idx.shape[1])
        k = min(len(prompts) - 1, len(target) - 1)
        logits = torch.full((idx.shape[0], idx.shape[1], tok.vocab_size), -1e4)
        logits[:, -1, target[k]] = 1e4
        return logits, None
    model.forward = forced_forward
    model.new_cache = lambda: type("C", (), {"length": 0})()
    client = TestClient(build_app(model, tok))
    req = {"messages": [{"role": "user", "content": "2+3?"}], "tools": calc_schemas(),
           "temperature": 0, "repetition_penalty": 1.0, "max_tokens": 80}
    body = client.post("/v1/chat/completions", json=req).json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    (c,) = choice["message"]["tool_calls"]
    assert c["function"] == {"name": "add", "arguments": '{"a":2,"b":3}'}
    # streaming with tools: content delta, tool_calls delta, finish_reason, [DONE]
    prompts.clear()
    events = [l[6:] for l in client.post("/v1/chat/completions", json={**req, "stream": True}).text.split("\n")
              if l.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "add"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    # tool_choice="none": no tool list in the prompt, raw text back, finish "stop"
    prompts.clear()
    body = client.post("/v1/chat/completions", json={**req, "tool_choice": "none"}).json()
    assert body["choices"][0]["finish_reason"] == "stop" and "<tool_call>" in body["choices"][0]["message"]["content"]
    # a follow-up request with the assistant's call and the tool result is accepted
    prompts.clear()
    follow = req["messages"] + [{"role": "assistant", "content": None, "tool_calls": [c]},
                                {"role": "tool", "tool_call_id": c["id"], "content": "5"}]
    r = client.post("/v1/chat/completions", json={**req, "messages": follow})
    from llm.tools import format_tool_chat
    want = tok.encode(format_tool_chat([*follow[:2], {**follow[2], "tool_call_id": None}], req["tools"], True))
    assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == len(want)


def test_plain_requests_unchanged():
    """Without tools the server renders the original template and returns plain text."""
    from fastapi.testclient import TestClient

    from llm.finetune import format_chat
    from llm.generate import stream
    from llm.serve import build_app
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size).eval()
    client = TestClient(build_app(model, tok))
    msgs = [{"role": "user", "content": "hi there"}]
    body = client.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 6, "temperature": 0}).json()
    x = torch.tensor([tok.encode(format_chat(msgs, add_generation_prompt=True))])
    ref = tok.decode(list(stream(model, x, 6, 0.0, 50, 0.95, stop_ids={tok.token_id("<|eos|>")})))
    assert body["choices"][0]["message"] == {"role": "assistant", "content": ref}
    assert body["choices"][0]["finish_reason"] == "stop" and body["usage"]["prompt_tokens"] == x.shape[1]


def test_sft_teaches_tool_use_end_to_end_through_the_server():
    """Overfit a tiny model on 4 trajectories; the agent loop over HTTP then solves them,
    and the local and HTTP paths produce the same message."""
    from fastapi.testclient import TestClient

    from llm.config import ModelConfig
    from llm.model import GPT
    from llm.serve import build_app
    from llm.tokenizer import BPETokenizer
    from llm.tools import (calculator_tools, chat_with_tools, chitchat_trajectory, http_chat_fn, run_agent,
                           sft_conversations, tool_trajectory)
    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)
    tools = calculator_tools()
    schemas = calc_schemas()
    probs = [("mul", 47, 38), ("add", 12, 81), ("sub", 90, 25)]
    convs = [{"messages": tool_trajectory(*p, schemas), "tools": schemas} for p in probs]
    convs.append({"messages": chitchat_trajectory("owl"), "tools": schemas})
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                            context_length=192))
    sft_conversations(model, tok, convs, steps=200, batch_size=4, lr=3e-3, log=lambda *_: None)
    model.eval()
    client = TestClient(build_app(model, tok))
    chat_fn = http_chat_fn(client, temperature=0.0, repetition_penalty=1.0, max_tokens=96)
    for op, a, b in probs:
        r = run_agent(chat_fn, [{"role": "user", "content": f"What is {a}{'+-*'[['add', 'sub', 'mul'].index(op)]}{b}?"}],
                      tools)
        want = str({"add": a + b, "sub": a - b, "mul": a * b}[op])
        assert r.answer == want and r.tool_calls == 1 and r.tool_errors == 0
        assert json.loads(r.messages[1]["tool_calls"][0]["function"]["arguments"]) == {"a": a, "b": b}
    r = run_agent(chat_fn, [{"role": "user", "content": "Repeat: owl"}], tools)
    assert r.answer == "owl" and r.tool_calls == 0
    q = [{"role": "user", "content": "What is 47*38?"}]
    local = chat_with_tools(model, tok, q, schemas)
    remote = chat_fn(q, schemas)
    assert local["tool_calls"][0]["function"] == remote["tool_calls"][0]["function"]
