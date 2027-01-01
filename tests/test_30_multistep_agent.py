import json
import random

import torch

from helpers import tiny_tok


def _schemas():
    from llm.tools import calculator_tools, tool_schema
    return [tool_schema(t) for t in calculator_tools()]


def test_chained_task_and_trajectory():
    from llm.multistep import chained_answer, chained_problems, chained_question, chained_trajectory
    from llm.tools import format_tool_chat
    probs = chained_problems(200, seed=1)
    assert len(set(probs)) == 200 and all(10 <= x <= 99 for p in probs for x in (p[1], p[2], p[4]))
    held = chained_problems(50, seed=2, exclude=set(probs))
    assert not set(held) & set(probs)
    assert chained_question("add", 47, 12, "mul", 38) == "What is (47+12)*38?"
    assert chained_answer("add", 47, 12, "mul", 38) == 2242
    msgs = chained_trajectory("add", 47, 12, "mul", 38)
    text = format_tool_chat(msgs, _schemas())
    # step 2 copies step 1's result into its arguments
    assert ('<tool_call>{"name":"add","arguments":{"a":47,"b":12}}</tool_call><|eos|><|user|><tool_response>59'
            '</tool_response><|assistant|><tool_call>{"name":"mul","arguments":{"a":59,"b":38}}</tool_call>') in text
    assert text.endswith("<tool_response>2242</tool_response><|assistant|>2242<|eos|>")


def test_untrained_assistant_turn_is_masked_and_default_unchanged():
    from llm.multistep import chained_trajectory
    from llm.tools import encode_conversation
    tok, tools = tiny_tok(), _schemas()
    msgs = chained_trajectory("sub", 50, 8, "add", 11)
    ids, labels = encode_conversation(tok, msgs, tools)
    masked = [dict(m) for m in msgs]
    masked[1]["train"] = False                                     # the first call: seen, not learned
    ids2, labels2 = encode_conversation(tok, masked, tools)
    assert ids2 == ids                                             # rendering is identical
    trained = tok.decode([i for i, l in zip(ids2, labels2) if l != -100])
    assert '"a":50' not in trained and '"a":42' in trained and trained.endswith("53<|eos|>")
    explicit = [dict(m, train=True) if m["role"] == "assistant" else m for m in msgs]
    assert encode_conversation(tok, explicit, tools) == (ids, labels)   # train=True == default


def test_inject_error_kinds_use_real_error_text():
    from llm.multistep import chained_trajectory, inject_error
    from llm.tools import calculator_tools, execute_call
    tools = calculator_tools()
    clean = chained_trajectory("add", 47, 12, "mul", 38)
    for kind, expect, train in [("transient", "error: ToolUnavailable: service busy, retry", True),
                                ("bad_name", "error: unknown tool", False),
                                ("bad_args", "unexpected keyword argument 'x'", False)]:
        out = inject_error(clean, tools, kind, random.Random(3))
        assert len(out) == len(clean) + 2 and out[-1] == clean[-1]
        i = next(j for j, m in enumerate(out) if m["role"] == "tool" and m["content"].startswith("error:"))
        bad, err, retry = out[i - 1], out[i], out[i + 1]
        assert expect in err["content"] and bad["train"] is train and "train" not in retry
        # the recovery is the correct call and it succeeds
        assert execute_call(retry["tool_calls"][0], {t.name: t for t in tools})[1]
        if kind == "transient":
            assert bad["tool_calls"][0]["function"] == retry["tool_calls"][0]["function"]   # retry the same call
    assert "train" not in json.dumps(clean)                          # the input was not mutated


def test_agent_dataset_mix():
    from llm.multistep import agent_dataset, chained_problems
    from llm.tools import arithmetic_problems, calculator_tools
    tools = calculator_tools()
    single, chained = arithmetic_problems(20, seed=0), chained_problems(40, seed=0)
    clean = agent_dataset(single, chained, tools, 0.0)
    noisy = agent_dataset(single, chained, tools, 0.3, seed=0)

    def n_err(ds):
        return sum(any(m["role"] == "tool" and m["content"].startswith("error:") for m in c["messages"]) for c in ds)
    assert len(clean) == len(noisy) == 60 and n_err(clean) == 0 and n_err(noisy) == 18
    masked = sum(m.get("train") is False for c in noisy for m in c["messages"])
    assert masked == 12                                             # 2 of 3 kinds are the model's own mistakes


def test_flaky_tools_and_corrupting_chat_fn_are_seeded():
    from llm.multistep import corrupting_chat_fn, flaky_tools
    from llm.tools import calculator_tools, execute_call
    call = {"function": {"name": "add", "arguments": '{"a":2,"b":3}'}}

    def outcomes(seed):
        reg = {t.name: t for t in flaky_tools(calculator_tools(), 0.5, seed)}
        return [execute_call(call, reg) for _ in range(40)]
    o = outcomes(7)
    assert o == outcomes(7) and {ok for _, ok in o} == {True, False}
    assert all(txt == "5" for txt, ok in o if ok)
    assert all(ok for _, ok in [execute_call(call, {t.name: t for t in flaky_tools(calculator_tools(), 0.0)})])

    model_msg = {"role": "assistant", "content": None, "tool_calls": [dict(call, id="c0", type="function")]}
    always = corrupting_chat_fn(lambda m, t: model_msg, 1.0, seed=0)
    bad = always([{"role": "user", "content": "q"}], [])["tool_calls"][0]["function"]
    assert bad != call["function"]
    # at most once per episode: once an error is in the transcript, calls pass through untouched
    after = always([{"role": "user", "content": "q"}, {"role": "tool", "content": "error: unknown tool 'plus'"}], [])
    assert after["tool_calls"][0]["function"] == call["function"]
    assert corrupting_chat_fn(lambda m, t: model_msg, 0.0)([], [])["tool_calls"][0]["function"] == call["function"]


def test_run_agent_chains_recovers_and_gives_up():
    from llm.multistep import ToolUnavailable
    from llm.tools import Tool, calculator_tools, run_agent
    tools = calculator_tools()

    def scripted(messages, schemas):
        last = messages[-1]
        if last["role"] == "user":
            return {"content": None, "tool_calls": [{"id": "1", "function": {"name": "times", "arguments": '{"a":6,"b":7}'}}]}
        if last["content"].startswith("error:"):
            return {"content": None, "tool_calls": [{"id": "2", "function": {"name": "mul", "arguments": '{"a":6,"b":7}'}}]}
        if last["content"] == "42":
            return {"content": None, "tool_calls": [{"id": "3", "function": {"name": "add", "arguments": '{"a":42,"b":1}'}}]}
        return {"content": last["content"]}
    r = run_agent(scripted, [{"role": "user", "content": "(6*7)+1?"}], tools, max_turns=6)
    assert r.answer == "43" and r.tool_calls == 3 and r.tool_errors == 1 and r.turns == 4

    def down(a: int, b: int) -> int:
        raise ToolUnavailable("service busy, retry")
    retry = lambda m, s: {"content": None, "tool_calls": [{"id": "x", "function": {"name": "add", "arguments": '{"a":1,"b":2}'}}]}  # noqa: E731
    r = run_agent(retry, [{"role": "user", "content": "1+2"}], [Tool("add", down)], max_turns=10, max_consecutive_errors=3)
    assert r.answer is None and r.turns == 3 and r.tool_errors == 3 and "gave up" in r.trace[-1]
    r = run_agent(retry, [{"role": "user", "content": "1+2"}], [Tool("add", down)], max_turns=5)
    assert r.turns == 5                                             # default: no early stop, as before


def test_recovery_sft_teaches_retry_end_to_end():
    """Overfit a tiny byte-level model on 2 problems, each clean and with an injected tool failure:
    the agent loop then retries after an error and still answers; without an error it calls once."""
    from llm.config import ModelConfig
    from llm.model import GPT
    from llm.multistep import ToolUnavailable, inject_error
    from llm.tokenizer import BPETokenizer
    from llm.tools import Tool, calculator_tools, chat_with_tools, run_agent, sft_conversations, tool_schema, tool_trajectory
    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)
    tools = calculator_tools()
    schemas = [tool_schema(t) for t in tools]
    convs = []
    for p in [("add", 12, 21), ("mul", 47, 38)]:
        clean = tool_trajectory(*p, schemas)
        convs += [{"messages": clean, "tools": schemas},
                  {"messages": inject_error(clean, tools, "transient", random.Random(0)), "tools": schemas}]
    torch.manual_seed(0)
    m = GPT(ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, context_length=512))
    sft_conversations(m, tok, convs, steps=200, batch_size=4, lr=3e-3, log=lambda *_: None)
    m.eval()
    chat_fn = lambda msgs, t: chat_with_tools(m, tok, msgs, t, max_new_tokens=96)  # noqa: E731
    calls = {"n": 0}

    def add_fails_once(a: int, b: int) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ToolUnavailable("service busy, retry")
        return a + b
    patched = [Tool("add", add_fails_once)] + tools[1:]
    r = run_agent(chat_fn, [{"role": "user", "content": "What is 12+21?"}], patched, max_turns=4)
    assert r.tool_errors == 1 and r.tool_calls == 2 and r.answer == "33", r.trace
    r = run_agent(chat_fn, [{"role": "user", "content": "What is 47*38?"}], tools, max_turns=4)
    assert r.tool_errors == 0 and r.tool_calls == 1 and r.answer == "1786", r.trace


def test_sft_warns_when_trajectories_are_truncated():
    from helpers import tiny_model
    from llm.multistep import chained_trajectory
    from llm.tools import sft_conversations
    tok = tiny_tok()
    logs = []
    convs = [{"messages": chained_trajectory("add", 47, 12, "mul", 38), "tools": _schemas()}]
    sft_conversations(tiny_model(tok.vocab_size), tok, convs, steps=1, batch_size=1, log=logs.append)
    assert "1/1 conversations are longer than context_length=32" in logs[0]
