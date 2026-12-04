# Advanced — Tool calling and an agent loop over the OpenAI-compatible API

**Code:** `llm/tools.py`, `llm/serve.py` · **Scripts:** `scripts/tool_calling_experiment.py`, `scripts/agent.py`
· **Tests:** `tests/test_28_tool_calling.py` · **Chapter:** [7 — Apps](../07-apps.md)

A language model can only write text. It can't run code, read a clock or multiply 47 by 38 reliably.
**Tool calling** (a.k.a. function calling) is a convention that lets it ask *your* program to do
those things: the model writes a structured call, your code runs it, the result goes back into the
prompt, and the model continues. Put that in a loop and you have an **agent**. ChatGPT plugins and
function calling, Claude's tool use, Llama 3.1 / Qwen 2.5 / Mistral tool use, MCP servers and every
"agent framework" are built on exactly this.

```
user: What is 47*38?
                       ┌────────────── the agent loop (your code) ──────────────┐
model ──► <tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call>       │
          parse ──► run mul(a=47, b=38) ──► 1786                                  │
model ◄── <tool_response>1786</tool_response>                                     │
model ──► 1786          (no call → this is the answer, stop)  ◄──────────────────┘
```

## How it works

### 1. The chat template — `format_tool_chat(messages, tools)`
The model needs to *see* which tools exist, and it needs a fixed way to write a call and to read a
result. We use the text tags of Hermes / Qwen 2.5 — `<tool_call>…</tool_call>` and
`<tool_response>…</tool_response>` — so no new special token (and no new tokenizer) is needed:

```
<|bos|><tools>add(a,b) sub(a,b) mul(a,b)</tools>
<|user|>What is 47*38?
<|assistant|><tool_call>{"name":"mul","arguments":{"a":47,"b":38}}</tool_call><|eos|>
<|user|><tool_response>1786</tool_response>
<|assistant|>1786<|eos|>
```

(Shown on several lines for reading; the real string has no newlines.) Real templates dump the
full JSON schema of every tool (hundreds of tokens each); `render_tools` keeps only names and
parameter names because our nano model has a 128–256 token context. Pass `descriptions=True` for
the longer form. Tool results go back in a user turn — Qwen 2.5 does the same — because the
tokenizer has no `<|tool|>` role token; several results in a row share one turn. A `system`
message is pasted after the tool list.

The messages are the **OpenAI format**, so the same history works with a hosted API:

```python
{"role": "assistant", "content": None,
 "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "mul", "arguments": "{\"a\": 47, \"b\": 38}"}}]}
{"role": "tool", "tool_call_id": "call_1", "content": "1786"}
```

### 2. Teaching the format — `encode_conversation`, `sft_conversations`
A pre-trained model has never seen `<tool_call>`. We fine-tune on whole trajectories
(question → call → result → answer), and the loss mask is the important part: **only the assistant's
outputs are trained** — the call it writes and the answer it gives. The tool list, the question and
the tool *result* are inputs. Training on the result would teach the model to predict 47×38 itself,
which is exactly what it can't do. Because every segment boundary is a special token,
encoding the pieces one by one gives the same ids as encoding the whole string (tested).

The data mixes in requests that need **no** tool ("Repeat: owl" → "owl") so the model learns *when*
to call, not only *how*.

### 3. Parsing — `parse_tool_calls(text)`
Find every `<tool_call>{json}</tool_call>`, `json.loads` it, check it has a string `name` and an
object `arguments`, and turn it into an OpenAI `tool_calls` entry (arguments as a JSON *string*, as
OpenAI sends them, with a fresh `call_…` id). Broken JSON or an unterminated tag (generation hit
`max_tokens`) is reported in `errors` and dropped, so a small model's mistake becomes a plain text
answer instead of a 500 error. Text outside the tags stays as `content` (some models "think out
loud" before calling).

### 4. The server — `llm/serve.py`
`/v1/chat/completions` now accepts `tools`, `tool_choice` and messages with `tool_calls` /
`role: "tool"`. When a request carries tools, the prompt is rendered with `format_tool_chat`; if the
reply contains calls, the response has `message.tool_calls` and `finish_reason: "tool_calls"`,
exactly like OpenAI. With `stream: true` the call is generated in full first (a half-written call
can't be parsed), then sent as OpenAI-style chunks: content delta, tool_calls delta, finish reason,
`[DONE]`. `tool_choice: "none"` hides the tools. A new optional `repetition_penalty` field (vLLM has
the same one) defaults to the old 1.1; agents should send **1.0**, because a call must repeat characters
that are already in the context (quotes, braces, the digits of the question) and the penalty pushes
the model away from exactly those. Requests without tools render with the original `format_chat` — unchanged.

### 5. The agent loop — `run_agent(chat_fn, messages, tools, max_turns)`
```
repeat up to max_turns:
    msg = chat_fn(messages, tool_schemas)        # think
    if no msg.tool_calls: return msg.content     # answer
    for call in msg.tool_calls:                  # act
        result = registry[call.name](**json.loads(call.arguments))
        messages += [msg, {"role": "tool", "tool_call_id": call.id, "content": result}]   # observe
```
That's ReAct (Yao et al. 2022) without the free-text "Thought:" lines. `chat_fn` is either a local
model (`chat_with_tools`) or any OpenAI-compatible server (`http_chat_fn(httpx.Client(base_url=…))`)
— ours, vLLM, llama.cpp, or a hosted API. Unknown tools, bad arguments and exceptions are turned
into `"error: …"` tool results for the model to see, never a crash; `max_turns` stops a model that
calls forever. `Tool("name", fn)` infers the JSON schema from the Python signature and the first
docstring line.

## Run it

```bash
python -m pytest -q tests/test_28_tool_calling.py          # 8 tests, ~1 min on CPU
python scripts/tool_calling_experiment.py                   # the 1500-step rows (~12 min on 2 CPU cores)
python scripts/tool_calling_experiment.py --steps 400        # / --steps 3000 for the other rows
python scripts/tool_calling_experiment.py --out checkpoints/tools.pt   # also save the tools model
python -m llm.serve --ckpt checkpoints/tools.pt --tokenizer checkpoints/tools_tokenizer.json
python scripts/agent.py "What is 73*58?"                    # the agent loop over HTTP
python scripts/agent.py --base-url https://api.openai.com --model gpt-4o-mini --api-key $OPENAI_API_KEY
```

```python
import httpx
from llm.tools import Tool, http_chat_fn, run_agent

def mul(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

chat = http_chat_fn(httpx.Client(base_url="http://127.0.0.1:8000"), temperature=0, repetition_penalty=1.0)
r = run_agent(chat, [{"role": "user", "content": "What is 47*38?"}], [Tool("mul", mul)])
print(r.answer, r.trace)      # with a trained model: 1786 ['mul({"a":47,"b":38}) -> 1786', "answer: '1786'"]
```

## Measured result

Toy task: 2-digit `add` / `sub` / `mul` questions ("What is 47*38?") plus 20 % "Repeat: <random word>"
chit-chat that must be answered without a tool. Byte-level tokenizer (one token per digit), a fresh
0.77M-parameter nano-sized model (d 128, 4 layers, context 256 — a full trajectory is ~170 tokens,
too long for the 128-token Tiny Shakespeare preset, so this experiment doesn't use the Shakespeare
checkpoint). 9,000 training problems, 300 held-out problems (100 per op, disjoint from training) and
60 held-out words. Both arms: same init, same steps, batch 32, lr 1e-3, greedy decoding. The tools
arm is evaluated end to end through the HTTP server and `run_agent`.

| SFT steps | arm | add | sub | mul | **all arithmetic** | chit-chat exact | exact tool call | chit-chat that called a tool |
|---|---|---|---|---|---|---|---|---|
| 400 | direct (from the weights) | 4.0 % | 0.0 % | 0.0 % | 1.3 % | 0.0 % | — | — |
| 400 | tools (agent loop over HTTP) | 3.0 % | 3.0 % | 0.0 % | 2.0 % | 0.0 % | 0.3 % | 0 / 60 |
| 1500 | direct | 7.0 % | 5.0 % | 0.0 % | 4.0 % | 0.0 % | — | — |
| 1500 | tools | **100 %** | **100 %** | **100 %** | **100 %** | 0.0 % | 100 % | 0 / 60 |
| 3000 | direct | 3.0 % | 9.0 % | 1.0 % | 4.3 % | 100 % | — | — |
| 3000 | tools | **100 %** | **100 %** | **100 %** | **100 %** | 100 % | 100 % | 0 / 60 |

What the numbers say:
- **The tool wins outright once the format is learned.** From 1500 steps on, every held-out call has
  the right tool name and the right arguments, every answer is the tool's result copied back, 2.00
  model turns per question, no parse errors. The same model trained to answer from its weights gets
  4 % — including 0–1 % on multiplication, which a 0.77M model can't learn from 9,000 examples.
  (With addition alone and a bare `23+45=` prompt the same size of model reaches 0.78–0.90 after
  600–1000 SFT steps — see [GRPO](grpo.md); three operations, negative results and 4-digit products
  make the direct task much harder.)
- **Format first, content later.** At 400 steps the model already calls a tool for 100 % of
  arithmetic questions and for 0 / 60 chit-chat prompts, but almost never copies the operands
  correctly (0.3 % exact calls; e.g. `mul({"a":80,"b":58})` for 73*58) and its final answer doesn't
  even echo the tool result (287 / 300 wrong echoes). Copying digits from the prompt arrives between
  400 and 1500 steps.
- **"When to call" is easy, copying random words is not.** No run ever called a tool on a chit-chat
  prompt. But repeating a random 3–7 letter word only works at 3000 steps in *both* arms: copying an
  arbitrary string needs induction heads, which form late at this size. Copying digits out of
  `<tool_response>` right before the answer is learned earlier.
- Cost: a tool trajectory is ~170 tokens vs ~25 for a direct answer, so each tools step is ~3–4×
  slower to train (131 s vs 24 s for 400 steps; the 1500 / 3000-step timings ran concurrently with
  other jobs on 2 CPU cores: 441 / 841 s vs 172 / 740 s). Evaluating 360 prompts through the HTTP
  server + agent loop takes ~1 minute.

Example transcript (3000-step model, served with `llm.serve`, driven by `scripts/agent.py`):

```
$ python scripts/agent.py "What is 64-91?"
   sub({"a":64,"b":91}) -> -27
   answer: '-27'
-27
$ python scripts/agent.py "Repeat: radar"
   answer: 'radar'
radar
```

Caveat: this is the friendliest possible case for tools — a task the model can't do, one obvious
tool per question, and training data in exactly the test format. It shows the mechanism end to end;
it says nothing about picking among many tools or about unseen phrasings.

## Exercises
1. **Two-step problems.** Add "What is 12*34+5?" trajectories that need two calls in a row (or two
   calls in one turn). How many training examples does the model need before it chains them?
2. **Learn from the error message.** Add trajectories where the first call has a typo'd tool name,
   the result is `error: unknown tool`, and the model retries correctly. Does it transfer?
3. **Constrained decoding.** After `<tool_call>`, mask the logits so only valid JSON for one of the
   listed tools can be generated (a tiny grammar: `{"name":"` + one of the names + …). Measure the
   parse-error rate before/after on an under-trained model (e.g. `--steps 150`).
4. **Full schemas.** Render tools with `render_tools(..., descriptions=True)` or the full JSON
   schema. How much longer are the prompts, and does the 0.77M model still learn the format?
5. **Hosted comparison.** Run `scripts/agent.py` against a hosted model with the same tools and the
   same questions; compare the transcripts (hosted models often add text before the call).

## Which real models use it
- **OpenAI** function calling (June 2023) introduced the `tools` / `tool_calls` / `role: "tool"`
  wire format our server speaks; it is now the de-facto standard (vLLM, llama.cpp, Ollama, TGI).
- **Hermes 2 Pro / Qwen 2.5 / Qwen 3** write `<tool_call>{"name": …, "arguments": …}</tool_call>`
  and read `<tool_response>` — the format used here.
- **Llama 3.1+** uses a `<|python_tag|>` token and an `ipython` role for results; **Mistral** uses
  `[TOOL_CALLS]` / `[TOOL_RESULTS]` special tokens; **Anthropic Claude** returns `tool_use` content
  blocks and takes `tool_result` blocks back. Same loop, different tags.
- **Toolformer** (Schick et al. 2023) showed a model can learn *when* to call a calculator from
  self-labelled data; **ReAct** (Yao et al. 2022) is the think → act → observe loop.
- **MCP** (Model Context Protocol, Anthropic 2024) standardises how tools are *served* to the loop;
  built from scratch in [MCP: tools from another process](mcp.md) (`llm/mcp.py`).
