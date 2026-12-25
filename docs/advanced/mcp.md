# Advanced — MCP: serving tools from another process (JSON-RPC over stdio)

**Code:** `llm/mcp.py` (+ a 2-line hook in `llm/tools.py`) · **Scripts:** `scripts/mcp_experiment.py`,
`scripts/agent.py --mcp` · **Tests:** `tests/test_29_mcp.py` · **Chapter:** [7 — Apps](../07-apps.md)
· **Builds on:** [Tool calling & agent loop](tool-calling.md)

In [tool calling](tool-calling.md) the agent called Python functions living in its own process. Real
agents — Claude Desktop and Claude Code, Cursor, VS Code, the OpenAI Agents SDK — get most of their
tools from **other programs**: a filesystem server, a GitHub server, a database server, written by
other people in other languages. The **Model Context Protocol (MCP)** is the plug between the two.
It sounds big; for tools it is about 150 lines, and this page writes both ends from scratch.

```
 agent process                                          tool server (subprocess)
 ┌──────────────────────────────┐   stdin  (JSON lines)  ┌─────────────────────────┐
 │ run_agent ──► Tool("mul")  ──┼──────────────────────► │ MCPServer.handle(msg)   │
 │   (MCPClient.tools())        │                        │   tools/call mul(47,38) │
 │              ◄───────────────┼─────────────────────── │   -> "1786"             │
 └──────────────────────────────┘   stdout (JSON lines)  └─────────────────────────┘
                                    stderr = server logs
```

## How it works

### 1. The wire format — JSON-RPC 2.0
Every message is a JSON object with `"jsonrpc": "2.0"`:

| kind | has | gets |
|---|---|---|
| request | `id`, `method`, `params` | exactly one response with the same `id`: `result` **or** `error: {code, message}` |
| notification | `method`, `params`, **no `id`** | nothing, ever |

Error codes are the standard JSON-RPC ones: `-32700` parse error, `-32600` invalid request,
`-32601` method not found, `-32602` invalid params, `-32603` internal error.

### 2. The stdio transport
The client starts the server as a subprocess and writes **one JSON message per line** to its stdin; the
server answers one line per response on stdout. stdout is reserved for protocol messages — a stray
`print()` would corrupt the stream — so servers log to **stderr**. Shutdown is just closing stdin: the
server reads EOF and exits. That's why any language can implement a server and why Claude Desktop can
launch it from a one-line config:

```json
{"mcpServers": {"course-tools": {"command": "python", "args": ["-m", "llm.mcp", "--calculator", "--docs", "docs/"],
                                 "cwd": "/path/to/llm-from-scratch"}}}
```

### 3. The session — `initialize`, then tools
```
→ {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{…}}}
← {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{"listChanged":false}},"serverInfo":{…}}}
→ {"jsonrpc":"2.0","method":"notifications/initialized"}
→ {"jsonrpc":"2.0","id":2,"method":"tools/list"}
← {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"mul","description":"Multiply two integers.",
                                              "inputSchema":{"type":"object","properties":{"a":{"type":"integer"},…}}}]}}
→ {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mul","arguments":{"a":47,"b":38}}}
← {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"1786"}],"isError":false}}
```
* **Version negotiation**: the client proposes a revision; a server that supports it echoes it,
  otherwise it answers with its own and the client decides whether to continue (`SUPPORTED_VERSIONS`).
* **Capabilities**: the server announces what it offers (`tools`; real servers may also offer
  `resources` and `prompts`). We implement tools only.
* An MCP tool **is** an OpenAI function schema: `inputSchema` is `parameters` under another name. So
  `MCPClient.tools()` returns plain `Tool` objects whose `fn` sends `tools/call`, and `run_agent`,
  the chat template and the trained model never know the tool is in another process.

### 4. Two kinds of failure — the important design decision
| what went wrong | who caused it | MCP answer | what the agent does |
|---|---|---|---|
| malformed JSON, unknown method, unknown tool | the **client code** | JSON-RPC `error` | raise `MCPError` |
| wrong argument types / missing argument, the tool raised | the **model** | normal `result` with `"isError": true` + text | `MCPToolError` → `execute_call` → `error: …` goes back to the model |

The second row is what makes agents recover: the model reads
`<tool_response>error: argument 'a' must be of type integer, got "47"</tool_response>` and can retry.
The server checks arguments against the tool's JSON schema *before* running it (`check_arguments`:
required keys, unexpected keys, primitive types — and `true` is not an integer even though Python
thinks `bool` is an `int`). A 2-line hook in `execute_call` shows a remote tool's error text exactly as
a local tool's, so transcripts are identical whichever side the tool lives on.

### 5. The client — `MCPClient`
* spawns the server (`subprocess.Popen`, line-buffered text pipes, stderr passed through),
* a daemon **reader thread** pushes stdout lines into a queue, so `request()` can wait with a
  **timeout** — a hung server becomes an `MCPError`, not a frozen agent,
* matches responses by `id` and skips anything else (late answers, server notifications; a server
  *request* — e.g. sampling — is answered with "method not found" since we offer no client features),
* follows `nextCursor` pagination in `tools/list`,
* `mcp_tools([cmd1, cmd2, …])` connects to several servers and merges their tools, refusing duplicate
  names (two servers both offering `search` would be ambiguous for the model).

## Run it
```bash
# a server (calculator + BM25 search over the course docs) — any MCP client can launch this
python -m llm.mcp --calculator --docs docs/

# talk to it by hand: three JSON lines in, two out
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mul","arguments":{"a":47,"b":38}}}' \
  | python -m llm.mcp

# the agent from the tool-calling chapter, its tools now served over MCP
python scripts/tool_calling_experiment.py --out checkpoints/tools.pt
python -m llm.serve --ckpt checkpoints/tools.pt --tokenizer checkpoints/tools_tokenizer.json   # terminal 1
python scripts/agent.py --mcp "python -m llm.mcp --calculator" "What is 47*38?"                # terminal 2

# the measurement below
python scripts/mcp_experiment.py --ckpt checkpoints/tools.pt
```
In Python:
```python
from llm.mcp import MCPClient
from llm.tools import run_agent
with MCPClient("python -m llm.mcp --calculator") as c:
    r = run_agent(chat_fn, [{"role": "user", "content": "What is 47*38?"}], c.tools())
```

## Measured result
The 0.77M tool-calling model from [tool calling](tool-calling.md) (bytes tokenizer, context 256, 1500 SFT
steps — retrained today: direct 4.0 % vs tools 100 % on the held-out set, same as before), evaluated on
the same 300 held-out 2-digit add / sub / mul questions three ways (2 CPU cores):

| setup | accuracy | tool calls | tool errors | traces identical to in-process | time / question |
|---|---:|---:|---:|---:|---:|
| in-process tools (`llm/tools.py`) | 100.0 % | 300 | 0 | — | 73.6 ms |
| tools over MCP stdio | 100.0 % | 300 | 0 | 300 / 300 | 72.9 ms |
| model over HTTP (`llm.serve`) + tools over MCP | 100.0 % | 300 | 0 | 300 / 300 | 164.2 ms |

| cost of … | time |
|---|---:|
| one in-process call of `mul` | 0.2 µs |
| one MCP `tools/call` round trip (JSON encode → pipe → decode → run → back) | 90.4 µs |
| one model turn (greedy, until `<|eos|>`) | 64.6 ms |

**Reading it.** Moving the tools into another process changes *nothing* the model sees — every one of
the 300 transcripts is byte-identical — and the stdio round trip is ~450× slower than a function call
but ~700× cheaper than a single model turn: ~0.1 % of the agent's time even for this 0.77M model, far
less for a real one. The HTTP hop between agent and model (TestClient, JSON + per-request prompt
rendering) costs more than MCP does. What MCP buys is not speed but **separation**: tools written once,
in any language, reused by every agent, sandboxed in their own process, crashable without taking the
agent down. (No accuracy *gain* is expected or seen — this is plumbing, not modelling.)

## Exercises
1. Write an MCP server in another language (Node, Go, even `bash` + `jq`) for the same calculator and
   point `scripts/agent.py --mcp` at it. Only the wire format matters.
2. Add **`resources/list`** and **`resources/read`** to `MCPServer` so the docs folder is exposed as
   readable resources (`file:///…` URIs), not only as a search tool. What should a client do with them?
3. Make `tools/list` paginate (2 tools per page with an opaque `nextCursor`) and check `list_tools()`
   still returns all of them.
4. Implement `notifications/tools/list_changed`: a server that adds a tool at runtime notifies the client,
   which re-lists. Where in `MCPClient.request` would you handle it?
5. Kill the server in the middle of an agent run (`c.proc.kill()`). What does the agent see? Turn
   `MCPError` from a dead server into an `error: …` tool result and reconnect on the next call.
6. Use the under-trained 400-step tool model (0.3 % exact arguments in the tool-calling chapter) and count
   how many of its broken calls the schema check catches before execution.

## Which real systems use it
* **Anthropic** introduced MCP (Nov 2024); Claude Desktop, Claude Code and the Claude API's MCP connector
  speak it. **OpenAI** (Agents SDK, ChatGPT connectors, Responses API), **Google** (Gemini CLI, ADK) and
  **Microsoft** (VS Code / GitHub Copilot, Windows) adopted it in 2025; Cursor, Zed, Windsurf, Cline and
  most open agent frameworks are MCP clients.
* Reference servers (filesystem, git, fetch, memory, …) and thousands of community servers use exactly the
  stdio transport written here; remote servers use the **Streamable HTTP** transport — same JSON-RPC
  messages, carried by HTTP POST (+ optional server-sent events) instead of pipes.
* Not implemented here: resources, prompts, sampling / elicitation (server → client requests),
  progress and cancellation notifications, OAuth for remote servers.
