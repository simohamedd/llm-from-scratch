"""Chapter 7c — the Model Context Protocol (MCP): tools as separate processes, from scratch.

`llm/tools.py` calls Python functions that live in the agent's own process. Real agents (Claude
Desktop / Code, Cursor, VS Code, the OpenAI Agents SDK, ...) get most of their tools from *other*
programs instead: a filesystem server, a GitHub server, a database server. The Model Context
Protocol is the plug between the two, and it is small enough to write by hand:

    agent (client)                                    tool server (a subprocess)
    ───────────────                                   ─────────────────────────
    {"jsonrpc":"2.0","id":1,"method":"initialize",…}  ──stdin──▶
                                       ◀──stdout──    {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":…,
                                                         "capabilities":{"tools":{}},"serverInfo":{…}}}
    {"jsonrpc":"2.0","method":"notifications/initialized"}  ──▶  (a notification: no id, no reply)
    {"jsonrpc":"2.0","id":2,"method":"tools/list"}          ──▶
                                       ◀──            {"id":2,"result":{"tools":[{"name":"mul",
                                                         "description":…,"inputSchema":{JSON schema}}]}}
    {"jsonrpc":"2.0","id":3,"method":"tools/call",
     "params":{"name":"mul","arguments":{"a":47,"b":38}}}   ──▶
                                       ◀──            {"id":3,"result":{"content":[{"type":"text","text":"1786"}],
                                                         "isError":false}}

* the wire format is JSON-RPC 2.0: requests carry an `id` and get exactly one response with the same
  `id` (a `result` or an `error` with a numeric code); notifications have no `id` and get no response
* the stdio transport is one JSON message per line: the client writes to the server's stdin and reads
  its stdout. stdout is reserved for protocol messages, so servers log to stderr
* two kinds of failure, kept apart on purpose:
    - protocol errors (malformed JSON, unknown method, unknown tool) -> a JSON-RPC `error` object;
      the *client code* has done something wrong
    - tool errors (bad arguments, the tool raised) -> a normal `result` with `"isError": true`;
      the *model* has done something wrong, and the text goes back to it so it can try again

An MCP tool is exactly an OpenAI function schema under another name (`inputSchema` vs `parameters`),
so `MCPClient.tools()` returns ordinary `Tool` objects and `run_agent` never knows the difference.

Pieces:

  MCPServer        expose `Tool`s over stdio: initialize / ping / tools/list / tools/call
  MCPClient        spawn a server, handshake, list tools, call them (reader thread + timeouts)
  mcp_tools        tools from one or more servers, ready for `run_agent`
  docs_search_tool a BM25 search over local files (`llm/rag.py`) as a tool

    python -m llm.mcp --calculator --docs docs/        # a server any MCP client can launch
    python scripts/agent.py --mcp "python -m llm.mcp --calculator" "What is 47*38?"

Only the tools part of the spec is implemented (no resources, prompts, sampling, or the HTTP
transport); the wire format follows protocol revision 2025-06-18 (no JSON-RPC batches).
"""
from __future__ import annotations

import argparse
import itertools
import json
import queue
import shlex
import subprocess
import sys
import threading
from typing import IO, Any

from .tools import Tool, _content_text

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

# JSON-RPC 2.0 error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603


def rpc_result(id_, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def rpc_error(id_, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def mcp_tool_schema(tool: Tool) -> dict:
    """`Tool` -> the entry `tools/list` returns (OpenAI's `parameters` is MCP's `inputSchema`)."""
    return {"name": tool.name, "description": tool.description, "inputSchema": tool.parameters}


_JSON_TYPES = {"integer": int, "number": (int, float), "string": str, "boolean": bool,
               "object": dict, "array": list}


def check_arguments(schema: dict, args: Any) -> str | None:
    """Minimal JSON-schema check (object, required keys, primitive types). Returns an error or None.

    Validating before running turns a model's `{"a":"47"}` into a clear message it can fix,
    instead of a confusing exception from deep inside the tool."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    if schema.get("additionalProperties") is False or props:
        extra = [k for k in args if k not in props]
        if extra:
            return f"unexpected argument(s): {', '.join(extra)}"
    for k, v in args.items():
        want = _JSON_TYPES.get(props.get(k, {}).get("type"))
        is_bool = isinstance(v, bool)          # bool is a subclass of int in Python, not in JSON
        if want is not None and (not isinstance(v, want) or (is_bool and want is not bool)):
            return f"argument {k!r} must be of type {props[k]['type']}, got {json.dumps(v)}"
    return None


# ----------------------------------------------------------------- the server
class MCPServer:
    """Serve a list of `Tool`s over MCP. `handle(msg)` is the whole protocol; `serve()` adds stdio.

        server = MCPServer(calculator_tools(), name="calc")
        server.serve()                  # read JSON lines from stdin until EOF, answer on stdout
    """

    def __init__(self, tools: list[Tool], name: str = "llm-from-scratch", version: str = "0.1.0",
                 instructions: str | None = None):
        self.tools = {t.name: t for t in tools}
        assert len(self.tools) == len(tools), "tool names must be unique"
        self.name, self.version, self.instructions = name, version, instructions
        self.initialized = False                       # set by the client's `notifications/initialized`

    def handle(self, msg: Any) -> dict | None:
        """One parsed JSON-RPC message -> its response, or None for a notification."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return rpc_error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST,
                             "expected a JSON-RPC 2.0 object with a string 'method' (batches are not supported)")
        method, params = msg["method"], msg.get("params") or {}
        if "id" not in msg:                            # notification: act, never answer
            if method == "notifications/initialized":
                self.initialized = True
            return None
        id_ = msg["id"]
        try:
            if method == "initialize":
                asked = params.get("protocolVersion")
                result = {"protocolVersion": asked if asked in SUPPORTED_VERSIONS else PROTOCOL_VERSION,
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": self.name, "version": self.version}}
                if self.instructions:
                    result["instructions"] = self.instructions
                return rpc_result(id_, result)
            if method == "ping":
                return rpc_result(id_, {})
            if method == "tools/list":
                return rpc_result(id_, {"tools": [mcp_tool_schema(t) for t in self.tools.values()]})
            if method == "tools/call":
                return self._call(id_, params)
            return rpc_error(id_, METHOD_NOT_FOUND, f"method not found: {method}")
        except Exception as e:  # noqa: BLE001 — a bug in the server must not kill the connection
            return rpc_error(id_, INTERNAL_ERROR, f"{type(e).__name__}: {e}")

    def _call(self, id_, params: dict) -> dict:
        name = params.get("name")
        if name not in self.tools:                     # protocol error: the client asked for something unlisted
            return rpc_error(id_, INVALID_PARAMS, f"unknown tool: {name!r}")
        tool, args = self.tools[name], params.get("arguments") or {}
        problem = check_arguments(tool.parameters, args)
        if problem:                                    # tool error: the model's arguments are wrong
            return rpc_result(id_, {"content": [{"type": "text", "text": problem}], "isError": True})
        try:
            out = tool(**args)
        except Exception as e:  # noqa: BLE001 — reported to the model, like `execute_call` does locally
            return rpc_result(id_, {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                                    "isError": True})
        result = {"content": [{"type": "text", "text": _content_text(out)}], "isError": False}
        if isinstance(out, dict):
            result["structuredContent"] = out
        return rpc_result(id_, result)

    def handle_line(self, line: str) -> str | None:
        """One line of the stdio transport -> one line to write back (or None)."""
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            return json.dumps(rpc_error(None, PARSE_ERROR, f"parse error: {e}"))
        resp = self.handle(msg)
        return None if resp is None else json.dumps(resp, separators=(",", ":"))

    def serve(self, rfile: IO[str] | None = None, wfile: IO[str] | None = None) -> None:
        """The stdio transport: newline-delimited JSON in, newline-delimited JSON out, until EOF."""
        rfile, wfile = rfile or sys.stdin, wfile or sys.stdout
        for line in rfile:
            if not line.strip():
                continue
            out = self.handle_line(line)
            if out is not None:
                wfile.write(out + "\n")
                wfile.flush()


# ----------------------------------------------------------------- the client
class MCPError(RuntimeError):
    """A JSON-RPC error response (protocol error), or the server dying / timing out."""


class MCPToolError(RuntimeError):
    """A tool result with isError=true. `tool_message` is what `execute_call` shows the model."""

    def __init__(self, message: str):
        super().__init__(message)
        self.tool_message = message


class MCPClient:
    """Talk to one MCP server running as a subprocess.

        with MCPClient("python -m llm.mcp --calculator") as c:
            c.list_tools()                     # [{"name": "add", "inputSchema": {...}}, ...]
            c.call_tool("mul", {"a": 47, "b": 38})["content"][0]["text"]   # "1786"
            tools = c.tools()                  # `Tool`s for run_agent

    A daemon thread reads the server's stdout into a queue, so a hung server becomes an
    `MCPError` after `timeout` seconds instead of blocking the agent forever."""

    def __init__(self, command: str | list[str], timeout: float = 30.0, env: dict | None = None,
                 cwd: str | None = None, client_name: str = "llm-from-scratch-agent"):
        self.command = shlex.split(command) if isinstance(command, str) else list(command)
        self.timeout = timeout
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, text=True, bufsize=1, env=env, cwd=cwd)
        self._ids = itertools.count(1)
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.server_info = self.initialize(client_name)

    def _read(self):
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)                          # EOF: the server exited

    def _send(self, msg: dict):
        try:
            self.proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise MCPError(f"server {self.command[0]!r} is not running: {e}") from e

    def request(self, method: str, params: dict | None = None) -> dict:
        """Send a request and wait for the response with the same id. Returns its `result`."""
        id_ = next(self._ids)
        self._send({"jsonrpc": "2.0", "id": id_, "method": method, **({"params": params} if params else {})})
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                raise MCPError(f"{method}: no response within {self.timeout}s") from None
            if line is None:
                raise MCPError(f"{method}: server exited (code {self.proc.poll()})")
            msg = json.loads(line)
            if "method" in msg:                        # a request / notification from the server
                if "id" in msg:                        # we offer no client features (sampling, roots, ...)
                    self._send(rpc_error(msg["id"], METHOD_NOT_FOUND, "client supports no requests"))
                continue
            if msg.get("id") != id_:
                continue                               # a late answer to a request we gave up on
            if "error" in msg:
                raise MCPError(f"{method}: {msg['error'].get('message')} (code {msg['error'].get('code')})")
            return msg["result"]

    def notify(self, method: str, params: dict | None = None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def initialize(self, client_name: str) -> dict:
        """The handshake: agree on a protocol version, then confirm with `notifications/initialized`."""
        res = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                          "clientInfo": {"name": client_name, "version": "0.1.0"}})
        if res.get("protocolVersion") not in SUPPORTED_VERSIONS:
            raise MCPError(f"server speaks protocol {res.get('protocolVersion')!r}, we support {SUPPORTED_VERSIONS}")
        self.notify("notifications/initialized")
        return res

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:                                    # follow pagination if the server uses it
            res = self.request("tools/list", {"cursor": cursor} if cursor else None)
            tools += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        return self.request("tools/call", {"name": name, "arguments": arguments or {}})

    def tools(self) -> list[Tool]:
        """The server's tools as `Tool`s. Calling one runs `tools/call`; isError raises `MCPToolError`."""
        def make(name: str):
            def call(**kwargs):
                res = self.call_tool(name, kwargs)
                text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
                if res.get("isError"):
                    raise MCPToolError(text)
                return text
            return call
        return [Tool(t["name"], make(t["name"]), t.get("description", ""),
                     t.get("inputSchema") or {"type": "object", "properties": {}})
                for t in self.list_tools()]

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()                # stdio shutdown: close stdin, the server sees EOF
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def mcp_tools(commands: list[str | list[str]], timeout: float = 30.0) -> tuple[list[Tool], list[MCPClient]]:
    """Connect to several servers and merge their tools (names must not clash). Close the clients when done."""
    clients, tools, seen = [], [], {}
    try:
        for cmd in commands:
            c = MCPClient(cmd, timeout=timeout)
            clients.append(c)
            for t in c.tools():
                if t.name in seen:
                    raise MCPError(f"tool {t.name!r} is offered by both {seen[t.name]!r} and {cmd!r}")
                seen[t.name] = cmd
                tools.append(t)
    except Exception:
        for c in clients:
            c.close()
        raise
    return tools, clients


# ----------------------------------------------------------------- a useful tool to serve
def docs_search_tool(paths: list[str], k: int = 3, chunk_tokens: int = 96) -> Tool:
    """`search_docs(query)`: BM25 over the .md / .txt files under `paths` (`llm/rag.py`, no model needed).

    Chunks are measured with a bytes-only tokenizer, so this works without any trained checkpoint."""
    from .rag import RAGIndex, load_documents
    from .tokenizer import BPETokenizer
    tok = BPETokenizer()
    tok.train("", vocab_size=256 + 5)
    index = RAGIndex(None, tok, chunk_tokens=chunk_tokens).add_documents(load_documents(paths)).build()

    def search_docs(query: str) -> str:
        hits = index.search(query, k=k, method="bm25")
        return "\n\n".join(f"[{h.source}] {h.text.strip()}" for h in hits if h.score > 0) or "no match"
    return Tool("search_docs", search_docs, f"Search {len(index.chunks)} chunks of local documents (BM25).")


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Serve tools over MCP (JSON-RPC 2.0 on stdio).")
    ap.add_argument("--calculator", action="store_true", help="add / sub / mul (the default if nothing is chosen)")
    ap.add_argument("--docs", nargs="+", default=None, help="files / folders to expose as `search_docs`")
    ap.add_argument("--name", default="llm-from-scratch")
    a = ap.parse_args(argv)
    from .tools import calculator_tools
    tools = []
    if a.calculator or not a.docs:
        tools += calculator_tools()
    if a.docs:
        tools.append(docs_search_tool(a.docs))
    print(f"[mcp] serving {[t.name for t in tools]} on stdio", file=sys.stderr, flush=True)
    MCPServer(tools, name=a.name).serve()


if __name__ == "__main__":
    main()
