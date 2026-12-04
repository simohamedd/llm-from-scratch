import io
import json
import os
import sys
from pathlib import Path

import pytest

import helpers  # noqa: F401  (puts the repo on sys.path)

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}

SERVER_SCRIPT = '''
from llm.mcp import MCPServer
from llm.tools import Tool, calculator_tools

def div(a: int, b: int) -> int:
    """Integer division."""
    return a // b

def info(word: str) -> dict:
    """A structured result."""
    return {"word": word, "length": len(word)}

MCPServer(calculator_tools() + [Tool("div", div), Tool("info", info)], name="test-server").serve()
'''


def server_cmd(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    return [sys.executable, str(script)]


def local_tools():
    from llm.tools import Tool, calculator_tools

    def div(a: int, b: int) -> int:
        """Integer division."""
        return a // b
    return calculator_tools() + [Tool("div", div)]


def rpc(server, method, params=None, id_=1):
    msg = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    return server.handle(msg)


def test_server_handshake_list_and_call():
    from llm.mcp import PROTOCOL_VERSION, MCPServer
    s = MCPServer(local_tools(), name="calc", instructions="Exact integer maths.")
    init = rpc(s, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                 "clientInfo": {"name": "t", "version": "0"}})["result"]
    assert init["protocolVersion"] == "2024-11-05"          # a supported older version is echoed back
    assert init["serverInfo"] == {"name": "calc", "version": "0.1.0"} and "tools" in init["capabilities"]
    assert init["instructions"] == "Exact integer maths."
    assert rpc(s, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and s.initialized
    assert rpc(s, "ping", id_="abc") == {"jsonrpc": "2.0", "id": "abc", "result": {}}
    tools = rpc(s, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["add", "sub", "mul", "div"]
    assert tools[2] == {"name": "mul", "description": "Multiply two integers.",
                        "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"},
                                                                          "b": {"type": "integer"}},
                                        "required": ["a", "b"]}}
    res = rpc(s, "tools/call", {"name": "mul", "arguments": {"a": 47, "b": 38}}, id_=7)
    assert res == {"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "1786"}],
                                                         "isError": False}}


def test_protocol_errors_vs_tool_errors():
    from llm.mcp import INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR, MCPServer
    s = MCPServer(local_tools())
    # protocol errors -> JSON-RPC error objects
    assert rpc(s, "resources/list")["error"]["code"] == METHOD_NOT_FOUND
    assert rpc(s, "tools/call", {"name": "pow", "arguments": {}})["error"]["code"] == INVALID_PARAMS
    assert s.handle({"id": 3, "method": "ping"})["error"]["code"] == INVALID_REQUEST          # no "jsonrpc"
    assert s.handle([{"jsonrpc": "2.0", "id": 1, "method": "ping"}])["error"]["code"] == INVALID_REQUEST  # batch
    assert json.loads(s.handle_line("{not json"))["error"]["code"] == PARSE_ERROR
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None        # unknown notification
    # tool errors -> a normal result with isError, text meant for the model

    def err(args):
        r = rpc(s, "tools/call", {"name": "div", "arguments": args})["result"]
        assert r["isError"] is True
        return r["content"][0]["text"]
    assert err({"a": 1, "b": 0}) == "ZeroDivisionError: integer division or modulo by zero"
    assert err({"a": 1}) == "missing required argument(s): b"
    assert err({"a": "47", "b": 2}) == 'argument \'a\' must be of type integer, got "47"'
    assert err({"a": True, "b": 2}) == "argument 'a' must be of type integer, got true"
    assert err({"a": 1, "b": 2, "c": 3}) == "unexpected argument(s): c"


def test_check_arguments_and_structured_content():
    from llm.mcp import MCPServer, check_arguments
    from llm.tools import Tool
    schema = {"type": "object", "properties": {"x": {"type": "number"}, "f": {"type": "boolean"}},
              "required": ["x"]}
    assert check_arguments(schema, {"x": 1}) is None and check_arguments(schema, {"x": 1.5, "f": False}) is None
    assert check_arguments(schema, [1]) == "arguments must be a JSON object"
    assert check_arguments(schema, {"x": 1, "f": 0}) is not None

    def info(word: str) -> dict:
        """A structured result."""
        return {"word": word, "length": len(word)}
    r = rpc(MCPServer([Tool("info", info)]), "tools/call", {"name": "info", "arguments": {"word": "abc"}})["result"]
    assert r["structuredContent"] == {"word": "abc", "length": 3}
    assert json.loads(r["content"][0]["text"]) == {"word": "abc", "length": 3}


def test_serve_stdio_line_protocol():
    from llm.mcp import MCPServer
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add", "arguments": {"a": 2, "b": 3}}}]
    rfile = io.StringIO("\n".join(json.dumps(m) for m in lines) + "\n\n")
    wfile = io.StringIO()
    MCPServer(local_tools()).serve(rfile, wfile)
    out = [json.loads(line) for line in wfile.getvalue().splitlines()]
    assert [m["id"] for m in out] == [1, 2]                 # the notification got no reply
    assert out[1]["result"]["content"][0]["text"] == "5"
    assert all("\n" not in line for line in wfile.getvalue().splitlines())


def test_client_against_a_real_subprocess(tmp_path):
    from llm.mcp import MCPClient, MCPError, MCPToolError
    with MCPClient(server_cmd(tmp_path), timeout=20, env=ENV) as c:
        assert c.server_info["serverInfo"]["name"] == "test-server"
        assert [t["name"] for t in c.list_tools()] == ["add", "sub", "mul", "div", "info"]
        assert c.call_tool("mul", {"a": 47, "b": 38})["content"][0]["text"] == "1786"
        assert c.request("ping") == {}
        with pytest.raises(MCPError, match="unknown tool"):
            c.call_tool("pow", {"a": 2, "b": 3})
        with pytest.raises(MCPError, match="method not found"):
            c.request("prompts/list")
        tools = {t.name: t for t in c.tools()}
        assert tools["sub"](a=10, b=3) == "7" and tools["sub"].parameters["required"] == ["a", "b"]
        assert json.loads(tools["info"](word="hello")) == {"word": "hello", "length": 5}
        with pytest.raises(MCPToolError) as e:
            tools["div"](a=1, b=0)
        assert e.value.tool_message.startswith("ZeroDivisionError")
        proc = c.proc
    assert proc.poll() == 0                                  # closing stdin shut the server down cleanly


def test_client_timeout_and_dead_server():
    from llm.mcp import MCPClient, MCPError
    with pytest.raises(MCPError, match="no response within"):
        MCPClient([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5).proc.kill()
    with pytest.raises(MCPError, match="server exited"):
        MCPClient([sys.executable, "-c", "pass"], timeout=10)


def test_agent_loop_same_transcript_local_and_mcp(tmp_path):
    """run_agent can't tell an MCP tool from a local one: same calls, same results, same errors."""
    from llm.mcp import MCPClient
    from llm.tools import run_agent, tool_schema
    script = iter([])

    def scripted(messages, schemas):
        return next(script)

    def plan():
        return iter([
            {"content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "mul", "arguments": '{"a":47,"b":38}'}},
                {"id": "c2", "type": "function", "function": {"name": "div", "arguments": '{"a":5,"b":0}'}},
                {"id": "c3", "type": "function", "function": {"name": "nope", "arguments": "{}"}}]},
            {"content": None, "tool_calls": [
                {"id": "c4", "type": "function", "function": {"name": "add", "arguments": '{"a":1786,"b":1}'}}]},
            {"content": "1787"}])

    q = [{"role": "user", "content": "What is 47*38+1?"}]
    script = plan()
    local = run_agent(scripted, q, local_tools())
    with MCPClient(server_cmd(tmp_path), timeout=20, env=ENV) as c:
        remote_tools = [t for t in c.tools() if t.name != "info"]
        assert [tool_schema(t) for t in remote_tools] == [tool_schema(t) for t in local_tools()]
        script = plan()
        remote = run_agent(scripted, q, remote_tools)
    assert remote.messages == local.messages and remote.trace == local.trace
    assert local.answer == "1787" and local.tool_calls == 4 and local.tool_errors == 2
    results = [m["content"] for m in local.messages if m["role"] == "tool"]
    assert results == ["1786", "error: ZeroDivisionError: integer division or modulo by zero",
                       "error: unknown tool 'nope'", "1787"]


def test_mcp_tools_merges_servers_and_rejects_clashes(tmp_path):
    from llm.mcp import MCPError, mcp_tools
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Rotary embeddings rotate query and key vectors.\n\nMuon orthogonalises updates.\n")
    calc = [sys.executable, "-m", "llm.mcp", "--calculator"]
    search = [sys.executable, "-m", "llm.mcp", "--docs", str(docs)]
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        tools, clients = mcp_tools([calc, search], timeout=20)
        try:
            by = {t.name: t for t in tools}
            assert list(by) == ["add", "sub", "mul", "search_docs"]
            assert by["add"](a=2, b=2) == "4"
            assert by["search_docs"](query="rotary").startswith("[")
            assert "Rotary" in by["search_docs"](query="rotary")
            assert by["search_docs"](query="zzzz") == "no match"
        finally:
            for c in clients:
                c.close()
        with pytest.raises(MCPError, match="offered by both"):
            mcp_tools([calc, calc], timeout=20)
    finally:
        os.chdir(old)


def test_docs_search_tool_in_process(tmp_path):
    from llm.mcp import docs_search_tool
    (tmp_path / "x.txt").write_text("The KV cache stores keys and values.\n\nLoRA adds low-rank adapters.\n")
    t = docs_search_tool([str(tmp_path)], k=1, chunk_tokens=40)
    assert t.name == "search_docs" and t.parameters["required"] == ["query"]
    out = t(query="low-rank adapters")
    assert out.startswith("[") and "LoRA" in out and "KV cache" not in out
