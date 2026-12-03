"""Chapter 6b — Use your model like a real LLM: an OpenAI-compatible HTTP API.

Run:   python -m llm.serve --ckpt checkpoints/best.pt --tokenizer checkpoints/tokenizer.json
Then any OpenAI client works:

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    client.chat.completions.create(model="tiny-llm", messages=[{"role": "user", "content": "Hi"}])

Tool calling (OpenAI format): pass `tools=[...]`; if the model writes `<tool_call>{...}</tool_call>`, the
reply has `message.tool_calls` and `finish_reason="tool_calls"`. Send the results back as
`{"role": "tool", "tool_call_id": ..., "content": ...}` messages. See llm/tools.py and
docs/advanced/tool-calling.md (the model must be fine-tuned on tool trajectories first).
"""
# NOTE: no `from __future__ import annotations` here — FastAPI must resolve the
# locally defined pydantic models at runtime.
import argparse
import json
import time
import uuid

import torch

from .finetune import format_chat
from .generate import stream
from .prefix_cache import PrefixCache
from .tokenizer import BPETokenizer
from .tools import format_tool_chat, parse_tool_calls
from .trainer import load_checkpoint, pick_device


def build_app(model, tokenizer, model_name: str = "tiny-llm", prefix_cache: int = 0):
    """prefix_cache: keep the KV caches of the last N prompts and reuse their longest common
    prefix (repeated system prompts / earlier turns). 0 = off (default)."""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    class Message(BaseModel):
        role: str
        content: str | None = None
        tool_calls: list[dict] | None = None      # assistant turns that called tools
        tool_call_id: str | None = None           # role == "tool": which call this answers

    class ChatRequest(BaseModel):
        model: str = model_name
        messages: list[Message]
        max_tokens: int = 200
        temperature: float = 0.8
        top_p: float = 0.95
        stream: bool = False
        tools: list[dict] | None = None           # OpenAI function-tool schemas
        tool_choice: str | dict | None = None     # "none" hides the tools; other values = "auto"
        repetition_penalty: float = 1.1           # non-standard (vLLM has it); use 1.0 for tool calls

    def uses_tools(req: ChatRequest) -> bool:
        return bool(req.tools) or any(m.role == "tool" or m.tool_calls for m in req.messages)

    def render(req: ChatRequest) -> str:
        msgs = [m.model_dump(exclude_none=True) for m in req.messages]
        if not uses_tools(req):                   # original template: default behaviour unchanged
            return format_chat([{"role": m["role"], "content": m.get("content") or ""} for m in msgs],
                               add_generation_prompt=True)
        tools = None if req.tool_choice == "none" else req.tools
        return format_tool_chat(msgs, tools, add_generation_prompt=True)

    app = FastAPI(title="llm-from-scratch")
    device = next(model.parameters()).device
    eos = tokenizer.token_id("<|eos|>")
    pcache = PrefixCache(model, max_entries=prefix_cache) if prefix_cache > 0 else None

    def token_iter(req: ChatRequest, usage: dict | None = None):
        x = torch.tensor([tokenizer.encode(render(req))], dtype=torch.long, device=device)
        if usage is not None:
            usage["prompt_tokens"] = x.shape[1]
        yield from stream(model, x, req.max_tokens, req.temperature, 50, req.top_p, req.repetition_penalty,
                          stop_ids={eos}, prefix_cache=pcache)
        if usage is not None and pcache is not None:   # OpenAI-style "cached input tokens"
            usage["prompt_tokens_details"] = {"cached_tokens": pcache.local.last_reused}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "you"}]}

    @app.get("/health")
    def health():
        out = {"status": "ok", "params": model.num_params()}
        if pcache is not None:
            st = pcache.stats
            out["prefix_cache"] = {"entries": len(pcache.entries), "lookups": st.lookups, "hits": st.hits,
                                   "reused_tokens": st.reused_tokens, "prefilled_tokens": st.prefilled_tokens,
                                   "hit_rate": round(st.hit_rate, 4)}
        return out

    def tool_message(text: str) -> tuple[dict, str]:
        """Generated text -> OpenAI assistant message (+ tool_calls) and finish_reason."""
        content, calls, _ = parse_tool_calls(text)
        if not calls:
            return {"role": "assistant", "content": content}, "stop"
        return {"role": "assistant", "content": content or None, "tool_calls": calls}, "tool_calls"

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        with_tools = bool(req.tools) and req.tool_choice != "none"
        if req.stream and with_tools:
            # a call is only parseable once complete: generate it all, then stream it as OpenAI does
            # (one delta with the content, one with the tool_calls, then the finish_reason)
            msg, finish = tool_message(tokenizer.decode(list(token_iter(req))))
            def sse_tools():
                base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name}
                deltas = [{"role": "assistant", "content": msg.get("content") or ""}]
                if msg.get("tool_calls"):
                    deltas.append({"tool_calls": [{"index": i, **c} for i, c in enumerate(msg["tool_calls"])]})
                for d in deltas:
                    yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': d, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse_tools(), media_type="text/event-stream")
        if req.stream:
            def sse():
                for tok in token_iter(req):
                    chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                             "choices": [{"index": 0, "delta": {"content": tokenizer.decode([tok])}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")
        usage: dict = {}
        ids = list(token_iter(req, usage))
        usage["completion_tokens"] = len(ids)
        text = tokenizer.decode(ids)
        msg, finish = tool_message(text) if with_tools else ({"role": "assistant", "content": text}, "stop")
        return {"id": cid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": usage}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prefix-cache", type=int, default=0,
                    help="reuse the KV cache of the last N prompts' shared prefixes (0 = off)")
    a = ap.parse_args()
    import uvicorn
    model = load_checkpoint(a.ckpt, pick_device())
    uvicorn.run(build_app(model, BPETokenizer.load(a.tokenizer), prefix_cache=a.prefix_cache), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
