"""OpenAI-compatible HTTP API: POST /v1/chat/completions (streaming and not), plus
GET /v1/models, /v1/slo, /metrics and /health."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Literal

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .engine import encode_chat
from .metrics import prometheus
from .request import SamplingParams


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "developer"]
    content: str | list[TextPart]

    def text(self) -> str:
        return self.content if isinstance(self.content, str) else "".join(p.text for p in self.content)


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False  # vLLM extension, used by benchmarks to fix output lengths

    @field_validator("stop")
    @classmethod
    def _stops(cls, v):
        v = [v] if isinstance(v, str) else (v or [])
        if len(v) > 4 or any(not s for s in v):
            raise ValueError("stop takes up to 4 non-empty strings")
        return v


def error(status: int, message: str, kind: str = "invalid_request_error", param: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "param": param,
                                                               "code": None}})


class Detokenizer:
    """Incremental text from token ids, holding back incomplete UTF-8 and checking stop strings."""

    def __init__(self, tokenizer, stops: list[str], skip_ids: tuple[int, ...]):
        self.tok = tokenizer
        self.stops = stops
        self.skip = set(skip_ids)
        self.ids: list[int] = []
        self.sent = 0
        self.text = ""
        self.stopped = False

    def add(self, tid: int) -> str:
        if tid not in self.skip:
            self.ids.append(tid)
        self.text = self.tok.decode(self.ids, skip_special_tokens=True)
        end = len(self.text)
        for s in self.stops:
            i = self.text.find(s, max(0, self.sent - len(s)))
            if i != -1:
                end, self.stopped = min(end, i), True
        if self.stopped:
            self.text = self.text[:end]
        elif self.text.endswith("�"):
            end = self.sent  # wait for the rest of a multi-byte character
        delta = self.text[self.sent:end]
        self.sent = max(self.sent, end)
        return delta


def create_app(engines: dict, router=None, default_max_tokens: int = 256) -> FastAPI:
    app = FastAPI(title="Forge", version="0.1.0")
    app.state.engines = engines
    app.state.router = router

    @app.exception_handler(RequestValidationError)
    async def _invalid(_, exc: RequestValidationError):
        errs = exc.errors()
        first = errs[0] if errs else {}
        if first.get("type") == "json_invalid":
            return error(400, "the request body is not valid JSON")
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        return error(400, f"{loc + ': ' if loc else ''}{first.get('msg', 'invalid request')}", param=loc or None)

    @app.exception_handler(Exception)
    async def _crash(_, exc: Exception):
        logging.getLogger("forge.server").exception("unhandled error", exc_info=exc)
        return error(500, f"internal error: {type(exc).__name__}", kind="server_error")

    @app.get("/health")
    async def health():
        return {"status": "ok", "models": list(engines)}

    @app.get("/v1/models")
    async def models():
        names = list(engines) + (["auto"] if router is not None else [])
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "forge"} for n in names]}

    @app.get("/v1/slo")
    async def slo():
        return {n: e.slo.status() for n, e in engines.items() if getattr(e, "slo", None) is not None}

    @app.get("/metrics")
    async def metrics():
        snaps = {n: e.metrics.snapshot() for n, e in engines.items()}
        for n, e in engines.items():
            if getattr(e, "cache", None) is not None:
                snaps[n]["kv_cache_utilization"] = e.cache.utilization
        slos = {n: e.slo.status() for n, e in engines.items() if getattr(e, "slo", None) is not None}
        return PlainTextResponse(prometheus(snaps, slos))

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest):
        name = body.model
        if name == "auto":
            if router is None:
                return error(400, "model 'auto' needs a router: start the server with --router", param="model")
            last = next((m.text() for m in reversed(body.messages) if m.role == "user"), body.messages[-1].text())
            name, _ = router.route(last)
        engine = engines.get(name)
        if engine is None:
            return error(404, f"model {body.model!r} is not served here; available: {', '.join(engines)}",
                         kind="not_found_error", param="model")
        tok = engine.tokenizer
        try:
            prompt = encode_chat(tok, [{"role": m.role, "content": m.text()} for m in body.messages])
        except Exception as e:  # noqa: BLE001 - e.g. a chat template that rejects this role order
            return error(400, f"cannot apply the chat template: {e}", param="messages")
        max_tokens = body.max_completion_tokens or body.max_tokens or max(1, min(default_max_tokens,
                                                                                 engine.max_len - len(prompt)))
        params = SamplingParams(max_tokens=max_tokens,
                                temperature=body.temperature, top_p=body.top_p, ignore_eos=body.ignore_eos)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_token(tid, reason):
            loop.call_soon_threadsafe(queue.put_nowait, (tid, reason))

        try:
            req = engine.submit(prompt, params, on_token)
        except ValueError as e:
            return error(400, str(e), param="max_tokens")
        detok = Detokenizer(tok, body.stop or [], params.stop_token_ids)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        headers = {"x-forge-model": name}

        def usage(n_out: int) -> dict:
            return {"prompt_tokens": len(prompt), "completion_tokens": n_out, "total_tokens": len(prompt) + n_out}

        received = [0]

        async def next_token():
            tid, reason = await queue.get()
            if tid is None:
                return None, reason, received[0]
            received[0] += 1
            n_out = received[0]
            delta = detok.add(tid)
            if detok.stopped and reason is None:
                engine.abort(req)
                reason = "stop"
            return delta, reason, n_out

        if not body.stream:
            text, reason, n_out = [], None, 0
            while reason is None:
                delta, reason, n_out = await next_token()
                if delta is None:
                    return error(500, "the engine failed while generating this request", kind="server_error")
                text.append(delta)
            return JSONResponse(headers=headers, content={
                "id": cid, "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                             "finish_reason": "length" if reason == "length" else "stop"}],
                "usage": usage(n_out)})

        def chunk(delta: dict, finish=None, **extra) -> str:
            return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                          "model": name, "choices": [{"index": 0, "delta": delta,
                                                                      "finish_reason": finish}], **extra}) + "\n\n"

        async def events():
            reason, n_out = None, 0
            try:
                yield chunk({"role": "assistant", "content": ""})
                while reason is None:
                    delta, reason, n_out = await next_token()
                    if delta is None:
                        yield "data: " + json.dumps({"error": {"message": "the engine failed while generating "
                                                               "this request", "type": "server_error"}}) + "\n\n"
                        break
                    yield chunk({"content": delta})
                else:
                    yield chunk({}, "length" if reason == "length" else "stop")
                    if body.stream_options and body.stream_options.include_usage:
                        yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                                     "model": name, "choices": [], "usage": usage(n_out)}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if not req.finished:  # client went away mid-stream: free its KV blocks now
                    engine.abort(req)

        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    return app
