"""Benchmark client: drives any OpenAI-compatible server over HTTP with streaming requests
and records what a user sees: time to first token, every inter-token gap, total time."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

import httpx
import numpy as np


@dataclass
class Result:
    ok: bool
    sent: float
    ttft: float | None = None
    itl: list[float] = field(default_factory=list)  # gaps between consecutive token chunks
    e2e: float | None = None
    tokens: int = 0
    text: str = ""
    model: str = ""
    error: str = ""


async def one(client: httpx.AsyncClient, url: str, body: dict) -> Result:
    sent = time.perf_counter()
    r = Result(ok=False, sent=sent)
    last = None
    chunks = []
    try:
        async with client.stream("POST", url + "/v1/chat/completions", json={**body, "stream": True,
                                 "stream_options": {"include_usage": True}}) as resp:
            if resp.status_code != 200:
                r.error = f"HTTP {resp.status_code}: {(await resp.aread()).decode()[:200]}"
                return r
            r.model = resp.headers.get("x-forge-model", body["model"])
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                if "error" in ev:
                    r.error = ev["error"]["message"]
                    return r
                if ev.get("usage"):
                    r.tokens = ev["usage"]["completion_tokens"]
                for ch in ev.get("choices", []):
                    if "content" in ch["delta"] and "role" not in ch["delta"]:
                        now = time.perf_counter()
                        if last is None:
                            r.ttft = now - sent
                        else:
                            r.itl.append(now - last)
                        last = now
                        chunks.append(ch["delta"]["content"])
        r.e2e = time.perf_counter() - sent
        r.text = "".join(chunks)
        r.ok = True
    except httpx.HTTPError as e:
        r.error = f"{type(e).__name__}: {e}"
    return r


async def closed_loop(url: str, bodies: list[dict], concurrency: int, timeout: float = 3600) -> tuple[list[Result], float]:
    """`concurrency` users, each sending its next request as soon as the last one finishes."""
    queue: asyncio.Queue = asyncio.Queue()
    for i, b in enumerate(bodies):
        queue.put_nowait((i, b))
    out: list[Result | None] = [None] * len(bodies)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def user():
            while not queue.empty():
                i, b = queue.get_nowait()
                out[i] = await one(client, url, b)
        t0 = time.perf_counter()
        await asyncio.gather(*(user() for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    return out, wall


async def open_loop(url: str, bodies: list[dict], arrivals: list[float], timeout: float = 3600) -> tuple[list[Result], float]:
    """Requests sent at fixed offsets (seconds) regardless of how the server keeps up."""
    limits = httpx.Limits(max_connections=len(bodies) + 4, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        t0 = time.perf_counter()

        async def at(t, b):
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            return await one(client, url, b)
        out = await asyncio.gather(*(at(t, b) for t, b in zip(arrivals, bodies)))
        wall = time.perf_counter() - t0
    return list(out), wall


def pct(xs, q) -> float | None:
    return round(float(np.quantile(xs, q)), 5) if len(xs) else None


def summarize(results: list[Result], wall: float, usd_per_hour: float) -> dict:
    ok = [r for r in results if r.ok]
    tokens = sum(r.tokens for r in ok)
    ttft = [r.ttft for r in ok if r.ttft is not None]
    itl = [g for r in ok for g in r.itl]
    tpot = [float(np.mean(r.itl)) for r in ok if r.itl]
    return {
        "requests": len(results), "failed": len(results) - len(ok), "completion_tokens": tokens,
        "wall_s": round(wall, 3), "tokens_per_s": round(tokens / wall, 3) if wall else None,
        "ttft_p50_s": pct(ttft, 0.5), "ttft_p99_s": pct(ttft, 0.99),
        "itl_p50_s": pct(itl, 0.5), "itl_p99_s": pct(itl, 0.99),
        "tpot_p50_s": pct(tpot, 0.5), "tpot_p99_s": pct(tpot, 0.99),
        "e2e_p50_s": pct([r.e2e for r in ok], 0.5), "e2e_p99_s": pct([r.e2e for r in ok], 0.99),
        "usd_per_1m_tokens": round(usd_per_hour * wall / 3600 / tokens * 1e6, 4) if tokens else None,
        "errors": sorted({r.error for r in results if not r.ok})[:5],
    }
