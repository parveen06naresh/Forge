"""Integration: start `python -m forge serve` as a real process and talk to it over HTTP."""
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from forge.router import DIM, Ladder

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "forge-s"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("srv")
    twin = tmp / "forge-twin"
    shutil.copytree(MODEL, twin)
    policy = tmp / "policy.json"
    Ladder(models=["forge-twin", "forge-s"], W=np.zeros((DIM, 1), dtype=np.float32), threshold=0.0).save(policy)
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "forge", "serve", "--model", str(MODEL), "--model", str(twin),
                             "--router", str(policy), "--port", str(port), "--profile-steps", "8",
                             "--kv-cache-tokens", "4096", "--threads", "2"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("server did not start:\n" + proc.stdout.read())
    yield url
    proc.terminate()
    proc.wait(timeout=30)


def ask(content: str, **kw) -> dict:
    return {"model": "forge-s", "messages": [{"role": "user", "content": content}], **kw}


def test_curl_style_streamed_reply(server):
    chunks, usage, finish = [], None, None
    with httpx.stream("POST", server + "/v1/chat/completions", timeout=30,
                      json=ask("Reverse the word: planet", stream=True, stream_options={"include_usage": True})) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln]
    assert lines[-1] == "data: [DONE]"
    for ln in lines[:-1]:
        ev = json.loads(ln.removeprefix("data: "))
        assert ev["object"] == "chat.completion.chunk"
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev["choices"]:
            chunks.append(ch["delta"].get("content", ""))
            finish = ch["finish_reason"] or finish
    assert "".join(chunks) == "tenalp"            # a real answer from a real trained model
    assert sum(1 for c in chunks if c) >= 3       # streamed token by token, not in one piece
    assert finish == "stop" and usage["completion_tokens"] >= 3


def test_openai_client_streaming_and_plain(server):
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(base_url=server + "/v1", api_key="unused")
    stream = client.chat.completions.create(model="forge-s", stream=True, temperature=0,
                                            messages=[{"role": "user", "content": "Sort these digits: 7 2 9 4"}])
    assert "".join(c.choices[0].delta.content or "" for c in stream if c.choices) == "2 4 7 9"
    out = client.chat.completions.create(model="forge-s", temperature=0, max_tokens=12,
                                         messages=[{"role": "user", "content": "Reverse the word: abc"}])
    assert out.choices[0].message.content == "cba" and out.usage.completion_tokens >= 1
    assert {m.id for m in client.models.list()} == {"forge-s", "forge-twin", "auto"}


def test_router_auto_picks_a_tier(server):
    r = httpx.post(server + "/v1/chat/completions", timeout=30,
                   json={**ask("What is 2 + 2?", temperature=0), "model": "auto"})
    assert r.status_code == 200 and r.headers["x-forge-model"] == "forge-twin" and r.json()["model"] == "forge-twin"


def test_stop_strings(server):
    r = httpx.post(server + "/v1/chat/completions", timeout=30,
                   json=ask("Sort these digits: 9 1 8 2 7", temperature=0, stop=["7"]))
    assert r.json()["choices"][0]["message"]["content"] == "1 2 "


@pytest.mark.parametrize("body,status,needle", [
    ("{not json", 400, "not valid JSON"),
    ({"model": "forge-s"}, 400, "messages"),
    ({"model": "forge-s", "messages": []}, 400, "messages"),
    (ask("hi", temperature=7), 400, "temperature"),
    (ask("hi", n=3), 400, "n"),
    (ask("hi", max_tokens=0), 400, "max_tokens"),
    (ask("hi", max_tokens=100000), 400, "context length"),
    ({"model": "forge-s", "messages": [{"role": "wizard", "content": "x"}]}, 400, "role"),
    ({"model": "nope", "messages": [{"role": "user", "content": "x"}]}, 404, "not served"),
])
def test_malformed_requests_get_clean_errors(server, body, status, needle):
    kw = {"content": body, "headers": {"content-type": "application/json"}} if isinstance(body, str) else {"json": body}
    r = httpx.post(server + "/v1/chat/completions", timeout=30, **kw)
    assert r.status_code == status
    assert needle in r.json()["error"]["message"]
    assert httpx.get(server + "/health").status_code == 200  # and the server is still up


def test_many_concurrent_streams(server):
    import asyncio

    async def go():
        async with httpx.AsyncClient(timeout=60) as c:
            rs = await asyncio.gather(*(c.post(server + "/v1/chat/completions",
                                               json=ask(f"What is {i} + {i}?", temperature=0)) for i in range(32)))
        return [r.json()["choices"][0]["message"]["content"] for r in rs]
    outs = asyncio.run(go())
    assert len(outs) == 32 and all(o.strip().isdigit() for o in outs)


def test_slo_and_metrics_endpoints(server):
    slo = httpx.get(server + "/v1/slo").json()["forge-s"]
    assert slo["controller"] == "on" and slo["state"] in ("holding", "violated")
    m = httpx.get(server + "/metrics").text
    assert 'forge_completion_tokens{model="forge-s"}' in m and "forge_slo_holding" in m


def test_bad_model_exits_cleanly(tmp_path):
    p = subprocess.run([sys.executable, "-m", "forge", "serve", "--model", str(tmp_path / "missing")],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 1
    assert "forge: error: cannot load the tokenizer" in p.stderr and "Traceback" not in p.stderr
