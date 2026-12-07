"""The engine thread end to end on a real trained model: continuous batching gives every
request exactly the tokens it would get alone, and EOS / max_tokens / abort all finish cleanly."""
import threading
import time
from pathlib import Path

import pytest
import torch

from forge.engine import Engine, encode_chat
from forge.request import SamplingParams

MODEL = Path(__file__).resolve().parent.parent / "models" / "forge-s"
QUESTIONS = ["What is 12 + 30?", "Reverse the word: planet", "Sort these digits: 7 2 9 4 1",
             "What is 905 - 388?", "Reverse the word: abc", "What is 7 + 8?"]


@pytest.fixture(scope="module")
def engine():
    e = Engine.build("forge-s", str(MODEL), profile_steps=8, kv_cache_tokens=2048, block_size=4,
                     max_step_tokens=24).start()
    yield e
    e.stop()


def generate(e, prompts, max_tokens=12, ignore_eos=False):
    done, outs, reasons = threading.Event(), {}, {}
    lock = threading.Lock()

    def cb(i):
        def f(tok, reason):
            with lock:
                if tok is not None:
                    outs.setdefault(i, []).append(tok)
                if reason:
                    reasons[i] = reason
                    if len(reasons) == len(prompts):
                        done.set()
        return f

    for i, p in enumerate(prompts):
        e.submit(p, SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=ignore_eos), cb(i))
    assert done.wait(60)
    return [outs[i] for i in range(len(prompts))], [reasons[i] for i in range(len(prompts))]


def test_batched_equals_alone_equals_huggingface(engine):
    from transformers import AutoModelForCausalLM

    tok = engine.tokenizer
    prompts = [encode_chat(tok, [{"role": "user", "content": q}]) for q in QUESTIONS]
    together, reasons = generate(engine, prompts)
    alone = [generate(engine, [p])[0][0] for p in prompts]
    assert together == alone
    assert set(reasons) == {"stop"}
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    for p, out in zip(prompts, together):
        ref = hf.generate(torch.tensor([p]), max_new_tokens=12, do_sample=False, eos_token_id=tok.eos_token_id,
                          pad_token_id=tok.pad_token_id)[0, len(p):].tolist()
        assert out == ref
    assert tok.decode(together[1], skip_special_tokens=True) == "tenalp"


def test_max_tokens_and_ignore_eos(engine):
    p = encode_chat(engine.tokenizer, [{"role": "user", "content": "What is 1 + 1?"}])
    outs, reasons = generate(engine, [p], max_tokens=5, ignore_eos=True)
    assert len(outs[0]) == 5 and reasons == ["length"]


def test_abort_frees_kv_blocks(engine):
    p = encode_chat(engine.tokenizer, [{"role": "user", "content": "What is 1 + 1?"}])
    free0 = engine.cache.num_free
    seen = threading.Event()
    r = engine.submit(p, SamplingParams(max_tokens=200, temperature=0.0, ignore_eos=True), lambda t, s: seen.set())
    assert seen.wait(10)
    engine.abort(r)
    deadline = time.time() + 10
    while (engine.cache.num_free != free0 or not r.finished) and time.time() < deadline:
        time.sleep(0.01)
    assert r.finish_reason == "abort" and engine.cache.num_free == free0


def test_rejects_requests_that_can_never_fit(engine):
    with pytest.raises(ValueError, match="context length"):
        engine.submit([1] * 10, SamplingParams(max_tokens=10_000), None)
    with pytest.raises(ValueError, match="empty"):
        engine.submit([], SamplingParams(max_tokens=4), None)
