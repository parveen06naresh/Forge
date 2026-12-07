"""The paged executor reproduces Hugging Face's own forward pass, family by family."""
import pytest
import torch
from conftest import tiny_hf_model

from forge.executor import Executor
from forge.kv_cache import PagedKVCache
from forge.model import ModelLoadError, PagedLM
from forge.request import Request, SamplingParams


def run_paged(model: PagedLM, prompt: list[int], chunk: int, n_new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Greedy-generate with chunked prefill through the paged cache; return tokens and per-token logits."""
    cache = PagedKVCache.for_budget(model.cfg, 256, block_size=4, dtype=torch.float32, device="cpu")
    ex = Executor(model, cache)
    r = Request(0, prompt, SamplingParams(max_tokens=n_new, temperature=0.0))
    r.blocks = cache.allocate(r.footprint)
    logits = []
    orig = model.forward

    def spy(inp, k, v):
        out = orig(inp, k, v)
        logits.append(out[0].clone())
        return out

    model.forward = spy
    while len(r.output_ids) < n_new:
        ex.run([(r, min(chunk, r.remaining_prefill) if r.in_prefill else 1)])
    model.forward = orig
    return r.output_ids, logits


@pytest.mark.parametrize("arch", ["llama", "llama3-rope", "mistral", "qwen2", "qwen3"])
def test_matches_huggingface(arch, tmp_path):
    from transformers import AutoModelForCausalLM

    path = tiny_hf_model(arch, tmp_path / arch)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    model = PagedLM.from_pretrained(str(path))
    prompt = torch.randint(0, 97, (23,), generator=torch.Generator().manual_seed(1)).tolist()
    toks, logits = run_paged(model, prompt, chunk=7, n_new=12)

    with torch.no_grad():
        ids = torch.tensor([prompt + toks])
        ref = hf(ids).logits[0]
    # Every sampled position: prompt end, then each generated token.
    sampled_logits = logits[-12:]
    for j, lg in enumerate(sampled_logits):
        torch.testing.assert_close(lg, ref[len(prompt) - 1 + j], atol=2e-4, rtol=1e-4)
    hf_greedy = hf.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False)[0, len(prompt):].tolist()
    assert toks == hf_greedy


def test_unsupported_architecture_is_a_clean_error(tmp_path):
    import transformers as T

    T.GPT2LMHeadModel(T.GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=50)).save_pretrained(tmp_path)
    with pytest.raises(ModelLoadError, match="gpt2"):
        PagedLM.from_pretrained(str(tmp_path))


def test_missing_model_is_a_clean_error(tmp_path):
    with pytest.raises(ModelLoadError, match="cannot read the model config"):
        PagedLM.from_pretrained(str(tmp_path / "does-not-exist"))
