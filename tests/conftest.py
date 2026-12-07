import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


def tiny_hf_model(arch: str, path: Path, seed: int = 0) -> Path:
    """Save a randomly initialised, very small Hugging Face model of the given family."""
    import transformers as T

    torch.manual_seed(seed)
    common = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg, cls = {
        "llama": (T.LlamaConfig(**common, tie_word_embeddings=False), T.LlamaForCausalLM),
        "llama3-rope": (T.LlamaConfig(**common, rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0,
                        "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                        "original_max_position_embeddings": 64}), T.LlamaForCausalLM),
        "mistral": (T.MistralConfig(**common, sliding_window=None), T.MistralForCausalLM),
        "qwen2": (T.Qwen2Config(**common, tie_word_embeddings=True), T.Qwen2ForCausalLM),
        "qwen3": (T.Qwen3Config(**common, head_dim=32), T.Qwen3ForCausalLM),
    }[arch]
    model = cls(cfg).eval()
    with torch.no_grad():  # random but non-trivial norms and biases, so every weight is exercised
        for n, p in model.named_parameters():
            if "norm" in n or n.endswith("bias"):
                p.add_(torch.randn_like(p) * 0.1)
    model.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_llama(tmp_path_factory):
    return tiny_hf_model("llama", tmp_path_factory.mktemp("llama"))
