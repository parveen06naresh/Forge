"""Build a model with exactly Qwen2.5-0.5B's architecture and size, with random weights.

    python -m benchmarks.make_shape_model --out models/qwen2.5-0.5b-shape

Hugging Face downloads are blocked where these benchmarks were run, so the real weights
could not be fetched. Serving cost (FLOPs, bytes moved, KV footprint) depends only on
the architecture, never on the weight values, so this checkpoint measures the latency and
throughput the real model would get on the same machine. Its text output is meaningless,
so benchmarks run it with ignore_eos and a fixed max_tokens. The tokenizer is Forge's
small local one; generated ids outside it decode to empty strings but still stream as
one chunk per token.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

# From Qwen/Qwen2.5-0.5B-Instruct config.json.
QWEN25_05B = dict(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                  num_attention_heads=14, num_key_value_heads=2, max_position_embeddings=32768,
                  rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=True, use_sliding_window=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/qwen2.5-0.5b-shape")
    ap.add_argument("--tokenizer", default="models/forge-s")
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = Qwen2Config(**QWEN25_05B, max_window_layers=24)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cfg.eos_token_id = tok.eos_token_id
    cfg.pad_token_id = tok.pad_token_id
    model = Qwen2ForCausalLM(cfg)
    n = sum(p.numel() for p in model.parameters())
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"wrote {out} ({n / 1e6:.1f}M parameters)")


if __name__ == "__main__":
    main()
