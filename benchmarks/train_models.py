"""Train the two local models Forge serves in its benchmarks (Hugging Face format).

    python -m benchmarks.train_models --out models

Writes models/forge-s (small, cheap) and models/forge-l (larger, stronger): standard
LlamaForCausalLM checkpoints with a byte-level BPE tokenizer and a chat template, loadable
by `transformers.AutoModelForCausalLM` and by `python -m forge serve --model models/forge-l`.
They exist because this environment cannot download pretrained weights; Forge itself
serves any Llama/Mistral/Qwen2/Qwen3-architecture checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from .tasks import dataset, sample

SPECIALS = ["<|pad|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)
SIZES = {
    "forge-s": dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    intermediate_size=384, steps=2500, lr=3e-3),
    "forge-l": dict(hidden_size=256, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4,
                    intermediate_size=768, steps=6000, lr=1e-3),
}


def build_tokenizer(out: Path) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    corpus = [f"{p}\n{a}" for p, a, _, _ in dataset(20000, seed=123)]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=384, special_tokens=SPECIALS,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|end|>", pad_token="<|pad|>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out)
    return fast


def encode(tok, prompt: str, answer: str) -> tuple[list[int], int]:
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    h = tok(head, add_special_tokens=False)["input_ids"]
    a = tok(answer + "<|end|>", add_special_tokens=False)["input_ids"]
    return h + a, len(h)


def batch(tok, rng: random.Random, n: int):
    seqs = [encode(tok, *sample(rng)[:2]) for _ in range(n)]
    L = max(len(s) for s, _ in seqs)
    ids = torch.full((n, L), tok.pad_token_id)
    labels = torch.full((n, L), -100)
    for i, (s, h) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        labels[i, h:len(s)] = torch.tensor(s[h:])
    return ids, labels


@torch.no_grad()
def exact_match(model, tok, n: int = 400, seed: int = 999) -> float:
    model.eval()
    ok = 0
    for p, a, _, _ in dataset(n, seed):
        _, h = encode(tok, p, a)
        ids = torch.tensor([encode(tok, p, a)[0][:h]])
        out = model.generate(ids, max_new_tokens=32, do_sample=False, eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id)
        ok += tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip() == a
    model.train()
    return ok / n


def train(name: str, tok, out: Path, batch_size: int, seed: int) -> dict:
    spec = dict(SIZES[name])
    steps, peak = spec.pop("steps"), spec.pop("lr")
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=len(tok), max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=True,
                      bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **spec)
    model = LlamaForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(0.9, 0.98), weight_decay=0.01)
    rng = random.Random(seed)
    warm = 200
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = peak * min(step / warm, 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, labels = batch(tok, rng, batch_size)
        loss = model(input_ids=ids, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == 1:
            print(f"[{name}] step {step}/{steps} loss {loss.item():.4f} lr {lr:.2e} {time.time() - t0:.0f}s", flush=True)
    acc = exact_match(model, tok)
    path = out / name
    model.save_pretrained(path)
    tok.save_pretrained(path)
    info = {"name": name, "params": sum(p.numel() for p in model.parameters()), "steps": steps,
            "batch_size": batch_size, "peak_lr": peak, "train_seconds": round(time.time() - t0, 1), "exact_match_400": acc}
    (path / "training.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--only", choices=list(SIZES))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_dir = out / "_tokenizer"
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir) if tok_dir.exists() else build_tokenizer(tok_dir)
    for name in [args.only] if args.only else list(SIZES):
        train(name, tok, out, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
