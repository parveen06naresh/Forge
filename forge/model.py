"""A decoder-only transformer that runs Hugging Face weights over Forge's paged KV cache.

Supported families (the architectures behind Llama 2/3, TinyLlama, Mistral, Qwen2/2.5,
Qwen3, SmolLM and many fine-tunes): RMSNorm, rotary embeddings, grouped-query attention,
SwiGLU MLP. Weights are read with `transformers`, then held as plain tensors; the forward
pass below is Forge's own code, adapted from Pacer's engine (pacer/model.py).

Every step takes a *packed, variable-length* batch: all new tokens of all scheduled
sequences in one [T, d] tensor. Prefill chunks and decode tokens share a step, which is
what makes chunked prefill and continuous batching possible.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

SUPPORTED = ("llama", "mistral", "qwen2", "qwen3")


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArchConfig:
    model_type: str
    vocab_size: int
    hidden: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn: int
    eps: float
    max_len: int
    qk_norm: bool


@dataclass
class StepInput:
    """One engine step over a packed batch.

    token_ids:    [T] new tokens of all scheduled sequences, concatenated.
    positions:    [T] absolute position of each new token in its sequence.
    slot_mapping: [T] flat KV-cache slot each new token's K/V is written to.
    seq_spans:    per sequence, (start, end) offsets into the packed tokens.
    block_tables: per sequence, the KV blocks holding its context, in order.
    ctx_lens:     per sequence, context length after this step's tokens are added.
    logits_idx:   [S] packed index of each sequence's last token.
    """
    token_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    seq_spans: list[tuple[int, int]]
    block_tables: list[list[int]]
    ctx_lens: list[int]
    logits_idx: torch.Tensor


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    # Same arithmetic as the Hugging Face reference: normalise in fp32, cast, then scale.
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE (the Hugging Face convention). x: [T, H, D]; cos/sin: [T, D]."""
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


class PagedAttentionWorkspace:
    """Reusable buffers for gathering paged K/V (allocating per layer is slow on CPU)."""

    def __init__(self):
        self.buf: dict[tuple, torch.Tensor] = {}

    def gather(self, cache: torch.Tensor, tables: list[list[int]], max_len: int, slot: str) -> torch.Tensor:
        """[num_blocks, bs, Hkv, D] -> [B, Hkv, max_len, D], copying whole blocks at a time."""
        bs = cache.shape[1]
        nb = -(-max_len // bs)
        idx = torch.tensor([t[:nb] + [0] * (nb - len(t[:nb])) for t in tables], device=cache.device)
        n = idx.numel()
        key = (slot, cache.device, cache.dtype, tuple(cache.shape[1:]))
        ws = self.buf.get(key)
        if ws is None or ws.shape[0] < n:
            ws = self.buf[key] = torch.empty((max(n, 256), *cache.shape[1:]), dtype=cache.dtype, device=cache.device)
        kv = torch.index_select(cache, 0, idx.view(-1), out=ws[:n]).view(len(tables), nb * bs, *cache.shape[2:])
        return kv[:, :max_len].transpose(1, 2)


@dataclass
class AttentionMeta:
    """Per-step attention bookkeeping. It is the same for every layer, so the compiled path
    builds it once per step; the eager path rebuilds it in every layer."""
    decode_tok: torch.Tensor | None          # packed index of each decode token
    decode_tables: list[list[int]]
    decode_len: int                          # longest decode context
    decode_mask: torch.Tensor | None         # [B, 1, 1, L] additive length mask
    prefill: list[tuple[int, int, int, list[int], torch.Tensor]]  # (start, end, ctx_len, table, causal mask)

    @classmethod
    def build(cls, inp: StepInput, device, dtype) -> AttentionMeta:
        decode = [s for s, (a, b) in enumerate(inp.seq_spans) if b - a == 1]
        tok = mask = None
        L = 0
        if decode:
            lens = torch.tensor([inp.ctx_lens[s] for s in decode], device=device)
            L = int(lens.max())
            valid = torch.arange(L, device=device)[None, :] < lens[:, None]
            mask = torch.zeros(valid.shape, dtype=dtype, device=device).masked_fill_(~valid, float("-inf"))
            mask = mask[:, None, None, :]
            tok = torch.tensor([inp.seq_spans[s][0] for s in decode], device=device)
        prefill = []
        for s, (a, b) in enumerate(inp.seq_spans):
            if b - a > 1:
                n, L_s = b - a, inp.ctx_lens[s]
                causal = torch.ones(n, L_s, dtype=torch.bool, device=device).tril(diagonal=L_s - n)
                prefill.append((a, b, L_s, inp.block_tables[s], causal))
        return cls(tok, [inp.block_tables[s] for s in decode], L, mask, prefill)


class PagedLM:
    """Weights + forward pass. Create with `PagedLM.from_pretrained(name_or_path)`."""

    def __init__(self, cfg: ArchConfig, weights: dict[str, torch.Tensor], inv_freq: torch.Tensor,
                 rope_scale: float, device: str, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.w = weights
        self.ws = PagedAttentionWorkspace()
        pos = torch.arange(cfg.max_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = (emb.cos() * rope_scale).to(dtype)
        self.sin = (emb.sin() * rope_scale).to(dtype)

    # ------------------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, name: str, device: str = "cpu", dtype: torch.dtype = torch.float32,
                        max_len: int | None = None) -> PagedLM:
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
            hf_cfg = AutoConfig.from_pretrained(name)
        except Exception as e:  # noqa: BLE001 - any failure here means "cannot load this model"
            raise ModelLoadError(f"cannot read the model config for {name!r}: {e}") from e
        mt = getattr(hf_cfg, "model_type", None)
        if mt not in SUPPORTED:
            raise ModelLoadError(f"{name!r} is a {mt!r} model; Forge's paged executor supports {', '.join(SUPPORTED)}")
        rope_params = getattr(hf_cfg, "rope_parameters", None) or {}
        rope_type = rope_params.get("rope_type", "default")
        if rope_type in ("dynamic", "longrope"):
            raise ModelLoadError(f"{name!r} uses {rope_type!r} RoPE scaling, which depends on sequence length; not supported")
        try:
            hf = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"cannot load weights for {name!r}: {e}") from e
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        rot = LlamaRotaryEmbedding(hf_cfg)
        heads = hf_cfg.num_attention_heads
        head_dim = getattr(hf_cfg, "head_dim", None) or hf_cfg.hidden_size // heads
        limit = hf_cfg.max_position_embeddings
        window = getattr(hf_cfg, "sliding_window", None)
        if window and getattr(hf_cfg, "use_sliding_window", True):
            limit = min(limit, window)  # within the window, sliding attention == full attention
        cfg = ArchConfig(
            model_type=mt, vocab_size=hf_cfg.vocab_size, hidden=hf_cfg.hidden_size,
            n_layers=hf_cfg.num_hidden_layers, n_heads=heads,
            n_kv_heads=getattr(hf_cfg, "num_key_value_heads", None) or heads, head_dim=head_dim,
            ffn=hf_cfg.intermediate_size, eps=hf_cfg.rms_norm_eps,
            max_len=min(limit, max_len) if max_len else limit, qk_norm=(mt == "qwen3"))
        sd = {k.removeprefix("model."): v.detach().to(device) for k, v in hf.state_dict().items()}
        if "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["embed_tokens.weight"]
        del hf
        return cls(cfg, sd, rot.inv_freq, float(rot.attention_scaling), device, dtype)

    def _lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, inp: StepInput, meta: AttentionMeta,
               k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        """Paged attention for one layer. q: [T, H, D]; k, v: [T, Hkv, D]. Returns [T, H, D].

        Writes this step's K/V into their cache slots, then attends: decode tokens in one
        padded, masked batch; each prompt chunk causally over its whole cached context.
        """
        c = self.cfg
        k_cache.view(-1, c.n_kv_heads, c.head_dim)[inp.slot_mapping] = k
        v_cache.view(-1, c.n_kv_heads, c.head_dim)[inp.slot_mapping] = v
        out = torch.empty_like(q)
        if meta.decode_tok is not None:
            kd = self.ws.gather(k_cache, meta.decode_tables, meta.decode_len, "k")
            vd = self.ws.gather(v_cache, meta.decode_tables, meta.decode_len, "v")
            od = F.scaled_dot_product_attention(q[meta.decode_tok].unsqueeze(2), kd, vd, attn_mask=meta.decode_mask,
                                                enable_gqa=True)
            out[meta.decode_tok] = od.squeeze(2)
        for a, b, L, table, causal in meta.prefill:
            kp = self.ws.gather(k_cache, [table], L, "k")[0]
            vp = self.ws.gather(v_cache, [table], L, "v")[0]
            op = F.scaled_dot_product_attention(q[a:b].transpose(0, 1), kp, vp, attn_mask=causal, enable_gqa=True)
            out[a:b] = op.transpose(0, 1)
        return out

    # ------------------------------------------------------------------------- forward
    def _attention(self, i: int, x: torch.Tensor, inp: StepInput, k_cache: torch.Tensor, v_cache: torch.Tensor):
        c = self.cfg
        p = f"layers.{i}.self_attn."
        T = x.shape[0]
        q = self._lin(x, p + "q_proj").view(T, c.n_heads, c.head_dim)
        k = self._lin(x, p + "k_proj").view(T, c.n_kv_heads, c.head_dim)
        v = self._lin(x, p + "v_proj").view(T, c.n_kv_heads, c.head_dim)
        if c.qk_norm:
            q = rms_norm(q, self.w[p + "q_norm.weight"], c.eps)
            k = rms_norm(k, self.w[p + "k_norm.weight"], c.eps)
        cos, sin = self.cos[inp.positions], self.sin[inp.positions]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        out = self.attend(q, k, v, inp, AttentionMeta.build(inp, x.device, q.dtype), k_cache, v_cache)
        return self._lin(out.reshape(T, -1), p + "o_proj")

    @torch.inference_mode()
    def forward(self, inp: StepInput, k_caches: list[torch.Tensor], v_caches: list[torch.Tensor]) -> torch.Tensor:
        """Run one packed step; returns fp32 logits [S, vocab] at each sequence's last token."""
        c = self.cfg
        x = F.embedding(inp.token_ids, self.w["embed_tokens.weight"])
        for i in range(c.n_layers):
            p = f"layers.{i}."
            x = x + self._attention(i, rms_norm(x, self.w[p + "input_layernorm.weight"], c.eps), inp,
                                    k_caches[i], v_caches[i])
            h = rms_norm(x, self.w[p + "post_attention_layernorm.weight"], c.eps)
            m = p + "mlp."
            x = x + self._lin(F.silu(self._lin(h, m + "gate_proj")) * self._lin(h, m + "up_proj"), m + "down_proj")
        x = rms_norm(x[inp.logits_idx], self.w["norm.weight"], c.eps)
        return F.linear(x, self.w["lm_head.weight"]).float()
