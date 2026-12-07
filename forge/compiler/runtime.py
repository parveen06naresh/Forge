"""Lowering the optimised graph to an executable program.

`compile_model` runs frontend -> passes -> memory plan -> codegen and returns a
`CompiledModel` whose `forward` replaces PagedLM.forward. Two backends:

  cpp    float32 on CPU: fused operators call generated C++ kernels; GEMMs write into
         planned buffers (torch.mm(out=)); no tensor is allocated per step except by attention.
  torch  any device / dtype (CUDA, MPS, bf16): the same optimised graph (fused GEMMs, hoisted
         RoPE gathers, sunk gather), with fused operators expressed as PyTorch ops.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from ..model import AttentionMeta, PagedLM, StepInput, apply_rope, rms_norm
from . import passes
from .codegen import KernelLibrary
from .frontend import lower
from .ir import Graph


@dataclass
class CompileReport:
    backend: str
    ops_before: dict
    ops_after: dict
    rewrites: dict
    buffers: int
    planned_bytes_per_token: int
    unplanned_bytes_per_token: int
    kernels: list[str] = field(default_factory=list)
    compile_seconds: float = 0.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _bytes_per_row(values) -> int:
    return 4 * sum(v.cols for v in values)


def _ptr(t: torch.Tensor):
    return t.data_ptr()


class CompiledModel:
    def __init__(self, model: PagedLM, graph: Graph, backend: str, lib: KernelLibrary | None,
                 where: dict, slots: list, report: CompileReport):
        self.model = model
        self.g = graph
        self.backend = backend
        self.lib = lib
        self.where = where
        self.slots = slots
        self.report = report
        self.capacity = {"T": 0, "S": 0}
        self.arena: list[torch.Tensor] = []
        self._build_steps()

    # ------------------------------------------------------------------ buffers
    def _ensure(self, T: int, S: int) -> None:
        if T <= self.capacity["T"] and S <= self.capacity["S"]:
            return
        cap = {"T": max(T, 2 * self.capacity["T"], 64), "S": max(S, 2 * self.capacity["S"], 64)}
        dev, dt = self.model.device, self.model.dtype
        self.arena = [torch.empty(cap[r] * w, device=dev, dtype=dt) for r, w in self.slots]
        self.capacity = cap

    def _buf(self, v, rows: int) -> torch.Tensor:
        # A slot is flat storage, so a narrower value still gets a contiguous [rows, cols] tensor.
        return self.arena[self.where[id(v)]][: rows * v.cols].view(rows, v.cols)

    # ------------------------------------------------------------------ program
    def _build_steps(self) -> None:
        self.steps = [("param", n.outputs[0], n.attrs["tensor"]) if n.op == "param" else (n.op, n, None)
                      for n in self.g.nodes]
        self._cpp = self.backend == "cpp"
        self._lib = self.lib

    def forward(self, inp: StepInput, k_caches, v_caches) -> torch.Tensor:
        """Same contract as PagedLM.forward. On the cpp backend the returned logits live in a
        planned buffer that the next call overwrites (the executor samples before then)."""
        m = self.model
        T, S = inp.token_ids.shape[0], inp.logits_idx.shape[0]
        rows = {"T": T, "S": S}
        cpp = self._cpp
        if cpp:
            self._ensure(T, S)
        env: dict[int, torch.Tensor] = {}
        g = self.g
        env[id(g.inputs[0])] = F.embedding(inp.token_ids, m.w["embed_tokens.weight"])
        env[id(g.inputs[1])] = inp.positions
        env[id(g.inputs[2])] = inp.logits_idx
        meta = AttentionMeta.build(inp, m.device, m.dtype)   # hoisted: once per step, not per layer
        lib = self._lib

        def out(v):
            r = v.rows if isinstance(v.rows, int) else rows[v.rows]
            return self._buf(v, r) if cpp else None

        with torch.inference_mode():
            for op, n, t in self.steps:
                if op == "param":
                    env[id(n)] = t
                    continue
                ins = [env[id(v)] for v in n.inputs]
                o, a = n.outputs, n.attrs
                if op == "linear":
                    x, W = ins[0], ins[1]
                    if cpp:
                        y = out(o[0])
                        if len(ins) == 3:
                            torch.addmm(ins[2], x, W.t(), out=y)
                        else:
                            torch.mm(x, W.t(), out=y)
                    else:
                        y = F.linear(x, W, ins[2] if len(ins) == 3 else None)
                    env[id(o[0])] = y
                elif op == "slice_cols":
                    env[id(o[0])] = ins[0][:, a["start"]:a["end"]]
                elif op == "take_rows":
                    src, idx = ins
                    if cpp:
                        y = out(o[0])
                        torch.index_select(src, 0, idx, out=y)
                    else:
                        y = src.index_select(0, idx)
                    env[id(o[0])] = y
                elif op == "rms_norm":
                    x, w = ins
                    if cpp:
                        y = out(o[0])
                        lib[a["kernel"]](_ptr(x), x.stride(0), _ptr(w), _ptr(y), x.shape[0])
                    else:
                        y = rms_norm(x, w, a["eps"])
                    env[id(o[0])] = y
                elif op == "add_rms_norm":
                    x1, x2, w = ins
                    if cpp:
                        s, y = out(o[0]), out(o[1])
                        lib[a["kernel"]](_ptr(x1), x1.stride(0), _ptr(x2), x2.stride(0), _ptr(w), _ptr(s), _ptr(y),
                                         x1.shape[0])
                    else:
                        s = x1 + x2
                        y = rms_norm(s, w, a["eps"])
                    env[id(o[0])], env[id(o[1])] = s, y
                elif op == "silu_mul":
                    gu = ins[0]
                    if cpp:
                        y = out(o[0])
                        lib[a["kernel"]](_ptr(gu), gu.stride(0), _ptr(y), gu.shape[0])
                    else:
                        Fd = o[0].cols
                        y = F.silu(gu[:, :Fd]) * gu[:, Fd:]
                    env[id(o[0])] = y
                elif op == "rope_qk":
                    qkv, cos, sin = ins[:3]
                    D = a["head_dim"]
                    if cpp:
                        q, k = out(o[0]), out(o[1])
                        extra = [_ptr(ins[3]), _ptr(ins[4])] if a["qk_norm"] else []
                        lib[a["kernel"]](_ptr(qkv), qkv.stride(0), _ptr(cos), _ptr(sin), *extra, _ptr(q), _ptr(k),
                                         qkv.shape[0])
                    else:
                        Tn = qkv.shape[0]
                        q = qkv[:, a["q_off"]:a["q_off"] + a["q_heads"] * D].reshape(Tn, a["q_heads"], D)
                        k = qkv[:, a["k_off"]:a["k_off"] + a["k_heads"] * D].reshape(Tn, a["k_heads"], D)
                        if a["qk_norm"]:
                            q, k = rms_norm(q, ins[3], a["eps"]), rms_norm(k, ins[4], a["eps"])
                        q = apply_rope(q, cos, sin).reshape(Tn, -1)
                        k = apply_rope(k, cos, sin).reshape(Tn, -1)
                    env[id(o[0])], env[id(o[1])] = q, k
                elif op == "attention":
                    q, k, v = ins
                    c = m.cfg
                    Tn = q.shape[0]
                    i = a["layer"]
                    res = m.attend(q.view(Tn, c.n_heads, c.head_dim), k.view(Tn, c.n_kv_heads, c.head_dim),
                                   v.view(Tn, c.n_kv_heads, c.head_dim), inp, meta, k_caches[i], v_caches[i])
                    env[id(o[0])] = res.view(Tn, -1)
                else:  # unfused reference operators (only reached if a pattern did not match)
                    env[id(o[0])] = _reference(op, ins, a)
        return env[id(g.outputs[0])].float()


def _reference(op: str, ins: list[torch.Tensor], a: dict) -> torch.Tensor:
    if op == "add":
        return ins[0] + ins[1]
    if op == "mul":
        return ins[0] * ins[1]
    if op == "silu":
        return F.silu(ins[0])
    if op == "rms_norm":
        return rms_norm(ins[0], ins[1], a["eps"])
    if op == "head_rms_norm":
        T = ins[0].shape[0]
        return rms_norm(ins[0].reshape(T, a["heads"], -1), ins[1], a["eps"]).reshape(T, -1)
    if op == "rope":
        T = ins[0].shape[0]
        return apply_rope(ins[0].reshape(T, a["heads"], -1), ins[1], ins[2]).reshape(T, -1)
    raise ValueError(f"no lowering for {op!r}")


def compile_model(model: PagedLM, backend: str | None = None, cache_dir: Path | None = None) -> CompiledModel:
    t0 = time.perf_counter()
    if backend is None:
        backend = "cpp" if model.device == "cpu" and model.dtype == torch.float32 else "torch"
    if backend == "cpp" and (model.device != "cpu" or model.dtype != torch.float32):
        raise ValueError("the cpp backend generates float32 CPU kernels; use backend='torch' for other devices")
    g = lower(model)
    before = g.op_counts()
    unplanned = _bytes_per_row([v for n in g.nodes if n.op != "param" for v in n.outputs if v.rows == "T"])
    rewrites = passes.optimize(g)
    where, slots = passes.plan_memory(g)
    lib = None
    if backend == "cpp":
        lib = KernelLibrary()
        for n in g.nodes:
            a = n.attrs
            if n.op == "rms_norm":
                a["kernel"] = lib.request("rms_norm", H=n.outputs[0].cols, eps=a["eps"])
            elif n.op == "add_rms_norm":
                a["kernel"] = lib.request("add_rms_norm", H=n.outputs[1].cols, eps=a["eps"])
            elif n.op == "silu_mul":
                a["kernel"] = lib.request("silu_mul", F=n.outputs[0].cols)
            elif n.op == "rope_qk":
                a["kernel"] = lib.request("rope_qk", QH=a["q_heads"], KH=a["k_heads"], D=a["head_dim"], qoff=a["q_off"],
                                          koff=a["k_off"], eps=a.get("eps") if a["qk_norm"] else None)
        lib.build(cache_dir or Path(__file__).resolve().parent.parent.parent / "_build")
    # Keep only the weights the compiled program still reads (fusion replaced the rest).
    keep = {id(n.attrs["tensor"]) for n in g.nodes if n.op == "param"}
    model.w = {k: v for k, v in model.w.items() if id(v) in keep or k == "embed_tokens.weight"}
    report = CompileReport(
        backend=backend, ops_before=before, ops_after=g.op_counts(), rewrites=rewrites, buffers=len(slots),
        planned_bytes_per_token=4 * sum(w for r, w in slots if r == "T"),
        unplanned_bytes_per_token=unplanned,
        kernels=sorted(lib.sources) if lib else [], compile_seconds=round(time.perf_counter() - t0, 3))
    return CompiledModel(model, g, backend, lib, where, slots, report)
