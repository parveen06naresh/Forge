"""Forge's graph IR: a flat, SSA-form dataflow graph of tensor operators.

Every value is a 2-D tensor [rows, cols] whose row count is symbolic: "T" (all tokens in the
step), "S" (one row per sequence, at the sampled positions) or a fixed number (parameters).
Columns are always static, which is what lets the code generator bake them into kernels.

Operators (inputs -> outputs):
  input                       -> x                 graph input (token embeddings, rope tables, ...)
  param                       -> w                 a constant tensor (weights)
  linear        x, w[, b]     -> y                 y = x @ w.T + b
  rms_norm      x, w          -> y                 per row; attr eps
  add           a, b          -> y
  silu          x             -> y
  mul           a, b          -> y
  head_rms_norm x, w          -> y                 rms_norm over each head_dim slice; attrs heads, eps
  rope          x, cos, sin   -> y                 rotate-half RoPE per head; attr heads
  take_rows     x, idx        -> y                 y = x[idx]; changes the row symbol (T -> S)
  attention     q, k, v       -> o                 paged attention incl. KV-cache write; attr layer
Fused operators, introduced only by passes (forge/compiler/passes.py):
  slice_cols    x             -> y                 a column range of x (a view, no copy)
  silu_mul      gu            -> y                 silu(gu[:, :F]) * gu[:, F:]
  add_rms_norm  a, b, w       -> s, y              s = a + b; y = rms_norm(s)
  rope_qk       qkv, cos, sin[, qn, kn] -> q, k    optional per-head norm, then RoPE, for q and k at once
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field


@dataclass
class Value:
    name: str
    rows: str | int     # "T", "S" or a constant
    cols: int
    producer: Node | None = None

    def __repr__(self) -> str:
        return f"%{self.name}[{self.rows}x{self.cols}]"


@dataclass(eq=False)
class Node:
    op: str
    inputs: list[Value]
    outputs: list[Value]
    attrs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        outs = ", ".join(map(repr, self.outputs))
        ins = ", ".join(f"%{v.name}" for v in self.inputs)
        attrs = "".join(f" {k}={v}" for k, v in self.attrs.items() if k != "tensor")
        return f"{outs} = {self.op}({ins}){attrs}"


class Graph:
    def __init__(self):
        self.nodes: list[Node] = []
        self.inputs: list[Value] = []
        self.outputs: list[Value] = []
        self._ids = itertools.count()

    def value(self, rows, cols: int, hint: str = "v") -> Value:
        return Value(f"{hint}{next(self._ids)}", rows, cols)

    def add(self, op: str, inputs: list[Value], outs: list[tuple], **attrs) -> list[Value]:
        """Append a node; `outs` is a list of (rows, cols, name hint)."""
        values = [self.value(r, c, h) for r, c, h in outs]
        node = Node(op, list(inputs), values, attrs)
        for v in values:
            v.producer = node
        self.nodes.append(node)
        return values

    def input(self, name: str, rows, cols: int) -> Value:
        v = Value(name, rows, cols)
        self.inputs.append(v)
        return v

    def param(self, tensor, hint: str = "w") -> Value:
        rows, cols = (tensor.shape[0], tensor.shape[1]) if tensor.dim() == 2 else (1, tensor.shape[0])
        return self.add("param", [], [(rows, cols, hint)], tensor=tensor)[0]

    # ------------------------------------------------------------------ analysis
    def users(self) -> dict[int, list[Node]]:
        out: dict[int, list[Node]] = {}
        for n in self.nodes:
            for v in n.inputs:
                out.setdefault(id(v), []).append(n)
        return out

    def replace_uses(self, old: Value, new: Value) -> None:
        for n in self.nodes:
            n.inputs = [new if v is old else v for v in n.inputs]
        self.outputs = [new if v is old else v for v in self.outputs]

    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n in self.nodes:
            counts[n.op] = counts.get(n.op, 0) + 1
        return counts

    def verify(self) -> None:
        """Every input is defined before use; row symbols and column counts agree."""
        defined = {id(v) for v in self.inputs}
        for n in self.nodes:
            for v in n.inputs:
                if id(v) not in defined:
                    raise ValueError(f"{n!r} uses %{v.name} before it is defined")
            for v in n.outputs:
                defined.add(id(v))
            _check_shapes(n)
        for v in self.outputs:
            if id(v) not in defined:
                raise ValueError(f"graph output %{v.name} is never defined")

    def __str__(self) -> str:
        head = "graph(" + ", ".join(map(repr, self.inputs)) + "):"
        body = [f"  {n!r}" for n in self.nodes if n.op != "param"]
        return "\n".join([head, *body, "  return " + ", ".join(f"%{v.name}" for v in self.outputs)])


def _check_shapes(n: Node) -> None:
    i, o = n.inputs, n.outputs
    bad = None
    if n.op == "linear" and i[0].cols != i[1].cols:
        bad = "x.cols != w.cols"
    elif n.op == "linear" and o[0].cols != i[1].rows:
        bad = "output width != weight rows"
    elif n.op == "linear" and o[0].rows != i[0].rows:
        bad = "output rows != input rows"
    elif n.op in ("add", "mul") and (i[0].cols != i[1].cols or i[0].rows != i[1].rows):
        bad = "operand shapes differ"
    elif n.op in ("rms_norm", "add_rms_norm") and i[-1].cols != o[-1].cols:
        bad = "norm weight width != row width"
    elif n.op == "silu_mul" and i[0].cols != 2 * o[0].cols:
        bad = "silu_mul input must be twice the output width"
    if bad:
        raise ValueError(f"{n!r}: {bad}")
