"""Optimisation passes over the graph IR. Each pass rewrites the graph in place and returns
how many rewrites it made, so tests and `forge compile --explain` can show what happened.

Pipeline (see `optimize`):
  cse                  merge identical nodes (the per-layer RoPE-table gathers become one)
  sink_gather          take_rows(add(a, b)) -> add(take_rows(a), take_rows(b)): the last residual
                       add runs on one row per sequence instead of every token of the step
  fuse_linears         linears that share an input become one GEMM over concatenated weights
                       (Q, K, V -> QKV; gate, up -> gate_up), outputs become column views
  fuse_silu_mul        mul(silu(gate), up) over adjacent column views -> silu_mul
  fuse_rope_qk         (head norm +) RoPE of the Q and K views of one QKV buffer -> rope_qk
  fuse_add_rms_norm    rms_norm(add(a, b)) -> add_rms_norm: one pass makes the residual and its norm
  dce                  drop nodes nobody uses (attention is kept: it writes the KV cache)
Then `plan_memory` assigns every intermediate to a reusable buffer by liveness.
"""
from __future__ import annotations

import torch

from .ir import Graph, Node, Value

SIDE_EFFECTS = {"attention"}
VIEWS = {"slice_cols"}


def _key(n: Node):
    attrs = tuple(sorted((k, id(v) if k == "tensor" else v) for k, v in n.attrs.items()))
    return (n.op, tuple(id(v) for v in n.inputs), attrs)


def cse(g: Graph) -> int:
    seen: dict = {}
    hits = 0
    for n in list(g.nodes):
        if n.op in SIDE_EFFECTS or n.op == "input":
            continue
        k = _key(n)
        if k in seen:
            for old, new in zip(n.outputs, seen[k].outputs):
                g.replace_uses(old, new)
            g.nodes.remove(n)
            hits += 1
        else:
            seen[k] = n
    return hits


def sink_gather(g: Graph) -> int:
    hits = 0
    users = g.users()
    for n in list(g.nodes):
        if n.op != "take_rows":
            continue
        src = n.inputs[0].producer
        if src is None or src.op != "add" or len(users.get(id(src.outputs[0]), [])) != 1:
            continue
        idx, rows = n.inputs[1], n.outputs[0].rows
        i = g.nodes.index(n)
        a = g.value(rows, src.inputs[0].cols, "ga")
        b = g.value(rows, src.inputs[1].cols, "gb")
        ga = Node("take_rows", [src.inputs[0], idx], [a])
        gb = Node("take_rows", [src.inputs[1], idx], [b])
        a.producer, b.producer = ga, gb
        n.op, n.inputs = "add", [a, b]
        g.nodes[i:i] = [ga, gb]
        g.nodes.remove(src)
        hits += 1
        users = g.users()
    return hits


def fuse_linears(g: Graph) -> int:
    hits = 0
    groups: dict[tuple, list[Node]] = {}
    for n in g.nodes:  # same input and same bias-ness (Llama-3.x style: biased QKV, unbiased o_proj)
        if n.op == "linear":
            groups.setdefault((id(n.inputs[0]), len(n.inputs)), []).append(n)
    for group in groups.values():
        if len(group) < 2:
            continue
        weights = [n.inputs[1].producer.attrs["tensor"] for n in group]
        W = g.param(torch.cat(weights, 0).contiguous(), "wcat")
        ins = [group[0].inputs[0], W]
        if len(group[0].inputs) == 3:
            ins.append(g.param(torch.cat([n.inputs[2].producer.attrs["tensor"] for n in group]).contiguous(), "bcat"))
        g.nodes.remove(W.producer)
        if len(ins) == 3:
            g.nodes.remove(ins[2].producer)
        first = g.nodes.index(group[0])
        y = g.value(group[0].outputs[0].rows, W.rows, "ycat")
        fused = Node("linear", ins, [y])
        y.producer = fused
        new = [W.producer] + ([ins[2].producer] if len(ins) == 3 else []) + [fused]
        off = 0
        for n in group:
            out = n.outputs[0]
            view = Node("slice_cols", [y], [out], {"start": off, "end": off + out.cols})
            out.producer = view
            new.append(view)
            off += out.cols
        for n in group:
            g.nodes.remove(n)
        g.nodes[first:first] = new
        hits += 1
    return hits


def _slice(v: Value):
    p = v.producer
    return (p.inputs[0], p.attrs["start"], p.attrs["end"]) if p is not None and p.op == "slice_cols" else None


def fuse_silu_mul(g: Graph) -> int:
    hits = 0
    users = g.users()
    for n in list(g.nodes):
        if n.op != "mul":
            continue
        s = n.inputs[0].producer
        if s is None or s.op != "silu" or len(users.get(id(s.outputs[0]), [])) != 1:
            continue
        a, b = _slice(s.inputs[0]), _slice(n.inputs[1])
        if not a or not b or a[0] is not b[0]:
            continue
        F = n.outputs[0].cols
        if (a[1], a[2], b[1], b[2]) != (0, F, F, 2 * F) or a[0].cols != 2 * F:
            continue
        n.op, n.inputs = "silu_mul", [a[0]]
        g.nodes.remove(s)
        hits += 1
    dce(g)
    return hits


def fuse_rope_qk(g: Graph) -> int:
    hits = 0
    by_src: dict = {}
    for n in g.nodes:
        if n.op != "rope":
            continue
        x, norm = n.inputs[0], None
        if x.producer is not None and x.producer.op == "head_rms_norm":
            norm = x.producer
            x = x.producer.inputs[0]
        sl = _slice(x)
        if sl:
            by_src.setdefault((id(sl[0]), id(n.inputs[1]), id(n.inputs[2])), []).append((n, norm, sl))
    for items in by_src.values():
        if len(items) != 2:
            continue
        (rq, nq, sq), (rk, nk, sk) = sorted(items, key=lambda t: t[2][1])
        if (nq is None) != (nk is None):
            continue
        D = rq.inputs[1].cols
        ins = [sq[0], rq.inputs[1], rq.inputs[2]] + ([nq.inputs[1], nk.inputs[1]] if nq else [])
        attrs = {"q_heads": rq.attrs["heads"], "k_heads": rk.attrs["heads"], "head_dim": D,
                 "q_off": sq[1], "k_off": sk[1], "qk_norm": nq is not None}
        if nq:
            attrs["eps"] = nq.attrs["eps"]
        fused = Node("rope_qk", ins, [rq.outputs[0], rk.outputs[0]], attrs)
        rq.outputs[0].producer = rk.outputs[0].producer = fused
        g.nodes[g.nodes.index(rk)] = fused
        g.nodes.remove(rq)
        for nn in (nq, nk):
            if nn is not None:
                g.nodes.remove(nn)
        hits += 1
    dce(g)
    return hits


def fuse_add_rms_norm(g: Graph) -> int:
    hits = 0
    for n in list(g.nodes):
        if n.op != "rms_norm":
            continue
        a = n.inputs[0].producer
        if a is None or a.op != "add":
            continue
        s = a.outputs[0]
        n.op, n.inputs, n.outputs = "add_rms_norm", [a.inputs[0], a.inputs[1], n.inputs[1]], [s, n.outputs[0]]
        s.producer = n
        g.nodes.remove(a)
        hits += 1
    return hits


def dce(g: Graph) -> int:
    removed = 0
    while True:
        used = {id(v) for n in g.nodes for v in n.inputs} | {id(v) for v in g.outputs}
        dead = [n for n in g.nodes if n.op not in SIDE_EFFECTS and not any(id(v) in used for v in n.outputs)]
        if not dead:
            return removed
        for n in dead:
            g.nodes.remove(n)
        removed += len(dead)


PIPELINE = [cse, sink_gather, fuse_linears, fuse_silu_mul, fuse_rope_qk, fuse_add_rms_norm, dce]


def optimize(g: Graph, passes=PIPELINE) -> dict[str, int]:
    report = {}
    for p in passes:
        report[p.__name__] = p(g)
        g.verify()
    return report


# --------------------------------------------------------------------- memory planning
def plan_memory(g: Graph) -> tuple[dict[int, int], list[tuple[str, int]]]:
    """Assign each intermediate value a buffer slot, reusing slots whose values are dead.

    Returns ({id(value): slot}, [(row symbol, width) per slot]). Views share their parent's
    slot and keep it alive; parameters and graph inputs are not planned. Outputs of a node
    never share a slot with that node's inputs (kernels do not work in place).
    """
    alias: dict[int, Value] = {}
    for n in g.nodes:
        if n.op in VIEWS:
            alias[id(n.outputs[0])] = alias.get(id(n.inputs[0]), n.inputs[0])
    root = lambda v: alias.get(id(v), v)  # noqa: E731
    last: dict[int, int] = {}
    for i, n in enumerate(g.nodes):
        for v in n.inputs:
            last[id(root(v))] = i
    for v in g.outputs:
        last[id(root(v))] = len(g.nodes)
    slots: list[list] = []          # [rows, width, busy_until]
    where: dict[int, int] = {}
    for i, n in enumerate(g.nodes):
        if n.op in ("param", *VIEWS):
            continue
        for v in n.outputs:
            end = last.get(id(v), i)
            free = [s for s, (r, _, until) in enumerate(slots) if r == v.rows and until < i]
            fit = [s for s in free if slots[s][1] >= v.cols]
            if fit:
                s = min(fit, key=lambda s: slots[s][1])
            elif free:
                s = max(free, key=lambda s: slots[s][1])
                slots[s][1] = v.cols
            else:
                slots.append([v.rows, v.cols, end])
                s = len(slots) - 1
            slots[s][2] = max(end, i)
            where[id(v)] = s
    for v_id, r in alias.items():
        where[v_id] = where[id(r)]
    return where, [(r, w) for r, w, _ in slots]
