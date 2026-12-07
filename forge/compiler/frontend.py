"""Frontend: lower a loaded PagedLM into the graph IR, one operator per step of the eager
forward pass (forge/model.py), with no optimisation. The passes do all the work."""
from __future__ import annotations

from ..model import PagedLM
from .ir import Graph


def lower(model: PagedLM) -> Graph:
    c, w = model.cfg, model.w
    g = Graph()
    qd, kd = c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim
    x = g.input("x", "T", c.hidden)           # token embeddings of the step
    pos = g.input("pos", "T", 1)              # absolute position of each token
    lidx = g.input("lidx", "S", 1)            # packed index of each sequence's last token
    cos_t, sin_t = g.param(model.cos, "cos_table"), g.param(model.sin, "sin_table")

    def lin(h, name, rows="T"):
        W = g.param(w[name + ".weight"], "w")
        ins = [h, W] + ([g.param(w[name + ".bias"], "b")] if name + ".bias" in w else [])
        return g.add("linear", ins, [(rows, W.rows, "y")])[0]

    def norm(h, key, rows="T"):
        return g.add("rms_norm", [h, g.param(w[key], "g")], [(rows, h.cols, "h")], eps=c.eps)[0]

    for i in range(c.n_layers):
        p = f"layers.{i}."
        h = norm(x, p + "input_layernorm.weight")
        a = p + "self_attn."
        q, k, v = lin(h, a + "q_proj"), lin(h, a + "k_proj"), lin(h, a + "v_proj")
        if c.qk_norm:
            q = g.add("head_rms_norm", [q, g.param(w[a + "q_norm.weight"], "g")], [("T", qd, "q")],
                      heads=c.n_heads, eps=c.eps)[0]
            k = g.add("head_rms_norm", [k, g.param(w[a + "k_norm.weight"], "g")], [("T", kd, "k")],
                      heads=c.n_kv_heads, eps=c.eps)[0]
        # The eager model gathers the RoPE rows in every layer; CSE will merge these.
        cos = g.add("take_rows", [cos_t, pos], [("T", c.head_dim, "cos")])[0]
        sin = g.add("take_rows", [sin_t, pos], [("T", c.head_dim, "sin")])[0]
        q = g.add("rope", [q, cos, sin], [("T", qd, "q")], heads=c.n_heads)[0]
        k = g.add("rope", [k, cos, sin], [("T", kd, "k")], heads=c.n_kv_heads)[0]
        o = g.add("attention", [q, k, v], [("T", qd, "o")], layer=i)[0]
        x = g.add("add", [x, lin(o, a + "o_proj")], [("T", c.hidden, "x")])[0]
        h = norm(x, p + "post_attention_layernorm.weight")
        m = p + "mlp."
        s = g.add("silu", [lin(h, m + "gate_proj")], [("T", c.ffn, "s")])[0]
        u = g.add("mul", [s, lin(h, m + "up_proj")], [("T", c.ffn, "u")])[0]
        x = g.add("add", [x, lin(u, m + "down_proj")], [("T", c.hidden, "x")])[0]

    xs = g.add("take_rows", [x, lidx], [("S", c.hidden, "xs")])[0]
    g.outputs = [lin(norm(xs, "norm.weight", "S"), "lm_head", "S")]
    g.verify()
    return g
