"""The graph compiler: IR, every pass, the memory plan, every generated kernel, and end to end
compiled == eager for every supported model family on both backends."""
import copy

import pytest
import torch
import torch.nn.functional as F
from conftest import tiny_hf_model

from forge.compiler import compile_model
from forge.compiler import passes as P
from forge.compiler.codegen import KernelLibrary
from forge.compiler.frontend import lower
from forge.compiler.ir import Graph
from forge.executor import Executor
from forge.kv_cache import PagedKVCache
from forge.model import PagedLM, apply_rope, rms_norm
from forge.request import Request, SamplingParams

ARCHS = ["llama", "llama3-rope", "mistral", "qwen2", "qwen3"]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("compiler_models")
    return {a: str(tiny_hf_model(a, root / a, seed=3)) for a in ARCHS}


# ----------------------------------------------------------------------------- IR
def test_ir_verify_rejects_bad_graphs():
    g = Graph()
    x = g.input("x", "T", 8)
    w = g.param(torch.zeros(4, 8))
    (y,) = g.add("linear", [x, w], [("T", 4, "y")])
    g.outputs = [y]
    g.verify()
    g.add("linear", [x, w], [("T", 5, "bad")])            # wrong output width
    with pytest.raises(ValueError):
        g.verify()

    g2 = Graph()
    x = g2.input("x", "T", 8)
    w = g2.param(torch.zeros(4, 8))
    orphan = g2.value("T", 4, "orphan")                    # used before anything defines it
    (y,) = g2.add("add", [orphan, orphan], [("T", 4, "y")])
    g2.outputs = [y]
    with pytest.raises(ValueError):
        g2.verify()


# ----------------------------------------------------------------------------- passes
def test_pipeline_rewrites_every_layer(models):
    m = PagedLM.from_pretrained(models["qwen3"])
    g = lower(m)
    L = m.cfg.n_layers
    before = g.op_counts()
    assert before["linear"] == 7 * L + 1 and before["rope"] == 2 * L and before["take_rows"] == 2 * L + 1
    rw = P.optimize(g)
    after = g.op_counts()
    # RoPE gathers: 2 per layer -> 2 in total. The sunk gather adds one more take_rows pair.
    assert rw["cse"] == 2 * (L - 1)
    assert rw["sink_gather"] == 1
    assert rw["fuse_linears"] == 2 * L                     # QKV and gate_up in every layer
    assert after["linear"] == 4 * L + 1
    assert rw["fuse_silu_mul"] == L and after["silu_mul"] == L and "silu" not in after and "mul" not in after
    assert rw["fuse_rope_qk"] == L and after["rope_qk"] == L
    assert "rope" not in after and "head_rms_norm" not in after   # Qwen3 head norms folded in
    assert rw["fuse_add_rms_norm"] == 2 * L and after["add_rms_norm"] == 2 * L
    assert after["attention"] == L                          # side effects survive DCE
    g.verify()


def test_cse_merges_only_identical_nodes():
    g = Graph()
    x = g.input("x", "T", 4)
    idx = g.input("i", "T", 1)
    t = g.param(torch.zeros(16, 4))
    a = g.add("take_rows", [t, idx], [("T", 4, "a")])[0]
    b = g.add("take_rows", [t, idx], [("T", 4, "b")])[0]
    c = g.add("take_rows", [t, x], [("T", 4, "c")])[0]   # different index: not merged
    (y,) = g.add("add", [a, b], [("T", 4, "y")])
    (z,) = g.add("add", [y, c], [("T", 4, "z")])
    g.outputs = [z]
    assert P.cse(g) == 1
    assert g.op_counts()["take_rows"] == 2
    g.verify()


def test_sink_gather_only_when_add_has_one_user():
    def build(extra_user: bool):
        g = Graph()
        x = g.input("x", "T", 4)
        r = g.input("r", "T", 4)
        idx = g.input("i", "S", 1)
        (s,) = g.add("add", [x, r], [("T", 4, "s")])
        (o,) = g.add("take_rows", [s, idx], [("S", 4, "o")])
        g.outputs = [o]
        if extra_user:
            (u,) = g.add("add", [s, s], [("T", 4, "u")])
            g.outputs.append(u)
        return g

    g = build(False)
    assert P.sink_gather(g) == 1
    assert [n.op for n in g.nodes if n.op != "input"] == ["take_rows", "take_rows", "add"]
    assert g.outputs[0].rows == "S"
    g.verify()
    assert P.sink_gather(build(True)) == 0


def test_fuse_linears_concatenates_weights_and_keeps_bias_groups_apart():
    g = Graph()
    x = g.input("x", "T", 8)
    w1, w2 = torch.randn(3, 8), torch.randn(5, 8)
    b = torch.randn(4)
    (y1,) = g.add("linear", [x, g.param(w1)], [("T", 3, "y1")])
    (y2,) = g.add("linear", [x, g.param(w2)], [("T", 5, "y2")])
    (y3,) = g.add("linear", [x, g.param(torch.randn(4, 8)), g.param(b)], [("T", 4, "y3")])  # has a bias
    g.outputs = [y1, y2, y3]
    assert P.fuse_linears(g) == 1
    ops = g.op_counts()
    assert ops["linear"] == 2 and ops["slice_cols"] == 2
    fused = next(n for n in g.nodes if n.op == "linear" and n.outputs[0].cols == 8)
    assert torch.equal(fused.inputs[1].producer.attrs["tensor"], torch.cat([w1, w2]))
    assert [(v.producer.attrs["start"], v.producer.attrs["end"]) for v in (y1, y2)] == [(0, 3), (3, 8)]
    g.verify()


def test_dce_keeps_attention_and_drops_dead_values():
    g = Graph()
    x = g.input("x", "T", 4)
    g.add("silu", [x], [("T", 4, "dead")])
    g.add("attention", [x, x, x], [("T", 4, "o")], layer=0)
    (y,) = g.add("add", [x, x], [("T", 4, "y")])
    g.outputs = [y]
    assert P.dce(g) == 1
    assert g.op_counts().get("attention") == 1 and "silu" not in g.op_counts()


@pytest.mark.parametrize("arch", ARCHS)
def test_memory_plan_never_overlaps_live_values(models, arch):
    m = PagedLM.from_pretrained(models[arch])
    g = lower(m)
    P.optimize(g)
    where, slots = P.plan_memory(g)
    alias = {}
    for n in g.nodes:
        if n.op in P.VIEWS:
            alias[id(n.outputs[0])] = alias.get(id(n.inputs[0]), n.inputs[0])
    root = lambda v: alias.get(id(v), v)  # noqa: E731
    born, dies, vals = {}, {}, {}
    for i, n in enumerate(g.nodes):
        if n.op in ("param", "input", *P.VIEWS):
            continue
        for v in n.outputs:
            born[id(v)], dies[id(v)], vals[id(v)] = i, i, v
    for i, n in enumerate(g.nodes):
        for v in n.inputs:
            if id(root(v)) in dies:
                dies[id(root(v))] = max(dies[id(root(v))], i)
    for v in g.outputs:
        dies[id(root(v))] = len(g.nodes)
    ids = list(vals)
    assert all(v in where for v in ids)
    for k, a in enumerate(ids):
        r, width = slots[where[a]]
        assert r == vals[a].rows and width >= vals[a].cols
        for b in ids[k + 1:]:
            if where[a] == where[b]:   # same slot: lifetimes must not overlap (an output never reuses an input)
                assert dies[a] < born[b] or dies[b] < born[a], (vals[a], vals[b])
    # Planning really reuses memory: far fewer slots than values.
    assert len(slots) < len(ids) / 2


# ----------------------------------------------------------------------------- kernels
@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    lib = KernelLibrary()
    names = {
        "rms": lib.request("rms_norm", H=48, eps=1e-6),
        "add_rms": lib.request("add_rms_norm", H=48, eps=1e-5),
        "silu_mul": lib.request("silu_mul", F=40),
        "rope": lib.request("rope_qk", QH=4, KH=2, D=16, qoff=0, koff=64, eps=None),
        "rope_norm": lib.request("rope_qk", QH=4, KH=2, D=16, qoff=0, koff=64, eps=1e-6),
    }
    lib.build(tmp_path_factory.mktemp("kernels"))
    return lib, names


def p(t):
    return t.data_ptr()


def test_kernel_rms_norm(lib):
    lib, k = lib
    big = torch.randn(9, 60)
    x, w = big[:, 5:53], torch.randn(48)            # a strided column view
    y = torch.empty(9, 48)
    lib[k["rms"]](p(x), x.stride(0), p(w), p(y), 9)
    torch.testing.assert_close(y, rms_norm(x, w, 1e-6), atol=1e-5, rtol=1e-5)


def test_kernel_add_rms_norm(lib):
    lib, k = lib
    a, b, w = torch.randn(7, 48), torch.randn(7, 80)[:, 10:58], torch.randn(48)
    s, y = torch.empty(7, 48), torch.empty(7, 48)
    lib[k["add_rms"]](p(a), a.stride(0), p(b), b.stride(0), p(w), p(s), p(y), 7)
    torch.testing.assert_close(s, a + b)
    torch.testing.assert_close(y, rms_norm(a + b, w, 1e-5), atol=1e-5, rtol=1e-5)


def test_kernel_silu_mul_including_extreme_inputs(lib):
    lib, k = lib
    gu = torch.randn(11, 80) * 6
    gu[0, :4] = torch.tensor([-200.0, 200.0, 0.0, -88.5])   # clamp paths of the custom exp
    y = torch.empty(11, 40)
    lib[k["silu_mul"]](p(gu), gu.stride(0), p(y), 11)
    torch.testing.assert_close(y, F.silu(gu[:, :40]) * gu[:, 40:], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("norm", [False, True])
def test_kernel_rope_qk(lib, norm):
    lib, k = lib
    T, D = 6, 16
    qkv = torch.randn(T, 4 * D + 2 * D + 2 * D)             # q | k | v, as the fused QKV GEMM writes it
    ang = torch.randn(T, D // 2)
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    qn, kn = torch.randn(D), torch.randn(D)
    q, kk = torch.empty(T, 4 * D), torch.empty(T, 2 * D)
    extra = [p(qn), p(kn)] if norm else []
    lib[k["rope_norm" if norm else "rope"]](p(qkv), qkv.stride(0), p(cos), p(sin), *extra, p(q), p(kk), T)
    rq, rk = qkv[:, :4 * D].reshape(T, 4, D), qkv[:, 4 * D:6 * D].reshape(T, 2, D)
    if norm:
        rq, rk = rms_norm(rq, qn, 1e-6), rms_norm(rk, kn, 1e-6)
    torch.testing.assert_close(q, apply_rope(rq, cos, sin).reshape(T, -1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kk, apply_rope(rk, cos, sin).reshape(T, -1), atol=1e-5, rtol=1e-5)


def test_kernel_library_dedupes_and_rejects_unknown_ops():
    lib = KernelLibrary()
    assert lib.request("silu_mul", F=8) == lib.request("silu_mul", F=8)
    assert len(lib.sources) == 1
    with pytest.raises(ValueError):
        lib.request("softmax", F=8)


# ----------------------------------------------------------------------------- end to end
def generate(model, forward, prompt, chunk, n_new, *, second=None):
    """Greedy generation through the paged executor; optionally a second request in the same batch."""
    cache = PagedKVCache.for_budget(model.cfg, 512, block_size=4, dtype=model.dtype, device="cpu")
    ex = Executor(model, cache)
    model.forward = forward
    logits = []

    def spy(inp, k, v):
        out = forward(inp, k, v)
        logits.append(out.clone())
        return out

    model.forward = spy
    reqs = [Request(i, pr, SamplingParams(max_tokens=n_new, temperature=0.0))
            for i, pr in enumerate([prompt] + ([second] if second else []))]
    for r in reqs:
        r.blocks = cache.allocate(r.footprint)
    while any(len(r.output_ids) < n_new for r in reqs):
        ex.run([(r, min(chunk, r.remaining_prefill) if r.in_prefill else 1) for r in reqs if len(r.output_ids) < n_new])
    return [r.output_ids for r in reqs], logits


@pytest.mark.parametrize("backend", ["cpp", "torch"])
@pytest.mark.parametrize("arch", ARCHS)
def test_compiled_matches_eager(models, arch, backend):
    eager = PagedLM.from_pretrained(models[arch])
    comp_model = PagedLM.from_pretrained(models[arch])
    compiled = compile_model(comp_model, backend=backend)
    assert compiled.report.backend == backend
    gen = torch.Generator().manual_seed(7)
    prompt = torch.randint(0, 97, (21,), generator=gen).tolist()
    other = torch.randint(0, 97, (9,), generator=gen).tolist()
    # Mixed steps: chunked prefill of one request beside decode/prefill of another.
    ref_toks, ref_logits = generate(eager, eager.forward, prompt, 5, 10, second=other)
    toks, logits = generate(comp_model, compiled.forward, prompt, 5, 10, second=other)
    assert toks == ref_toks
    assert len(logits) == len(ref_logits)
    for a, b in zip(logits, ref_logits):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_compile_prunes_fused_weights_and_reports(models):
    m = PagedLM.from_pretrained(models["llama"])
    n_before = len(m.w)
    c = compile_model(m, backend="cpp")
    r = c.report
    assert len(m.w) < n_before
    assert not any(k.endswith("q_proj.weight") for k in m.w)    # replaced by the fused QKV weight
    assert r.planned_bytes_per_token < r.unplanned_bytes_per_token
    assert set(r.kernels) and all(k.split("_")[0] in {"rms", "add", "silu", "rope"} for k in r.kernels)
    assert sum(r.ops_after.values()) < sum(r.ops_before.values())


def test_cpp_backend_refuses_non_fp32(models):
    m = PagedLM.from_pretrained(models["llama"], dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        compile_model(m, backend="cpp")
    assert compile_model(copy.copy(m)).report.backend == "torch"   # the default picks what works


def test_buffers_grow_with_the_step(models):
    m = PagedLM.from_pretrained(models["qwen2"])
    c = compile_model(m, backend="cpp")
    eager = PagedLM.from_pretrained(models["qwen2"])
    small = list(range(3))
    big = list(range(40))
    for prompt in (small, big, small):          # capacity grows once, then is reused
        t1, _ = generate(m, c.forward, prompt, 64, 3)
        t2, _ = generate(eager, eager.forward, prompt, 64, 3)
        assert t1 == t2
    assert c.capacity["T"] >= 40
