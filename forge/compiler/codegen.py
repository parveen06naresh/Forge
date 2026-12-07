"""C++ code generation for the fused operators, specialised to the model's shapes.

Every distinct (operator, constants) pair becomes one `extern "C"` function in a single
translation unit, with the widths, head counts, offsets and epsilon baked in as compile-time
constants so the compiler can fully vectorise the inner loops. The unit is compiled with the
system C++ compiler (-O3, native ISA, OpenMP SIMD pragmas only: no OpenMP runtime, which would
fight PyTorch's own thread pool) and loaded with ctypes. Matrix multiplies are not generated:
they stay on PyTorch's tuned GEMM, the way device compilers hand matmuls to the matrix engine.

All kernels are float32, row-major, and take a row stride for inputs that may be column views.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

PRELUDE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int64_t i64;

// exp(x) for the SiLU, vectorisable (no libm call): x = k*ln2 + r, |r| <= ln2/2,
// exp(r) by a degree-7 polynomial, 2^k by building the exponent bits. Max rel. error ~2e-7.
static inline float fexp(float x) {
  x = x < -87.f ? -87.f : (x > 88.f ? 88.f : x);
  const float k = std::nearbyint(x * 1.4426950408889634f);
  const float r = x - k * 0.693145751953125f - k * 1.428606765330187e-06f;
  float p = 1.f / 5040.f;
  p = p * r + 1.f / 720.f;
  p = p * r + 1.f / 120.f;
  p = p * r + 1.f / 24.f;
  p = p * r + 1.f / 6.f;
  p = p * r + 0.5f;
  p = p * r + 1.f;
  p = p * r + 1.f;
  int32_t bits = (static_cast<int32_t>(k) + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return p * scale;
}
"""


def _rms_norm(name: str, H: int, eps: float) -> str:
    return f"""
extern "C" void {name}(const float* x, i64 ldx, const float* w, float* y, i64 T) {{
  for (i64 t = 0; t < T; ++t) {{
    const float* xr = x + t * ldx;
    float* yr = y + t * {H};
    float ss = 0.f;
    #pragma omp simd reduction(+:ss)
    for (i64 j = 0; j < {H}; ++j) ss += xr[j] * xr[j];
    const float inv = 1.f / std::sqrt(ss / {H}.f + {eps!r}f);
    #pragma omp simd
    for (i64 j = 0; j < {H}; ++j) yr[j] = w[j] * (xr[j] * inv);
  }}
}}
"""


def _add_rms_norm(name: str, H: int, eps: float) -> str:
    return f"""
extern "C" void {name}(const float* a, i64 lda, const float* b, i64 ldb, const float* w, float* s, float* y, i64 T) {{
  for (i64 t = 0; t < T; ++t) {{
    const float* ar = a + t * lda;
    const float* br = b + t * ldb;
    float* sr = s + t * {H};
    float* yr = y + t * {H};
    float ss = 0.f;
    #pragma omp simd reduction(+:ss)
    for (i64 j = 0; j < {H}; ++j) {{ const float v = ar[j] + br[j]; sr[j] = v; ss += v * v; }}
    const float inv = 1.f / std::sqrt(ss / {H}.f + {eps!r}f);
    #pragma omp simd
    for (i64 j = 0; j < {H}; ++j) yr[j] = w[j] * (sr[j] * inv);
  }}
}}
"""


def _silu_mul(name: str, F: int) -> str:
    return f"""
extern "C" void {name}(const float* gu, i64 ld, float* y, i64 T) {{
  for (i64 t = 0; t < T; ++t) {{
    const float* g = gu + t * ld;
    const float* u = g + {F};
    float* yr = y + t * {F};
    #pragma omp simd
    for (i64 j = 0; j < {F}; ++j) yr[j] = g[j] / (1.f + fexp(-g[j])) * u[j];
  }}
}}
"""


def _rope_qk(name: str, QH: int, KH: int, D: int, qoff: int, koff: int, eps: float | None) -> str:
    half = D // 2
    norm_args = "const float* qn, const float* kn, " if eps is not None else ""

    def head(src: str, dst: str, wn: str | None) -> str:
        if wn is None:
            load = f"const float* x = {src};"
        else:  # per-head RMSNorm before RoPE (Qwen3)
            load = f"""float xn[{D}];
      {{ float ss = 0.f;
        #pragma omp simd reduction(+:ss)
        for (i64 j = 0; j < {D}; ++j) ss += {src}[j] * {src}[j];
        const float inv = 1.f / std::sqrt(ss / {D}.f + {eps!r}f);
        #pragma omp simd
        for (i64 j = 0; j < {D}; ++j) xn[j] = {wn}[j] * ({src}[j] * inv); }}
      const float* x = xn;"""
        return f"""{{
      {load}
      #pragma omp simd
      for (i64 j = 0; j < {half}; ++j) {{
        {dst}[j] = x[j] * c[j] - x[j + {half}] * s[j];
        {dst}[j + {half}] = x[j + {half}] * c[j + {half}] + x[j] * s[j + {half}];
      }}
    }}"""

    return f"""
extern "C" void {name}(const float* qkv, i64 ld, const float* cos, const float* sin, {norm_args}float* q, float* k, i64 T) {{
  for (i64 t = 0; t < T; ++t) {{
    const float* row = qkv + t * ld;
    const float* c = cos + t * {D};
    const float* s = sin + t * {D};
    for (i64 h = 0; h < {QH}; ++h) {head(f"(row + {qoff} + h * {D})", f"(q + t * {QH * D} + h * {D})",
                                          "qn" if eps is not None else None)}
    for (i64 h = 0; h < {KH}; ++h) {head(f"(row + {koff} + h * {D})", f"(k + t * {KH * D} + h * {D})",
                                          "kn" if eps is not None else None)}
  }}
}}
"""


P, I64 = ctypes.c_void_p, ctypes.c_int64
SIGNATURES = {
    "rms_norm": [P, I64, P, P, I64],
    "add_rms_norm": [P, I64, P, I64, P, P, P, I64],
    "silu_mul": [P, I64, P, I64],
    "rope_qk": [P, I64, P, P, P, P, I64],
    "rope_qk_norm": [P, I64, P, P, P, P, P, P, I64],
}


class KernelLibrary:
    """Collects kernel requests, emits one C++ file, compiles it once, hands out functions."""

    def __init__(self):
        self.sources: dict[str, str] = {}
        self.kinds: dict[str, str] = {}
        self.lib = None

    def request(self, op: str, **c) -> str:
        if op == "rms_norm":
            name, kind = f"rms_norm_{c['H']}", "rms_norm"
            src = lambda: _rms_norm(name, c["H"], c["eps"])  # noqa: E731
        elif op == "add_rms_norm":
            name, kind = f"add_rms_norm_{c['H']}", "add_rms_norm"
            src = lambda: _add_rms_norm(name, c["H"], c["eps"])  # noqa: E731
        elif op == "silu_mul":
            name, kind = f"silu_mul_{c['F']}", "silu_mul"
            src = lambda: _silu_mul(name, c["F"])  # noqa: E731
        elif op == "rope_qk":
            norm = c.get("eps") is not None
            name = f"rope_qk_{c['QH']}_{c['KH']}_{c['D']}_{c['qoff']}_{c['koff']}" + ("_norm" if norm else "")
            kind = "rope_qk_norm" if norm else "rope_qk"
            src = lambda: _rope_qk(name, c["QH"], c["KH"], c["D"], c["qoff"], c["koff"], c.get("eps"))  # noqa: E731
        else:
            raise ValueError(f"no kernel template for {op!r}")
        if name not in self.sources:
            self.sources[name] = src()
            self.kinds[name] = kind
        return name

    def source(self) -> str:
        return PRELUDE + "".join(self.sources[k] for k in sorted(self.sources))

    def build(self, cache_dir: Path) -> None:
        src = self.source()
        digest = hashlib.sha256(src.encode()).hexdigest()[:16]
        so = cache_dir / f"kernels_{digest}.so"
        if not so.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            cpp = cache_dir / f"kernels_{digest}.cpp"
            cpp.write_text(src)
            compile_shared(cpp, so)
        self.lib = ctypes.CDLL(str(so))
        for name, kind in self.kinds.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = SIGNATURES[kind], None

    def __getitem__(self, name: str):
        return getattr(self.lib, name)


def compile_shared(cpp: Path, so: Path) -> None:
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise RuntimeError("the Forge compiler needs a C++17 compiler (g++ or clang++) to build kernels")
    arch = ["-mcpu=native"] if platform.machine() in ("arm64", "aarch64") else ["-march=native"]
    base = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp-simd", "-ffp-contract=fast"]
    tmp = so.with_suffix(f".{os.getpid()}.tmp")
    for flags in (arch, []):  # fall back to the default ISA if this compiler rejects "native"
        proc = subprocess.run([*base, *flags, str(cpp), "-o", str(tmp)], capture_output=True, text=True)
        if proc.returncode == 0:
            os.replace(tmp, so)
            return
    raise RuntimeError(f"kernel build failed:\n{proc.stderr}")
