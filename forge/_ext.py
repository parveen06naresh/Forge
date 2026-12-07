"""Build and load the C++17 extension forge._core.

The first import compiles forge/csrc/core.cpp with the system C++ compiler (about 10 s)
and caches the shared library next to it; later imports load the cached build. If the
source changes, it is rebuilt. No separate build step is needed after
`pip install -r requirements.txt`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

_SRC = Path(__file__).parent / "csrc" / "core.cpp"


class BuildError(RuntimeError):
    pass


def _cache_dir() -> Path:
    here = _SRC.parent.parent / "_build"
    try:
        here.mkdir(exist_ok=True)
        if os.access(here, os.W_OK):
            return here
    except OSError:
        pass
    alt = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "forge"
    alt.mkdir(parents=True, exist_ok=True)
    return alt


def _build(out: Path) -> None:
    import pybind11

    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise BuildError("Forge needs a C++17 compiler (g++ or clang++) to build its scheduler core; none was found")
    cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden",
           f"-I{pybind11.get_include()}", f"-I{sysconfig.get_paths()['include']}",
           str(_SRC), "-o", str(out)]
    if sys.platform == "darwin":
        cmd[1:1] = ["-undefined", "dynamic_lookup"]
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    cmd[-1] = str(tmp)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BuildError(f"building forge._core failed:\n{' '.join(cmd)}\n{proc.stderr}")
    os.replace(tmp, out)


def load():
    digest = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    out = _cache_dir() / f"_core_{digest}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not out.exists():
        _build(out)
    spec = importlib.util.spec_from_file_location("forge._core", out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["forge._core"] = mod
    return mod


core = load()
