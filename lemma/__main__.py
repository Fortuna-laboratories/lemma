"""`lemma doctor` (or `python -m lemma`): say which of Lemma's outside tools are found and work.

Lemma itself needs only numpy. Each tool below adds one stage of the pipeline, and
without it that stage is skipped and the code still runs, on the reference interpreter:

  cupy + a GPU   compiles the CUDA with NVRTC and runs it
  clang          reads the LLM's CUDA back into equations (libclang, from pip)
  bend           proves those equations equal to the spec
  pi             asks an LLM to write the CUDA
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

OK, MISSING = "ok", "missing"

HINTS = {
    "cupy": 'pip install cupy-cuda13x nvidia-cuda-nvrtc nvidia-cuda-runtime   (CUDA 12: the -cu12 ones)',
    "clang": "pip install libclang (a dependency of lemma), or set LEMMA_CLANG to a clang program",
    "bend": "curl -fsSL https://bend-lang.com/install.sh | sh   (or set LEMMA_BEND)",
    "pi": "curl -fsSL https://pi.dev/install.sh | sh, then run `pi` and /login\n"
          "         (or set an API key such as ANTHROPIC_API_KEY)",
}


def _run(*argv, timeout=20) -> str:
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or r.stderr).strip().splitlines()[0] if r.returncode == 0 else ""


def check_numpy():
    import numpy
    return OK, f"numpy {numpy.__version__}"


def check_cupy():
    try:
        import cupy as cp
    except Exception as e:                                  # noqa: BLE001 (any import failure)
        return MISSING, f"cupy not importable ({type(e).__name__}); kernels run on the CPU interpreter"
    try:
        n = cp.cuda.runtime.getDeviceCount()
        if n == 0:
            return MISSING, "cupy found no GPU"
        name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        k = cp.RawKernel(r'extern "C" __global__ void k(float* o) { o[threadIdx.x] = 2.0f * threadIdx.x; }', "k")
        out = cp.zeros(4, dtype=cp.float32)
        k((1,), (4,), (out,))
        if out.get().tolist() != [0.0, 2.0, 4.0, 6.0]:
            return MISSING, f"{name}: a test kernel gave a wrong result"
        return OK, f"cupy {cp.__version__}, {name}, NVRTC compiled and ran a test kernel"
    except Exception as e:                                  # noqa: BLE001
        return MISSING, f"cupy is installed but cannot run a kernel: {e}"


def check_clang():
    from . import clang, libclang_tree
    path = clang.binary()
    if path is None and not libclang_tree.available():
        return MISSING, "neither the libclang wheel nor a clang program; CUDA cannot be read"
    try:
        clang._tree("__global__ void k(float* o) { o[threadIdx.x] = 1.0f; }")
    except clang.Reject as e:
        return MISSING, f"cannot read CUDA ({e})"
    if path is None:
        from importlib.metadata import version
        return OK, f"libclang {version('libclang')} (from pip)"
    return OK, f"{_run(path, '--version') or path}"


def check_bend():
    from . import prove
    path = prove.bend_binary()
    if path is None:
        return MISSING, "not found; nothing can be proved, so a function without cached CUDA raises"
    version = _run(path, "version")
    return (OK, f"{version} ({path})") if version else (MISSING, f"{path} does not run")


def check_pi():
    if os.environ.get("LEMMA_LLM", "1") == "0":
        return OK, "LEMMA_LLM=0: only CUDA already cached in .lemma/ is used"
    path = shutil.which("pi")
    if path is None:
        return MISSING, "not found; a function without cached CUDA in .lemma/ raises"
    version = _run(path, "--version")
    if not version:
        return MISSING, f"{path} does not run"
    models = subprocess.run([path, "--list-models"], capture_output=True, text=True, timeout=60)
    if "No models available" in models.stdout + models.stderr:
        return MISSING, f"pi {version} has no model: set an API key or run `pi` and /login"
    model = os.environ.get("LEMMA_LLM_MODEL", "its default model")
    return OK, f"pi {version}, asking {model}"


CHECKS = [("numpy", check_numpy), ("cupy", check_cupy), ("clang", check_clang),
          ("bend", check_bend), ("pi", check_pi)]


def doctor() -> int:
    print(f"lemma doctor (Python {sys.version.split()[0]})\n")
    missing = []
    for name, check in CHECKS:
        try:
            state, detail = check()
        except Exception as e:                              # noqa: BLE001
            state, detail = MISSING, f"check failed: {e}"
        print(f"  {'✓' if state == OK else '✗'} {name:<6} {detail}")
        if state != OK:
            missing.append(name)
    if missing:
        print("\nTo add what is missing:")
        for name in missing:
            print(f"  {name:<6} {HINTS.get(name, '')}")
    else:
        print("\nEverything is in place: CUDA is written, proved and run on the GPU.")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv in ([], ["doctor"]):
        return doctor()
    print("usage: lemma doctor", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
