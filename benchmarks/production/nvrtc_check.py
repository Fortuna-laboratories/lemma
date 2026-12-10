"""Compile CUDA with NVIDIA's own runtime compiler (NVRTC), on a machine with no GPU.

Lemma's reader trusts that clang reads a kernel the way NVRTC compiles it. This tool is the
ground truth for half of that: whether NVRTC accepts a text at all, and what PTX it makes of
it. It is a development aid for the production benchmark and for soundness tests, and it is
not part of the verifier.

    pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12
    python benchmarks/production/nvrtc_check.py kernel.cu            # ok / error log
    python benchmarks/production/nvrtc_check.py kernel.cu --ptx      # print the PTX
    python benchmarks/production/nvrtc_check.py --all                # every benchmark kernel

The CUDA headers NVRTC reads (cuda_fp16.h, the math and intrinsic headers) are in the
`nvidia/cuda_runtime/include` directory this prints with `--where`: read them for the exact
overloads CUDA declares.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import site
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def _site_dirs() -> list[str]:
    dirs = list(site.getsitepackages())
    user = site.getusersitepackages()
    return dirs + ([user] if isinstance(user, str) else list(user))


def library() -> str | None:
    for sp in _site_dirs():
        for path in sorted(glob.glob(os.path.join(sp, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))):
            if "builtins" not in os.path.basename(path):
                return path
    return None


def include_dirs() -> list[str]:
    out = []
    for sp in _site_dirs():
        for sub in (("nvidia", "cuda_runtime", "include"), ("nvidia", "cuda_cccl", "include")):
            path = os.path.join(sp, *sub)
            if os.path.isdir(path):
                out.append(path)
    return out


def compile_cuda(src: str, name: str = "kernel.cu", std: str = "c++14", arch: str = "sm_90",
                 extra: tuple[str, ...] = ()) -> tuple[bool, str, str]:
    """(accepted, log, ptx) for one translation unit."""
    path = library()
    if path is None:
        raise RuntimeError("NVRTC is not installed: pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12")
    lib = ctypes.CDLL(path)
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with {rc}")
    opts = [f"--std={std}".encode(), f"--gpu-architecture={arch}".encode(),
            *(b"-I" + d.encode() for d in include_dirs()), *(e.encode() for e in extra)]
    rc = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, buf)
    log = buf.value.decode(errors="replace")
    ptx = ""
    if rc == 0:
        lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetPTX(prog, buf)
        ptx = buf.value.decode(errors="replace")
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return rc == 0, log, ptx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--all", action="store_true", help="every benchmarks/production/*/kernel.cu")
    ap.add_argument("--ptx", action="store_true", help="print the PTX of each accepted file")
    ap.add_argument("--std", default="c++14", help="the dialect; Lemma's launcher compiles with c++14")
    ap.add_argument("--arch", default="sm_90")
    ap.add_argument("--where", action="store_true", help="print the library and header directories")
    ap.add_argument("-v", action="store_true", help="print the full log of each rejected file")
    args = ap.parse_args()
    if args.where:
        print(library())
        print("\n".join(include_dirs()))
        return 0
    files = list(args.files)
    if args.all:
        files += sorted(glob.glob(os.path.join(ROOT, "*", "kernel.cu")))
    if not files:
        ap.error("name a file, or pass --all")
    bad = 0
    for path in files:
        std = args.std
        meta = os.path.join(os.path.dirname(os.path.abspath(path)), "meta.json")
        if args.all and os.path.isfile(meta):
            with open(meta) as f:
                std = json.load(f).get("std", std)      # a port that needs another dialect says so
        with open(path) as f:
            ok, log, ptx = compile_cuda(f.read(), os.path.basename(path), std, args.arch)
        label = os.path.basename(os.path.dirname(os.path.abspath(path))) if args.all else path
        first = next((line for line in log.splitlines() if "error" in line), "")
        print(f"{'ok      ' if ok else 'REJECTED'}  {label}" + ("" if ok else f"  {first.strip()[:160]}"))
        if not ok:
            bad += 1
            if args.v:
                print(log)
        elif args.ptx:
            print(ptx)
    if len(files) > 1:
        print(f"\n{len(files) - bad}/{len(files)} accepted by NVRTC")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
