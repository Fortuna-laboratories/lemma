"""Where a compiled function meets its candidate.

Each traced function gets a directory next to the file that defines it:

    .lemma/<function>-<hash of the spec>/
        spec.lm          the spec, in the core calculus
        spec.cu          its naive lowering to CUDA (what a candidate must beat)
        candidate.cu     CUDA written by an LLM            (optional)
        PROOF.bend       its proof of equality, in Bend    (optional)
        LAWS.bend        the claim that proof must fill    (generated)
        report.txt       what happened

A candidate runs only if the front-end can lift it and Bend accepts the
proof.  Anything else leaves the function running as written.
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np

from . import core, cuda, gpu, prove


def kernel_dir(fn, kernel) -> str:
    base = os.environ.get("LEMMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(fn.__code__.co_filename)), ".lemma")
    return os.path.join(base, f"{fn.__name__}-{kernel.key}")


def _write(path: str, text: str) -> None:
    try:
        with open(path) as f:
            if f.read() == text:
                return
    except OSError:
        pass
    with open(path, "w") as f:
        f.write(text)


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _close(a: dict, b: dict, names) -> str | None:
    for n in names:
        x, y = np.asarray(a[n], dtype=np.float64).reshape(-1), np.asarray(b[n], dtype=np.float64).reshape(-1)
        if not np.allclose(x, y, rtol=2e-3, atol=1e-5, equal_nan=True):
            return f"{n} differs by up to {np.nanmax(np.abs(x - y)):.3g}"
    return None


def attach(kernel, fn) -> None:
    """Find, verify and install a candidate for a freshly traced kernel."""
    device = os.environ.get("LEMMA_DEVICE", "auto")
    spec = kernel.ir
    if spec is None:                 # the spec has no CUDA lowering: it runs as written, nothing else
        kernel.status, kernel.detail, kernel.dir, kernel.first = "reference", kernel.unsupported, None, None
        if not os.environ.get("LEMMA_QUIET"):
            print(f"lemma: {fn.__name__}: reference ({kernel.detail})", file=sys.stderr)
        return
    lines = [f"{fn.__name__}: {len(spec.defs)} tensors, cost {core.cost(spec):,} scalar ops"]
    d = kernel_dir(fn, kernel)
    try:
        os.makedirs(d, exist_ok=True)
        _write(os.path.join(d, "spec.lm"), spec.text())
        _write(os.path.join(d, "spec.cu"), cuda.emit(spec))
    except (OSError, cuda.Reject) as e:
        lines.append(f"cache unavailable ({e})")
        d = None
    kernel.dir = d

    src = _read(os.path.join(d, "candidate.cu")) if d else None
    if src is None:
        kernel.status, kernel.detail = "reference", "no candidate"
        if device == "gpu" and gpu.available():
            _install(kernel, cuda.emit(spec), spec, "gpu", lines, "naive kernels")
    else:
        _candidate(kernel, d, src, device, lines)
    lines.append(f"status: {kernel.status} ({kernel.detail})")
    kernel.first = None
    if d:
        _write(os.path.join(d, "report.txt"), "\n".join(lines) + "\n")
    if not os.environ.get("LEMMA_QUIET"):
        print(f"lemma: {fn.__name__}: {kernel.status} ({kernel.detail})", file=sys.stderr)


def _candidate(kernel, d, src, device, lines) -> None:
    spec = kernel.ir
    try:
        cand = cuda.lift(src, spec)
    except cuda.Reject as e:
        kernel.status, kernel.detail = "reference", f"candidate rejected by the front-end: {e}"
        return
    try:
        l = prove.laws(spec, cand)
        for f in ("Prelude.bend", "Lemmas.bend"):
            shutil.copy(os.path.join(prove.HERE, "bend", f), os.path.join(d, f))
        _write(os.path.join(d, "LAWS.bend"), l.text)
        _write(os.path.join(d, "candidate.lm"), cand.text())
        _write(os.path.join(d, "PROOF.skeleton.bend"), prove.skeleton(l))
    except prove.Unsupported:
        pass
    proof = _read(os.path.join(d, "PROOF.bend")) or ""
    r = prove.check(spec, cand, proof)
    lines.append(f"candidate: {len(cand.defs)} kernels, cost {core.cost(cand):,} scalar ops")
    lines.append(f"  {len(r.identical)} kernels are the spec's equation verbatim, {len(r.laws)} need a proof")
    if not r.ok:
        kernel.status, kernel.detail = "reference", f"candidate not proven: {r.reason}"
        lines.append(r.output)
        return
    lines.append(f"  bend: {r.reason}")
    kernel.candidate = cand
    where = "gpu" if device != "cpu" and gpu.available() else "cpu"
    _install(kernel, src, cand, where, lines, f"proven candidate, {len(cand.defs)} kernels")


def _install(kernel, src, prog, where, lines, what) -> None:
    try:
        run = gpu.GpuProgram(src, prog) if where == "gpu" else (lambda inputs: core.run(prog, inputs))
    except Exception as e:                       # a kernel nvrtc will not compile is no kernel
        lines.append(f"  could not build: {e}")
        if where == "gpu" and prog is not kernel.ir:
            return _install(kernel, src, prog, "cpu", lines, what)
        return
    # Defence in depth: the proof is about the reals, but a bug in the lifter
    # or the law generator would show up as different numbers.
    if kernel.first is not None:
        inputs, expected = kernel.first
        try:
            bad = _close(run(inputs), expected, kernel.spec.outputs)
        except Exception as e:
            bad = f"failed to run: {e}"
        if bad:
            lines.append(f"  NUMERIC MISMATCH against the reference: {bad}")
            kernel.status, kernel.detail = "reference", f"{what} disagree with the reference numerically ({bad})"
            return
    kernel.executor = run
    kernel.status = "verified" if prog is not kernel.ir else "reference"
    kernel.detail = f"{what} on {'the GPU' if where == 'gpu' else 'the reference interpreter'}"
