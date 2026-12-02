"""Where a compiled function meets its candidate.

Each traced function gets a directory next to the file that defines it:

    .lemma/<function>-<hash of the spec>/
        spec.lm          the spec, in the core calculus
        spec.cu          its naive lowering to CUDA (what a candidate must beat)
        candidate.cu     CUDA written by an LLM            (optional)
        LAWS.bend        the required equalities           (generated)
        PROOF.auto.bend  their checked proof, when needed  (generated)
        report.txt       what happened

A candidate runs only if the front-end can lift it and Bend accepts the
proof.  Anything else leaves the function running as written.
"""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import sys
import subprocess
import tempfile

import numpy as np

from . import core, cuda, gpu, kernels, prove


def _cache_base(fn):
    return Path(os.environ.get("LEMMA_CACHE") or Path(fn.__code__.co_filename).resolve().parent / ".lemma")


def has_flat_candidate(fn, tensors):
    """The full flat spec hash decides compatibility. Input headers let a
    structured specialization skip tracing when no flat candidate can apply."""
    shapes = {}
    for name, arg in tensors:
        shape = f"{arg.kind}[{','.join(map(str, arg.shape))}]"
        shapes.setdefault(name, set()).add(shape)

    def compatible(line):
        name, _, desc = line.removeprefix("input ").partition(": ")
        shape = desc.split(" < ", 1)[0].strip()
        # The tracer appends underscores to resolve name collisions. Any
        # of those possible sources is sufficient for the full hash check.
        possible = set(shapes.get(name, ()))
        while name.endswith("_"):
            name = name[:-1]
            possible.update(shapes.get(name, ()))
        return not possible or shape in possible

    for src in _cache_base(fn).glob(f"{fn.__name__}-*/candidate.cu"):
        try:
            with (src.parent / "spec.lm").open() as f:
                for line in f:
                    if not line.startswith("input "):
                        return True
                    if not compatible(line):
                        break
                else:
                    return True
        except OSError:
            if not (src.parent / "control.lm").is_file():
                return True
    return False


def kernel_dir(fn, kernel) -> str:
    return str(_cache_base(fn) / f"{fn.__name__}-{kernel.key}")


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
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return f"{n} has a nonfinite candidate or reference value"
        if not np.allclose(x, y, rtol=2e-3, atol=1e-5):
            return f"{n} differs by up to {np.max(np.abs(x - y)):.3g}"
    return None


def attach(kernel, fn, *, fuse=False, candidate_path=None) -> None:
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
        baseline = cuda.emit(spec)
        _write(os.path.join(d, "spec.cu"), baseline)
    except (OSError, cuda.Reject) as e:
        lines.append(f"cache unavailable ({e})")
        d = None
    kernel.dir = d

    src = _read(candidate_path or os.path.join(d, "candidate.cu")) if d else None
    own = False                      # True when Lemma printed the candidate source itself
    if src is None and d and fuse:
        from . import fusion
        proposal = fusion.propose(spec)
        if proposal is not None:
            try:
                src = cuda.emit(proposal)
                own = True
                lines.append("proposed elementwise-to-sum fusion")
            except cuda.Reject as e:
                lines.append(f"could not lower fusion: {e}")
    generated = False
    generation_error = None
    if src is None and d and os.environ.get("LEMMA_LLM", "1") != "0":
        from . import llm
        try:
            src = llm.propose(fn, spec.text(), baseline)
            if not src:
                raise ValueError("empty model response")
            generated = True
            lines.append("proposed by Codex")
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            src = None
            generation_error = f"LLM generation failed: {e}"
            lines.append(generation_error)
    certificate = None
    if src is None:
        kernel.status, kernel.detail = "reference", generation_error or "no candidate"
        if device == "gpu" and gpu.available():
            _install(kernel, spec, "gpu", lines, "naive kernels")
    else:
        certificate = _candidate(kernel, d, src, device, lines, own=own)
        if generated and kernel.status == "verified":
            # Publish only a complete, verified file. Preserve concurrent proposals.
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=d) as draft:
                    draft.write(src)
                    draft.flush()
                    os.link(draft.name, os.path.join(d, "candidate.cu"))
            except FileExistsError:
                pass
            except OSError as e:
                lines.append(f"could not cache generated candidate: {e}")
    lines.append(f"status: {kernel.status} ({kernel.detail})")
    kernel.first = None
    if d:
        proof_path = os.path.join(d, "PROOF.auto.bend")
        if certificate:
            _write(proof_path, certificate)
        else:
            # A previous proposal for this specialization may have been proved.
            try:
                os.unlink(proof_path)
            except FileNotFoundError:
                pass
        _write(os.path.join(d, "report.txt"), "\n".join(lines) + "\n")
    if not os.environ.get("LEMMA_QUIET"):
        print(f"lemma: {fn.__name__}: {kernel.status} ({kernel.detail})", file=sys.stderr)


def _candidate(kernel, d, src, device, lines, *, own=False) -> str | None:
    spec = kernel.ir
    plan = None
    try:
        if kernels.has_launches(src):
            # The candidate states its own launches: read it with clang.
            cand, plan = kernels.lift(src, spec)
        else:
            cand = cuda.lift(src, spec)
    except cuda.Reject as e:
        kernel.status, kernel.detail = "reference", f"candidate rejected by the front-end: {e}"
        return
    launches = len(plan.launches) if plan else len(cand.defs)
    lines.append(f"candidate: {len(cand.defs)} tensors in {launches} launches, cost {core.cost(cand):,} scalar ops")
    try:
        l = prove.laws(spec, cand)
    except prove.Unsupported as e:
        kernel.status, kernel.detail = "reference", f"candidate not proven: {e}"
        return
    r = prove.check(spec, cand)
    l = r.obligations or l
    for f in ("Prelude.bend", "Lemmas.bend"):
        shutil.copy(os.path.join(prove.HERE, "bend", f), os.path.join(d, f))
    _write(os.path.join(d, "LAWS.bend"), l.text)
    _write(os.path.join(d, "candidate.lm"), cand.text())
    _write(os.path.join(d, "PROOF.skeleton.bend"), prove.skeleton(l))
    lines.append(f"  {len(l.identical)} identical equations, {len(l.names)} proof obligations")
    if not r.ok:
        kernel.status, kernel.detail = "reference", f"candidate not proven: {r.reason}"
        lines.append(r.output)
        return
    lines.append(f"  bend: {r.reason}")
    kernel.candidate = cand
    where = "gpu" if device != "cpu" and gpu.available() else "cpu"
    _install(kernel, cand, where, lines, f"proven candidate, {launches} kernels", source=src, cooperative=own,
             plan=plan)
    return r.certificate


def _install(kernel, prog, where, lines, what, *, source=None, cooperative=False, plan=None) -> None:
    """Install `prog`. On the GPU a candidate runs as `source`, the exact text
    that was lifted and proved, so the proof covers the run only as far as
    the front-end reads that text the way NVRTC compiles it. Without `source`
    (the naive kernels) Lemma prints the CUDA. `cooperative` lets the backend
    replace a row sum with its own template; it is off for supplied source.
    `plan` holds the launches a candidate chose for itself."""
    try:
        if where == "gpu":
            launches = {} if plan is None else {"plan": plan}
            run = gpu.GpuProgram(cuda.emit(prog) if source is None else source, prog, cooperative=cooperative,
                                 **launches)
            # A tensor's array is never written after it is made: the same array is the same value.
            run.immutable_inputs = True
            if run.cooperative_names:
                lines.append("  cooperative reduction: " + ", ".join(run.cooperative_names))
        else:
            run = lambda inputs: core.run(prog, inputs)
    except Exception as e:                       # a kernel nvrtc will not compile is no kernel
        lines.append(f"  could not build: {e}")
        if where == "gpu" and prog is not kernel.ir:
            return _install(kernel, prog, "cpu", lines, what, source=source, cooperative=cooperative, plan=plan)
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
