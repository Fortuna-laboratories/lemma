"""Where a compiled function meets its candidate.

Each traced function gets a directory next to the file that defines it:

    .lemma/<function>-<hash of the spec>/
        spec.lm          the spec, in the core calculus
        spec.cu          its naive lowering to CUDA (what a candidate must beat)
        candidate.cu     CUDA written by an LLM            (optional)
        rejected-1.cu    a refused cached or built-in candidate   (optional)
        LAWS.bend        the required equalities           (generated)
        PROOF.auto.bend  their checked proof, when needed  (generated)
        report.txt       what happened

A candidate runs only if the front-end can lift it and Bend accepts the
proof.  Its numbers on the tracing inputs are compared with the eager result
as a cross-check that can only warn (`NumericMismatch`).  A rejected
candidate never runs. A Pi session can check candidates within its budget.
It must explicitly submit the last passing check or compilation raises Rejected.
"""
from __future__ import annotations

from pathlib import Path
import itertools
import os
import re
import shutil
import sys
import subprocess
import tempfile
import warnings

import numpy as np

from . import core, cuda, gpu, kernels, prove


class NumericMismatch(RuntimeWarning):
    """An installed candidate and the eager result differ on the tracing inputs by more than
    float32 rounding explains. A warning only: admission is decided by the proof."""


class Rejected(RuntimeError):
    """No candidate for a compiled function was proved, and none will run in its place.
    `kernel` is the specialization that was refused; its `detail` says why."""

    def __init__(self, message, kernel=None):
        super().__init__(message)
        self.kernel = kernel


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
        # An element is a float32 sum whose terms can be as large as the tensor's largest
        # element while it is itself near zero, so rounding is allowed for at that scale too.
        scale = float(np.max(np.abs(y), initial=0.0))
        if np.any(np.abs(x - y) > 1e-5 + 2e-3 * np.abs(y) + 1e-5 * scale):
            return f"{n} differs by up to {np.max(np.abs(x - y)):.3g}"
    return None


INSTALL = {
    "Bend": "curl -fsSL https://bend-lang.com/install.sh | sh",
    "pi": "curl -fsSL https://pi.dev/install.sh | sh   (then run `pi` and /login)",
}


def llm_missing() -> str | None:
    """What keeps the LLM from being asked, and how to install it: the pi CLI, or Bend,
    without which nothing it writes could be proved. Then only cached CUDA can run;
    without it the call raises `Rejected` with this text."""
    bend = prove.bend_binary()
    missing = [name for name, absent in (("Bend", bend is None or shutil.which(bend) is None),
                                         ("pi", shutil.which("pi") is None)) if absent]
    if not missing:
        return None
    verb = "is" if len(missing) == 1 else "are"
    lines = "".join(f"\n  {INSTALL[name]}" for name in missing)
    return (f"{' and '.join(missing)} {verb} not installed. Install {'it' if len(missing) == 1 else 'them'} with:"
            f"{lines}\nor set LEMMA_LLM=0 to run on the reference interpreter instead.")


def llm_ready() -> bool:
    return llm_missing() is None


def attach(kernel, fn, *, fuse=False, candidate_path=None, options) -> None:
    """Find, verify and install a candidate for a freshly traced kernel."""
    device = os.environ.get("LEMMA_DEVICE", "auto")
    spec = kernel.ir
    if spec is None:                 # the spec has no CUDA lowering: it runs as written, nothing else
        kernel.status, kernel.detail, kernel.dir, kernel.first = "reference", kernel.unsupported, None, None
        if not os.environ.get("LEMMA_QUIET"):
            print(f"lemma: {fn.__name__}: reference ({kernel.detail})", file=sys.stderr)
        return
    lines = [f"{fn.__name__}: {len(spec.defs)} tensors, cost {core.cost(spec):,} scalar ops"]
    source_proof = getattr(kernel, "source_proof", None)
    if source_proof is not None:
        lines.append(f"Python to IR: {source_proof.reason}")
    d = kernel_dir(fn, kernel)
    failure = None
    try:
        os.makedirs(d, exist_ok=True)
        _write(os.path.join(d, "spec.lm"), spec.text())
        baseline = cuda.emit(spec)
        _write(os.path.join(d, "spec.cu"), baseline)
        if source_proof is not None:
            for name, body in source_proof.auxiliary_files.items():
                _write(os.path.join(d, name), body)
    except (OSError, cuda.Reject) as e:
        failure = f"cache unavailable ({e})"
        lines.append(failure)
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
    certificate = None
    refused = None
    if src is not None:
        kernel.rejection = None
        certificate = _candidate(kernel, d, src, device, lines, own=own)
        if kernel.status != "verified":
            failure = kernel.detail + (f"\n{kernel.rejection}" if kernel.rejection else "")
            refused = src, failure
            lines.append(f"rejected: {failure}")
            try:
                _write(os.path.join(d, "rejected-1.cu"), src)
            except OSError:
                pass

    online = os.environ.get("LEMMA_LLM", "1") != "0"
    if kernel.status != "verified" and online and d is not None:
        if not llm_ready():
            failure = f"no CUDA was written: {llm_missing()}"
        else:
            from . import agent_workspace
            try:
                src, session = agent_workspace.propose(d, options, fn, kernel, baseline, refused)
                src = f"// Pi session: {session}\n{src}"
                lines.append(f"submitted by pi ({options.model})")
                kernel.rejection = None
                certificate = _candidate(kernel, d, src, device, lines)
                if kernel.status == "verified":
                    # Publish exactly the verified submission, including the generating session.
                    try:
                        with tempfile.NamedTemporaryFile(mode="w", dir=d, delete=False) as draft:
                            draft.write(src)
                        os.replace(draft.name, os.path.join(d, "candidate.cu"))
                    except OSError as e:
                        lines.append(f"could not cache generated candidate: {e}")
                else:
                    failure = f"submitted kernel rejected: {kernel.detail}"
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                failure = str(e)
    if kernel.status != "verified":
        if online or refused:
            kernel.status, kernel.detail = "rejected", failure or "no kernel was submitted"
        elif device == "gpu" and gpu.available():
            _install(kernel, spec, "gpu", lines, "naive kernels")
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
    if kernel.status == "rejected":
        raise Rejected(f"{fn.__name__}: {kernel.detail}", kernel)


# Accepted (specification, candidate) pairs of this process, per prover. Functions that
# trace to the same specification and read the same candidate, such as the layers of one
# model, are the same proof obligation: Bend is asked once.
_PROVED: dict = {}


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
    source = getattr(kernel, "source", None)
    # Key a derivation by the two actual trees, including their input and
    # output interfaces. Pretty-printed equations are for people to read.
    pair = (source, tuple(spec.inputs), tuple(spec.defs), tuple(spec.outputs),
            tuple(cand.inputs), tuple(cand.defs), tuple(cand.outputs),
            prove.check, prove.bend_binary(), os.environ.get("LEMMA_STRICT", "0"))
    r = _PROVED.get(pair)
    if r is None:
        r = prove.check(spec, cand, source=source) if source is not None else prove.check(spec, cand)
        if r.ok and (source is None or r.claim):
            _PROVED[pair] = r
    l = r.obligations or l
    for f in ("Prelude.bend", "Lemmas.bend"):
        shutil.copy(os.path.join(prove.HERE, "bend", f), os.path.join(d, f))
    _write(os.path.join(d, "LAWS.bend"), l.text)
    _write(os.path.join(d, "candidate.lm"), cand.text())
    _write(os.path.join(d, "PROOF.skeleton.bend"), prove.skeleton(l))
    lines.append(f"  {len(l.identical)} identical equations, {len(l.names)} proof obligations")
    if not r.ok or (source is not None and not r.claim):
        kernel.status, kernel.detail = "reference", f"candidate not proven: {r.reason}"
        kernel.rejection = _explain(spec, cand, r)
        lines.append(r.output)
        return
    lines.append(f"  bend: {r.reason}")
    kernel.candidate = cand
    where = "gpu" if device != "cpu" and gpu.available() else "cpu"
    _install(kernel, cand, where, lines, f"proven candidate, {launches} kernels", source=src, cooperative=own,
             plan=plan)
    if source is not None and kernel.status == "verified":
        for name, body in r.auxiliary_files.items():
            _write(os.path.join(d, name), body)
    return r.certificate


def _explain(spec, cand, r, limit=2000) -> str | None:
    """What the LLM is told when Bend refuses: the tensor whose equation failed, as the spec
    and as its CUDA define it, then the end of Bend's own message."""
    parts = []
    failed = re.search(r" of eq_(\w+)$", r.reason)
    if failed:
        name = failed[1]
        given = set(spec.outputs) | ({d.name for d in spec.defs} & {d.name for d in cand.defs})
        mine, theirs = _inlined(cand, name, given), _inlined(spec, name, given)
        if mine is not None and theirs is not None:
            parts.append(
                f"Bend could not prove that your {name} equals the spec's. Inside this equation every other "
                "output and every tensor you named after the spec is taken as given, so the right side must "
                "reach the left by algebra alone (associativity, commutativity, distributivity, the usual "
                "laws of exp, log, recip and relu): no inequalities, no floating-point reasoning.\n"
                f"The spec:  {core.print_def(theirs)[:limit]}\n"
                f"Your CUDA, as read back:  {core.print_def(mine)[:limit]}")
    if r.output:
        parts.append("Bend said (end of its message):\n" + r.output[-limit:])
    return "\n\n".join(parts) or None


def _inlined(p, name, given, depth=6):
    """`name`'s definition with the tensors not in `given` written out, for reading only."""
    defs = {d.name: d for d in p.defs}
    if name not in defs:
        return None
    fresh = (f"u{k}" for k in itertools.count())

    def expand(x, m, left):
        """x with index variables renamed by m and private reads written out."""
        idx = lambda e: core.subst_i(e, m)
        if isinstance(x, core.Read):
            at = tuple(map(idx, x.idx))
            d = defs.get(x.tensor)
            if d is None or x.tensor in given or left == 0:
                return core.Read(x.tensor, at)
            return expand(d.body, dict(zip(d.vars, at)), left - 1)
        if isinstance(x, core.Reduction):
            v = next(fresh)
            return type(x)(v, x.size, expand(x.body, {**m, x.var: core.IVar(v)}, left), expand(x.init, m, left))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(expand(x.a, m, left), expand(x.b, m, left))
        if isinstance(x, core.Neg):
            return core.Neg(expand(x.a, m, left))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, expand(x.a, m, left))
        if isinstance(x, core.Select):
            return core.Select(idx(x.i), idx(x.j), expand(x.a, m, left), expand(x.b, m, left))
        return core.subst(x, m)

    d = defs[name]
    return core.Def(d.name, d.vars, d.shape, expand(d.body, {}, depth))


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
        kernel.status, kernel.detail = "reference", f"{what} could not build ({e})"
        return
    # The gate is the proof, and it is about the reals. Running the candidate once on the
    # tracing inputs and comparing with what the function returned is a cross-check: float32
    # may round the two differently, so a mismatch is a warning and refuses nothing.
    if kernel.first is not None:
        inputs, expected = kernel.first
        try:
            got = run(inputs)
        except Exception as e:                   # a candidate that cannot run cannot serve a call
            lines.append(f"  failed to run on the tracing inputs: {e}")
            kernel.status, kernel.detail = "reference", f"{what} failed to run on the tracing inputs ({e})"
            return
        bad = _close(got, expected, kernel.spec.outputs)
        if bad:
            lines.append(f"  warning: numeric mismatch against the eager result on the tracing inputs: {bad}")
            warnings.warn(f"lemma: {kernel.name}: {what} and the eager result differ on the tracing inputs: "
                          f"{bad}. The candidate is installed: its proof is about real numbers, not float32.",
                          NumericMismatch, stacklevel=2)
    kernel.executor = run
    kernel.status = "verified" if prog is not kernel.ir else "reference"
    kernel.detail = f"{what} on {'the GPU' if where == 'gpu' else 'the reference interpreter'}"
