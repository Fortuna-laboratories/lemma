"""Where a compiled function meets its candidate.

Each traced function gets a directory next to the file that defines it:

    .lemma/<function>-<hash of the spec>/
        spec.lm          the spec, in the core calculus
        spec.cu          its naive lowering to CUDA (what a candidate must beat)
        candidate.cu     CUDA written by an LLM            (optional)
        rejected-N.cu    a refused attempt, kept to read   (optional)
        LAWS.bend        the required equalities           (generated)
        PROOF.auto.bend  their checked proof, when needed  (generated)
        report.txt       what happened

A candidate runs only if the front-end can lift it and Bend accepts the
proof.  A rejected candidate never runs: the reason goes back to the LLM,
which gets LEMMA_LLM_ATTEMPTS tries (default 3) in all, and if none is
proved the call raises `Rejected`.  Only a function with no candidate at all
(LEMMA_LLM=0 and nothing cached, or a spec with no CUDA lowering) runs as
written.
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

import numpy as np

from . import core, cuda, gpu, kernels, prove, prover_overlay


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


def _numerically_matches(cand, kernel) -> bool:
    """Quick pre-check before spending LLM tokens on in-session proofs: if the
    lifted candidate disagrees numerically on the tracing inputs, it is almost
    certainly buggy CUDA rather than a verifier false negative."""
    if kernel.first is None:
        return True
    inputs, expected = kernel.first
    try:
        got = core.run(cand, inputs)
    except Exception:
        return False
    return _close(got, expected, kernel.spec.outputs) is None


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
    ask = d is not None and os.environ.get("LEMMA_LLM", "1") != "0"
    budget = int(os.environ.get("LEMMA_LLM_ATTEMPTS", 3))
    rejected: list[tuple[str, str]] = []      # (candidate, why the verifier refused it)
    asked = 0
    generated = False
    certificate = None
    failure = None
    while True:
        if src is None:
            if not ask or asked >= budget:
                break
            from . import llm
            asked += 1
            try:
                src = llm.propose(fn, spec.text(), baseline, rejected)
                if not src:
                    raise ValueError("empty model response")
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                failure = f"LLM generation failed: {e}"
                lines.append(failure)
                break
            generated, own = True, False
            lines.append(f"proposed by Codex (attempt {asked} of {budget})")
        kernel.status, kernel.detail, kernel.rejection = "reference", "no candidate", None
        certificate = _candidate(kernel, d, src, device, lines, own=own, allow_llm_proof=ask)
        if kernel.status == "verified":
            break
        reason = kernel.detail + (f"\n{kernel.rejection}" if kernel.rejection else "")
        rejected.append((src, reason))
        lines.append(f"rejected: {kernel.detail}")
        if d:                        # kept for diagnosis; never read back as a candidate
            try:
                _write(os.path.join(d, f"rejected-{len(rejected)}.cu"), src)
            except OSError:
                pass
        src, generated, certificate = None, False, None
    if kernel.status == "verified":
        if prover_overlay.prover_dir() is not None and prover_overlay.prover_diff():
            msg = (
                "verified using local `.lemma/prover/` edits! If your solution is elegant and "
                "general, you can run `python -m lemma.prover_overlay --diff` and open a Tier 1 PR "
                "to contribute to Lemma (see CONTRIBUTING.md)."
            )
            lines.append(msg)
            if not os.environ.get("LEMMA_QUIET"):
                print(f"lemma: {fn.__name__}: {msg}", file=sys.stderr)
        if generated:
            # Publish only a complete, verified file. It replaces a cached candidate that was refused.
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=d, delete=False) as draft:
                    draft.write(src)
                os.replace(draft.name, os.path.join(d, "candidate.cu"))
            except OSError as e:
                lines.append(f"could not cache generated candidate: {e}")
    elif rejected or failure:
        why = "; ".join(r.split("\n", 1)[0] for _, r in rejected) or failure
        if failure and rejected:
            why += f"; {failure}"
        kernel.status, kernel.detail = "rejected", f"no candidate was proved ({why})"
    elif device == "gpu" and gpu.available():
        kernel.status, kernel.detail = "reference", "no candidate"
        _install(kernel, spec, "gpu", lines, "naive kernels")
    else:
        kernel.status, kernel.detail = "reference", "no candidate"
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
        raise Rejected(
            f"{fn.__name__}: {kernel.detail}\n"
            f"Artifacts saved in {d}. Note: this could be a verifier false negative (valid, "
            "equivalent code that Lemma cannot prove yet). If you believe it is, you can either "
            "rewrite the kernel into a form the prover already handles, or call "
            "`lemma.propose_proof()` (or `python -m lemma.prover_overlay`) to edit the Tier 1 "
            "prover locally in `.lemma/prover/`. See docs/false-negatives.md for details.",
            kernel,
        )


def _candidate(kernel, d, src, device, lines, *, own=False, allow_llm_proof=False) -> str | None:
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
    shutil.copy(os.path.join(prove.HERE, "bend", "Prelude.bend"), os.path.join(d, "Prelude.bend"))
    try:
        lemmas_src = prover_overlay.bend_library_path("Lemmas.bend")
    except ValueError:
        lemmas_src = os.path.join(prove.HERE, "bend", "Lemmas.bend")
    shutil.copy(lemmas_src, os.path.join(d, "Lemmas.bend"))
    _write(os.path.join(d, "LAWS.bend"), l.text)
    _write(os.path.join(d, "candidate.lm"), cand.text())
    skeleton = prove.skeleton(l)
    _write(os.path.join(d, "PROOF.skeleton.bend"), skeleton)
    lines.append(f"  {len(l.identical)} identical equations, {len(l.names)} proof obligations")
    custom_proof = None
    if not r.ok and l.names and prove.bend_binary() is not None:
        # 1. Replay a previously cached PROOF.bend if present (works offline with LEMMA_LLM=0).
        cached_proof = _read(os.path.join(d, "PROOF.bend")) if d else None
        if cached_proof:
            r_cached = prove.check(spec, cand, proof=cached_proof)
            if r_cached.ok:
                r = r_cached
                custom_proof = cached_proof
                lines.append("  replayed cached PROOF.bend")
    if not r.ok and allow_llm_proof and l.names and prove.bend_binary() is not None:
        # 2. In-session LLM proof fallback: only run if the candidate actually matches
        #    numerically on the tracing inputs (don't waste tokens proving buggy CUDA).
        proof_budget = int(os.environ.get("LEMMA_LLM_PROOF_ATTEMPTS", 2))
        if proof_budget > 0 and not _numerically_matches(cand, kernel):
            lines.append("  skipped LLM proof fallback (candidate differs numerically on tracing inputs)")
            proof_budget = 0
        if proof_budget > 0:
            from . import llm
            proof_rejected: list[tuple[str, str]] = []
            initial_detail = _explain(spec, cand, r)
            for attempt in range(1, proof_budget + 1):
                try:
                    proposed = llm.propose_proof(
                        l.text, skeleton, spec.text(), cand.text(),
                        r.reason, initial_detail, proof_rejected,
                    )
                    if not proposed:
                        raise ValueError("empty proof response")
                except (OSError, subprocess.SubprocessError, ValueError) as e:
                    lines.append(f"  LLM proof attempt {attempt} failed: {e}")
                    break
                r_try = prove.check(spec, cand, proof=proposed)
                if r_try.ok:
                    r = r_try
                    custom_proof = proposed
                    lines.append(f"  LLM proof accepted (attempt {attempt} of {proof_budget})")
                    if d:
                        try:
                            with tempfile.NamedTemporaryFile(mode="w", dir=d, delete=False) as draft:
                                draft.write(proposed)
                            os.replace(draft.name, os.path.join(d, "PROOF.bend"))
                        except OSError as e:
                            lines.append(f"  could not cache PROOF.bend: {e}")
                    break
                why_proof = r_try.reason + (f"\n{r_try.output[-2000:]}" if r_try.output else "")
                proof_rejected.append((proposed, why_proof))
                lines.append(f"  LLM proof attempt {attempt} rejected: {r_try.reason}")
                if d:
                    try:
                        _write(os.path.join(d, f"rejected-proof-{attempt}.bend"), proposed)
                    except OSError:
                        pass
    if not r.ok:
        kernel.status, kernel.detail = "reference", f"candidate not proven: {r.reason}"
        kernel.rejection = _explain(spec, cand, r)
        lines.append(r.output)
        return
    lines.append(f"  bend: {r.reason}")
    kernel.candidate = cand
    where = "gpu" if device != "cpu" and gpu.available() else "cpu"
    _install(kernel, cand, where, lines, f"proven candidate, {launches} kernels", source=src, cooperative=own,
             plan=plan)
    return r.certificate or custom_proof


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
