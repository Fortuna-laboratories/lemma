"""Flat CUDA optimization workspace and the checker invoked by Pi."""
import os
from pathlib import Path
import pickle
import shlex
import sys

from . import cuda, gpu, kernels, llm, prove, prover_overlay, verify


def propose(directory, options, fn, kernel, refused=None):
    spec, first = kernel.ir, kernel.first
    source = llm._source(fn)

    workspace_dir: list[Path] = []

    def _write_check_script(work: Path, prover_path: Path | None = None) -> None:
        # The PTX gate's settings travel too: check.py must prove the way this process does.
        settings = {key: os.environ[key] for key in ("LEMMA_DEVICE", "LEMMA_DTYPE", "LEMMA_BEND", "LEMMA_STRICT",
                                                     "LEMMA_PTX_VERIFY", "LEMMA_PTX_ARCH", "LEMMA_PTX_NVRTC_OPTIONS")
                    if key in os.environ}
        active_prover = prover_path or prover_overlay.prover_dir()
        if active_prover is not None:
            settings["LEMMA_PROVER_DIR"] = str(active_prover)
        (work / "check.py").write_text(
            "import os, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            f"os.environ.update({settings!r})\n"
            "from lemma.agent_workspace import check\ncheck()\n"
        )

    def prepare(work):
        workspace_dir.append(work)
        (work / "function.py").write_text(source)
        (work / "spec.lm").write_text(spec.text())
        if refused:
            (work / "candidate.cu").write_text(refused[0])
        with (work / "trace.pkl").open("wb") as file:
            pickle.dump((spec, first), file, protocol=pickle.HIGHEST_PROTOCOL)
        _write_check_script(work)

    workspace = os.environ.get("LEMMA_PI_WORKSPACE") == "1"
    prompt = llm._instructions()
    if getattr(kernel, "rows", None) is not None:
        prompt += llm.LOOPS
    if workspace:
        prompt += f"""
Read function.py for context and spec.lm for the equations.
Edit candidate.cu and call check_kernel() to check a snapshot. check_kernel proves it and
does not time it. To measure a version, run a profiler (ncu or nsys) on
{shlex.quote(sys.executable)} check.py, which runs the same check in this directory and
launches a proved candidate.cu once on the GPU.
"""
    else:
        prompt += f"\nPython function:\n{source}\n\nspec.lm:\n{spec.text()}\n"
    if refused:
        prompt += f"\nThe previous candidate was refused:\n{refused[1]}\n"
        if not workspace:
            prompt += refused[0] + "\n"
    if os.environ.get("LEMMA_DEVICE") != "cpu" and gpu.available():
        import cupy as cp
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        prompt += f"Target: {props['name']} (SM {device.compute_capability}, {props['multiProcessorCount']} SMs).\n"
    prompt += "Optimize latency. check_kernel does not time kernels: measure them with a profiler.\n"
    def propose_proof_tool(*, overwrite=False):
        target = prover_overlay.propose_proof(overwrite=overwrite, _quiet=True)
        if workspace_dir:
            _write_check_script(workspace_dir[0], prover_path=target)
        return prover_overlay.propose_proof_message(target)

    return llm.generate(directory, options, prompt, lambda src: check_source(spec, first, src, workspace=workspace),
                        prepare_workspace=prepare if workspace else None,
                        propose_proof=propose_proof_tool if workspace else None)


def _false_negative_hint(workspace: bool) -> str:
    if workspace:
        return (
            "Note: this could be a verifier false negative (valid, equivalent code that Lemma cannot "
            "prove yet). If you believe it is, you can either rewrite the kernel into a form the prover "
            "already follows, or call `propose_proof()` to materialize the editable Tier 1 prover files "
            "in `.lemma/prover/`. See docs/false-negatives.md for details."
        )
    return (
        "Note: this could be a verifier false negative (valid, equivalent code that Lemma cannot "
        "prove yet). If you believe it is, you can either rewrite the kernel into a form the prover "
        "already follows, or use workspace mode (`LEMMA_PI_WORKSPACE=1`) / `lemma.propose_proof()` "
        "to edit the Tier 1 prover locally in `.lemma/prover/`. See docs/false-negatives.md for details."
    )


def check_source(spec, first, src, *, workspace=False):
    """Prove this exact snapshot and, on the GPU, run it once on the tracing inputs (a numeric
    cross-check that only warns, and a launch for a profiler to measure). Nothing is timed."""
    from . import core

    inputs, expected = first
    if os.environ.get("LEMMA_PTX_VERIFY") == "1":
        return _check_ptx(spec, inputs, expected, src, workspace=workspace)
    if kernels.has_launches(src):
        cand, plan = kernels.lift(src, spec)
    else:
        cand, plan = cuda.lift(src, spec), None
    result = prove.check(spec, cand)
    if not result.ok:
        detail = verify._explain(spec, cand, result) or ""
        parts = [f"candidate not proven: {result.reason}"]
        if detail:
            parts.append(detail)
        parts.append(_false_negative_hint(workspace))
        raise ValueError("\n".join(parts))
    if result.claim is None:                 # nothing is timed, submitted or run without the derived claim
        raise ValueError(f"candidate not proven: {verify.NO_CLAIM}\n{_false_negative_hint(workspace)}")
    use_gpu = os.environ.get("LEMMA_DEVICE") != "cpu" and gpu.available()
    run = gpu.GpuProgram(src, cand, plan=plan) if use_gpu else lambda x: core.run(cand, x)
    # The proof decides. A numeric difference on the tracing inputs is reported, not refused.
    mismatch = verify._close(run(inputs), expected, spec.outputs)
    note = f" Warning: on the tracing inputs {mismatch}." if mismatch else ""
    if prover_overlay.has_local_edits():
        note += (
            " Verified using local `.lemma/prover/` edits (checked by Bend against the stock claim). "
            "If the solution is elegant and general, you can run `lemma prover diff` "
            "and open a Tier 1 PR to contribute to Lemma (see CONTRIBUTING.md)."
        )
    return f"PASS. Proved{' and run once on the GPU' if use_gpu else ', checked on the CPU'}.{note}"


def _check_ptx(spec, inputs, expected, src, *, workspace=False):
    """`check_source` under LEMMA_PTX_VERIFY=1: the PTX NVRTC emits for this snapshot is
    proved (`ptx_admit`), and on the GPU that proved PTX, checked against its digest, is
    what runs. The CUDA reader is not asked, and a refusal is not retried with it."""
    from . import core, ptx_admit

    verdict = ptx_admit.verify_cuda(spec, src)
    if not verdict.ok:
        raise ValueError(f"candidate not proven: PTX {verdict.stage}: {verdict.reason}\n"
                         f"{_false_negative_hint(workspace)}")
    use_gpu = os.environ.get("LEMMA_DEVICE") != "cpu" and gpu.available()
    if use_gpu:
        run = gpu.GpuProgram(src, spec, **ptx_admit.gpu_arguments(verdict))
    else:
        run = lambda x: core.run(spec, x)
    mismatch = verify._close(run(inputs), expected, spec.outputs)
    note = f" Warning: on the tracing inputs {mismatch}." if mismatch else ""
    where = " and its PTX run once on the GPU" if use_gpu else ", checked on the CPU"
    return f"PASS. PTX proved (sha256 {verdict.ptx_sha256[:16]}, {verdict.arch}){where}.{note}"


def check():
    """Standalone profiler entry point in a saved workspace."""
    with open("trace.pkl", "rb") as file:
        spec, first = pickle.load(file)
    print(check_source(spec, first, Path("candidate.cu").read_text()))
