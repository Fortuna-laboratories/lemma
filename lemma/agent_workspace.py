"""Flat CUDA optimization workspace and the checker invoked by Pi."""
import os
from pathlib import Path
import pickle
import shlex
import statistics
import sys
import time

from . import cuda, gpu, kernels, llm, prove, prover_overlay, verify


def propose(directory, options, fn, kernel, refused=None):
    spec, first = kernel.ir, kernel.first
    source = llm._source(fn)

    workspace_dir: list[Path] = []

    def _write_check_script(work: Path, prover_path: Path | None = None) -> None:
        settings = {key: os.environ[key] for key in ("LEMMA_DEVICE", "LEMMA_DTYPE", "LEMMA_BEND", "LEMMA_STRICT")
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
Edit candidate.cu and call check_kernel() to check a snapshot. For standalone profiling,
{shlex.quote(sys.executable)} check.py runs the same check in this directory.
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
    prompt += "Optimize latency. check_kernel reports each passing version's latency on the target device: compare them.\n"
    def propose_proof_tool(*, overwrite=False):
        target = prover_overlay.propose_proof(overwrite=overwrite, _quiet=True)
        if workspace_dir:
            _write_check_script(workspace_dir[0], prover_path=target)
        return prover_overlay.propose_proof_message(target)

    return llm.generate(directory, options, prompt, lambda src: check_source(spec, first, src, workspace=workspace),
                        prepare_workspace=prepare if workspace else None,
                        propose_proof=propose_proof_tool if workspace else None)


def _latency(run, inputs):
    # GpuProgram returns host outputs after a blocking copy.
    run(inputs)
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        run(inputs)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return statistics.median(samples)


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
    """Check this exact snapshot and measure its latency when CUDA is available."""
    from . import core

    inputs, expected = first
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
            " Verified using local `.lemma/prover/` edits (local results are only as trustworthy "
            "as those edits). If the solution is elegant and general, you can run "
            "`python -m lemma.prover_overlay --diff` and open a Tier 1 PR to verify it against "
            "stock trusted code in CI and contribute to Lemma (see CONTRIBUTING.md)."
        )
    if use_gpu:
        run.immutable_inputs = True
        return f"PASS. GPU median, same inputs, host outputs: {_latency(run, inputs):.2f} us.{note}"
    return f"PASS. Checked on CPU. GPU latency unavailable.{note}"


def check():
    """Standalone profiler entry point in a saved workspace."""
    with open("trace.pkl", "rb") as file:
        spec, first = pickle.load(file)
    print(check_source(spec, first, Path("candidate.cu").read_text()))
