"""Flat CUDA optimization workspace and the checker invoked by Pi."""
import os
from pathlib import Path
import pickle
import shlex
import statistics
import sys
import time

from . import gpu, kernels, llm, prove, verify


def propose(directory, options, fn, kernel, refused=None):
    spec, first = kernel.ir, kernel.first
    source = llm._source(fn)

    def prepare(work):
        (work / "function.py").write_text(source)
        (work / "spec.lm").write_text(spec.text())
        if refused:
            (work / "candidate.cu").write_text(refused[0])
        with (work / "trace.pkl").open("wb") as file:
            pickle.dump((spec, first), file, protocol=pickle.HIGHEST_PROTOCOL)
        settings = {key: os.environ[key] for key in ("LEMMA_DEVICE", "LEMMA_DTYPE", "LEMMA_BEND", "LEMMA_STRICT",
                                                      "LEMMA_VERIFIED_CUDA")
                    if key in os.environ}
        (work / "check.py").write_text(
            "import os, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            f"os.environ.update({settings!r})\n"
            "from lemma.agent_workspace import check\ncheck()\n"
        )

    workspace = os.environ.get("LEMMA_PI_WORKSPACE") == "1"
    prompt = llm._instructions()
    if os.environ.get("LEMMA_VERIFIED_CUDA") == "1":
        prompt += ("\nThe verified CUDA frontend accepts one exact 1-D launch with one thread per vector element. "
                   "Use int i = blockIdx.x * blockDim.x + threadIdx.x and assign output[i] once, using "
                   "same-index const float input reads, +, -, or *. The grid and block sizes must be literals.\n")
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
    return llm.generate(directory, options, prompt, lambda src: check_source(spec, first, src),
                        prepare_workspace=prepare if workspace else None)


def _latency(run, inputs):
    # GpuProgram returns host outputs after a blocking copy.
    run(inputs)
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        run(inputs)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return statistics.median(samples)


def check_source(spec, first, src):
    """Check this exact snapshot and measure its latency when CUDA is available."""
    from . import core

    inputs, expected = first
    cand, plan = kernels.read_candidate(src, spec)
    result = prove.check(spec, cand)
    if not result.ok:
        raise ValueError(f"candidate not proven: {result.reason}\n{verify._explain(spec, cand, result) or ''}")
    if result.claim is None:                 # nothing is timed, submitted or run without the derived claim
        raise ValueError(f"candidate not proven: {verify.NO_CLAIM}")
    use_gpu = os.environ.get("LEMMA_DEVICE") != "cpu" and gpu.available()
    run = gpu.GpuProgram(src, cand, plan=plan) if use_gpu else lambda x: core.run(cand, x)
    # The proof decides. A numeric difference on the tracing inputs is reported, not refused.
    mismatch = verify._close(run(inputs), expected, spec.outputs)
    note = f" Warning: on the tracing inputs {mismatch}." if mismatch else ""
    if use_gpu:
        run.immutable_inputs = True
        return f"PASS. GPU median, same inputs, host outputs: {_latency(run, inputs):.2f} us.{note}"
    return f"PASS. Checked on CPU. GPU latency unavailable.{note}"


def check():
    """Standalone profiler entry point in a saved workspace."""
    with open("trace.pkl", "rb") as file:
        spec, first = pickle.load(file)
    print(check_source(spec, first, Path("candidate.cu").read_text()))
