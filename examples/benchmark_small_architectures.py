"""Compare eager and compiled Lemma inference on the small or historical suite.

Run examples.benchmark_torch_compile with --backend jax for jax.jit on the same cases.
"""
import argparse
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np

import lemma as lm
from lemma import gpu
from examples.small_architectures import cases as small_cases


def prepare(case, args):
    """Stage the CUDA saved for this case under examples/proposals/ (codex/ holds replies of
    the Codex proposer; where historical/ came from is not recorded) in the caller's isolated
    LEMMA_CACHE. Lemma writes no CUDA of its own, so a case with no saved file has nothing
    to run offline. A function that
    keeps its loops has no candidate at all: it runs as written on the CPU interpreter."""
    if case.keeps_loops:
        return lm.compile(case.model, model="openai/gpt-5.4", effort="high")
    probe = lm.compile(case.model, model="openai/gpt-5.4", effort="high")
    probe(*args)
    directory = Path(probe.last.dir)
    proposals = Path(__file__).with_name("proposals")
    saved = [p for p in (proposals / "codex" / f"{case.name}.cu", proposals / "historical" / f"{case.name}.cu")
             if p.exists()]
    if not saved:
        raise FileNotFoundError(f"no saved CUDA for {case.name}")
    (directory / "candidate.cu").write_bytes(saved[0].read_bytes())
    return lm.compile(case.model, model="openai/gpt-5.4", effort="high")


def check_outputs(actual, expected, *, rtol, atol):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected), "output signature differs"
        for got, want in zip(actual, expected, strict=True):
            check_outputs(got, want, rtol=rtol, atol=atol)
        return
    assert isinstance(actual, lm.Tensor), "expected a tensor output"
    got = actual.numpy()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert np.isfinite(got).all() and np.isfinite(expected).all(), "nonfinite output"
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


def execution_path(case, compiled, device):
    kernel = compiled.last
    if case.keeps_loops:
        return "kept loops/CPU, as written"
    if kernel.status != "verified" or kernel.executor is None or kernel.candidate is None:
        raise ValueError(f"candidate was not installed ({kernel.detail})")
    uses_gpu = isinstance(kernel.executor, gpu.GpuProgram)
    if uses_gpu != (device == "gpu"):
        raise ValueError(f"requested {device} but ran {kernel.detail}")
    return "saved CUDA" + ("/GPU" if uses_gpu else ", run as CPU IR")


def measure(case, device, samples, warmups):
    initial = case.inputs(0)
    compiled = prepare(case, initial)
    start = time.perf_counter_ns()
    first = compiled(*initial)
    first_ms = (time.perf_counter_ns() - start) / 1e6
    check_outputs(first, case.expected(*initial), rtol=2e-5, atol=2e-6)
    path = execution_path(case, compiled, device)
    kernel = compiled.last
    timings = {"eager": [], "compiled": []}
    # Each pair sees the same fresh inputs and weights. Outputs are back on the
    # host at return on both supported GPU paths, so the clock includes transfers.
    for i in range(warmups + samples):
        args = case.inputs(i + 1)
        expected = case.expected(*args)
        functions = [("eager", case.model), ("compiled", compiled)]
        if i % 2:
            functions.reverse()
        for label, fn in functions:
            start = time.perf_counter_ns()
            output = fn(*args)
            ms = (time.perf_counter_ns() - start) / 1e6
            check_outputs(output, expected, rtol=2e-5, atol=2e-6)
            if i >= warmups:
                timings[label].append(ms)
        if compiled.last is not kernel or execution_path(case, compiled, device) != path:
            raise ValueError("execution path changed during measurement")
    eager, cached = (statistics.median(timings[k]) for k in ("eager", "compiled"))
    print(f"{case.name:20} {path:21} {first_ms:10.2f} {eager:10.3f} {cached:10.3f} {eager/cached:8.2f}x",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("small", "historical"), default="small")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--strict", action="store_true", help="require the compiler's LEMMA_STRICT acceptance")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=51)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1:
        parser.error("warmups must be nonnegative and samples must be positive")
    if args.device == "gpu" and not gpu.available():
        parser.error("GPU execution requires a CUDA device visible to CuPy")
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(LEMMA_DEVICE=args.device, LEMMA_CACHE=cache, LEMMA_QUIET="1", LEMMA_LLM="0")
        if args.strict:
            os.environ["LEMMA_STRICT"] = "1"
        print(f"Compiled device={args.device}, strict={os.getenv('LEMMA_STRICT', '0')}, "
              f"warmups={args.warmups}, samples={args.samples}; eager runs on CPU.")
        print("Times in ms. First call excludes candidate staging. Warm times are host-to-host medians.")
        print(f"{'case':20} {'compiled path':21} {'first':>10} {'eager':>10} {'compiled':>10} {'speedup':>9}")
        failures = []
        if args.suite == "historical":
            from examples.historical_architectures import cases
            workloads = cases()
        else:
            workloads = small_cases()
        for case in workloads:
            try:
                measure(case, args.device, args.samples, args.warmups)
            except (AssertionError, ValueError, RuntimeError) as error:
                failures.append(case.name)
                print(f"{case.name}: FAILED — {error}", flush=True)
        if failures:
            raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
