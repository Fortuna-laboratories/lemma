"""Squared L2 norm of each row. Run with --benchmark to compare CUDA schedules."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np

import lemma as lm
from lemma import cuda, gpu


@lm.compile(fuse=True, model="openai/gpt-5.4", effort="high")
def row_energy(x):
    return (x * x).sum(1)


def benchmark(program, x, expected):
    # Both cases compile the same fused equation and copy inputs and outputs on
    # every call. GpuProgram returns NumPy arrays, so the timings include sync.
    source = cuda.emit(program)
    inputs = {"x": x}
    runners = [gpu.GpuProgram(source, program, cooperative=flag) for flag in (False, True)]
    if runners[1].cooperative_names != ("ret",):
        raise RuntimeError("cooperative schedule did not pass its Bend check")
    for run in runners:
        for _ in range(5):
            out = run(inputs)
        np.testing.assert_allclose(out["ret"], expected, rtol=2e-5)
    times = [[], []]
    for trial in range(50):
        for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
            start = perf_counter()
            runners[i](inputs)
            times[i].append(1000 * (perf_counter() - start))
    for label, samples in zip(("serial", "cooperative"), times):
        print(f"{label} median {median(samples):.3f} ms per call (host to host)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    x = np.random.default_rng(42).standard_normal((2048, 256)).astype(np.float32)
    expected = np.einsum("ij,ij->i", x, x, dtype=np.float64)
    t = lm.tensor(x)
    row_energy(t)  # trace and check the fusion
    np.testing.assert_allclose(row_energy(t).numpy(), expected, rtol=2e-5)
    print(row_energy.status, row_energy.last.detail)
    if args.benchmark:
        if not gpu.available() or row_energy.status != "verified":
            raise SystemExit("Benchmark needs a CUDA GPU and the verified example candidate.")
        benchmark(row_energy.last.candidate, x, expected)
