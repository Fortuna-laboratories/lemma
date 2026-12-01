"""Numerical error of the fixed tree, relative to its float32 inputs."""
import numpy as np
import pytest

from lemma import cuda, gpu, prove
from test_cooperative import program


@pytest.mark.skipif(not gpu.available() or not prove.bend_binary(), reason="needs CUDA and Bend")
@pytest.mark.parametrize("width", (32, 64, 128, 256))
def test_row_energy_roundoff_bound(width, rng):
    p = program(rows=51, width=width, squared=True)
    run = gpu.GpuProgram(cuda.emit(p), p, cooperative=True)
    assert run.cooperative_names == ("ret",)
    # Binary exponents keep the squares and partial sums well inside normal
    # float32 range while making rows with widely different term magnitudes.
    x = np.ldexp(rng.uniform(0.5, 1, (51, width)), rng.integers(-48, 48, (51, width))).astype(np.float32)
    expected = np.square(x.astype(np.float64)).sum(axis=1)
    got = run({"x": x})["ret"]
    stages = width.bit_length()  # one square, followed by log2(width) additions
    bound = (1 + 2.0**-24)**stages - 1
    np.testing.assert_allclose(got, expected, rtol=bound, atol=0)
