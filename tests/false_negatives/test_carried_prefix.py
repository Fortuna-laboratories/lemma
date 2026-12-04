"""Three correct kernels pi wrote for the cumulative sum (session of 2026-12-04, 64 rows,
256 channels) that Lemma read and could not prove.

Each computes a running total in two parts: the rows before a point, summed afresh, and
the rows after it, added one by one. Proving the first two equal to `sum(rows[:end])`
takes one step: a sum over the first a + b rows is the sum over the first a, plus the sum
of the next b (`autoprove.appended`). The first is the shape that is fast on long
sequences: a prefix per tile, then a total carried inside the tile.

The third starts its sum at the first term and adds the rest, with a bound that depends
on the thread. It is still not proved.

The kernels are pi's, as it wrote them. They are read and checked on the CPU only.
"""
import numpy as np
import pytest

import lemma as lm
from lemma import core, kernels, prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

TEXTS = {
    "a prefix per tile, then a total carried inside the tile": """\
// lemma: size n x 0
// lemma: launch prefix grid n*2 block 32
__global__ void prefix(float* ret, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = i / 256;
    int c = i % 256;
    float p = 0.00000000f;
    for (int k = 0; k < tile * 4; k++) p += x[k * 256 + c];
    float s = p;
    for (int r = 0; r < 4; r++) {
        s += x[(tile * 4 + r) * 256 + c];
        ret[(tile * 4 + r) * 256 + c] = s;
    }
}
""",
    "a prefix per tile, then each row of the tile summed from it": """\
// lemma: size n x 0
// lemma: launch prefix grid n*2 block 32
__global__ void prefix(float* ret, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = i / 256;
    int c = i % 256;
    float p = 0.00000000f;
    for (int k = 0; k < tile * 4; k++) p += x[k * 256 + c];
    for (int r = 0; r < 4; r++) {
        float s = p;
        for (int j = 0; j < r + 1; j++) s += x[(tile * 4 + j) * 256 + c];
        ret[(tile * 4 + r) * 256 + c] = s;
    }
}
""",
    "a sum that starts from its first term": """\
// lemma: size n x 0
// lemma: launch prefix grid n*2 block 128
__global__ void prefix(float* ret, const float* x, int n) {
    int t = blockIdx.x % n;
    int c = blockIdx.x / n * 128 + threadIdx.x;
    float s = x[c];
    for (int k = 1; k < t + 1; k++) s += x[k * 256 + c];
    ret[t * 256 + c] = s;
}
""",
}


@pytest.fixture
def spec(monkeypatch, tmp_path):
    from examples import running
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    cumsum = lm.compile(running.cumsum, model="test/model", effort="high")
    cumsum(lm.tensor(np.zeros((64, 256), dtype="float32")))
    return cumsum.last.ir


@pytest.mark.parametrize("what", TEXTS)
def test_the_text_computes_the_cumulative_sum(what, spec):
    candidate, _ = kernels.lift(TEXTS[what], spec)
    rng = np.random.default_rng(1)
    inputs = {i.name: rng.normal(size=i.shape) for i in spec.inputs}
    want, got = core.run(spec, inputs), core.run(candidate, inputs)
    for name in spec.outputs:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-4, atol=1e-4)


UNPROVED = pytest.mark.xfail(strict=True, reason="a sum that starts from its first term, with a varying bound")


@pytest.mark.parametrize("what", [pytest.param(w, marks=UNPROVED) if "first term" in w else w for w in TEXTS])
def test_the_text_is_proved(what, spec, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    candidate, _ = kernels.lift(TEXTS[what], spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
