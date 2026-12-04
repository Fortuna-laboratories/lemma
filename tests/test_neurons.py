"""Nonlinear and gated recurrences from examples/neurons.py: a carried float in CUDA is
proved against the Python loop, and kernels that compute something else are refused."""
import numpy as np
import pytest

import lemma as lm
from lemma import prove
from lemma.verify import Rejected
from proposal import supply_agent

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")

LIF = """// lemma: size n current 0
// lemma: launch lif grid 1 block 3
__global__ void lif(float* ret, const float* current, const float* v, int n) {
    int c = threadIdx.x;
    float s = v[c];
    for (int t = 0; t < n; t++) {
        float fired = (s - 1.0f > 0.0f) ? 1.0f : 0.0f;
        s = 0.9f * s + current[t * 3 + c] - fired;
        ret[t * 3 + c] = s;
    }
}
"""

GATED = """// lemma: size n x 0
// lemma: launch gated grid 1 block 3
__global__ void gated(float* ret, const float* a, const float* x, const float* h, int n) {
    int c = threadIdx.x;
    float s = h[c];
    for (int t = 0; t < n; t++) {
        s = a[t * 3 + c] * s + x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
}
"""


def lif_loop(current, v):
    out = []
    for row in current:
        v = 0.9 * v + row - (v > 1.0)
        out.append(v)
    return np.stack(out)


def gated_loop(a, x, h):
    out = []
    for at, xt in zip(a, x):
        h = at * h + xt
        out.append(h)
    return np.stack(out)


def check(name, text, n, rng, monkeypatch):
    from examples import neurons
    monkeypatch.setenv("LEMMA_STRICT", "1")
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: text)
    compiled = lm.compile(getattr(neurons, name), model="test/model", effort="high")
    if name == "lif":
        args = [rng.normal(size=(n, 3)) * 0.8 + 0.3, rng.normal(size=(3,))]
        want = lif_loop(*args)
    else:
        args = [rng.uniform(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=(3,))]
        want = gated_loop(*args)
    rows = compiled(*[lm.tensor(a) for a in args])
    return compiled, np.stack([r.numpy() for r in rows]), want


@needs_bend
@pytest.mark.parametrize("name, text", [("lif", LIF), ("gated", GATED)])
@pytest.mark.parametrize("n", [1, 4, 40])
def test_a_carried_state_is_proved(name, text, n, rng, monkeypatch):
    compiled, got, want = check(name, text, n, rng, monkeypatch)
    assert compiled.status == "verified", compiled.last.detail
    assert compiled.last.ir is not None and ("recur(" in compiled.last.ir.text() or n == 1)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


WRONG = {
    "the neuron fires at or above the threshold": ("lif", LIF, "(s - 1.0f > 0.0f)", "(s - 1.0f >= 0.0f)"),
    "the neuron leaks to 0.8": ("lif", LIF, "0.9f * s", "0.8f * s"),
    "the reset reads the new potential": ("lif", LIF,
        "        float fired = (s - 1.0f > 0.0f) ? 1.0f : 0.0f;\n        s = 0.9f * s + current[t * 3 + c] - fired;",
        "        s = 0.9f * s + current[t * 3 + c];\n        s = s - ((s - 1.0f > 0.0f) ? 1.0f : 0.0f);"),
    "the gate reads the next step": ("gated", GATED, "a[t * 3 + c]", "a[((t + 1) % n) * 3 + c]"),
}


@needs_bend
@pytest.mark.parametrize("what", sorted(WRONG))
def test_a_wrong_recurrence_is_refused(what, rng, monkeypatch):
    name, text, old, new = WRONG[what]
    assert old in text
    with pytest.raises(Rejected):
        compiled, _, _ = check(name, text.replace(old, new), 6, rng, monkeypatch)
        assert compiled.status != "verified"
        raise Rejected("refused", compiled.last)
