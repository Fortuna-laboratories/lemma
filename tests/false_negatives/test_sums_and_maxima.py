"""Valid rewrites of sums and maxima.

Each case is a pair of flat programs that compute the same thing. The ones marked as known
false negatives are refused today: the proof writer treats a sum as one opaque term, so it
does not move a factor across it, split it over an addition or shift where a maximum
starts. An LLM that hoists the division out of a softmax writes exactly these, so they are
kept here until the proof writer learns them. When one starts to pass, its mark comes off.

`examples/proposals/kv_cache` is proved only because its attention mirrors the spec term for
term (tests/test_kv_cache.py).
"""
import numpy as np
import pytest

from lemma import core, prove
from lemma.core import Add, Def, Fn, IBin, IConst, IVar, Input, Max, Mul, Program, Read, Sum

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

t, j = IVar("t"), IVar("j")
PREFIX = IBin("+", t, IConst(1))        # the first t + 1 rows


def a(i):
    return Read("a", (i,))


def v(i):
    return Read("v", (i,))


def c(i):
    return Read("c", (i,))


def program(body):
    inputs = [Input("a", (8,), "real"), Input("v", (8,), "real"), Input("c", (8,), "real")]
    return core.normalize(Program(inputs, [Def("ret", ("t",), (8,), body)], ["ret"]))


known = pytest.mark.xfail(strict=True, reason="known false negative: the proof writer does not rewrite across a sum")

CASES = {
    "terms reordered inside a prefix sum":
        (Sum("j", PREFIX, Mul(a(j), v(j))), Sum("j", PREFIX, Mul(v(j), a(j))), None),
    "a factor moved out of a sum":
        (Sum("j", 8, Mul(Mul(a(j), c(t)), v(j))), Mul(Sum("j", 8, Mul(a(j), v(j))), c(t)), known),
    "a factor moved out of a prefix sum":
        (Sum("j", PREFIX, Mul(Mul(a(j), c(t)), v(j))), Mul(Sum("j", PREFIX, Mul(a(j), v(j))), c(t)), known),
    "a division moved out of a prefix sum":
        (Sum("j", PREFIX, Mul(Mul(a(j), Fn("recip", c(t))), v(j))),
         Mul(Sum("j", PREFIX, Mul(a(j), v(j))), Fn("recip", c(t))), known),
    "a prefix sum split over an addition":
        (Sum("j", PREFIX, Add(a(j), v(j))), Add(Sum("j", PREFIX, a(j)), Sum("j", PREFIX, v(j))), known),
    "a maximum that counts its start again":
        (Max("j", 7, a(IBin("+", j, IConst(1))), a(IConst(0))), Max("j", 8, a(j), a(IConst(0))), known),
    "a prefix maximum that counts its start again":
        (Max("j", t, a(IBin("+", j, IConst(1))), a(IConst(0))), Max("j", PREFIX, a(j), a(IConst(0))), known),
}


@pytest.mark.parametrize("name", [pytest.param(n, marks=[m] if m else []) for n, (_, _, m) in CASES.items()])
def test_equal_programs_are_proved(name, rng, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    left, right, _ = CASES[name]
    spec, candidate = program(left), program(right)
    inputs = {i.name: rng.normal(size=i.shape) + (3.0 if i.name == "c" else 0.0) for i in spec.inputs}
    np.testing.assert_allclose(core.run(spec, inputs)["ret"], core.run(candidate, inputs)["ret"], rtol=1e-5, atol=1e-6)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
