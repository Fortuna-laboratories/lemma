"""Valid rewrites of sums and maxima: pairs of flat programs that compute the same thing.

A kernel that divides by the total once, after its loop, moves a factor out of a sum, and
one that keeps two partial sums splits a sum over an addition. The proof writer proves
those through `normal.py`'s linear pass (`sum_scale`, `sum_add` in Lemmas.bend), for sums
of a fixed length and for sums over the first t + 1 rows.

The cases marked as known false negatives are still refused. Both shift where a maximum
starts, which is only true because the shift is by exactly one, and a claim states sizes as
opaque numbers that are at least one. When one of them starts to pass, its mark comes off.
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
    inputs = [Input("a", (8,), "real"), Input("v", (8,), "real"), Input("c", (8,), "real"), Input("s", (8, 8), "real")]
    return core.normalize(Program(inputs, [Def("ret", ("t",), (8,), body)], ["ret"]))


known = pytest.mark.xfail(strict=True, reason="known false negative: a maximum shifted by one, which a claim cannot say")


def s(i):
    return Read("s", (t, i))


# softmax over the first t + 1 scores, shifted by their maximum, as the attention writes it
PEAK = Max("m", t, s(IBin("+", IVar("m"), IConst(1))), s(IConst(0)))


def weight(i):
    return Fn("exp", Add(s(i), core.Neg(PEAK)))


TOTAL = Sum("k", PREFIX, weight(IVar("k")))

CASES = {
    "terms reordered inside a prefix sum":
        (Sum("j", PREFIX, Mul(a(j), v(j))), Sum("j", PREFIX, Mul(v(j), a(j))), None),
    "a factor moved out of a sum":
        (Sum("j", 8, Mul(Mul(a(j), c(t)), v(j))), Mul(Sum("j", 8, Mul(a(j), v(j))), c(t)), None),
    "a factor moved out of a prefix sum":
        (Sum("j", PREFIX, Mul(Mul(a(j), c(t)), v(j))), Mul(Sum("j", PREFIX, Mul(a(j), v(j))), c(t)), None),
    "a division moved out of a prefix sum":
        (Sum("j", PREFIX, Mul(Mul(a(j), Fn("recip", c(t))), v(j))),
         Mul(Sum("j", PREFIX, Mul(a(j), v(j))), Fn("recip", c(t))), None),
    "a prefix sum split over an addition":
        (Sum("j", PREFIX, Add(a(j), v(j))), Add(Sum("j", PREFIX, a(j)), Sum("j", PREFIX, v(j))), None),
    "a factor moved out of a sum of sums":
        (Sum("j", PREFIX, Mul(c(t), Add(a(j), v(j)))), Add(Mul(c(t), Sum("j", PREFIX, a(j))), Mul(Sum("j", PREFIX, v(j)), c(t))),
         None),
    "the division of a softmax moved out of the weighted sum":
        (Sum("j", PREFIX, Mul(Mul(weight(j), Fn("recip", TOTAL)), v(j))),
         Mul(Sum("j", PREFIX, Mul(weight(j), v(j))), Fn("recip", TOTAL)), None),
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
