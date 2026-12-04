"""Reductions over a varying number of terms: `sum[j: t + 1](...)` adds the first t + 1
terms, a different number for each t. The size is an index expression over the variables
outside the reduction. This is what attention over the rows filled so far is made of.
"""
import numpy as np
import pytest

from lemma import core, prove
from lemma.core import Def, IBin, IConst, IVar, Input, Max, Mul, Program, Read, Sum

from conftest import HAVE_BEND

N = 6
T, J, C = IVar("t"), IVar("j"), IVar("c")
FIRST = IBin("+", T, IConst(1))          # the first t + 1


def program():
    x, y = Input("x", (N,)), Input("y", (N, 3))
    return Program([x, y], [
        Def("s", ("t",), (N,), Sum("j", FIRST, Read("x", (J,)))),
        Def("m", ("t", "c"), (N, 3), Max("j", T, Read("y", (IBin("+", J, IConst(1)), C)), Read("y", (IConst(0), C)))),
        Def("w", ("t",), (N,), Sum("j", FIRST, Mul(Read("x", (J,)), Read("s", (J,))))),
    ], ["s", "m", "w"])


def test_the_interpreter_counts_each_elements_own_terms(rng):
    x, y = rng.normal(size=N), rng.normal(size=(N, 3))
    out = core.run(program(), {"x": x, "y": y})
    np.testing.assert_allclose(out["s"], np.cumsum(x))
    np.testing.assert_allclose(out["m"], np.maximum.accumulate(y, axis=0))        # no terms at t = 0: the start value
    np.testing.assert_allclose(out["w"], [sum(x[k] * np.cumsum(x)[k] for k in range(t + 1)) for t in range(N)])


def test_printing_normalizing_and_renaming_keep_the_size():
    p = core.normalize(program())
    assert p.text().splitlines()[2:5] == [
        "def s[v0:6] = sum[v1:v0 + 1](x[v1])",
        "def m[v0:6, v1:3] = max[v2:v0](init=y[0, v1], y[v2 + 1, v1])",
        "def w[v0:6] = sum[v1:v0 + 1](x[v1] * s[v1])",
    ]
    renamed = core.subst(p.defs[0].body, {"v0": IVar("row")})
    assert renamed.size == IBin("+", IVar("row"), IConst(1))
    assert core.ints_of(p.defs[0].body) == {1}
    assert core.cost(p) > 0


def test_a_term_that_counts_must_be_in_bounds(rng):
    """Terms past an element's own size are thrown away and may lie anywhere. One that
    counts may not: here t + 2 terms are read from an axis of t + 1 at the last row."""
    over = Program([Input("x", (N,))],
                   [Def("s", ("t",), (N,), Sum("j", IBin("+", T, IConst(2)), Read("x", (J,))))], ["s"])
    with pytest.raises(IndexError):
        core.run(over, {"x": rng.normal(size=N)})
    with pytest.raises(prove.Unsupported, match="may read index 6 of an axis of size 6"):
        prove.claim(over, over)


def pair(candidate_size):
    """y[j] = sum_c x[j, c] * w[c] and out[t] = the sum of the first t + 1 rows of y, against
    one definition with y written in place and its factors the other way round."""
    x, w = Input("x", (N, 3)), Input("w", (3,))
    spec = Program([x, w], [
        Def("y", ("j",), (N,), Sum("c", 3, Mul(Read("x", (J, C)), Read("w", (C,))))),
        Def("out", ("t",), (N,), Sum("j", FIRST, Read("y", (J,)))),
    ], ["out"])
    cand = Program([x, w], [
        Def("out", ("t",), (N,), Sum("j", candidate_size, Sum("c", 3, Mul(Read("w", (C,)), Read("x", (J, C)))))),
    ], ["out"])
    return core.normalize(spec), core.normalize(cand)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_bend_derives_the_claim_for_the_same_number_of_terms(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, cand = pair(FIRST)
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    # the size is an index expression of the kernel: the row variable plus an opaque size
    assert "K.Sum{K.IAdd{K.IVar{0n}, K.ISize{0n}}" in result.claim


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_one_term_short_is_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, cand = pair(T)
    assert not prove.check(spec, cand).ok


# -- the same from CUDA: a loop whose bound the thread sets ------------------------------------

from lemma import clang, kernels          # noqa: E402

needs_clang = pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang")

PREFIX = """// lemma: shape y 6
// lemma: launch rows grid 1 block 6
// lemma: launch prefix grid 1 block 6
__global__ void rows(float* y, const float* x, const float* w) {
    int t = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 3; c++) s += w[c] * x[t * 3 + c];
    y[t] = s;
}
__global__ void prefix(float* total, float* top, const float* y) {
    int t = threadIdx.x;
    float acc = 0.0f;
    for (int j = 0; j < t + 1; j++) acc += y[j];
    total[t] = acc;
    float m = y[0];
    for (int j = 0; j < t; j++) m = fmaxf(m, y[j + 1]);
    top[t] = m;
}
"""


def running_spec():
    x, w = Input("x", (N, 3)), Input("w", (3,))
    return core.normalize(Program([x, w], [
        Def("y", ("j",), (N,), Sum("c", 3, Mul(Read("x", (J, C)), Read("w", (C,))))),
        Def("total", ("t",), (N,), Sum("j", FIRST, Read("y", (J,)))),
        Def("top", ("t",), (N,), Max("j", T, Read("y", (IBin("+", J, IConst(1)),)), Read("y", (IConst(0),)))),
    ], ["total", "top"]))


@needs_clang
def test_a_loop_up_to_the_threads_own_bound_is_a_sum_of_that_many_terms(rng):
    spec = running_spec()
    cand, plan = kernels.lift(PREFIX, spec)
    assert [core.print_def(d) for d in cand.defs][1:] == [
        "def total[v0:6] = sum[v1:v0 + 1](y[v1])",
        "def top[v0:6] = max[v1:v0](init=y[0], y[v1 + 1])",          # thread 0 runs no iteration and keeps y[0]
    ]
    data = {"x": rng.normal(size=(N, 3)), "w": rng.normal(size=3)}
    want, got = core.run(spec, data), core.run(cand, data)
    for name in spec.outputs:
        np.testing.assert_allclose(got[name], want[name])
    # `j <= t` is the same loop
    assert kernels.lift(PREFIX.replace("j < t + 1", "j <= t"), spec)[0] == cand


@needs_clang
@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_the_loop_from_cuda_derives_its_claim_and_one_term_short_does_not(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = running_spec()
    good = prove.check(spec, kernels.lift(PREFIX, spec)[0])
    assert good.ok and good.claim, good.reason
    short = kernels.lift(PREFIX.replace("j < t + 1", "j < t"), spec)[0]
    assert not prove.check(spec, short).ok


@needs_clang
def test_a_loop_from_one_after_an_accumulator_that_starts_at_the_first_term(rng):
    """`m = y[0]; for (j = 1; j <= t; j++) m = fmaxf(m, y[j]);` is how a maximum is usually
    written. It has t terms, the first of them y[1]."""
    spec = running_spec()
    natural = PREFIX.replace("for (int j = 0; j < t; j++) m = fmaxf(m, y[j + 1]);",
                             "for (int j = 1; j <= t; j++) m = fmaxf(m, y[j]);")
    assert natural != PREFIX and kernels.lift(natural, spec)[0] == kernels.lift(PREFIX, spec)[0]
    # a sum from 1 leaves the first row out
    tail = kernels.lift(PREFIX.replace("int j = 0; j < t + 1", "int j = 1; j < t + 1"), spec)[0]
    assert core.print_def(tail.get("total")) == "def total[v0:6] = sum[v1:v0](y[v1 + 1])"
    data = {"x": rng.normal(size=(N, 3)), "w": rng.normal(size=3)}
    y = data["x"] @ data["w"]
    np.testing.assert_allclose(core.run(tail, data)["total"], np.cumsum(y) - y[0])


@needs_clang
def test_short_loops_are_read_as_c_runs_them(rng):
    """With two rows the loop for the maximum runs once, for the second row only, and with
    one row it runs for no thread. C runs both, so both are read: the first as a maximum of
    one term or none, the second as nothing at all."""
    two = PREFIX.replace("shape y 6", "shape y 2").replace("block 6", "block 2")
    x, w = Input("x", (2, 3)), Input("w", (3,))
    spec = core.normalize(Program([x, w], [
        Def("y", ("j",), (2,), Sum("c", 3, Mul(Read("x", (J, C)), Read("w", (C,))))),
        Def("total", ("t",), (2,), Sum("j", FIRST, Read("y", (J,)))),
        Def("top", ("t",), (2,), Max("j", T, Read("y", (IConst(1),)), Read("y", (IConst(0),)))),
    ], ["total", "top"]))
    cand, _ = kernels.lift(two, spec)
    assert core.print_def(cand.get("top")) == "def top[v0:2] = max[v1:v0](init=y[0], y[1])"
    data = {"x": rng.normal(size=(2, 3)), "w": rng.normal(size=3)}
    y = data["x"] @ data["w"]
    np.testing.assert_allclose(core.run(cand, data)["top"], [y[0], max(y[0], y[1])])
    np.testing.assert_allclose(core.run(cand, data)["total"], [y[0], y[0] + y[1]])
    # one row: `for (int j = 0; j < t; j++)` has no iteration, and the maximum is y[0]
    one = PREFIX.replace("shape y 6", "shape y 1").replace("block 6", "block 1")
    spec1 = core.normalize(Program([Input("x", (1, 3)), Input("w", (3,))], [
        Def("y", ("j",), (1,), Sum("c", 3, Mul(Read("x", (J, C)), Read("w", (C,))))),
        Def("total", ("t",), (1,), Read("y", (IConst(0),))),
        Def("top", ("t",), (1,), Read("y", (IConst(0),))),
    ], ["total", "top"]))
    cand1, _ = kernels.lift(one, spec1)
    assert core.print_def(cand1.get("top")) == "def top[v0:1] = y[0]"
    data = {"x": rng.normal(size=(1, 3)), "w": rng.normal(size=3)}
    np.testing.assert_allclose(core.run(cand1, data)["total"], core.run(spec1, data)["total"])


@needs_clang
@pytest.mark.parametrize(("change", "why"), [
    (("j < t + 1", "j < t + 2"), "index may reach 6"),                       # the last thread would read past y
    (("j < t + 1; j++", "j < t + 1; j += 2"), "from a constant in steps of 1"),
    # C runs no iteration where the bound is below the start, and a sum has no negative length
    (("int j = 0; j < t; j++", "int j = 1; j < t; j++"), "which may be below 1"),
])
def test_loops_with_a_varying_bound_that_are_refused(change, why):
    with pytest.raises(clang.Reject, match=why):
        kernels.lift(PREFIX.replace(*change), running_spec())
