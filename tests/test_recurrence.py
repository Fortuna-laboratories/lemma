"""Recurrences in the flat IR: a tensor whose row t + 1 is a step over its row t.

`core.Scan(base, step)` is the whole body of such a definition, and `core.Prev(idx)` reads,
in the step, the row before. A value carried through a loop of n iterations is one with
n + 1 rows: row t is what it held on entry to iteration t. These tests pin what the
interpreter computes, what the claim says (`K.Rec`), and that a claim about every row is
derived by induction: a running sum against a sum of the first t + 1 terms.
"""
import numpy as np
import pytest

from lemma import core, prove, recur
from lemma.core import Add, Const, Def, IBin, IConst, IVar, Input, Mul, Prev, Program, Read, Scan, Sum

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
T, C, J = IVar("t"), IVar("c"), IVar("j")
N, K = 6, 3


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")          # an accept must derive its claim


def smooth(n=N, k=K, half=0.5):
    """state = half * state + row, for every row of x; out holds the state after each row."""
    x, state = Input("x", (n, k)), Input("state", (k,))
    X = Read("x", (T, C))
    carried = Def("P", ("t", "c"), (n + 1, k), Scan(Read("state", (C,)), Add(Mul(Const(half), Prev((C,))), X)))
    out = Def("out", ("t", "c"), (n, k), Add(Mul(Const(half), Read("P", (T, C))), X))
    return Program([x, state], [carried, out], ["out"])


def running_sum(base=Const(0.0), step=None, out=None, rows=N + 1):
    """(spec, candidate): the sum of the first t + 1 terms of x, and a carried total."""
    x = Input("x", (N,))
    X = Read("x", (T,))
    spec = Program([x], [Def("y", ("t",), (N,), Sum("j", IBin("+", T, IConst(1)), Read("x", (J,))))], ["y"])
    cand = Program([x], [Def("P", ("t",), (rows,), Scan(base, step or Add(Prev(()), X))),
                         Def("y", ("t",), (N,), out or Add(Read("P", (T,)), X))], ["y"])
    return spec, cand


# -- the interpreter ------------------------------------------------------------------------------

def test_the_interpreter_runs_a_recurrence_row_by_row(rng):
    p = smooth()
    x, state = rng.normal(size=(N, K)), rng.normal(size=(K,))
    got = core.run(p, {"x": x, "state": state})
    s, want = state.copy(), []
    for t in range(N):
        s = 0.5 * s + x[t]
        want.append(s.copy())
    np.testing.assert_allclose(got["out"], np.array(want), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got["P"][0], state, rtol=1e-6)        # row 0: what it held before the loop
    np.testing.assert_allclose(got["P"][N], s, rtol=1e-5, atol=1e-6)  # row n: what it held after it
    assert got["P"].shape == (N + 1, K)


def test_a_step_reads_at_the_row_before(rng):
    spec, cand = running_sum()
    x = rng.normal(size=(N,))
    rows = core.run(cand, {"x": x})["P"]
    np.testing.assert_allclose(rows, np.concatenate([[0.0], np.cumsum(x)]), rtol=1e-5, atol=1e-6)


def test_a_recurrence_prints_and_survives_normalizing():
    p = smooth()
    text = p.text()
    assert "def P[v0:7, v1:3] = recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in text
    assert core.normalize(p).text() == text
    assert core.live(p).text() == text
    # one row from the base, six from the step, three elements each; and the output
    assert core.cost(p) == 3 * 1 + 6 * 3 * 4 + 6 * 3 * 4
    assert recur.has(p) and not recur.has(running_sum()[0])


def test_a_recurrence_of_two_rows_has_its_row_variable_at_zero_in_the_step():
    x = Input("x", (1, K))
    p = Program([x], [Def("P", ("t", "c"), (2, K), Scan(Const(0.0), Add(Prev((C,)), Read("x", (T, C)))))], ["P"])
    assert "row v0 + 1: prev[v1] + x[0, v1]" in core.normalize(p).text()


# -- what the kernel is told ----------------------------------------------------------------------

def refused(p, why):
    with pytest.raises(prove.Unsupported, match=why):
        prove._wellformed(p, "candidate")


def test_what_is_not_a_recurrence_the_kernel_knows_is_refused():
    x = Input("x", (N,))
    X = Read("x", (T,))
    scan = Scan(Const(0.0), Add(Prev(()), X))
    prove._wellformed(Program([x], [Def("P", ("t",), (N + 1,), scan)], ["P"]), "candidate")
    # the step is read for every row but the last: with n + 2 rows it would read x[n]
    refused(Program([x], [Def("P", ("t",), (N + 2,), scan)], ["P"]), "may read index 6")
    refused(Program([x], [Def("P", ("t",), (N,), Add(Prev(()), X))], ["P"]), "prev is read outside the step")
    refused(Program([x], [Def("P", ("t",), (N + 1,), Scan(Prev(()), X))], ["P"]), "prev is read outside the step")
    refused(Program([x], [Def("P", ("t",), (N + 1,), Add(scan, X))], ["P"]), "Scan has no meaning")
    refused(Program([x], [Def("P", ("t",), (N + 1,), Scan(Const(0.0), Add(Prev((T,)), X)))], ["P"]),
            "prev has 0 axes, read with 1")
    refused(Program([x], [Def("P", (), (), Scan(Const(0.0), Const(1.0)))], ["P"]), "without a first row")
    wide = Program([Input("x", (N, K))],
                   [Def("P", ("t", "c"), (N + 1, K), Scan(Const(0.0), Prev((IBin("+", C, IConst(1)),))))], ["P"])
    refused(wide, r"prev\[v?c? ?\+? ?1?.*may read index 3")


def test_the_claim_states_a_recurrence_as_the_kernel_reads_it():
    spec, cand = running_sum()
    claim = prove.claim(spec, cand).text
    # the candidate's recurrence: base 0, and a step that adds x at the row before to the row before
    assert ("K.Rec{K.Const{0n}, K.Add{K.Local{0n, K.INil{}}, K.Input{0n, K.ICons{K.IVar{0n}, K.INil{}}}},"
            in claim)
    # the output above it reads the recurrence one place below, as any definition
    assert "K.Def{K.Add{K.Local{0n, K.ICons{K.IVar{0n}, K.INil{}}}, K.Input{0n, K.ICons{K.IVar{0n}, K.INil{}}}}," in claim
    assert "for ~lit_1: {n(0n) == 1n : Nat}" in claim                   # the value of each small literal
    assert "for +in_v0: {Nat.is_lt(v0, " in claim


def test_in_a_step_a_definition_below_is_one_place_further():
    """Place 0 of a step is the row before; the definitions below start at place 1."""
    x = Input("x", (N,))
    X = Read("x", (T,))
    sq = Def("sq", ("t",), (N,), Mul(X, X))
    carried = Def("P", ("t",), (N + 1,), Scan(Read("sq", (IConst(0),)), Add(Prev(()), Read("sq", (T,)))))
    p = Program([x], [sq, carried], ["P"])
    claim = prove.claim(p, p).text
    assert ("K.Rec{K.Local{0n, K.ICons{K.IZero{}, K.INil{}}}, "
            "K.Add{K.Local{0n, K.INil{}}, K.Local{1n, K.ICons{K.IVar{0n}, K.INil{}}}}," in claim)


# -- induction ------------------------------------------------------------------------------------

RIGHT = {
    "the carried total, stored after the update": {},
    "the term added first": dict(step=Add(Read("x", (T,)), Prev(()))),
    "the output reads the next row": dict(out=Read("P", (IBin("+", T, IConst(1)),))),
}
WRONG = {
    "it starts from one": dict(base=Const(1.0)),
    "it adds the term twice": dict(step=Add(Prev(()), Add(Read("x", (T,)), Read("x", (T,))))),
    "the total is stored before the update": dict(out=Read("P", (T,))),
    "the step forgets the row before": dict(step=Read("x", (T,))),
    "the step halves the row before": dict(step=Add(Mul(Const(0.5), Prev(())), Read("x", (T,)))),
}


@needs_bend
@pytest.mark.parametrize("what", RIGHT)
def test_a_running_sum_is_the_sum_of_the_first_terms_at_every_row(what, rng, strict):
    spec, cand = running_sum(**RIGHT[what])
    x = rng.normal(size=(N,))
    np.testing.assert_allclose(core.run(cand, {"x": x})["y"], core.run(spec, {"x": x})["y"], rtol=1e-5, atol=1e-6)
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason
    assert "K.Rec{" in r.claim
    # the obligations: the closed form satisfies the recurrence's two equations, and the output
    assert r.laws == ["recC_P_base", "recC_P_step", "eq_y"]


@needs_bend
@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_running_sum_is_refused(what, rng, strict):
    spec, cand = running_sum(**WRONG[what])
    x = rng.normal(size=(N,))
    assert not np.allclose(core.run(cand, {"x": x})["y"], core.run(spec, {"x": x})["y"], atol=1e-4)
    r = prove.check(spec, cand)
    assert not r.ok and r.claim is None


@needs_bend
def test_the_induction_is_bends_to_check(monkeypatch, strict):
    """The obligations of a right candidate do not carry a wrong one: a derivation that
    asserts the claim outright is refused, whatever the laws say."""
    from lemma import glue
    spec, cand = running_sum()
    good = prove.check(spec, cand)
    assert good.ok
    _, wrong = running_sum(base=Const(1.0))
    assert not prove.check(spec, wrong, good.certificate).ok
    hyps = [a for a, _ in prove.PRE + prove.claim(spec, wrong).hyps]
    forged = ("import Base\nimport ./Kernel.bend as K\nimport ./LAWS.bend as L\nimport ./PROOF.bend as Pf\n"
              f"import ./CLAIM.bend as C\n\ndef C.same0({', '.join(hyps + ['v0', 'in_v0'])}):\n  {{==}}\n")
    monkeypatch.setattr(glue, "flat", lambda *a, **k: forged)
    assert not prove.check(spec, wrong, good.certificate).ok


# -- two recurrences in lockstep ------------------------------------------------------------------

def filtered(cbase=None, cstep=None, name="P"):
    """(spec, candidate): the running filter of `smooth`, and the same with its operands the
    other way round, under the name `name`."""
    spec = smooth()
    X, half = Read("x", (T, C)), Const(0.5)
    cand = Program(list(spec.inputs),
                   [Def(name, ("t", "c"), (N + 1, K), Scan(cbase or Read("state", (C,)),
                                                           cstep or Add(X, Mul(Prev((C,)), half)))),
                    Def("out", ("t", "c"), (N, K), Add(X, Mul(Read(name, (T, C)), half)))], ["out"])
    return spec, cand


@needs_bend
@pytest.mark.parametrize("name", ["P", "s"])
def test_two_recurrences_that_step_alike_agree_at_every_row(name, rng, strict):
    """Neither has a closed form. The candidate's is taken to follow the spec's row for row,
    whatever it is called: equal bases, and equal steps over the same row before."""
    spec, cand = filtered(name=name)
    inputs = {"x": rng.normal(size=(N, K)), "state": rng.normal(size=(K,))}
    np.testing.assert_allclose(core.run(cand, inputs)["out"], core.run(spec, inputs)["out"], rtol=1e-5, atol=1e-6)
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason
    assert r.laws == ["eq_P_base", "eq_P_step", "eq_out"]
    assert r.claim == prove.claim(spec, cand).text          # the claim is of the two programs as they are
    assert r.claim.count("K.Rec{") == 2


@needs_bend
@pytest.mark.parametrize("what, wrong", [
    ("it starts from zero", dict(cbase=Const(0.0))),
    ("it keeps a quarter of the row before", dict(cstep=Add(Read("x", (T, C)), Mul(Prev((C,)), Const(0.25))))),
    ("it keeps all of the row before", dict(cstep=Add(Read("x", (T, C)), Prev((C,))))),
    ("it reads the row before of another channel",
     dict(cstep=Add(Read("x", (T, C)), Mul(Prev((IBin("%", IBin("+", C, IConst(1)), IConst(K)),)), Const(0.5))))),
])
def test_a_recurrence_that_steps_otherwise_is_refused(what, wrong, rng, strict):
    spec, cand = filtered(**wrong)
    inputs = {"x": rng.normal(size=(N, K)), "state": rng.normal(size=(K,))}
    assert not np.allclose(core.run(cand, inputs)["out"], core.run(spec, inputs)["out"], atol=1e-4)
    r = prove.check(spec, cand)
    assert not r.ok and r.claim is None


def test_alignment_is_bounded_on_a_large_identical_expression():
    """Trying both operand orders on every addition is exponential without a budget."""
    import time
    x = Input("x", (256,), "real")
    body = Read("x", (IConst(0),))
    for i in range(1, 256):
        body = Add(body, Read("x", (IConst(i),)))
    p = Program([x], [Def("ret", (), (1,), body)], ["ret"])
    start = time.perf_counter()
    assert recur.align(p, p, budget=2_000) == {}
    assert time.perf_counter() - start < 1.0


def test_blocks_of_a_sum_are_found_inside_a_step_and_never_of_length_zero():
    """Found by an outside review: `dm_b` was not stated for a sum taken in blocks inside a
    recurrence's step, and a sum of no terms read at `c * 0 + r` made the claim crash."""
    from lemma.core import IBin, IConst, Scan, Sum
    at = (IBin("+", IBin("*", IVar("c"), IConst(2)), IVar("r")),)
    step = Program([Input("x", (8,))], [Def("s", ("t", "c"), (3, 4), Scan(core.Const(0.0), Sum("r", 2, Read("x", at))))], ["s"])
    assert prove._block_lengths(step) == {2}
    none = (IBin("+", IBin("*", IVar("c"), IConst(0)), IVar("r")),)
    empty = Program([Input("x", (8,))], [Def("a", ("c",), (1,), Sum("r", 0, Read("x", none)))], ["a"])
    assert prove._block_lengths(empty) == set()
