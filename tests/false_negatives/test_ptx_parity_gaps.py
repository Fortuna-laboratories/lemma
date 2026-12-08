"""Prover false negatives that the CUDA PTX parity work found, each closed by a derivation
that Bend checks, and each paired with a wrong identity that Bend still refuses.

Every positive must derive the claim (`Result.claim`) under LEMMA_STRICT=1: the flat gate
with no translated route. The wrong twin differs from its positive only in the defect.
"""
import pytest

from lemma import prove
from lemma.core import (Add, Const, Def, Fn, IBin, IConst, Input, IVar, Max, Mul, Neg, ONE, Program, Read,
                        Sum)

from conftest import HAVE_BEND

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")

i, r, j = IVar("i"), IVar("r"), IVar("j")


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")


def derives(spec, cand) -> bool:
    res = prove.check(spec, cand, timeout=300)
    return bool(res.ok and res.claim is not None)


def flat(body, inputs="xyabs", n=4, var="i"):
    return Program([Input(name, (n,)) for name in inputs], [Def("ret", (var,), (n,), body)], ["ret"])


def pair(left, right, **kw):
    return flat(left, **kw), flat(right, **kw)


x, y, a, b, s = (Read(name, (i,)) for name in "xyabs")


def no(c):
    return Add(ONE, Neg(c))


def step(e):
    return Fn("step", e)


def fmax(u, v):
    """fmaxf(u, v) as the PTX reader writes max.f32: the one-term max with u as its start."""
    return Max("k", 1, v, u)


# -- double complement and affine expansion (algebra: neg_neg, neg_add) -------------------

C = step(Add(y, Neg(x)))        # y > x as a 0/1 real


@pytest.mark.parametrize("left, right", [
    (b, no(no(b))),                                                             # b = 1 - (1 - b)
    (Mul(s, b), Mul(no(no(s)), b)),                                             # s b = (1 - (1 - s)) b
    (Mul(no(s), Add(b, Neg(a))), Add(Add(Add(b, Neg(a)), Neg(Mul(s, b))), Mul(s, a))),
    (Mul(no(C), Add(b, Neg(a))), Add(Add(Add(b, Neg(a)), Neg(Mul(C, b))), Mul(C, a))),
    # where(x >= y, a, b) with its mask written from `>` alone, against where(y > x, b, a)
    (Add(Mul(no(C), a), Mul(no(no(C)), b)), Add(Mul(C, b), Mul(no(C), a))),
], ids=["double-complement", "scaled-double-complement", "affine", "affine-step", "select-ge"])
def test_negation_identities_derive(left, right):
    assert derives(*pair(left, right))


EQ = Mul(no(step(Add(x, Neg(y)))), no(C))       # x == y: neither x > y nor y > x


def test_select_ne_derives():
    # where(x != y, a, b) as the spec writes it, against the reader's a + [x == y] (b - a)
    spec = Add(Mul(no(EQ), a), Mul(no(no(EQ)), b))
    assert derives(*pair(spec, Add(a, Mul(EQ, Add(b, Neg(a))))))
    assert not derives(*pair(spec, Add(b, Mul(EQ, Add(a, Neg(b))))))          # arms swapped


@pytest.mark.parametrize("left, right", [
    (b, no(no(a))),
    (Mul(no(s), Add(b, Neg(a))), Add(Add(Add(b, Neg(a)), Neg(Mul(s, b))), Neg(Mul(s, a)))),
    (Add(Mul(no(C), a), Mul(no(no(C)), b)), Add(Mul(C, a), Mul(no(C), b))),        # arms swapped
], ids=["other-operand", "affine-sign", "select-ge-swapped"])
def test_wrong_negation_identities_are_refused(left, right):
    assert not derives(*pair(left, right))


# -- the reciprocal of a power of two (no KeyError; derived from cm_) ---------------------

def test_an_unfolded_reciprocal_states_and_derives():
    half = Fn("recip", Const(2.0))
    assert derives(*pair(Mul(half, x), Mul(x, half)))           # used to raise KeyError: 0.5
    assert derives(*pair(Add(Mul(x, half), y), Add(y, Mul(half, x))))


def test_a_reciprocal_meets_its_constant():
    assert derives(*pair(Mul(Fn("recip", Const(2.0)), x), Mul(Const(0.5), x)))
    assert derives(*pair(Add(Mul(x, Fn("recip", Const(8.0))), y), Add(y, Mul(Const(0.125), x))))


def test_a_reciprocal_is_not_another_constant():
    assert not derives(*pair(Mul(Fn("recip", Const(2.0)), x), Mul(Const(0.25), x)))
    # float32(1/3) is not 1/3: a folded f32 reciprocal is a different real
    assert not derives(*pair(Mul(Fn("recip", Const(3.0)), x), Mul(Const(0.33333334), x)))


# -- several claims with equal bodies in one program -------------------------------------

def _two(spec_bodies, cand_bodies, shape=(), var=()):
    inputs = [Input("x", (4,)), Input("y", (4,))]
    names = ["a", "b"]

    def program(bodies):
        return Program(inputs, [Def(n, var, shape, e) for n, e in zip(names, bodies)], names)
    return program(spec_bodies), program(cand_bodies)


def test_closed_claims_with_equal_bodies_derive():
    x1 = Read("x", (IConst(1),))
    assert derives(*_two([x1, x1], [Add(x1, Const(0.0)), Add(x1, Const(0.0))]))
    xi = Read("x", (i,))
    assert derives(*_two([xi, xi], [Add(Const(0.0), xi), Add(Const(0.0), xi)], shape=(4,), var=("i",)))


def test_equal_bodies_do_not_hide_a_wrong_claim():
    x1, x2 = Read("x", (IConst(1),)), Read("x", (IConst(2),))
    assert not derives(*_two([x1, x2], [Add(x1, Const(0.0)), Add(x1, Const(0.0))]))


def test_a_recomputed_claimed_tensor_still_folds():
    xi = Read("x", (i,))
    inputs = [Input("x", (4,))]
    spec = Program(inputs, [Def("a", ("i",), (4,), Add(xi, ONE)),
                            Def("b", ("i",), (4,), Mul(Read("a", (i,)), Const(2.0)))], ["a", "b"])
    cand = Program(inputs, [Def("a", ("i",), (4,), Add(xi, ONE)),
                            Def("b", ("i",), (4,), Mul(Add(xi, ONE), Const(2.0)))], ["a", "b"])
    assert derives(spec, cand)


# -- reductions over a few terms, written out (unroll) -----------------------------------

X44 = [Input("x", (4, 4))]


def xr(k):
    return Read("x", (r, IConst(k)))


def rows(body, inputs=X44):
    return Program(inputs, [Def("y", ("r",), (4,), body)], ["y"])


ROW_MAX = rows(Max("j", 3, Read("x", (r, IBin("+", j, IConst(1)))), xr(0)))


def test_an_unrolled_row_maximum_derives():
    assert derives(ROW_MAX, rows(fmax(fmax(fmax(xr(0), xr(1)), xr(2)), xr(3))))


def test_an_unrolled_row_maximum_with_the_first_term_folded_derives():
    # nvcc folds fmaxf(x0, x0) to x0: max(x, x) = x + relu(0) = x (relu_step)
    spec = rows(Max("j", 4, Read("x", (r, j)), xr(0)))
    assert derives(spec, rows(fmax(fmax(fmax(xr(0), xr(1)), xr(2)), xr(3))))
    assert derives(spec, rows(fmax(fmax(fmax(fmax(xr(0), xr(0)), xr(1)), xr(2)), xr(3))))


def test_a_wrong_unrolled_row_maximum_is_refused():
    assert not derives(ROW_MAX, rows(fmax(fmax(xr(0), xr(1)), xr(2))))                      # a term short
    assert not derives(ROW_MAX, rows(fmax(fmax(fmax(xr(0), xr(1)), xr(1)), xr(3))))          # a term repeated


def test_max_of_a_value_with_itself():
    xi = Read("x", (i,))
    assert derives(*pair(fmax(xi, xi), xi))
    assert not derives(*pair(fmax(xi, xi), Mul(xi, Const(0.0))))


def test_swapped_maximum_operands_stay_refused():
    # Not derivable from AXIOMS: with step = 0 every axiom holds and max(u, v) = v.
    # Commutativity of max needs a new trusted law, which this change does not add.
    xi, zi = Read("x", (i,)), Read("z", (i,))
    assert not derives(*pair(fmax(xi, zi), fmax(zi, xi), inputs="xz", n=8))


XZ = [Input("x", (4, 4)), Input("z", (4,))]
TIMES3 = [Mul(xr(k), Const(3.0)) for k in range(4)]
SUM4 = Sum("j", 4, Mul(Read("x", (r, j)), Const(3.0)))


def test_an_unrolled_sum_as_the_start_of_a_maximum_derives():
    z = Read("z", (r,))
    unrolled = Add(Add(Add(TIMES3[0], TIMES3[1]), TIMES3[2]), TIMES3[3])
    assert derives(rows(fmax(SUM4, z), XZ), rows(fmax(unrolled, z), XZ))
    short = Add(Add(TIMES3[0], TIMES3[1]), TIMES3[2])
    assert not derives(rows(fmax(SUM4, z), XZ), rows(fmax(short, z), XZ))


def test_a_nested_unrolled_sum_derives():
    # tests/cuda/929418c2a15ccdf5.cu, launch 1: nvcc's written-out sum of sums, with its zeros
    A = [Input("a", (3, 4))]

    def at(p, q):
        return Read("a", (IConst(p), IConst(q)))

    def row(p, cols=(0, 1, 2, 3)):
        return Add(Add(Add(Add(at(p, cols[0]), Const(0.0)), at(p, cols[1])), at(p, cols[2])), at(p, cols[3]))

    spec = Program(A, [Def("y", (), (), Sum("v0", 3, Sum("v1", 4, Read("a", (IVar("v0"), IVar("v1"))))))], ["y"])
    cand = Program(A, [Def("y", (), (), Add(Add(Add(row(0), Const(0.0)), row(1)), row(2)))], ["y"])
    assert derives(spec, cand)
    wrong = Program(A, [Def("y", (), (), Add(Add(Add(row(0), Const(0.0)), row(1)), row(2, (0, 1, 1, 3))))], ["y"])
    assert not derives(spec, wrong)


def test_a_sliding_window_sum_gathers():
    XS = [Input("x", (9, 12))]
    v0 = IVar("v0")

    def term(k):
        return Read("x", (IConst(8), v0 if k == 0 else IBin("+", v0, IConst(k))))

    spec = Program(XS, [Def("y", ("v0",), (10,), Sum("j", 3, Read("x", (IConst(8), IBin("+", v0, j)))))], ["y"])

    def cand(*ks):
        return Program(XS, [Def("y", ("v0",), (10,), Add(Add(term(ks[0]), term(ks[1])), term(ks[2])))], ["y"])
    assert derives(spec, cand(0, 1, 2))
    assert derives(spec, cand(2, 0, 1))
    assert not derives(spec, cand(0, 1, 1))


# -- a quotient of a quotient (qq_a_b) ---------------------------------------------------

def _qk(digit):
    """tests/cuda/6a2484b3b4933889.cu: q[t // 15, t // 5 % 3, k] k[t // 15, t % 5, k] summed
    over k, the spec taking the first digit as t // 5 // 3."""
    t = IVar("t")
    first = IBin("//", IBin("//", t, IConst(5)), IConst(3))
    mine = {"spec": first, "cand": IBin("//", t, IConst(15)), "wrong": IBin("%", t, IConst(2))}[digit]
    middle, last = IBin("%", IBin("//", t, IConst(5)), IConst(3)), IBin("%", t, IConst(5))
    inputs = [Input("q", (2, 3, 4)), Input("k", (2, 5, 4))]

    def term(kk):
        return Mul(Read("q", (mine, middle, kk)), Read("k", (mine, last, kk)))

    if digit == "spec":
        body = Sum("v", 4, term(IVar("v")))
    else:
        body = Add(term(IConst(3)), Add(term(IConst(2)), Add(term(IConst(1)), Add(term(IConst(0)), Const(0.0)))))
    return Program(inputs, [Def("s", ("t",), (30,), body)], ["s"])


def test_a_quotient_of_a_quotient_and_an_unrolled_sum_derive():
    assert derives(_qk("spec"), _qk("cand"))


def test_a_wrong_quotient_is_refused():
    assert not derives(_qk("spec"), _qk("wrong"))


def test_a_nested_weighted_window_gathers():
    # a 3 x 3 stencil written out, as nvcc unrolls it: sum over i, j < 3 of w[i, j] x[r + i, u + j]
    XW = [Input("x", (6, 6)), Input("w", (3, 3))]
    rr, u = IVar("r"), IVar("u")

    def off(v, k):
        return v if k == 0 else IBin("+", v, IConst(k))

    def term(p, q, wq=None):
        return Mul(Read("w", (IConst(p), IConst(q if wq is None else wq))), Read("x", (off(rr, p), off(u, q))))

    spec = Program(XW, [Def("y", ("r", "u"), (4, 4), Sum("i", 3, Sum("j", 3, Mul(
        Read("w", (IVar("i"), IVar("j"))), Read("x", (IBin("+", rr, IVar("i")), IBin("+", u, IVar("j"))))))))], ["y"])

    def cand(wrong=False):
        body = Const(0.0)
        for p in range(3):
            for q in range(3):
                body = Add(body, term(p, q, wq=(2 - q) if wrong and p == 1 else None))
        return Program(XW, [Def("y", ("r", "u"), (4, 4), body)], ["y"])
    assert derives(spec, cand())
    assert not derives(spec, cand(wrong=True))           # the middle row of weights reversed
