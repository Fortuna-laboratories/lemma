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


# -- a sum of no terms (a loop's entry claim: the running sum before its first trip) ------

def test_an_empty_sum_is_its_start():
    # tests/cuda/76ca647b1d3ba206.cu, entry_r78: step(sc) + sum[v:0](...) against step(sc)
    assert derives(*pair(Add(step(s), Sum("j", 0, Mul(y, a))), step(s)))
    assert derives(*pair(Sum("j", 0, Mul(y, a), x), x))                       # with a start


def test_a_one_term_sum_is_not_its_start():
    assert not derives(*pair(Add(step(s), Sum("j", 1, Mul(y, a))), step(s)))
    assert not derives(*pair(Sum("j", 0, Mul(y, a), x), y))


# -- a select decided by a bound (Lem.lt_ne) ---------------------------------------------

def _sel(i_, j_, n=2):
    from lemma.core import Select
    return Select(i_, j_, Mul(a, Const(-0.25)), Fn("recip", b))


def test_a_select_on_an_index_at_its_bound_takes_its_other_arm():
    # tests/cuda/76ca647b1d3ba206.cu, store_1: select(v0 == 2, -0.25, 1 / b[v0]), v0 below 2
    assert derives(*pair(_sel(i, IConst(2)), Fn("recip", b), n=2))
    assert derives(*pair(_sel(IConst(2), i), Fn("recip", b), n=2))           # the bound on the left


def test_a_select_the_bound_does_not_decide_is_refused():
    assert not derives(*pair(_sel(i, IConst(1)), Fn("recip", b), n=2))      # i may be 1
    assert not derives(*pair(_sel(i, IConst(2)), Mul(a, Const(-0.25)), n=2))  # the arm not taken


# -- a digit of a digit (Lem.mod_quot_digit, Lem.mod_rem_digit) ---------------------------

def _digits(middle, last):
    """tests/cuda/d0319c2411d9f165.cu, launch t0: out[v] = a[v / 12, v % 12 / 4, v % 12 % 4]."""
    v = IVar("v")
    A = [Input("a", (2, 3, 4))]

    def prog(mid, lst):
        return Program(A, [Def("out", ("v",), (24,), Read("a", (IBin("//", v, IConst(12)), mid(v), lst(v))))],
                       ["out"])
    spec = prog(lambda v: IBin("//", IBin("%", v, IConst(12)), IConst(4)),
                lambda v: IBin("%", IBin("%", v, IConst(12)), IConst(4)))
    return spec, prog(middle, last)


def _quot(d, m):
    return lambda v: IBin("%", IBin("//", v, IConst(d)), IConst(m))


def _rem(m):
    return lambda v: IBin("%", v, IConst(m))


def test_a_digit_of_a_digit_derives():
    assert derives(*_digits(_quot(4, 3), _rem(4)))
    spec, cand = _digits(_quot(4, 3), _rem(4))
    assert derives(cand, spec)                                                # the other way round


def test_a_wrong_digit_is_refused():
    assert not derives(*_digits(_rem(3), _rem(4)))                            # v % 3, not v / 4 % 3
    assert not derives(*_digits(_quot(4, 3), _quot(4, 4)))                    # v / 4 % 4, not v % 4


# -- a running maximum, one max.f32 at a time (unchained) ---------------------------------

def _running_max(*terms):
    """max over j < t + 2 of x[j] from 0, against the reader's one-term maxima on top of the
    maximum over j < t: the step of a loop that adds two terms to a running maximum."""
    t = IVar("t")
    X = [Input("x", (6,))]

    def at(k):
        return t if k == 0 else IBin("+", t, IConst(k))
    spec = Max("j", IBin("+", IBin("+", t, IConst(1)), IConst(1)), Read("x", (IVar("j"),)), Const(0.0))
    cand = Max("j", t, Read("x", (IVar("j"),)), Const(0.0))
    for k in terms:
        cand = Max("k", 1, Read("x", (at(k),)), cand)

    def prog(e):
        return Program(X, [Def("m", ("t",), (4,), e)], ["m"])
    return prog(spec), prog(cand)


def test_a_running_maximum_unchains():
    assert derives(*_running_max(0, 1))


def test_a_wrong_running_maximum_is_refused():
    assert not derives(*_running_max(0, 0))                 # a term repeated
    assert not derives(*_running_max(1))                    # a term short
    assert not derives(*_running_max(1, 0))                 # out of order: max is not commutative here


# -- a sum of two constants (`ca_`, exact) ---------------------------------------------------

def test_twice_a_value_is_its_double():
    # tests/cuda/d0319c2411d9f165.cu, launch ret: nvcc writes x * 2.0f as x + x. `ca_` states
    # c(1.0) + c(1.0) = c(2.0), checked in exact rational arithmetic.
    assert derives(*pair(Mul(x, Const(2.0)), Add(x, x)))
    assert derives(*pair(Add(x, x), Mul(Const(2.0), x)))
    assert derives(*pair(Add(Mul(Const(2.0), x), y), Add(Add(x, y), x)))                   # x + y + x
    assert derives(*pair(x, Add(Mul(x, Const(0.5)), Mul(Const(0.5), x))))                  # 0.5 + 0.5 = 1
    assert derives(*pair(Mul(Const(2.0), x), Add(Mul(x, Const(1.5)), Mul(Const(0.5), x))))
    assert derives(*pair(Mul(Add(x, y), Const(2.0)), Add(Add(x, y), Add(x, y))))


def test_a_wrong_double_is_refused():
    assert not derives(*pair(Mul(x, Const(3.0)), Add(x, x)))                               # no such fact
    assert not derives(*pair(Mul(x, Const(2.0001)), Add(x, x)))
    # the fact 1 + 1 = 2 is stated, but does not apply
    assert not derives(*pair(Mul(x, Const(2.0)), Add(Add(x, x), x)))                       # a term too many
    assert not derives(*pair(Mul(x, Const(2.0)), Add(x, y)))                               # another term
    # 0.1 + 0.2 is not 0.3 in exact arithmetic (as binary32 values, nor as binary64 ones)
    assert not derives(*pair(Mul(Const(0.3), x), Add(Mul(x, Const(0.1)), Mul(Const(0.2), x))))


def test_constant_sums_are_exact():
    from fractions import Fraction
    spec, cand = pair(Mul(Const(0.3), x), Add(Mul(x, Const(0.1)), Add(Mul(Const(0.2), x), Mul(Const(2.0), x))))
    em = prove._Emitter(spec, cand)
    for _, a, b, c in prove.constant_sums(em):
        assert prove.constant_value(a) + prove.constant_value(b) == prove.constant_value(c)
    named = {(prove.constant_value(a), prove.constant_value(b)) for _, a, b, _ in prove.constant_sums(em)}
    assert (Fraction(1), Fraction(1)) in named                                               # 1 + 1 = 2
    assert (Fraction(0.1), Fraction(0.2)) not in named and (Fraction(0.2), Fraction(0.1)) not in named


# -- equal blocks are not a partition into blocks (normal.blocks, no IndexError) -----------

def _row_twice(c):
    """prototypes/ptx_cfg/test_staging.py, after_loop: y[i] = s[(i + 1) % 32] + t[0], t[0] =
    s[0] * c, which nvcc writes s[0] + s[0] at c = 2. Two equal sums among three terms used
    to stop `blocks` with an IndexError."""
    ii = IVar("i")
    X = [Input("x", (32, 64))]

    def row(at, k):
        return Sum(k, 64, Read("x", (at, IVar(k))))
    at = IBin("%", IBin("+", ii, IConst(1)), IConst(32))

    def prog(body):
        return Program(X, [Def("y", ("i",), (32,), body)], ["y"])
    spec = prog(Add(row(at, "k"), Mul(row(IConst(0), "j"), Const(c))))
    return spec, prog(Add(row(at, "k"), Add(row(IConst(0), "j"), row(IConst(0), "j"))))


def test_two_equal_sums_derive_as_twice_the_sum():
    assert derives(*_row_twice(2.0))


def test_two_equal_sums_are_not_three_times_the_sum():
    assert not derives(*_row_twice(3.0))                     # refused, not an IndexError


# -- a long sum, written out in unrolled blocks (sumproof.unrolled, `lit_` to 128) ----------

def _hidden_sum(order=None, units=72, block=8):
    """examples/proposals/codex/mnist_mlp.cu, store_0: the spec sums relu(h_j) * w[j, i] over
    the hidden units j and adds the bias; the kernel's loops are unrolled, so the candidate is
    the bias plus blocks of `block` terms, each written last term first on top of a zero, at
    literal positions. `order` lists the positions the candidate writes, in blocks."""
    ii, k = IVar("i"), IVar("k")
    inputs = [Input("a", (3, units)), Input("w", (units, 4)), Input("b", (4,))]

    def term(j):
        return Mul(Fn("relu", Sum("k", 3, Read("a", (k, j)))), Read("w", (j, ii)))
    bias = Read("b", (ii,))
    spec = Add(Sum("j", units, term(IVar("j"))), bias)
    positions = list(range(units)) if order is None else order
    cand = bias
    for start in range(0, len(positions), block):
        chunk = Const(0.0)
        for p in positions[start:start + block]:
            chunk = Add(term(IConst(p)), chunk)
        cand = Add(cand, chunk)

    def prog(body):
        return Program(inputs, [Def("y", ("i",), (4,), body)], ["y"])
    return prog(spec), prog(cand)


def test_a_long_sum_written_out_in_blocks_derives():
    assert derives(*_hidden_sum())                                        # 72 terms: above SMALL
    assert derives(*_hidden_sum(order=list(range(71, -1, -1))))           # another order


def test_a_wrong_long_written_out_sum_is_refused():
    assert not derives(*_hidden_sum(order=[0] + list(range(1, 72))[:-1] + [1]))   # a term repeated
    assert not derives(*_hidden_sum(order=list(range(71))))                       # a term short


# -- recurrences (`core.Scan`): gated, lif (examples/.lemma/{gated,lif}-*/spec.lm) ---------
#
# The PTX VC states a loop that carries a recurrence's row in a register in terms of the
# spec's recurrence `t1`. What Bend derives today:
#
#   * a candidate whose own recurrence steps as the spec's does (lockstep, `recur.pair`)
#     and whose store is one step over its row: derives (below);
#   * a store that reads `t1` at a row the claim must reach by unrolling the recurrence:
#     `t1[m + 1] == step(t1[m])`, `t1[16 m + 16] == step^16(t1[16 m])`, the entry
#     `t1[0] == h`. The law (`eq_ret`) these become reads `t1` as an opaque tensor, and
#     takes no hypothesis that ties one row of it to the next: no Tier-1 derivation can
#     close it. Unrolling needs the recurrence's base and step equations as hypotheses
#     of the laws that read it (`prove._laws`, trusted), so these stay expected failures.

from lemma.core import IBin, Prev, Scan  # noqa: E402

M, Cr, Rr = IVar("m"), IVar("c"), IVar("r")
ROWS, CHANNELS = 64, 4


def _rec_inputs(kind):
    if kind == "gated":
        return [Input("x", (ROWS, CHANNELS)), Input("a", (ROWS, CHANNELS)), Input("h", (CHANNELS,))]
    return [Input("x", (ROWS, CHANNELS)), Input("v", (CHANNELS,))]


def _rec_step(kind, prev, row, wrong=False):
    """gated: a[row, c] * prev + x[row, c]; lif: 0.9 prev + x[row, c] - step(prev - 1)."""
    x = Read("a" if wrong and kind == "gated" else "x", (row, Cr))
    if kind == "gated":
        return Add(Mul(Read("a", (row, Cr)), prev), x)
    keep = Const(0.8 if wrong else 0.9)
    return Add(Add(Mul(keep, prev), x), Neg(step(Add(prev, Const(-1.0)))))


def _recurrence(kind, name="t1", wrong=False):
    base = Read("h" if kind == "gated" else "v", (Cr,))
    return Def(name, ("r", "c"), (ROWS + 1, CHANNELS), Scan(base, _rec_step(kind, Prev((Cr,)), Rr, wrong)))


def _rows(e, unroll, k):
    return IBin("+", IBin("*", IConst(unroll), e), IConst(k)) if k else IBin("*", IConst(unroll), e)


@pytest.mark.parametrize("kind", ["gated", "lif"])
def test_a_store_one_step_over_a_recurrence_in_lockstep_derives(kind):
    """ret[m] = step(t1[m]) against a candidate that carries its own recurrence s, stepping
    as t1 does, and stores one step over its row m."""
    spec = Program(_rec_inputs(kind), [_recurrence(kind), Def("ret", ("m", "c"), (ROWS, CHANNELS),
                                                              _rec_step(kind, Read("t1", (M, Cr)), M))], ["ret"])
    cand = Program(_rec_inputs(kind), [_recurrence(kind, "s"), Def("ret", ("m", "c"), (ROWS, CHANNELS),
                                                                   _rec_step(kind, Read("s", (M, Cr)), M))], ["ret"])
    assert derives(spec, cand)


@pytest.mark.parametrize("kind", ["gated", "lif"])
def test_a_recurrence_that_steps_otherwise_is_refused(kind):
    spec = Program(_rec_inputs(kind), [_recurrence(kind), Def("ret", ("m", "c"), (ROWS, CHANNELS),
                                                              _rec_step(kind, Read("t1", (M, Cr)), M))], ["ret"])
    cand = Program(_rec_inputs(kind), [_recurrence(kind, "s", wrong=True), Def(
        "ret", ("m", "c"), (ROWS, CHANNELS), _rec_step(kind, Read("s", (M, Cr)), M))], ["ret"])
    assert not derives(spec, cand)


def _unrolled(kind, unroll, k):
    """spec: ret[m] = t1[unroll m + k + 1]; candidate: k + 1 steps over t1[unroll m]."""
    rows = ROWS // unroll
    e = Read("t1", (_rows(M, unroll, 0), Cr))
    for j in range(k + 1):
        e = _rec_step(kind, e, _rows(M, unroll, j))
    spec_body = Read("t1", (_rows(M, unroll, k + 1), Cr))
    return (Program(_rec_inputs(kind), [_recurrence(kind), Def("ret", ("m", "c"), (rows, CHANNELS), spec_body)], ["ret"]),
            Program(_rec_inputs(kind), [_recurrence(kind), Def("ret", ("m", "c"), (rows, CHANNELS), e)], ["ret"]))


@pytest.mark.xfail(strict=True, reason="unrolling a recurrence needs its step equation as a hypothesis "
                                       "of the laws that read it (prove._laws, trusted)")
@pytest.mark.parametrize("kind, unroll, k", [("gated", 1, 0), ("lif", 1, 0), ("gated", 16, 15), ("gated", 16, 5)],
                         ids=["gated-1x", "lif-1x", "gated-16x", "gated-16x-store-5"])
def test_a_recurrence_unrolled_k_steps_derives(kind, unroll, k):
    assert derives(*_unrolled(kind, unroll, k))


# -- a row joined from its digits with the coefficient first (decode's `project`) ---------
# The spec's t24 is t23 split into (head, lane) digits of 64; read back at one row v0, the
# claim's index is v0 % 64 + 64 * (v0 // 64): the quotient times its divisor, written with
# the divisor first. It is v0 (`qr_64`, after `Lem.mul_comm_nat` and `Lem.add_comm`).

def _rows(index, n=128):
    """ret[i, j] = w[index(i), j] + bias[index(i)], as `project` stores one output row."""
    w, bias = Input("w", (n, 4)), Input("bias", (n,))
    jv = IVar("j")
    body = Add(Read("w", (index, jv)), Read("bias", (index,)))
    return Program([w, bias], [Def("ret", ("i", "j"), (n, 4), body)], ["ret"])


def _qr(rem, coef, quot):
    return IBin("+", IBin("%", i, IConst(rem)), IBin("*", IConst(coef), IBin("//", i, IConst(quot))))


@pytest.mark.parametrize("index", [
    _qr(64, 64, 64),                                                              # r + b (y // b)
    IBin("+", IBin("*", IConst(64), IBin("//", i, IConst(64))), IBin("%", i, IConst(64))),   # b (y // b) + r
], ids=["remainder-first", "quotient-first"])
def test_a_row_joined_with_its_divisor_first_derives(index):
    assert derives(_rows(index), _rows(i))
    assert derives(_rows(i), _rows(index))


@pytest.mark.parametrize("index", [
    _qr(64, 32, 64),           # the wrong coefficient: i % 64 + 32 (i // 64)
    _qr(32, 64, 64),           # the wrong remainder
    _qr(64, 64, 32),           # the wrong quotient
], ids=["coefficient", "remainder", "quotient"])
def test_a_row_joined_from_other_digits_is_refused(index):
    assert not derives(_rows(index), _rows(i))


# -- a row joined from three digits, coefficients first, after an offset (attend_decode) --
# attend_decode's `project` reads its query weights at row
# 64 * (v0 // 64 % 2) + v0 % 64 + 128 * (v0 // 128) + 512: the three digits of v0 by 64 and
# 2 (`join_three`: `qr_64`, `qr_2`, `qq_64_2`), each written with its coefficient first, and
# an offset after them. It is v0 + 512, the offset kept after the number it is added to.

def _three(index, n=16, rows=48):
    w = Input("w", (rows, 4))
    return Program([w], [Def("ret", ("i", "j"), (n, 4), Read("w", (index, IVar("j"))))], ["ret"])


def _digits3(a=4, b=2, ka=4, kab=8, ab=8, offset=16, rem=4):
    t1 = IBin("*", IConst(ka), IBin("%", IBin("//", i, IConst(a)), IConst(b)))
    t0 = IBin("%", i, IConst(rem))
    t2 = IBin("*", IConst(kab), IBin("//", i, IConst(ab)))
    out = IBin("+", IBin("+", t1, t0), t2)
    return IBin("+", out, IConst(offset)) if offset else out


@pytest.mark.parametrize("offset", [0, 16], ids=["no-offset", "offset"])
def test_three_digits_with_their_coefficients_first_derive(offset):
    plain = IBin("+", i, IConst(offset)) if offset else i
    assert derives(_three(_digits3(offset=offset)), _three(plain))


@pytest.mark.parametrize("kw", [dict(ka=2), dict(kab=4), dict(rem=2), dict(b=4)],
                         ids=["middle-coefficient", "top-coefficient", "remainder", "digit-overlaps-quotient"])
def test_three_wrong_digits_are_refused(kw):
    assert not derives(_three(_digits3(offset=16, **kw)), _three(IBin("+", i, IConst(16))))


def test_three_digits_at_another_offset_are_refused():
    assert not derives(_three(_digits3(offset=16)), _three(IBin("+", i, IConst(8))))
