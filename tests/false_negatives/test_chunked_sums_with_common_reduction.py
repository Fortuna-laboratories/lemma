"""A softmax whose denominator is added in lane chunks, with the shift a reduction.

A warp-per-row softmax adds each lane's chunk of two columns, then the lane that owns the last
odd column: `sum[l < 16](f(2 l) + f(2 l + 1)) + f(32)` is `sum[c < 33](f(c))`. When f subtracts
the row's maximum (a `max[...]` reduction, the same in every term), `normal.gather` used to
leave the terms alone because a reduction stood in them, so the chunks never merged. A reduction
that reads nothing at the run's positions is common to the run, and the terms gather.
"""
import pytest

from lemma import core, prove
from lemma.core import Add, Def, Fn, IBin, IConst, IVar, Input, Max, Mul, Neg, Program, Read, Sum

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

t, l, c = IVar("t"), IVar("l"), IVar("c")


def a(i):
    return Read("a", (i,))


def program(body):
    return core.normalize(Program([Input("a", (33,), "real")], [Def("ret", ("t",), (33,), body)], ["ret"]))


def flat(f):
    return Sum("c", 33, f(c))


def chunks(f, tail=32, second=1):
    """Sum of f(2 l) + f(2 l + second) over 16 lanes, then f(tail) (none: no tail)."""
    two_l = IBin("*", l, IConst(2))
    body = Sum("l", 16, Add(f(two_l), f(IBin("+", two_l, IConst(second)))))
    return body if tail is None else Add(body, f(IConst(tail)))


PEAK = Max("m", 33, a(IVar("m")), a(IConst(0)))


def shifted(x):
    return Fn("exp", Add(a(x), Neg(PEAK)))


def softmax(denominator):
    return Mul(shifted(t), Fn("recip", denominator))


def check(left, right, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    return prove.check(program(left), program(right))


def test_chunks_with_a_common_maximum_in_the_sum_are_one_sum(monkeypatch):
    result = check(flat(shifted), chunks(shifted), monkeypatch)
    assert result.ok and result.claim, result.reason


def test_the_softmax_denominator_added_in_chunks_is_proved(monkeypatch):
    result = check(softmax(flat(shifted)), softmax(chunks(shifted)), monkeypatch)
    assert result.ok and result.claim, result.reason


def test_a_dropped_tail_is_not_proved(monkeypatch):
    assert not check(softmax(flat(shifted)), softmax(chunks(shifted, tail=None)), monkeypatch).ok


def test_a_tail_at_the_wrong_column_is_not_proved(monkeypatch):
    # column 31 is added twice and column 32 never
    assert not check(softmax(flat(shifted)), softmax(chunks(shifted, tail=31)), monkeypatch).ok


def test_chunks_that_repeat_a_column_are_not_proved(monkeypatch):
    # (2 l, 2 l) in place of (2 l, 2 l + 1)
    assert not check(softmax(flat(shifted)), softmax(chunks(shifted, second=0)), monkeypatch).ok
