"""Prove a value chosen lane by lane against the same value read at the index itself.

A kernel that stores b cells at once (a float2, an int4) is read as one definition that
chooses among b values by the cell's lane: select(v % b == 0, a0, select(v % b == 1, a1, ...)),
value k read at (v / b) * b + k. The spec reads at v.
"""

import pytest

from lemma import core, prove
from lemma.core import IBin, IConst, IVar


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")


def gated(x, y):
    """silu(x) * y."""
    return core.Mul(core.Mul(x, core.Fn("recip", core.Add(core.Const(1.0), core.Fn("exp", core.Neg(x))))), y)


def program(body, width, d):
    return core.Program([core.Input("x", (2, 2 * d))], [core.Def("ret", ("v0", "v1"), (2, width), body)], ["ret"])


def chain(lane, values):
    body = values[-1]
    for k in reversed(range(len(values) - 1)):
        body = core.Select(lane, IConst(k), values[k], body)
    return body


def packed_pair(b, d=8, *, crossed=None, short=False, offset=None):
    """The spec ret[r, v] = silu(x[r, v]) * x[r, v + d], and a candidate that writes b cells
    at once. `crossed`: that lane reads its neighbour's gate. `short`: the last test is left
    out, so the lane before the last answers for the last too. `offset`: every lane reads
    the other half at this offset."""
    row, v = IVar("v0"), IVar("v1")
    spec = gated(core.Read("x", (row, v)), core.Read("x", (row, IBin("+", v, IConst(d)))))
    block = IBin("*", IBin("//", v, IConst(b)), IConst(b))

    def at(k):
        return block if k == 0 else IBin("+", block, IConst(k))

    def value(k):
        gate = at((k + 1) % b if k == crossed else k)
        return gated(core.Read("x", (row, gate)), core.Read("x", (row, at(k + (d if offset is None else offset)))))

    values = [value(k) for k in range(b)]
    if short:
        values = values[:-1]
    return program(spec, d, d), program(chain(IBin("%", v, IConst(b)), values), d, d)


def by_column(b, *, crossed=None):
    """The lane is an axis of the output itself: ret[r, v] over b columns."""
    row, v = IVar("v0"), IVar("v1")
    spec = core.Mul(core.Read("x", (row, v)), core.Const(2.0))
    values = [core.Mul(core.Read("x", (row, IConst((k + 1) % b if k == crossed else k))), core.Const(2.0))
              for k in range(b)]
    return program(spec, b, b), program(chain(v, values), b, b)


@pytest.mark.parametrize(("pair", "reverse"), [
    pytest.param(packed_pair(4), False, id="four-lanes"),
    pytest.param(packed_pair(2), False, id="two-lanes"),
    pytest.param(packed_pair(8), False, id="eight-lanes"),
    pytest.param(packed_pair(4), True, id="four-lanes-reversed"),
    pytest.param(by_column(4), False, id="lane-is-a-column"),
    pytest.param(by_column(2), True, id="lane-is-a-column-reversed"),
])
def test_a_value_chosen_by_lane_is_proved(pair, reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = pair[::-1] if reverse else pair
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@pytest.mark.parametrize("pair", [
    pytest.param(packed_pair(4, crossed=1), id="a-lane-reads-its-neighbour"),
    pytest.param(packed_pair(4, crossed=3), id="the-last-lane-reads-the-first"),
    pytest.param(packed_pair(4, short=True), id="the-last-lane-is-not-told-apart"),
    pytest.param(packed_pair(4, offset=4), id="the-other-half-at-another-offset"),
    pytest.param(packed_pair(2, crossed=0), id="two-lanes-crossed"),
    pytest.param(by_column(4, crossed=2), id="a-column-reads-its-neighbour"),
])
def test_a_wrong_lane_is_not_proved(pair, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = pair
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None
