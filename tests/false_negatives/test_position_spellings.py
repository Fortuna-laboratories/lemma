"""Prove one index spelled two ways: the digits of a position taken from a remainder, or from a quotient.

A spec that views a tensor as [rows, 8] and then as [rows, 2, 4] reads its position y as
(y % 8) // 4 and (y % 8) % 4. A kernel that gives each thread its lane reads the same digits as
(y / 4) % 2 and y % 4, and adds the terms of an index in another order. They are one index
(`rq_ab_a`, `rm_ab_a`: for a multiple ab of a, (y % ab) / a is (y / a) % (ab / a) and (y % ab) % a
is y % a), and the prover shows it where it compares two reads and two select conditions.
"""
import re

import pytest

from lemma import core, prove
from lemma.core import Const, IBin, IConst, IVar

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

V = IVar("v0")


def program(body):
    return core.Program([core.Input("x", (16,))], [core.Def("ret", ("v0",), (16,), core.Mul(body, Const(1.0)))], ["ret"])


def spec_body():
    """Position v = 8 b + 4 d + e: d is (v % 8) // 4 and e is (v % 8) % 4."""
    d, e = IBin("//", IBin("%", V, IConst(8)), IConst(4)), IBin("%", IBin("%", V, IConst(8)), IConst(4))
    base = IBin("+", IBin("*", IBin("//", V, IConst(8)), IConst(8)), e)
    first = core.Mul(core.Read("x", (base,)), Const(2.0))
    second = core.Mul(core.Read("x", (IBin("+", base, IConst(4)),)), Const(3.0))
    return core.Select(d, IConst(0), first, second)


def candidate_body(*, digit=None, remainder=4, swapped=False, offset=4):
    """The same, as a thread reads its lane: d is (v / 4) % 2, e is v % 4, in another order of terms."""
    d = IBin("%", IBin("//", V, IConst(4)), IConst(2)) if digit is None else digit
    e = IBin("%", V, IConst(remainder))
    block = IBin("*", IBin("//", V, IConst(8)), IConst(8))
    first = core.Mul(core.Read("x", (IBin("+", e, block),)), Const(2.0))
    second = core.Mul(core.Read("x", (IBin("+", IBin("+", e, block), IConst(offset)),)), Const(3.0))
    return core.Select(d, IConst(0), *((second, first) if swapped else (first, second)))


@pytest.mark.parametrize("reverse", [False, True], ids=["spec-then-lane", "lane-then-spec"])
def test_the_digits_of_a_position_spelled_two_ways_are_proved(reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = program(spec_body()), program(candidate_body())
    result = prove.check(*((candidate, spec) if reverse else (spec, candidate)))
    assert result.ok and result.claim, result.reason


@pytest.mark.parametrize("variant", [
    pytest.param(dict(digit=IBin("%", IBin("//", V, IConst(2)), IConst(2))), id="another-digit"),
    pytest.param(dict(remainder=2), id="another-remainder"),
    pytest.param(dict(swapped=True), id="arms-swapped"),
    pytest.param(dict(offset=3), id="another-offset"),
])
def test_another_position_is_not_proved(variant, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    result = prove.check(program(spec_body()), program(candidate_body(**variant)))
    assert not result.ok and result.claim is None


def test_the_facts_it_assumes_are_the_facts_of_division():
    """What the claim states for the sizes of this program is true: for every x and every pair of the
    sizes with a dividing ab, (x % ab) % a is x % a and (x % ab) / a is (x / a) % (ab / a)."""
    result = prove.check(program(spec_body()), program(candidate_body()))
    size = {int(i): int(v) for i, v in re.findall(r"\{n\((\d+)n\) == (\d+)n : Nat\}", result.claim)}
    stated = {"rm": re.findall(r"for ~(rm_\d+_\d+): @x: Nat -> \{io\(1n, io\(1n, x, n\((\d+)n\)\), n\((\d+)n\)\) == "
                               r"io\(1n, x, n\(\3n\)\) : Nat\}", result.claim),
              "rq": re.findall(r"for ~(rq_\d+_\d+): @x: Nat -> \{io\(0n, io\(1n, x, n\((\d+)n\)\), n\((\d+)n\)\) == "
                               r"io\(1n, io\(0n, x, n\(\3n\)\), n\((\d+)n\)\) : Nat\}", result.claim)}
    assert {name for name, *_ in stated["rm"]} >= {"rm_8_4"} and {name for name, *_ in stated["rq"]} >= {"rq_8_4"}, stated
    for name, ab, a in stated["rm"]:
        assert name == f"rm_{size[int(ab)]}_{size[int(a)]}" and size[int(ab)] % size[int(a)] == 0
        assert all((x % size[int(ab)]) % size[int(a)] == x % size[int(a)] for x in range(500)), name
    for name, ab, a, b in stated["rq"]:
        ab, a, b = size[int(ab)], size[int(a)], size[int(b)]
        assert name == f"rq_{ab}_{a}" and ab == a * b
        assert all((x % ab) // a == (x // a) % b for x in range(500)), name
