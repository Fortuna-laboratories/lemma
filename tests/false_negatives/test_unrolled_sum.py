"""Prove a fixed reduction against the same terms explicitly added."""

import pytest

from lemma import core, prove


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")


def weighted_sum_pair(size, order=None, *, wrong_weight=False):
    inputs = [core.Input("x", (size, 4)), core.Input("w", (size, 4))]
    lane, column = core.IVar("lane"), core.IVar("column")

    def program(body):
        return core.Program(inputs, [core.Def("ret", ("column",), (4,), body)], ["ret"])

    def term(x_index, w_index):
        return core.Mul(core.Read("x", (x_index, column)), core.Read("w", (w_index, column)))

    order = range(size) if order is None else order
    explicit = [term(core.IConst(i), core.IConst(0 if wrong_weight and i == size - 1 else i))
                for i in order]
    total = explicit[0]
    for value in explicit[1:]:
        total = core.Add(total, value)
    return program(core.Sum("lane", size, term(lane, lane))), program(total)


@pytest.mark.parametrize(("size", "order", "reverse"), [
    pytest.param(2, None, False, id="two"),
    pytest.param(4, None, False, id="four"),
    pytest.param(8, None, False, id="eight"),
    pytest.param(4, (3, 1, 0, 2), True, id="permuted-reverse"),
    pytest.param(24, tuple(reversed(range(24))), False, id="twenty-four-reordered"),
    pytest.param(64, tuple(reversed(range(64))), False, id="sixty-four-reordered"),
])
def test_explicit_terms_are_proved(size, order, reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = weighted_sum_pair(size, order)
    if reverse:
        spec, candidate = candidate, spec
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@pytest.mark.parametrize(("order", "wrong_weight"), [
    pytest.param(None, True, id="wrong-weight"),
    pytest.param((0, 1, 1), False, id="repeated-term"),
])
def test_changed_terms_are_refused(order, wrong_weight, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = weighted_sum_pair(2, order, wrong_weight=wrong_weight)
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None


def test_a_wrong_permutation_certificate_is_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = weighted_sum_pair(4, (3, 2, 1, 0))
    result = prove.check(spec, candidate)
    assert result.ok and result.claim and result.certificate, result.reason
    corrupted = result.certificate.replace("[3n, 2n, 1n, 0n]", "[0n, 2n, 1n, 0n]", 1)
    assert corrupted != result.certificate
    replay = prove.check(spec, candidate, proof=corrupted)
    assert not replay.ok and replay.claim is None
