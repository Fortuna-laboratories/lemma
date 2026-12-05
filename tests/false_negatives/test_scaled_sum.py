"""Direct proofs for a scale shared across the terms of a sum."""

import pytest

from lemma import core, prove, sumproof


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
ROWS = 4
CHANNELS = 2
row = core.IVar("row")
channel = core.IVar("channel")


def program(decay_shape, body):
    inputs = [core.Input("terms", (ROWS, CHANNELS)), core.Input("decay", decay_shape)]
    return core.Program(inputs, [core.Def("ret", ("channel",), (CHANNELS,), body)], ["ret"])


@pytest.mark.parametrize("reverse", [False, True])
def test_channel_scale_is_proved_directly(reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    term = core.Read("terms", (row, channel))
    decay = core.Read("decay", (channel,))
    left = core.Sum("row", ROWS, core.Mul(decay, term))
    right = core.Mul(decay, core.Sum("row", ROWS, term))
    if reverse:
        left, right = right, left
    spec, candidate = program((CHANNELS,), left), program((CHANNELS,), right)

    direct = sumproof.proof(left, right, prove._Emitter(spec, candidate))
    assert direct is not None and "Lem.sum_scale(" in direct
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


def test_row_scale_cannot_be_pulled_out_of_a_sum(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    term = core.Read("terms", (row, channel))
    decay = core.Read("decay", (row, channel))
    first_decay = core.Read("decay", (core.IConst(0), channel))
    left = core.Sum("row", ROWS, core.Mul(decay, term))
    right = core.Mul(first_decay, core.Sum("row", ROWS, term))
    spec, candidate = program((ROWS, CHANNELS), left), program((ROWS, CHANNELS), right)

    assert sumproof.proof(left, right, prove._Emitter(spec, candidate)) is None
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None
