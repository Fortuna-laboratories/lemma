"""Strict claims for gathers, remainder reads, empty outputs and saved unbounded proofs."""
import pytest

from lemma import core, prove
from lemma.core import Add, Def, IBin, IConst, IRead, IVar, Input, Program, Read

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
i = IVar("i")


def vector(inputs, length, body):
    return Program(inputs, [Def("y", ("i",), (length,), body)], ["y"])


@pytest.mark.parametrize("remainder_first", [False, True])
def test_gather_through_a_reconstructed_index(remainder_first):
    inputs = [Input("x", (5,)), Input("labels", (8,), "index", 5)]
    width = IConst(4)
    block = IBin("*", IBin("//", i, width), width)
    offset = IBin("%", i, width)
    joined = IBin("+", offset, block) if remainder_first else IBin("+", block, offset)

    def gather(index):
        return vector(inputs, 8, Read("x", (IRead("labels", (index,)),)))

    result = prove.check(gather(i), gather(joined))
    assert result.ok and result.claim, result.reason


def test_commuted_addition_with_a_shared_remainder():
    inputs = [Input("x", (5,))]
    read = Read("x", (IBin("%", i, IConst(5)),))
    spec = vector(inputs, 5, Add(read, core.ONE))
    candidate = vector(inputs, 5, Add(core.ONE, read))
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


def test_an_empty_axis_has_a_literal_zero_bound():
    spec = vector([Input("x", (0,))], 0, Read("x", (i,)))
    result = prove.check(spec, spec)
    assert result.ok and result.claim, result.reason
    assert "Nat.is_lt(v0, 0n)" in result.claim


def test_saved_unbounded_certificate_derives_the_current_claim():
    inputs = [Input("x", (8,))]
    read = Read("x", (IBin("%", i, IConst(8)),))
    spec = vector(inputs, 5, Add(read, core.ONE))
    candidate = vector(inputs, 5, Add(core.ONE, read))
    # This file uses the signature from before output bounds. Its only size, 8,
    # was n(0n). Adding the output axis of 5 gives 8 a different ID.
    proof = (
        "import Base\nimport ./LAWS.bend as L\n\n"
        "def L.eq_y(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, "
        "mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, "
        "Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, v0):\n"
        "  add_comm(t(0n, [io(1n, v0, n(0n))]), c(1n))\n"
    )
    result = prove.check(spec, candidate, proof)
    assert result.ok and result.claim == prove.claim(spec, candidate).text, result.reason
    wrong = vector(inputs, 5, Add(core.ZERO, read))
    assert not prove.check(spec, wrong, proof).ok
