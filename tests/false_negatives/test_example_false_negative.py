"""Regression tests for resolved verifier false negatives (Tier 1).

Each test in `tests/false_negatives/` demonstrates a valid `(spec, candidate)`
pair that the prover must accept under `LEMMA_STRICT=1` with a real Bend claim
(`result.ok` and `result.claim`), and—where relevant—a negative counterpart that
must still be rejected.

See `CONTRIBUTING.md` for how to add a false-negative test case or fix.
"""
from __future__ import annotations

import pytest

from conftest import HAVE_BEND
from lemma import core, prove

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


@needs_bend
def test_example_reassociated_sum_with_bias_init():
    """Template example: a sum initialized with a bias equals bias + sum from zero."""
    i = core.IVar("i")
    inputs = [core.Input("x", (4,)), core.Input("b", ())]
    x_i = core.Read("x", (i,))
    bias = core.Read("b", ())

    spec = core.Program(
        inputs,
        [core.Def("out", (), (), core.Add(bias, core.Sum("i", 4, x_i)))],
        ["out"],
    )
    cand = core.Program(
        inputs,
        [core.Def("out", (), (), core.Sum("i", 4, x_i, bias))],
        ["out"],
    )

    result = prove.check(spec, cand)
    assert result.ok, result
    assert result.claim, "Tier 1 proofs must derive a Bend claim"
