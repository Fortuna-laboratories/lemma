"""Both inputs to the direct proof API must describe the same tensor interface."""
from dataclasses import replace

import pytest

from lemma import core, prove


X = core.Input("x", (3,))
Y = core.Input("y", (), "index", 3)
RET = core.Def("ret", (), (), core.Read("x", (core.IRead("y", ()),)))
SPEC = core.Program([X, Y], [RET], ["ret"])


@pytest.mark.parametrize("inputs", [
    [X, replace(Y, bound=4)],
    [X, replace(Y, kind="real", bound=None)],
    [replace(X, shape=(4,)), Y],
    [X, Y, core.Input("unused", ())],
])
def test_identical_equations_need_matching_input_declarations(inputs):
    result = prove.check(SPEC, replace(SPEC, inputs=inputs))
    assert not result.ok and "input declarations" in result.reason


def test_reordering_named_inputs_preserves_the_claim():
    result = prove.check(SPEC, replace(SPEC, inputs=[Y, X]))
    assert result.ok and result.identical == ["ret"]


@pytest.mark.parametrize("outputs", [[], ["ret"], ["other", "ret"]])
def test_all_designated_outputs_must_match_in_order(outputs):
    spec = replace(SPEC, defs=[RET, replace(RET, name="other")], outputs=["ret", "other"])
    result = prove.check(spec, replace(spec, outputs=outputs))
    assert not result.ok and "outputs differ" in result.reason


@pytest.mark.parametrize(("program", "reason"), [
    (replace(SPEC, inputs=[X, Y, X]), "duplicate inputs"),
    (replace(SPEC, defs=[RET, RET]), "redefines ret"),
    (replace(SPEC, defs=[replace(RET, name="x"), RET]), "redefines x"),
    (replace(SPEC, inputs=[X]), "reads y before it is defined"),
    (replace(SPEC, defs=[replace(RET, body=core.Read("tmp", ())), replace(RET, name="tmp")]),
     "reads tmp before it is defined"),
    (replace(SPEC, outputs=["tmp"]), "does not compute tmp"),
    (replace(SPEC, outputs=["ret", "ret"]), "duplicate outputs"),
])
def test_invalid_tensor_bindings_do_not_pass_by_identity(program, reason):
    result = prove.check(program, program)
    assert not result.ok and reason in result.reason
