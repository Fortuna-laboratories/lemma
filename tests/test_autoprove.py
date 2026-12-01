"""Proof search on well-formed tensor IR, independent of CUDA spelling or trace samples."""
import pytest

from lemma import core, prove
from conftest import HAVE_BEND


needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


@needs_bend
def test_fusion_exposes_a_computable_index_test():
    zero = core.IConst(0)
    i = core.IVar("i")
    inputs = [core.Input(name, (3,)) for name in ("a", "b")]
    select = core.Select(i, zero, core.Read("a", (i,)), core.Read("b", (i,)))
    temp = core.Def("temp", ("i",), (3,), select)
    spec = core.Program(inputs, [temp, core.Def("out", (), (), core.Read("temp", (zero,)))], ["out"])
    for selected, valid in (("a", True), ("b", False)):
        cand = core.Program(inputs, [core.Def("out", (), (), core.Read(selected, (zero,)))], ["out"])
        result = prove.check(spec, cand)
        assert result.ok is valid, result


@needs_bend
def test_rewrite_inside_nested_reductions_preserves_binders():
    row, col = core.IVar("row"), core.IVar("col")
    inputs = [core.Input(name, (4, 4)) for name in ("x", "y")]
    x, y = (core.Read(name, (row, col)) for name in ("x", "y"))
    # 'row' in the caller is bound to the index passed into the private definition.
    private = core.Def("inner", ("row",), (4,), core.Sum("col", 4, core.Add(x, y)))
    result = core.Def("out", (), (), core.Sum("col", 4, core.Read("inner", (col,))))
    spec = core.Program(inputs, [private, result], ["out"])
    for indices, valid in (((row, col), True), ((row, row), False)):
        rhs = core.Add(y, core.Read("x", indices))
        candidate = core.Def("out", (), (), core.Sum("row", 4, core.Sum("col", 4, rhs)))
        verdict = prove.check(spec, core.Program(inputs, [candidate], ["out"]))
        assert verdict.ok is valid, verdict


def test_unfolding_a_doubled_dag_is_bounded():
    inputs = [core.Input("x", ())]
    defs = []
    prev = core.Read("x", ())
    for k in range(24):
        name = f"tmp{k}"
        defs.append(core.Def(name, (), (), core.Add(prev, prev)))
        prev = core.Read(name, ())
    spec = core.Program(inputs, defs + [core.Def("out", (), (), prev)], ["out"])
    cand = core.Program(inputs, [core.Def("out", (), (), core.Read("x", ()))], ["out"])
    verdict = prove.check(spec, cand)
    assert not verdict.ok and "eq_out" in verdict.reason and "budget" in verdict.reason


@needs_bend
def test_empty_sum_equals_its_initial_value():
    inputs = [core.Input("x", (0,)), core.Input("initial", ())]
    initial = core.Read("initial", ())
    empty = core.Sum("k", 0, core.Read("x", (core.IVar("k"),)), initial)
    spec = core.Program(inputs, [core.Def("out", (), (), empty)], ["out"])
    cand = core.Program(inputs, [core.Def("out", (), (), initial)], ["out"])
    result = prove.check(spec, cand)
    assert result.ok, result


@needs_bend
def test_same_private_name_can_have_a_different_shape_and_value():
    x = core.Read("x", ())
    args = [core.Input("x", ())]
    spec = core.Program(args, [
        core.Def("tmp", (), (), core.Add(x, x)),
        core.Def("out", (), (), core.Read("tmp", ())),
    ], ["out"])
    cand = core.Program(args, [
        core.Def("tmp", ("i",), (2,), x),
        core.Def("out", (), (), core.Add(core.Read("tmp", (core.IConst(0),)), core.Read("tmp", (core.IConst(1),)))),
    ], ["out"])
    assert prove.laws(spec, cand).names == ["eq_out"]
    assert prove.check(spec, cand).ok


@needs_bend
def test_identical_output_instruction_cannot_hide_a_changed_dependency():
    x, tmp = core.Read("x", ()), core.Read("tmp", ())
    args = [core.Input("x", ())]
    out = core.Def("out", (), (), tmp)
    spec = core.Program(args, [core.Def("tmp", (), (), x), out], ["out"])
    cand = core.Program(args, [core.Def("tmp", (), (), core.Neg(x)), out], ["out"])
    assert prove.laws(spec, cand).names == ["eq_out"]
    assert not prove.check(spec, cand).ok


@needs_bend
def test_division_cancellation_requires_nonzero_evidence():
    x = core.Read("x", ())
    args = [core.Input("x", ())]
    spec = core.Program(args, [core.Def("out", (), (), core.Mul(x, core.Fn("recip", x)))], ["out"])
    cand = core.Program(args, [core.Def("out", (), (), core.ONE)], ["out"])
    assert not prove.check(spec, cand).ok
