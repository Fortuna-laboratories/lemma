"""Connect the row-wise transpose theorem to the actual Tensor.pick and backward IR."""
from dataclasses import replace
from pathlib import Path

import pytest

import lemma as lm
from lemma import core, nn, prove


def _output(ir, name):
    """Expose one side of the traced identity under the name used by the law."""
    sliced = core.live(core.Program(ir.inputs, ir.defs, [name]))
    defs = [replace(d, name="ret") if d.name == name else d for d in sliced.defs]
    return core.Program(ir.inputs, defs, ["ret"])


def _check(scatter, gather):
    laws = prove.laws(scatter, gather)
    assert laws.names == ["eq_ret"]
    # Tensor/size ordinals are assigned by the same law generator used in production.
    em = prove._Emitter(scatter, gather)
    label = f"ix({em.xid['labels']}n, v0, 0n)"
    seed = f"t({em.tid['upstream']}n, [v0])"
    width = f"n({em.sid[scatter.input('labels').bound]}n)"
    row = f"~(+j => t({em.tid['direction']}n, [v0, j]))"
    selected = f"t({em.tid['direction']}n, [v0, {label}])"
    params = ", ".join(laws.params + laws.vars["ret"] + [p for p, _ in laws.bounds.get("ret", [])])
    # The upstream cotangent is 1 * seed because the scalar loss sums the rows.
    proof = f"""import Base
import ./Prelude.bend as P
import ./Lemmas.bend as Lem
import ./LAWS.bend as L

def L.eq_ret({params}):
  %Lem.left_id(~R, ~mul, ~(c(1n)), ~mul_comm, ~mul_one, {seed}) : {{L.S_ret(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, v0) == mul(_, {selected}) : R}}
  Lem.transpose(~R, ~add, ~mul, ~(c(0n)),
    ~(+a => Lem.left_id(~R, ~add, ~(c(0n)), ~add_comm, ~add_zero, a)),
    ~add_zero,
    ~(+a => Lem.absorb(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_zero, ~add_neg, ~add_assoc, ~mul_comm, ~distrib, a)),
    {row}, ~(mul(c(1n), {seed})), {label}, {width}, lt_labels(v0, 0n))
"""
    helpers = (Path(prove.HERE) / "bend" / "PickAdjoint.bend").read_text()
    return prove.check(scatter, gather, proof, lemmas=helpers)


@pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
def test_pick_backward_is_the_transpose_of_pick():
    params = nn.Module()
    params.x = lm.rand(3, 5)

    @lm.compile(model="test/model", effort="high")
    def products(labels, upstream, direction):
        picked = params.x.pick(labels)
        (picked * upstream).sum().backward()
        # Pick is linear: its forward directional derivative is pick(direction).
        # Each row gets an arbitrary tangent independently of the primal input.
        return (params.x.grad * direction).sum(-1), upstream * direction.pick(labels)

    products(lm.tensor([2, 2, 0]), lm.rand(3), lm.rand(3, 5))
    ir = products.last.ir
    scatter, gather = [_output(ir, name) for name in ir.outputs]
    checked = _check(scatter, gather)
    assert checked.ok, checked.output

    # A scatter that writes to the complementary set of columns must fail
    # the very same theorem, even though its indices and shapes are valid.
    selects = [d for d in scatter.defs if isinstance(d.body, core.Select)]
    assert len(selects) == 1
    select = selects[0]
    bad = replace(select, body=replace(select.body, a=select.body.b, b=select.body.a))
    wrong = replace(scatter, defs=[bad if d is select else d for d in scatter.defs])
    rejected = _check(wrong, gather)
    assert not rejected.ok and rejected.reason == "bend rejected the proof"
