"""A shape specialization must implement the rolled IR for arbitrary tensor data."""
from dataclasses import replace
from pathlib import Path

import pytest

import lemma as lm
from conftest import HAVE_BEND
from lemma import control, core, cuda, native_loop, native_specialization as ns, prove, structured_proposal
from examples import transformer


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def test_transformer_specialization_replays_independently_on_shapes(monkeypatch, rng):
    model = transformer.TransformerLayer(4, 3, 5)
    x = lm.tensor(rng.normal(size=(1, 3, 4)))
    bound = {'x': x, 'layer': model}
    ref = lm.compile(transformer.replay, model="test/model", effort="high")
    ref(x, model)
    proposal = Path(transformer.__file__).with_name('proposals') / 'transformer_replay_loop.json'
    program, _ = structured_proposal.decode(ref.spec, proposal.read_text())
    evidence = {}
    flat, bindings = native_loop._specialize(program, control.lower(program), bound, ref.last.cells, evidence=evidence)
    assert 'law same_outputs:' in evidence['Specialization.bend']
    assert 'def visits' in evidence['Specialization.bend']

    # Directly recheck the original artifact, with its exported dependencies.
    cert = evidence.pop('Specialization.bend')
    ok, detail = prove.check_generated('Specialization.bend', cert, tuple(evidence.items()), prove.bend_binary(), 60)
    assert ok, detail

    # No numeric evaluation, even on a different input of the same shape.
    different = lm.tensor(rng.normal(size=x.shape))
    monkeypatch.setattr(core, 'evaluate', lambda *a, **k: pytest.fail('read example data'))
    assert ns.check(program, dict(bound, x=different), ref.last.cells, flat, bindings) == cert
    for wrong in [replace(flat, outputs=list(reversed(flat.outputs))),
                  replace(flat, defs=[*flat.defs[:-1], replace(flat.defs[-1], body=core.Const(0.0))])]:
        with pytest.raises(cuda.Reject, match='disagree'):
            ns.check(program, bound, ref.last.cells, wrong, bindings)


def test_wrong_weight_binding_is_detected_even_for_aliased_example():
    x = control.Expr('local', arg='x')
    w = control.Expr('capture', arg='w')
    row = control.Expr('sub', (x, w))
    program = control.Program((control.Function('f', ('x',), (control.Return(control.Expr('pack', (row,))),)),))
    common = lm.ones(1, 1, 3)
    flat, bindings = native_loop._specialize(program, control.lower(program), {'x': common}, {'w': common})
    with pytest.raises(cuda.Reject, match='disagree'):
        ns.check(program, {'x': common}, {'w': common}, flat, tuple(reversed(bindings)))
