"""Loop-carried tensor reductions are checked at arbitrary cutpoints."""
import json
from pathlib import Path

import numpy as np
import pytest

from proposal import supply_rewrite
import lemma as lm
from examples.rolling_sum import replay
from lemma import control, verify, product_state, relational_terms as rt
from lemma.relational_eval import Rows
from conftest import HAVE_BEND


PROPOSAL = Path(__file__).parents[1] / 'examples/proposals/rolling_sum_loop.json'


def test_row_sum_uses_proven_endpoints_and_real_addition():
    t, length = rt.var('t'), rt.var('length')
    n = rt.shift_index(length, 3)
    bounds = ((rt.succ(t), length),)
    program = control.Program((control.Function('replay', ('x',), ()),))
    j = rt.var('index')
    x = Rows(rt.tabulate(n, j, rt.Term('input_row', (j,), 0)), input_id=0)
    rule = {'value': 'x[:, i:i+3].sum(1)'}
    before = product_state.value(rule, program, {'x': x}, t, bounds)
    after = product_state.value(rule, program, {'x': x}, rt.succ(t), bounds)
    outgoing = rt.Term('input_row', (t,), 0)
    incoming = rt.Term('input_row', (rt.shift_index(t, 3),), 0)
    diff = rt.prim('sub', (before, outgoing))
    assert rt.normalize(rt.prim('add', (diff, incoming)), bounds) == after
    assert rt.normalize(rt.prim('add', (diff, outgoing)), bounds) != after


def test_value_rule_keeps_empty_reduction_tensor_identity():
    empty = rt.lit(0)
    n = rt.lit(2)
    assert rt.input_sum(0, n, rt.lit(9), n, ()) == rt.input_sum(0, empty, empty, n, ())
    assert rt.input_sum(0, empty, empty, n, ()) != rt.input_sum(1, empty, empty, n, ())


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
@pytest.mark.parametrize('defect', [None, 'update', 'invariant', 'initial'])
def test_compile_sliding_sum_over_empty_short_and_arbitrary_inputs(monkeypatch, rng, defect):
    data = json.loads(PROPOSAL.read_text())
    if defect == 'update':
        data['body'] = data['body'].replace('total - x[:, j - 3]', 'total + x[:, j - 3]')
    elif defect == 'invariant':
        data['invariant']['total']['value'] = 'x[:, i:i+2].sum(1)'
    elif defect == 'initial':
        data['body'] = data['body'].replace('x[:, :3].sum(1)', 'x[:, :2].sum(1)')
    requests = []
    def propose(ir):
        requests.append(ir)
        return json.dumps(data)
    supply_rewrite(monkeypatch, propose)
    monkeypatch.setenv('LEMMA_DEVICE', 'cpu')
    monkeypatch.setenv('LEMMA_LLM', '1')
    compiled = lm.compile(replay, model="test/model", effort="high")
    if defect:
        with pytest.raises(verify.Rejected, match="without submitting"):
            compiled(lm.zeros(2, 0, 4))
        assert len(requests) == 1
        return
    for n in (0, 1, 2, 3, 4, 11):
        x = lm.tensor(rng.normal(size=(2, n, 4)))
        outputs = compiled(x)
        assert len(outputs) == max(0, n - 3)
        for actual, expected in zip(outputs, replay(x), strict=True):
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-12)
        assert compiled.last.relational_candidate is not None, compiled.last.detail
        assert compiled.status == 'verified'
    assert len(requests) == 1
