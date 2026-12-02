"""Bend validates both the original named block and the residuals used at admission."""
import json

import pytest

from conftest import HAVE_BEND
from lemma import control as ir, product_alignment, relational_terms as rt, structured_proposal, symbolic_block
from lemma.relational_eval import Evaluator, ListValue
from lemma.source import Unsupported


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def local(name):
    return ir.Expr('local', arg=name)


def append(name, item):
    return ir.Bind(name, ir.Expr('append', (local(name), item)))


def test_later_read_uses_the_appended_value_and_all_rebindings():
    body = (ir.Bind('token', local('old')),
            ir.Bind('token', local('new')),
            append('keys', local('token')),
            append('ys', ir.Expr('index', (local('keys'), ir.Expr('literal', arg=-1)))))
    ev = Evaluator(ir.Program(()))
    old, new = (rt.Term('input_row', (rt.lit(i),), 0) for i in (0, 1))
    frame = {'old': old, 'new': new, 'keys': ListValue(rt.empty()), 'ys': ListValue(rt.empty())}
    fold = ir.Fold('i', ir.Expr('range'), body, ())
    assert symbolic_block.transfer(ev, fold, frame, rt.lit(0), ()) == {'keys': new, 'ys': new}
    assert frame['ys'].seq == frame['keys'].seq == rt.singleton(new)

    # A symbolic compiler that uses the first 'token' binding still builds
    # a well-typed expression. Its named source cannot justify that summary.
    plan = symbolic_block.prepare(body, (*frame, 'i'), ('keys', 'ys'))
    correct = plan.residuals[2]
    plan.residuals[2] = ir.Expr(correct.op, (correct.args[0], plan.residuals[0]))
    ok, detail = plan.check()
    assert not ok and 'Location: residuals_checked' in detail, detail


def test_wrong_operand_position_fails_even_with_a_consistent_residual():
    plan = symbolic_block.prepare((ir.Bind('chosen', local('left')),), ('left', 'right'))
    # Corrupt both the numerical slot and the residual in exactly the same way.
    plan.instructions[0] = plan.residuals[0] = ir.Expr('$slot', arg=1)
    ok, detail = plan.check()
    assert not ok and 'Location: names_checked' in detail, detail


def test_unpacked_rhs_is_evaluated_before_any_target_is_rebound():
    env = {'a': rt.lit(4), 'b': rt.lit(11)}
    assignments = (ir.Bind(('a', 'b'), ir.Expr('pack', (local('b'), local('a')))),)
    symbolic_block.assignments(Evaluator(ir.Program(())), assignments, env)
    assert env == {'a': rt.lit(11), 'b': rt.lit(4)}


def test_partial_dead_read_is_still_checked_and_history_aliases_are_rejected():
    ev = Evaluator(ir.Program(()))
    env = {'xs': ListValue(rt.empty())}
    with pytest.raises(Unsupported, match='in-bounds'):
        symbolic_block.assignments(ev, (ir.Bind('unused', ir.Expr('index', (
            local('xs'), ir.Expr('literal', arg=0)))),), env)
    with pytest.raises(Unsupported, match='owner'):
        symbolic_block.assignments(ev, (ir.Bind('alias', local('xs')),), env)


def test_product_admission_rechecks_the_intermediate_block_proof(monkeypatch):
    shell = ir.Program((ir.Function('rows', ('x',), ()),))
    body = ('out = []\nfor i in range(x.shape[1]):\n    out.append(x[:, i])\nreturn tuple(out)')
    program, _ = structured_proposal.decode(shell, json.dumps({
        'body': body, 'align': ['i', 'i'], 'invariant': {},
    }))
    align = {side: {'loop': 'i', 'peel': 0} for side in ('reference', 'candidate')}
    hint = {'out': {'history': 'out'}}
    assert product_alignment.check(program, program, align, hint).ok

    prepare = symbolic_block.prepare
    def stale(*args, **kwargs):
        block = prepare(*args, **kwargs)
        if 'out' in block.appends:
            block.residuals[-1] = ir.Expr('$slot', arg=block.names.index('out'))
        return block
    monkeypatch.setattr(symbolic_block, 'prepare', stale)
    failed = product_alignment.check(program, program, align, hint)
    assert not failed.ok and 'symbolic block proof failed' in failed.reason
