"""Finite sequences, their binders, and the index side conditions used at admission."""
import ast
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest

from proposal import supply_rewrite
import lemma as lm
from examples import transformer

from lemma import control, prove, relational_terms as rt, sequence_certificate as scope, sequence_order, structured_proposal
from lemma.relational_eval import Evaluator, Rows
from lemma.source import Unsupported
from conftest import HAVE_BEND


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
SEQUENCE = scope.LIBRARY.with_name('Sequence.bend')


def test_finite_sequence_laws_and_stale_extension():
    source = SEQUENCE.read_text()
    ok, detail = prove.check_generated(SEQUENCE.name, source, (), prove.bend_binary(), 30)
    assert ok, detail
    # Reading the first row again typechecks, but violates the induction step.
    stale = source.replace('[f(offset(n, start))]', '[f(start)]')
    ok, detail = prove.check_generated(SEQUENCE.name, stale, (), prove.bend_binary(), 30)
    assert not ok and 'extend_tabulate' in detail, detail


def test_nested_capture_fails_universally_quantified_scope_check():
    n = rt.var('n')
    outer, inner = (rt.Term('bound', arg=i) for i in (1, 0))
    body = rt.Term('tabulate', (n, rt.Term('pair', (outer, inner))))
    with scope.recording(rt._normalize_body) as audit:
        expected = rt._instantiate(body, inner)
        assert expected == body
        ok, detail = audit.check(30)
        assert ok, detail
        captured = rt.Term('tabulate', (n, rt.Term('pair', (inner, inner))))
        audit.record('instantiate', body, inner, captured)
        ok, detail = audit.check(30)
        assert not ok and 'instantiate' in detail, detail


def test_order_uses_original_expressions_and_each_hypothesis():
    a, b, c = map(rt.var, ('a', 'b', 'c'))
    # Both orientations of addition occur. The intermediate indices need
    # different successor offsets, so transitivity alone is insufficient.
    left = rt.Term('nat_add', (a, rt.lit(2)))
    middle = rt.Term('nat_add', (rt.lit(3), b))
    right = rt.Term('nat_add', (c, rt.lit(1)))
    assumptions = ((rt.succ(a), b), (middle, c))
    ok, detail = sequence_order.check([(left, right, assumptions)], 30)
    assert ok, detail
    with pytest.raises(Unsupported, match='no proof'):
        sequence_order.check([(right, left, assumptions)], 30)
    actual = sequence_order.certificate([(left, right, assumptions)])
    wrong = actual.replace('O.weaken_by(', 'O.weaken_by(1n+', 1)
    assert wrong != actual
    ok, detail = prove.check_generated('Bounds.bend', wrong,
                                       ((sequence_order.LIBRARY.name, sequence_order.LIBRARY.read_text()),),
                                       prove.bend_binary(), 30)
    assert not ok and 'Location: bound0' in detail, detail


def test_admission_rejects_an_invalid_bound_which_discards_an_unused_read(monkeypatch):
    # Both programs emit exactly x's rows. Insert a bad read in the actual
    # candidate IR; its result never occurs in the output obligations.
    shell = control.Program((control.Function('rows', ('x',), ()),))
    body = 'rows = []\nfor j in range(x.shape[1]):\n    rows.append(x[:, j])\nreturn tuple(rows)'
    original, invariant = structured_proposal.decode(shell, json.dumps({
        'body': body, 'align': ['j', 'j'], 'invariant': {'rows': {'map': 'row'}},
    }))
    fn, = original.functions
    init, loop, ret = fn.body
    read = structured_proposal.Reader(original).expr(ast.parse('x[:, x.shape[1]]', mode='eval').body)
    broken = replace(loop, body=(control.Bind('unused', read), *loop.body))
    candidate = control.Program((replace(fn, body=(init, broken, ret)),))
    derive = rt._derive_le

    def accept_one_wrong_inequality(a, b, bounds):
        return a == rt.succ(b) or derive(a, b, bounds)

    monkeypatch.setattr(rt, '_derive_le', accept_one_wrong_inequality)
    verdict = prove.check(original, candidate, invariant=invariant)
    assert not verdict.ok and 'no proof of the sequence index bound' in verdict.reason, verdict


def test_prefix_and_index_proofs_check_actual_normalized_result(monkeypatch):
    x, n, k = map(rt.var, ('x', 'n', 'k'))
    seq = rt.tabulate(n, x, rt.Term('input_row', (x,), 0))
    assumptions = ((rt.succ(k), n),)
    # Force slicing to keep the entire tensor for an arbitrary k<n.
    monkeypatch.setattr(rt, '_take', lambda seq, end, bounds: seq)
    with scope.recording(rt._normalize_body) as audit:
        rt.prefix(seq, k, assumptions)
        ok, detail = audit.check(30)
        assert not ok and 'take_left' in detail, detail
    # Substitute a valid row at the wrong index.
    read = rt._read
    monkeypatch.setattr(rt, '_read', lambda seq, i, bounds: read(seq, rt.lit(0), bounds))
    with scope.recording(rt._normalize_body) as audit:
        rt.at(seq, k, assumptions)
        ok, detail = audit.check(30)
        assert not ok and 'Bindings.bend' in detail, detail


def test_installed_normalization_certificates_replay(tmp_path, monkeypatch):
    saved = Path(transformer.__file__).with_name('proposals') / 'transformer_replay_loop.json'
    monkeypatch.setenv('LEMMA_LLM', '1')
    monkeypatch.setenv('LEMMA_CACHE', str(tmp_path))
    supply_rewrite(monkeypatch, lambda ir: saved.read_text())
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    compiled(lm.zeros(1, 3, 4), transformer.TransformerLayer(4, 3, 6))
    assert compiled.status == 'verified', compiled.last.detail
    directory = Path(compiled.last.dir)
    bounds = (directory / 'Bounds.bend').read_text()
    assert all(f'def {rule}' in bounds for rule in ('read', 'take_left', 'extend', 'row_map'))
    for name in ('Bindings.bend', 'Bounds.bend', 'Concats.bend', 'FeatureRows.bend', 'Lengths.bend'):
        result = subprocess.run([prove.bend_binary(), name, '--verdict'], cwd=directory,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0 and 'ALL PROOFS CHECK' in result.stdout, result.stderr + result.stdout


def test_concat_certificate_rejects_reordering_and_dropping_rows(monkeypatch):
    x, y = rt.var('x'), rt.var('y')
    parts = (rt.singleton(x), rt.empty(), rt.singleton(y))
    for wrong in (rt.Term('concat', (parts[-1], parts[0])), parts[-1]):
        monkeypatch.setattr(rt, '_join', lambda parts, bounds, merges: wrong)
        with scope.recording(rt._normalize_body) as audit:
            rt.concat(parts)
            ok, detail = audit.check(30)
            assert not ok and 'Concats.bend' in detail, detail



def test_feature_axis_is_checked_against_the_actual_batched_operation(monkeypatch):
    x, n = map(rt.var, ('x', 'n'))
    rows = Rows(rt.tabulate(n, x, rt.Term('input_row', (x,), 0)))
    ev = Evaluator(control.Program(()))
    # Make the Python checker admit a reduction across tokens as rowwise.
    monkeypatch.setattr(ev, '_feature_reduction', lambda args, kw: True)
    with scope.recording(rt._normalize_body) as audit:
        ev._rowwise('mean', (rows, rt.lit(1), rt.lit(True)), ('keepdim',))
        ok, detail = audit.check(30)
        assert not ok and 'FeatureRows.bend' in detail, detail


def test_admission_rejects_a_forged_sequence_length(monkeypatch):
    shell = control.Program((control.Function('rows', ('x',), ()),))
    body = 'rows = []\nfor j in range(x.shape[1]):\n    rows.append(x[:, j])\nreturn tuple(rows)'
    def decode(text):
        return structured_proposal.decode(shell, json.dumps({
            'body': text, 'align': ['j', 'j'], 'invariant': {'rows': {'map': 'row'}},
        }))
    original, invariant = decode(body)
    candidate, _ = decode(body.replace('append(x[:, j])', 'append(tuple((x[:, j],))[0])'))
    assert prove.check(original, candidate, invariant=invariant).ok
    length = rt._length
    monkeypatch.setattr(rt, '_length', lambda s: rt.lit(2) if s.op == 'singleton' else length(s))
    result = prove.check(original, candidate, invariant=invariant)
    assert not result.ok and 'Lengths.bend' in result.output, (result.reason, result.output)
