"""The induction compares the final observations of executable named programs."""
import ast

import pytest

from conftest import HAVE_BEND
from lemma import control, product_alignment, prove, relational, structured_proposal, symbolic_loop


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
REFERENCE = """outputs = []
for i in range(x.shape[1]):
    token = x[:, i]
    outputs.append(token + token)
return tuple(outputs)
"""
CANDIDATE = """cache = []
result = []
for j in range(x.shape[1]):
    row = x[:, j]
    cache.append(row + row)
    result.append(cache[-1])
return tuple(result)
"""


def program(text):
    spec = control.Program((control.Function('rows', ('x',), ()),))
    body = tuple(map(structured_proposal.Reader(spec).stmt, ast.parse(text).body))
    return control.Program((control.Function('rows', ('x',), body),))


def test_executable_loops_are_compared_at_arbitrary_lengths():
    a, b = program(REFERENCE), program(CANDIDATE)
    hints = {'align': ['i', 'j'], 'invariant': {
        'cache': {'map': 'row + row'}, 'result': {'history': 'outputs'}}}
    result = prove.check(a, b, invariant=hints)
    assert result.ok and 'same_outputs' in result.laws, (result.reason, result.output)
    source = result.auxiliary_files['RowLoops.bend']
    assert 'F.same_observation' in source and 'L.execute' in source
    assert 'programB(' in source and 'for +n: Nat' in source
    dependencies = tuple((name, result.auxiliary_files[name])
                         for name in ('SymbolicBlock.bend', 'SymbolicLoop.bend', 'Fold.bend'))
    assert prove.check_generated('RowLoops.bend', source, dependencies, prove.bend_binary(), 30)[0]


def test_replaying_a_legacy_certificate_also_checks_current_obligations():
    a, b = program(REFERENCE), program(CANDIDATE)
    hints = {'align': ['i', 'j'], 'invariant': {
        'cache': {'map': 'row + row'}, 'result': {'history': 'outputs'}}}
    old = relational._replay_histories(a, b, hints, None, 30)
    assert old.ok, old.output
    upgraded = prove.check(a, b, invariant=hints, proof=old.certificate)
    assert upgraded.ok, upgraded.output
    assert 'PublicOutputs.bend' in upgraded.auxiliary_files
    assert 'RowLoops.bend' in upgraded.auxiliary_files
    assert 'def coversA' in upgraded.certificate


def test_wrong_program_fails_even_if_the_normalized_obligations_claim_success(monkeypatch):
    a = program(REFERENCE)
    wrong = program(CANDIDATE.replace('result.append(cache[-1])', 'result.append(row)'))
    align = {side: {'loop': name, 'peel': 0} for side, name in [('reference', 'i'), ('candidate', 'j')]}
    patterns = {'cache': {'map': 'row + row'}, 'result': {'history': 'outputs'}}
    monkeypatch.setattr(product_alignment.relational_proof, 'check_product',
                        lambda *args, **kwargs: prove.Result(True, 'all normalized obligations accepted'))
    result = product_alignment.check(a, wrong, align, patterns)
    assert not result.ok and 'equivalence of returned histories failed' in result.reason
    assert 'Location: rows_equal' in result.output
    result = symbolic_loop.check(a, wrong, prove.Result(True, 'all earlier obligations accepted'))
    assert not result.ok and 'named row-loop induction failed' in result.reason
    assert 'Location: preserve' in result.output


def test_a_different_public_return_changes_the_theorem():
    a = program(REFERENCE)
    body = CANDIDATE.replace('cache.append(row + row)', 'cache.append(row)').replace(
        'result.append(cache[-1])', 'result.append(cache[-1] + cache[-1])')
    assert symbolic_loop.check(a, program(body), prove.Result(True, 'prior')).ok
    changed = program(body.replace('return tuple(result)', 'return tuple(cache)'))
    result = symbolic_loop.check(a, changed, prove.Result(True, 'prior'))
    assert not result.ok and 'Location: preserve' in result.output


def test_indexing_a_different_token_is_outside_the_row_map_theorem():
    a = program(REFERENCE)
    different_range = CANDIDATE.replace('x[:, j]', 'x[:, 0]')
    assert symbolic_loop.certificate(a, program(different_range)) is None
