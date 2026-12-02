"""The schedule is untrusted. Both finite boundary cases and the steady step must match."""
import json

import pytest

from conftest import HAVE_BEND
from lemma import control, product_alignment, structured_proposal


def _program(body):
    shell = control.Program((control.Function('rows', ('x',), ()),))
    return structured_proposal.decode(shell, json.dumps({
        'body': body, 'align': ['t', 't'], 'invariant': {},
    }))[0]


PROLOGUE = ('out = []\n'
            'if x.shape[1] > 0:\n    out.append(x[:, 0])\n'
            'if x.shape[1] > 1:\n    out.append(x[:, 1])\n')
PEELED = PROLOGUE + 'for i in range(2, x.shape[1]):\n    out.append(x[:, i])\nreturn tuple(out)'
PLAIN = 'ys = []\nfor j in range(x.shape[1]):\n    ys.append(x[:, j])\nreturn tuple(ys)'
ALIGN = {'reference': {'loop': 'i', 'peel': 0}, 'candidate': {'loop': 'j', 'peel': 2}}


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
def test_candidate_can_advance_twice_before_synchronization():
    spec, candidate = _program(PEELED), _program(PLAIN)
    proof = product_alignment.check(spec, candidate, ALIGN, {'ys': {'history': 'out'}})
    assert proof.ok, (proof.reason, proof.output)


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
def test_boundary_path_cannot_be_hidden_by_a_correct_steady_state():
    # The altered program agrees at length zero and at every length >=2.
    # Only the length-one path is wrong.
    faulty = PEELED.replace('x.shape[1] > 0', 'x.shape[1] > 1')
    proof = product_alignment.check(_program(faulty), _program(PLAIN), ALIGN, {'ys': {'history': 'out'}})
    assert not proof.ok


@pytest.mark.parametrize('bad', [True, -1, 20000, '2'])
def test_untrusted_peel_bound_fails_closed(bad):
    align = dict(ALIGN, candidate={'loop': 'j', 'peel': bad})
    result = product_alignment.check(_program(PEELED), _program(PLAIN), align, {'ys': {'history': 'out'}})
    assert not result.ok and 'peel' in result.reason


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
def test_inline_window_trip_count_uses_python_signed_range_bounds():
    # N - 3 + 1 is negative for short inputs, including length zero.
    by_start = _program('r=[]\nfor i in range(x.shape[1]-3+1):\n    r.append(x[:, i+2])\nreturn tuple(r)')
    by_end = _program('s=[]\nfor j in range(2, x.shape[1]):\n    s.append(x[:, j])\nreturn tuple(s)')
    align = {side: {'loop': name, 'peel': 0} for side, name in [('reference', 'i'), ('candidate', 'j')]}
    verified = product_alignment.check(by_start, by_end, align, {'s': {'history': 'r'}})
    assert verified.ok, (verified.reason, verified.output)
    missing = _program('s=[]\nfor j in range(2, x.shape[1]-1):\n    s.append(x[:, j])\nreturn tuple(s)')
    assert not product_alignment.check(by_start, missing, align, {'s': {'history': 'r'}}).ok


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
def test_map_invariant_checks_rows_already_emitted_before_the_cutpoint():
    # The programs are identical. The proposed identity map is nevertheless
    # false at the first entry, which both programs double in their prologue.
    body = ('out=[]\nif x.shape[1] > 0:\n    out.append(x[:, 0] + x[:, 0])\n'
            'for j in range(1, x.shape[1]):\n    out.append(x[:, j])\nreturn tuple(out)')
    program = _program(body)
    align = {side: {'loop': 'j', 'peel': 0} for side in ('reference', 'candidate')}
    result = product_alignment.check(program, program, align, {'out': {'map': 'row'}})
    assert not result.ok
    assert product_alignment.check(program, program, align, {'out': {'history': 'out'}}).ok
