"""Exercise the real-addition certificates on a cancellation across a moving window."""
import pytest

from conftest import HAVE_BEND
from lemma import relational_terms as r, row_sum_proof


@pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')
def test_prefix_sum_algebra_checks_actual_input_and_coefficients():
    t = r.var('t')
    end = r.shift_index(t, 3)
    window = r._row_sum(0, ((t, -1), (end, 1)))
    row = r.Term('input_row', (t,), 0)
    left = r.Term('sub', (window, row))
    next_window = r._row_sum(0, ((r.succ(t), -1), (end, 1)))
    ok, detail = row_sum_proof.check_steps([(left, next_window)], 30)
    assert ok, detail
    for wrong in (r.Term('add', (window, row)), r.Term('sub', (window, r.Term('input_row', (t,), 1)))):
        assert not row_sum_proof.check_steps([(wrong, next_window)], 30)[0]
