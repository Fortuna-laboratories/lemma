"""The induction certificate checks the concrete base, successor, and observations."""
import pytest

from conftest import HAVE_BEND
from lemma import relational_proof as proof, relational_terms as terms


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize("changed", ["base", "step", "exit"])
def test_bend_rejects_a_false_relational_obligation(changed):
    t = terms.var('iteration')
    initial = terms.empty()
    row = terms.Term('read', (t,), arg='x')
    observation = terms.tabulate(t, t, row)
    pairs = {k: [(v, v)] for k, v in [('base', initial), ('step', row), ('exit', observation)]}
    valid = proof.check(**pairs, counter=t)
    assert valid.ok, valid.output
    (actual, _), = pairs[changed]
    pairs[changed] = [(actual, terms.lit(-1))]
    invalid = proof.check(**pairs, counter=t)
    assert not invalid.ok and 'SOME PROOFS FAIL' in invalid.output
    assert not proof.check(**pairs, counter=t, proof=valid.certificate).ok
