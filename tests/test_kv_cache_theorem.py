"""Check the standalone replay theorem and exercise its induction hypothesis."""
from pathlib import Path

import pytest

from conftest import HAVE_BEND
from lemma import prove


THEOREM = Path(__file__).parents[1] / "examples/proofs/KVCache.bend"
pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


def check(source):
    return prove.check_generated(THEOREM.name, source, (), prove.bend_binary(), 30)


def test_replay_and_cached_outputs_agree():
    ok, detail = check(THEOREM.read_text())
    assert ok, detail


@pytest.mark.parametrize("edits", [
    [("Snoc{ks, key(row)}", "Snoc{ks, value(row)}")],
    [("case Cache{ks, vs, outputs}:", "case Cache{+ks, vs, outputs}:"),
     ("Snoc{outputs, emit(row, keys, values)}", "Snoc{outputs, emit(row, ks, values)}")],
], ids=["value-in-key-cache", "attention-reads-previous-keys"])
def test_incorrect_decode_fails_the_induction_step(edits):
    source = THEOREM.read_text()
    for correct, incorrect in edits:
        assert source.count(correct) == 1
        source = source.replace(correct, incorrect)
    ok, detail = check(source)
    assert not ok and "Location: cache_invariant" in detail, detail
