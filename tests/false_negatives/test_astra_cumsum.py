"""Eight kernels gpt-6.2-astra wrote through pi for the cumulative sum (session of
2026-12-04, 1,024 rows, 256 channels) that Lemma read and did not prove.

Each agrees with the function on random inputs to float32 rounding (checked when they
were collected, through the interpreter). They are kept as pi wrote them, in
`astra_cumsum/`, and only read and checked on the CPU here. Most stage partial sums in
shared memory in more levels than `autoprove.appended` joins.
"""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import kernels, prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
TEXTS = sorted((Path(__file__).parent / "astra_cumsum").glob("*.cu"))


@pytest.fixture(scope="module")
def spec(tmp_path_factory):
    from examples import running
    patch = pytest.MonkeyPatch()
    patch.setenv("LEMMA_LLM", "0")
    patch.setenv("LEMMA_DEVICE", "cpu")
    patch.setenv("LEMMA_CACHE", str(tmp_path_factory.mktemp("cache")))
    try:
        cumsum = lm.compile(running.cumsum, model="test/model", effort="high")
        cumsum(lm.tensor(np.zeros((1024, 256), dtype="float32")))
        return cumsum.last.ir
    finally:
        patch.undo()


@pytest.mark.parametrize("text", TEXTS, ids=lambda p: p.stem)
@pytest.mark.xfail(strict=True, reason="a correct cumulative sum the proof writer does not reach yet")
def test_the_text_is_proved(text, spec, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    candidate, _ = kernels.lift(text.read_text(), spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
