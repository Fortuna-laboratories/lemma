"""Eight kernels gpt-6.2-astra wrote through pi for the cumulative sum (session of
2026-12-04, 1,024 rows, 256 channels) that Lemma read and did not prove.

Each agrees with the function on random inputs to float32 rounding (checked when they
were collected, through the interpreter). They are kept as pi wrote them, in
`astra_cumsum/`, and only read and checked on the CPU here.

Five of the eight (`call5`, `call6`, `call14`, `call16`, `call19`) are now proved by
`autoprove` (multi-level `appended`, loop-swapped / factored / commuted `blocked`, and
iterated `qr_b` reduction). The remaining three (`call9`, `call13`, `call23`) divide by
a composite stride `a * b` without taking the matching remainder, so the current claim
states no `qr_{a*b}` or quotient-composition hypothesis relating `v0 // (a * b)` to
`(v0 // b) // a`.
"""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import kernels, prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
TEXTS = sorted((Path(__file__).parent / "astra_cumsum").glob("*.cu"))
UNPROVED_STEMS = {"call9", "call13", "call23"}
UNPROVED = pytest.mark.xfail(
    strict=True,
    reason="uses v0 // (a * b) alongside (v0 // b) % a without a quotient-composition axiom in the claim",
)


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


@pytest.mark.parametrize(
    "text",
    [pytest.param(p, marks=UNPROVED, id=p.stem) if p.stem in UNPROVED_STEMS else pytest.param(p, id=p.stem)
     for p in TEXTS],
)
def test_the_text_is_proved(text, spec, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    candidate, _ = kernels.lift(text.read_text(), spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
