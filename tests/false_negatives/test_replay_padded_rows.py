"""The CUDA pi wrote for `replay` names its length n and stages a tile of 16 rows, row
`(t / 16) % n` in each slot: at lengths that do not fill the tile, rows are repeated, and
attention reads only the first end + 1 slots, which hold rows 0..end.

At 1, 8 and 16 tokens the modulo is no work for the prover and the text is proved (see
tests/test_shipped_candidate.py). At 2, 4 and 12 the candidate computes what the spec
computes, as the run on the reference interpreter below shows, but the proof search runs
out of budget: it would need `i < n` for the slot i a sum reads, to drop the modulo. When
one of these starts to pass, its mark comes off.
"""
import os

import numpy as np
import pytest

import lemma as lm
from lemma import core, kernels, prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

SHIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "examples", ".lemma", "replay-aa13a69a0887", "candidate.cu")


def spec_at(tokens, monkeypatch, tmp_path):
    from examples import transformer
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    layer = transformer.TransformerLayer(16, 8, 32)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    replay(lm.tensor(np.random.default_rng(0).normal(size=(2, tokens, 16))), layer)
    return replay.last.ir


@pytest.mark.parametrize("tokens", [2, 4, 12])
def test_the_text_computes_replay_at_a_length_that_does_not_fill_its_tile(tokens, monkeypatch, tmp_path):
    spec = spec_at(tokens, monkeypatch, tmp_path)
    candidate, _ = kernels.lift(open(SHIPPED).read(), spec)
    rng = np.random.default_rng(1)
    inputs = {i.name: rng.normal(size=i.shape) for i in spec.inputs}
    want, got = core.run(spec, inputs), core.run(candidate, inputs)
    for name in spec.outputs:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(strict=True, reason="known false negative: a row index modulo the length, read below it")
@pytest.mark.parametrize("tokens", [2, 4, 12])
def test_the_text_is_proved_at_a_length_that_does_not_fill_its_tile(tokens, monkeypatch, tmp_path):
    spec = spec_at(tokens, monkeypatch, tmp_path)
    candidate, _ = kernels.lift(open(SHIPPED).read(), spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
