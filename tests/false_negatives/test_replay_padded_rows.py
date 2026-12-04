"""The CUDA pi wrote for `replay` names its length n and stages a tile of 16 rows, row
`slot % n` in each slot: at lengths that do not fill the tile, rows are repeated, and
attention reads only the first end + 1 slots, which hold rows 0..end.

At an output row past the end the spec and this text read different rows, so the claim
holds only inside the outputs: that is what the claim states (`in_v` premises). Inside,
each `% n` is a no-op, because the slot read is below n (`lo_b`, the bound of a sum over
the first end + 1 rows, and `one`). The proof writer rewrites them away first.

Still refused at 2 tokens: there the reader itself folds the row read by the maximum,
`(j + 1) % 2` with j below end below 2, to the constant 1, and showing that j + 1 is 1
needs the value of the size 2, which a claim does not state.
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


@pytest.mark.parametrize("tokens", [4, 7, 12])
def test_the_text_is_proved_at_a_length_that_does_not_fill_its_tile(tokens, monkeypatch, tmp_path):
    spec = spec_at(tokens, monkeypatch, tmp_path)
    candidate, _ = kernels.lift(open(SHIPPED).read(), spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
    assert "for +in_v0: {Nat.is_lt(v0, " in result.claim          # the claim holds inside the output


@pytest.mark.xfail(strict=True, reason="known false negative: the reader folds (j + 1) % 2 to 1, "
                                       "which takes the value of the size 2 to prove")
def test_the_text_is_proved_at_two_tokens(monkeypatch, tmp_path):
    spec = spec_at(2, monkeypatch, tmp_path)
    candidate, _ = kernels.lift(open(SHIPPED).read(), spec)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@pytest.mark.parametrize("tokens", [4, 12])
def test_the_text_with_its_rows_shifted_is_refused(tokens, monkeypatch, tmp_path):
    """The same tile, each slot holding the next row round: wrong inside the output."""
    spec = spec_at(tokens, monkeypatch, tmp_path)
    text = open(SHIPPED).read()
    assert text.count("int row = (t / 16) % n;") == 1
    candidate, _ = kernels.lift(text.replace("int row = (t / 16) % n;", "int row = (t / 16 + 1) % n;"), spec)
    assert not prove.check(spec, candidate).ok
