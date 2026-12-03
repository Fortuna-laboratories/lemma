"""The default forward pass uses FP32 storage and arithmetic on first call and replay."""
import numpy as np
import pytest

import lemma as lm


def cancellation(x):
    return ((x + 16777216.) - 16777216.).sum()


def test_precision_default_and_explicit_fp64(monkeypatch):
    compiled = lm.compile(cancellation, loops=False, model="test/model", effort="high")
    for mode, dtype, expected in ((None, np.float32, 0), ("float64", np.float64, 3)):
        if mode is None:
            monkeypatch.delenv("LEMMA_DTYPE")
        else:
            monkeypatch.setenv("LEMMA_DTYPE", mode)
        x = lm.tensor([1., 1., 1.])
        for tensor in (x, lm.rand(4), lm.zeros(4), lm.ones(4), lm.nn.Linear(2, 4).weight):
            assert tensor.numpy().dtype == dtype
        for result in (cancellation(x), compiled(x), compiled(x)):
            assert result.numpy().dtype == dtype
            assert result.item() == expected
        assert lm.tensor([0, 1]).numpy().dtype == np.intp
    assert len(compiled.kernels) == 2


def test_default_fp32_gradient_audit(monkeypatch):
    monkeypatch.delenv("LEMMA_DTYPE")
    model = lm.nn.Linear(3, 2)
    x = lm.tensor([[.7, -.5, .1], [1., .3, -.2]])
    loss = lm.nn.functional.cross_entropy(model(x), lm.tensor([1, 0]))
    loss.backward(check=True)
    assert model.weight.grad.numpy().dtype == np.float32


def test_unknown_precision_fails_explicitly(monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "wrong")
    with pytest.raises(ValueError, match="LEMMA_DTYPE"):
        lm.tensor([1.])
