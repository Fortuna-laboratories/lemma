import numpy as np
import pytest

import lemma as lm
from lemma import core, grad, nn
from lemma.nn import functional as F


def test_forward_audit_of_training_loss_and_accumulated_gradients():
    model = nn.Linear(3, 2)
    x = lm.tensor([[0.7, -0.5, 0.1], [1., 0.3, -0.2]])
    labels = lm.tensor([1, 0])
    loss = F.cross_entropy(model(x) + 1000., labels)
    loss.backward(check=True)
    first = model.weight.grad.numpy()
    loss.backward(check=True)
    np.testing.assert_allclose(model.weight.grad.numpy(), 2 * first)


def test_failed_audit_preserves_previous_gradients(monkeypatch):
    model = nn.Linear(2, 1)
    x = lm.tensor([[1., 2.]])
    loss = model(x).exp().sum()
    loss.backward(check=True)
    previous = [p.grad for p in model.parameters()]
    monkeypatch.setattr(grad, "_dfn", lambda name, value: core.ZERO)
    with pytest.raises(ArithmeticError, match="gradient check failed"):
        loss.backward(check=True)
    assert all(p.grad is original for p, original in zip(model.parameters(), previous))


def test_constant_with_singular_derivative_is_held_fixed():
    model = nn.Module()
    model.w = lm.tensor(2.0)
    z = lm.tensor(0.0)
    (model.w + z.sqrt()).backward(check=True)
    assert model.w.grad.item() == 1.


def test_checked_backward_during_tracing():
    model = nn.Linear(2, 1)

    @lm.compile(model="test/model", effort="high")
    def derivative(x):
        y = model(x).relu().sum()
        y.backward(check=True)
        return model.weight.grad

    x = lm.tensor([[1., 2.]])
    expected = x.numpy() * (model(x).numpy()[0, 0] > 0)
    np.testing.assert_allclose(derivative(x).numpy(), expected)
    np.testing.assert_allclose(derivative(x).numpy(), expected)
