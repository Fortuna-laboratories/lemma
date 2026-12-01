"""3. nn and optim against hand-written numpy; the README examples run."""
import os
import runpy

import numpy as np
import pytest

import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

from conftest import T, close

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


class Quad(nn.Module):
    """loss = mean((w * x - y) ** 2) + sum(b * b), gradients known by hand."""

    def __init__(self, w, b):
        super().__init__()
        self.w = T(w)
        self.b = T(b)


def quad_loss(m, x, y):
    r = m.w * T(x) - T(y)
    return (r * r).mean() + (m.b * m.b).sum()


def quad_grads(w, b, x, y):
    return 2 * (w * x - y) * x / w.size, 2 * b


def test_sgd_trajectory(rng):
    w, b = rng.normal(size=(2, 3)), rng.normal(size=(4,))
    x, y = rng.normal(size=(2, 3)), rng.normal(size=(2, 3))
    m = Quad(w, b)
    opt = optim.SGD(m.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        loss = quad_loss(m, x, y)
        np.testing.assert_allclose(loss.item(), ((w * x - y) ** 2).mean() + (b * b).sum(), rtol=1e-12)
        loss.backward()
        opt.step()
        gw, gb = quad_grads(w, b, x, y)
        w, b = w - 0.1 * gw, b - 0.1 * gb
        close(m.w, w, rtol=1e-11)
        close(m.b, b, rtol=1e-11)


def test_sgd_default_lr(rng):
    m = Quad(np.ones((1, 1)), np.ones(1))
    opt = optim.SGD(m.parameters())
    (m.b * m.b).sum().backward()
    opt.step()
    close(m.b, [1 - 0.01 * 2])
    close(m.w, [[1.0]])                 # no grad, no update


@pytest.mark.parametrize("kw", [dict(), dict(lr=0.05, betas=(0.8, 0.95), eps=1e-6)])
def test_adam_trajectory(rng, kw):
    lr = kw.get("lr", 0.001)
    b1, b2 = kw.get("betas", (0.9, 0.999))
    eps = kw.get("eps", 1e-8)
    w, b = rng.normal(size=(2, 3)), rng.normal(size=(4,))
    x, y = rng.normal(size=(2, 3)), rng.normal(size=(2, 3))
    m = Quad(w, b)
    opt = optim.Adam(m.parameters(), **kw)
    state = {k: [np.zeros_like(p), np.zeros_like(p)] for k, p in (("w", w), ("b", b))}
    cur = {"w": w, "b": b}
    for t in range(1, 7):
        opt.zero_grad()
        quad_loss(m, x, y).backward()
        opt.step()
        gw, gb = quad_grads(cur["w"], cur["b"], x, y)
        for k, g in (("w", gw), ("b", gb)):
            mm, vv = state[k]
            mm = b1 * mm + (1 - b1) * g
            vv = b2 * vv + (1 - b2) * g * g
            state[k] = [mm, vv]
            cur[k] = cur[k] - lr * (mm / (1 - b1 ** t)) / (np.sqrt(vv / (1 - b2 ** t)) + eps)
        close(m.w, cur["w"], rtol=1e-9)
        close(m.b, cur["b"], rtol=1e-9)
    close(opt.b1t, b1 ** 6, rtol=1e-12)
    close(opt.b2t, b2 ** 6, rtol=1e-12)
    close(opt.m[0], state["w"][0], rtol=1e-9)
    close(opt.v[1], state["b"][1], rtol=1e-9)


def test_adam_first_step_moves_by_lr(rng):
    """With bias correction the first Adam step is lr * sign(g) (up to eps)."""
    b = rng.normal(size=(5,))
    m = Quad(np.ones((1, 1)), b)
    opt = optim.Adam(m.parameters(), lr=0.01)
    (m.b * m.b).sum().backward()
    opt.step()
    close(m.b, b - 0.01 * np.sign(b), rtol=1e-6)
    close(m.w, [[1.0]])


def test_zero_grad(rng):
    m = Quad(rng.normal(size=(2, 2)), rng.normal(size=(2,)))
    opt = optim.SGD(m.parameters())
    quad_loss(m, np.ones((2, 2)), np.ones((2, 2))).backward()
    assert m.w.grad is not None and m.b.grad is not None
    opt.zero_grad()
    assert m.w.grad is None and m.b.grad is None


# -- modules ----------------------------------------------------------------------

def test_linear_forward_and_init(rng):
    lm.manual_seed(11)
    lin = nn.Linear(6, 3)
    w, b = lin.weight.numpy(), lin.bias.numpy()
    assert w.shape == (3, 6) and b.shape == (3,)
    assert (b == 0).all()
    bound = 1 / np.sqrt(6)
    assert (np.abs(w) <= bound).all() and np.abs(w).max() > 0.5 * bound
    x = rng.normal(size=(4, 6))
    close(lin(T(x)), x @ w.T + b)
    x3 = rng.normal(size=(2, 5, 6))
    close(lin(T(x3)), x3 @ w.T + b)
    x1 = rng.normal(size=(6,))
    close(lin(T(x1)), w @ x1 + b)


def test_linear_init_is_seeded():
    lm.manual_seed(4)
    a = nn.Linear(3, 2).weight.numpy()
    c = nn.Linear(3, 2).weight.numpy()
    lm.manual_seed(4)
    assert np.array_equal(nn.Linear(3, 2).weight.numpy(), a)
    assert not np.array_equal(a, c)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(4, 3)
        self.l2 = nn.Linear(3, 2)
        self.scale = lm.ones(2)
        self.blocks = [nn.Linear(2, 2), nn.Linear(2, 2)]
        self.extras = (lm.zeros(1),)
        self.note = "not a parameter"
        self.count = 3

    def __call__(self, x):
        return self.l2(F.relu(self.l1(x))) * self.scale


def test_parameters_and_named_parameters():
    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert names == ["l1.weight", "l1.bias", "l2.weight", "l2.bias", "scale",
                     "blocks.0.weight", "blocks.0.bias", "blocks.1.weight", "blocks.1.bias", "extras.0"]
    ps = net.parameters()
    assert len(ps) == 10
    assert ps[0] is net.l1.weight and ps[3] is net.l2.bias and ps[4] is net.scale
    assert [p.shape for p in ps[:4]] == [(3, 4), (3,), (2, 3), (2,)]
    assert all(p.is_param for p in ps[:5])


def test_tied_weight_is_one_parameter():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(3, 3)
            self.b = nn.Linear(3, 3)
            self.b.weight = self.a.weight

    t = Tied()
    ps = t.parameters()
    assert len(ps) == 3
    assert sum(p is t.a.weight for p in ps) == 1


def test_module_forward_matches_numpy(rng):
    net = Net()
    x = rng.normal(size=(5, 4))
    w1, b1, w2, b2 = (p.numpy() for p in net.parameters()[:4])
    close(net(T(x)), np.maximum(x @ w1.T + b1, 0) @ w2.T + b2)


def test_training_a_module_reduces_the_loss(rng):
    net = Net()
    opt = optim.Adam(net.parameters(), lr=0.05)
    x, y = T(rng.normal(size=(6, 4))), lm.tensor([0, 1, 1, 0, 1, 0])
    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(b < a for a, b in zip(losses, losses[1:]))


# -- the README examples ---------------------------------------------------------------

def run_example(name, capsys):
    lm.manual_seed(0)
    capsys.readouterr()
    runpy.run_path(os.path.join(EXAMPLES, name), run_name="__main__")
    out = capsys.readouterr().out
    rows = [line.split() for line in out.strip().splitlines()]
    assert [int(r[0]) for r in rows] == list(range(10))
    return [float(r[1]) for r in rows]


@pytest.fixture(scope="module")
def example_losses():
    return {}


@pytest.mark.parametrize("name", ["untyped.py", "typed.py", "mixed.py"])
def test_example_runs_and_learns(name, capsys, example_losses):
    losses = run_example(name, capsys)
    example_losses[name] = losses
    assert all(np.isfinite(losses))
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    # 10 classes, small random logits: the first loss is near log(10)
    assert abs(losses[0] - np.log(10)) < 0.5


def test_examples_print_identical_losses(capsys, example_losses):
    for name in ["untyped.py", "typed.py", "mixed.py"]:
        if name not in example_losses:
            example_losses[name] = run_example(name, capsys)
    assert example_losses["untyped.py"] == example_losses["typed.py"] == example_losses["mixed.py"]


def test_examples_do_not_write_next_to_themselves(capsys, tmp_path):
    before = sorted(os.listdir(os.path.join(EXAMPLES, ".lemma"))) if os.path.isdir(os.path.join(EXAMPLES, ".lemma")) else None
    run_example("untyped.py", capsys)
    after = sorted(os.listdir(os.path.join(EXAMPLES, ".lemma"))) if os.path.isdir(os.path.join(EXAMPLES, ".lemma")) else None
    assert before == after
    cache = os.environ["LEMMA_CACHE"]
    made = os.listdir(cache)
    assert len(made) == 1 and made[0].startswith("step-")
    assert {"spec.lm", "spec.cu", "report.txt"} <= set(os.listdir(os.path.join(cache, made[0])))
