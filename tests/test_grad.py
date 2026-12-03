"""2. Autodiff: finite differences are the ground truth."""
import numpy as np
import pytest

import lemma as lm
from lemma import einsum, nn, rearrange
import lemma.nn.functional as F

from conftest import T, close


class Holder(nn.Module):
    """Parameters are the tensors a Module holds; this holds whatever it is given."""

    def __init__(self, **arrays):
        super().__init__()
        for name, a in arrays.items():
            setattr(self, name, T(a))


def fd_check(arrays: dict, loss_fn, eps=1e-6, rtol=2e-6, atol=1e-8):
    """Compare backward() with central differences, for every element of every parameter."""
    h = Holder(**arrays)
    loss = loss_fn(h)
    assert loss.shape == ()
    loss.backward()
    grads = {}
    for name in arrays:
        g = getattr(h, name).grad
        grads[name] = np.zeros_like(np.asarray(arrays[name], dtype=float)) if g is None else g.numpy()
    for name, a in arrays.items():
        a = np.asarray(a, dtype=np.float64)
        p = getattr(h, name)
        num = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            vals = []
            for sign in (+1, -1):
                b = a.copy()
                b[idx] += sign * eps
                p.assign(T(b))
                vals.append(loss_fn(h).item())
            num[idx] = (vals[0] - vals[1]) / (2 * eps)
        p.assign(T(a))
        assert grads[name].shape == a.shape
        np.testing.assert_allclose(grads[name], num, rtol=rtol, atol=atol, err_msg=f"d loss / d {name}")
    return grads


def away_from_zero(rng, shape, lo=0.2, hi=1.5):
    return rng.uniform(lo, hi, shape) * rng.choice([-1.0, 1.0], shape)


def test_elementwise_arithmetic(rng):
    arrays = dict(a=rng.uniform(0.5, 2, (3, 4)), b=rng.uniform(0.5, 2, (3, 4)))
    fd_check(arrays, lambda h: ((h.a * h.b - h.a / h.b + 2.0 * h.a - h.b / 3.0 + 1.5 / h.a) * (-h.b)).sum())


def test_exp_log_sqrt(rng):
    arrays = dict(a=rng.uniform(0.5, 2, (5,)))
    fd_check(arrays, lambda h: (h.a.exp() * h.a.log() + h.a.sqrt()).sum())


def test_broadcasting(rng):
    arrays = dict(a=rng.normal(size=(3, 4)), b=rng.normal(size=(4,)), c=rng.normal(size=(3, 1)),
                  s=rng.normal(size=()))
    g = fd_check(arrays, lambda h: ((h.a + h.b) * h.c * h.s + h.b * h.s).sum())
    assert g["b"].shape == (4,) and g["c"].shape == (3, 1) and g["s"].shape == ()


def test_broadcast_leading_axes(rng):
    arrays = dict(a=rng.normal(size=(2, 1, 4)), b=rng.normal(size=(3, 1)))
    fd_check(arrays, lambda h: ((h.a * h.b).exp()).mean())


def test_relu(rng):
    arrays = dict(a=away_from_zero(rng, (4, 5)))
    g = fd_check(arrays, lambda h: (h.a.relu() * h.a).sum())
    assert (g["a"][arrays["a"] < 0] == 0).all()


def test_relu_derivative_at_zero_is_zero():
    h = Holder(a=[-1.0, 0.0, 0.0, 2.0])
    h.a.relu().sum().backward()
    assert h.a.grad.numpy().tolist() == [0.0, 0.0, 0.0, 1.0]
    h2 = Holder(a=[0.0, 0.0])
    (F.relu(h2.a) * 3.0).sum().backward()
    assert h2.a.grad.numpy().tolist() == [0.0, 0.0]


@pytest.mark.parametrize("dim,keepdim", [(None, False), (0, False), (1, True), (-1, False), (2, True)])
def test_sum_and_mean(rng, dim, keepdim):
    arrays = dict(a=rng.normal(size=(2, 3, 4)))
    w = rng.normal(size=np.asarray(arrays["a"]).sum(axis=dim, keepdims=keepdim).shape)
    fd_check(arrays, lambda h: (h.a.mean(dim, keepdim=keepdim) * T(w)).sum())
    fd_check(arrays, lambda h: (h.a.sum(dim, keepdim=keepdim) * T(w)).sum())


def test_mean_gradient_value():
    h = Holder(a=np.ones((2, 5)))
    h.a.mean().backward()
    close(h.a.grad, np.full((2, 5), 0.1))


def test_softmax_and_log_softmax(rng):
    arrays = dict(a=rng.normal(size=(3, 4)))
    w = rng.normal(size=(3, 4))
    fd_check(arrays, lambda h: (F.softmax(h.a) * T(w)).sum())
    fd_check(arrays, lambda h: (F.log_softmax(h.a) * T(w)).sum())
    fd_check(arrays, lambda h: (F.softmax(h.a, dim=0) * T(w)).sum())


@pytest.mark.parametrize("shift", [0.0, 1000.0, -1000.0])
def test_extreme_logits_have_finite_losses_and_shift_invariant_gradients(shift):
    # The target in row 0 is 2000 below the maximum. Computing its
    # log-probability by taking log(softmax) would lose it to underflow.
    logits = np.array([[-1000., 1000., 1000.], [1., 2., 3.]])
    target = np.array([0, 1])
    h = Holder(a=logits + shift)
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    close(F.log_softmax(h.a), logp)
    close(F.softmax(h.a), np.exp(logp))
    loss = F.cross_entropy(h.a, lm.tensor(target))
    close(loss, -logp[np.arange(2), target].mean())
    loss.backward()
    expected = (np.exp(logp) - np.eye(3)[target]) / 2
    close(h.a.grad, expected)


def test_log(rng):
    arrays = dict(a=rng.uniform(0.5, 3.0, (6,)))
    g = fd_check(arrays, lambda h: h.a.log().sum())
    np.testing.assert_allclose(g["a"], 1.0 / arrays["a"], rtol=1e-12)


def test_pick(rng):
    arrays = dict(a=rng.normal(size=(4, 5)))
    y = np.array([1, 1, 4, 0])
    w = rng.normal(size=(4,))
    g = fd_check(arrays, lambda h: (h.a.pick(lm.tensor(y)) * T(w)).sum())
    expected = np.zeros((4, 5))
    expected[np.arange(4), y] = w
    np.testing.assert_allclose(g["a"], expected, atol=1e-14)


def test_pick_3d(rng):
    arrays = dict(a=rng.normal(size=(2, 3, 4)))
    y = rng.integers(0, 4, size=(2, 3))
    fd_check(arrays, lambda h: (h.a.pick(lm.tensor(y)) * h.a.sum(-1)).sum())


def test_cross_entropy(rng):
    arrays = dict(z=rng.normal(size=(4, 6)))
    y = np.array([5, 0, 3, 3])
    g = fd_check(arrays, lambda h: F.cross_entropy(h.z, lm.tensor(y)))
    e = np.exp(arrays["z"])
    sm = e / e.sum(-1, keepdims=True)
    sm[np.arange(4), y] -= 1
    np.testing.assert_allclose(g["z"], sm / 4, rtol=1e-10)      # the textbook formula


def test_einsum(rng):
    arrays = dict(q=rng.normal(size=(2, 3, 4)), k=rng.normal(size=(2, 5, 4)))
    w = rng.normal(size=(2, 3, 5))
    g = fd_check(arrays, lambda h: (einsum("b t d, b s d -> b t s", h.q, h.k) * T(w)).sum())
    np.testing.assert_allclose(g["q"], np.einsum("bts,bsd->btd", w, arrays["k"]), rtol=1e-10)


def test_einsum_same_tensor_twice(rng):
    arrays = dict(a=rng.normal(size=(3, 3)))
    g = fd_check(arrays, lambda h: einsum("i j, j k -> i k", h.a, h.a).sum())
    a = arrays["a"]
    one = np.ones((3, 3))
    np.testing.assert_allclose(g["a"], one @ a.T + a.T @ one, rtol=1e-10)


def test_einsum_summing_a_shared_axis(rng):
    arrays = dict(a=rng.normal(size=(3, 4)), b=rng.normal(size=(3, 4)))
    fd_check(arrays, lambda h: einsum("i j, i j ->", h.a, h.b) * einsum("i j, i j -> j", h.a, h.b).sum())


def test_flatten_and_rearrange(rng):
    arrays = dict(a=rng.normal(size=(2, 3, 4)))
    w = rng.normal(size=(2, 12))
    g = fd_check(arrays, lambda h: (h.a.flatten(1) * T(w)).sum())
    np.testing.assert_allclose(g["a"], w.reshape(2, 3, 4), atol=1e-14)
    w2 = rng.normal(size=(8, 3))
    g = fd_check(arrays, lambda h: (rearrange(h.a, "b t d -> (d b) t") * T(w2)).sum())
    np.testing.assert_allclose(g["a"], w2.reshape(4, 2, 3).transpose(1, 2, 0), atol=1e-14)
    fd_check(arrays, lambda h: (h.a.flatten() * h.a.flatten(0, 1).flatten()).sum())


def test_linear(rng):
    lm.manual_seed(2)
    lin = nn.Linear(5, 3)
    w0, b0 = lin.weight.numpy(), rng.normal(size=(3,))
    lin.bias.assign(T(b0))
    x = rng.normal(size=(4, 5))
    t = rng.normal(size=(4, 3))

    def loss():
        return (lin(T(x)) * T(t)).sum()

    loss().backward()
    np.testing.assert_allclose(lin.weight.grad.numpy(), t.T @ x, rtol=1e-12)
    np.testing.assert_allclose(lin.bias.grad.numpy(), t.sum(0), rtol=1e-12)
    np.testing.assert_allclose(loss().item(), ((x @ w0.T + b0) * t).sum(), rtol=1e-12)


def test_linear_finite_differences(rng):
    """Through nn.Linear.__call__ itself (typed einsum[*Bs, O] plus the broadcast bias),
    with one and with two batch axes."""
    for xshape in [(4, 5), (2, 3, 5)]:
        lm.manual_seed(3)
        lin = nn.Linear(5, 3)
        lin.bias.assign(T(rng.normal(size=(3,))))
        x = rng.normal(size=xshape)
        t = rng.normal(size=xshape[:-1] + (3,))

        def loss():
            out = lin(T(x))
            return (out * out * T(t)).sum() + F.cross_entropy(out, lm.tensor(np.zeros(xshape[:-1], dtype=int)))

        loss().backward()
        for p in (lin.weight, lin.bias):
            base = p.numpy()
            num = np.zeros_like(base)
            for idx in np.ndindex(base.shape):
                vals = []
                for sign in (+1, -1):
                    b = base.copy()
                    b[idx] += sign * 1e-6
                    p.assign(T(b))
                    vals.append(loss().item())
                num[idx] = (vals[0] - vals[1]) / 2e-6
            p.assign(T(base))
            assert p.grad.shape == base.shape
            np.testing.assert_allclose(p.grad.numpy(), num, rtol=2e-6, atol=1e-8)


def test_mlp_end_to_end(rng):
    """Linear -> relu -> Linear -> cross entropy, on a batch with extra axes flattened."""
    x = rng.normal(size=(3, 2, 2, 2))
    y = np.array([0, 2, 1])
    arrays = dict(w1=away_from_zero(rng, (5, 8)), b1=rng.normal(size=(5,)),
                  w2=rng.normal(size=(3, 5)), b2=rng.normal(size=(3,)))

    def loss(h):
        hid = F.relu(einsum("b i, o i -> b o", T(x).flatten(1), h.w1) + h.b1)
        return F.cross_entropy(einsum("b i, o i -> b o", hid, h.w2) + h.b2, lm.tensor(y))

    g = fd_check(arrays, loss, rtol=1e-5)

    # the same gradient by hand
    xf = x.reshape(3, 8)
    pre = xf @ arrays["w1"].T + arrays["b1"]
    hid = np.maximum(pre, 0)
    z = hid @ arrays["w2"].T + arrays["b2"]
    e = np.exp(z)
    dz = e / e.sum(-1, keepdims=True)
    dz[np.arange(3), y] -= 1
    dz /= 3
    dh = (dz @ arrays["w2"]) * (pre > 0)
    np.testing.assert_allclose(g["w2"], dz.T @ hid, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(g["b2"], dz.sum(0), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(g["w1"], dh.T @ xf, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(g["b1"], dh.sum(0), rtol=1e-10, atol=1e-14)


def test_parameter_used_many_times(rng):
    arrays = dict(a=rng.uniform(0.5, 2, (3,)))
    g = fd_check(arrays, lambda h: (h.a * h.a * h.a + h.a.exp() * h.a).sum())
    a = arrays["a"]
    np.testing.assert_allclose(g["a"], 3 * a * a + np.exp(a) * (a + 1), rtol=1e-10)


def test_grads_accumulate_across_backward_calls(rng):
    a = rng.normal(size=(3, 2))
    h = Holder(a=a)
    (h.a * h.a).sum().backward()
    close(h.a.grad, 2 * a)
    (h.a * h.a).sum().backward()
    close(h.a.grad, 4 * a)
    (h.a * 3.0).sum().backward()
    close(h.a.grad, 4 * a + 3.0)


def test_same_loss_backward_twice_accumulates(rng):
    a = rng.normal(size=(4,))
    h = Holder(a=a)
    loss = (h.a.exp()).sum()
    loss.backward()
    loss.backward()
    close(h.a.grad, 2 * np.exp(a))


def test_unused_parameter_has_no_grad(rng):
    h = Holder(a=rng.normal(size=(3,)), b=rng.normal(size=(3,)))
    (h.a * 2.0).sum().backward()
    assert h.b.grad is None
    close(h.a.grad, np.full(3, 2.0))


def test_non_parameters_get_no_grad(rng):
    x = T(rng.normal(size=(3,)))
    h = Holder(a=rng.normal(size=(3,)))
    (h.a * x).sum().backward()
    assert x.grad is None
    close(h.a.grad, x.numpy())


def test_backward_needs_a_real_scalar(rng):
    h = Holder(a=rng.normal(size=(3,)))
    with pytest.raises(ValueError):
        (h.a * 2.0).backward()


def test_gradient_of_a_gradient(rng):
    """Gradients are ordinary tensors: a loss built from one can be differentiated again."""
    a = rng.uniform(0.5, 2.0, (4,))
    h = Holder(a=a)
    (h.a * h.a * h.a).sum().backward()
    g = h.a.grad
    close(g, 3 * a * a)
    h.a.grad = None
    (g * g).sum().backward()                    # d/da sum(9 a^4) = 36 a^3
    close(h.a.grad, 36 * a ** 3, rtol=1e-12)


def test_loss_that_is_a_parameter():
    """d p / d p = 1, and like every gradient it accumulates."""
    h = Holder(s=3.0, other=5.0)
    h.s.backward()
    assert h.s.grad is not None and h.s.grad.shape == ()
    close(h.s.grad, 1.0)
    assert h.other.grad is None
    h.s.backward()
    close(h.s.grad, 2.0)
    (h.s * h.s).backward()
    close(h.s.grad, 2.0 + 6.0)


def test_parameters_after_assign_have_values_of_their_own():
    """`p2.assign(p1)` copies the weights: p2 gets a value of its own, so the parameter a loss
    was built from is the one that receives its gradient."""
    w = np.array([1.0, 2.0, 3.0])
    m1, m2 = Holder(w=w), Holder(w=np.zeros(3))
    m2.w.assign(m1.w)                           # copy weights from one model to another
    assert m2.w._v is not m1.w._v
    close(m2.w, w)
    (m2.w * m2.w).sum().backward()
    first = (m1.w.grad, m2.w.grad)
    m1.w.grad = m2.w.grad = None
    (m1.w * m1.w).sum().backward()
    second = (m1.w.grad, m2.w.grad)
    assert first[1] is not None and first[0] is None
    close(first[1], 2 * w)
    assert second[0] is not None and second[1] is None
    close(second[0], 2 * w)
    # a loss over both: each handle gets its own partial derivative
    m1.w.grad = m2.w.grad = None
    (m1.w * m2.w * m2.w + m1.w * 5.0).sum().backward()
    close(m1.w.grad, w * w + 5.0)
    close(m2.w.grad, 2 * w * w)
    # and the copy is a copy: updating one leaves the other alone
    m1.w.assign(T(w * 10))
    close(m2.w, w)


def test_assign_drops_the_history_of_the_assigned_value():
    """Outside a trace the new value has no definition: a gradient does not flow through assign."""
    h = Holder(a=[1.0, 2.0], b=[0.0, 0.0])
    h.b.assign(h.a * 3.0)
    (h.b * h.b).sum().backward()
    assert h.a.grad is None
    close(h.b.grad, [6.0, 12.0])


def test_two_parameter_handles_on_one_value_are_refused():
    """Gradients are found by value: two distinct handles holding the very same Value cannot be
    told apart, so backward() refuses instead of giving the gradient to one of them at random."""
    w = np.array([1.0, 2.0, 3.0])
    m1, m2 = Holder(w=w), Holder()
    m2.w = lm.Tensor(m1.w._v)                   # a second handle on the same value
    try:
        assert m2.w is not m1.w and m2.w._v is m1.w._v
        for loss in (lambda: (m1.w * m1.w).sum(), lambda: (m2.w * 2.0).sum(), lambda: Holder(z=[1.0]).z.sum()):
            with pytest.raises(RuntimeError, match="two parameters hold the same value.*store the same Tensor in both"):
                loss().backward()
        assert m1.w.grad is None and m2.w.grad is None
    finally:
        m2.w.assign(T(w))                       # un-share: PARAMS is global, and every backward() checks it
    (m1.w * m2.w).sum().backward()
    close(m1.w.grad, w)
    close(m2.w.grad, w)


def test_the_same_tensor_in_two_places_is_one_parameter():
    """The supported way to tie weights: one handle, stored twice."""
    w = np.array([1.0, 2.0, 3.0])
    m1, m2 = Holder(w=w), Holder()
    m2.w = m1.w
    (m1.w * m2.w).sum().backward()
    close(m1.w.grad, 2 * w)
    assert m2.w.grad is m1.w.grad


def test_sharing_a_value_inside_a_compiled_function_is_refused_by_backward():
    """Inside a trace assign() shares the value (the tracer needs to see where it came from), so a
    backward() after `p2.assign(p1)` meets two parameters on one value."""
    w = np.array([1.0, 2.0, 3.0])
    m1, m2 = Holder(w=w), Holder(w=np.zeros(3))

    @lm.compile(model="test/model", effort="high")
    def f(x):
        m2.w.assign(m1.w)
        loss = (m2.w * m2.w * x).sum()
        loss.backward()
        return loss

    with pytest.raises(RuntimeError, match="two parameters hold the same value"):
        f(T(np.ones(3)))
    assert m1.w._v is not m2.w._v
    (m1.w * m1.w).sum().backward()
    close(m1.w.grad, 2 * w)


# -- parameters in list attributes -----------------------------------------------------------------

class Stack(nn.Module):
    def __init__(self, ws, bs):
        super().__init__()
        self.ws = [T(w) for w in ws]            # a list of tensors
        self.bs = tuple(T(b) for b in bs)       # and a tuple

    def __call__(self, x):
        for w, b in zip(self.ws, self.bs):
            x = (einsum("b i, o i -> b o", x, w) + b).relu()
        return x


def test_parameters_in_a_list_attribute_receive_gradients(rng):
    ws = [away_from_zero(rng, (4, 3)), away_from_zero(rng, (2, 4))]
    bs = [rng.uniform(0.5, 1.0, (4,)), rng.uniform(0.5, 1.0, (2,))]
    x = rng.uniform(0.5, 1.5, (5, 3))
    m = Stack(ws, bs)
    assert [n for n, _ in m.named_parameters()] == ["ws.0", "ws.1", "bs.0", "bs.1"]
    assert all(p.is_param for p in m.parameters())

    def loss_of(ws, bs):
        return (Stack(ws, bs)(T(x)) * Stack(ws, bs)(T(x))).sum().item()

    out = m(T(x))
    (out * out).sum().backward()
    for group, attr in ((ws, "ws"), (bs, "bs")):
        for k, base in enumerate(group):
            g = getattr(m, attr)[k].grad
            assert g is not None and g.shape == base.shape, f"{attr}[{k}] got no gradient"
            num = np.zeros_like(base)
            for idx in np.ndindex(base.shape):
                vals = []
                for sign in (+1, -1):
                    moved = [a.copy() for a in ws], [a.copy() for a in bs]
                    moved[attr == "bs"][k][idx] += sign * 1e-6
                    vals.append(loss_of(*moved))
                num[idx] = (vals[0] - vals[1]) / 2e-6
            np.testing.assert_allclose(g.numpy(), num, rtol=2e-6, atol=1e-8, err_msg=f"d loss / d {attr}[{k}]")


def test_parameters_in_a_list_attribute_by_hand():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ws = [T([1.0, 2.0]), T([3.0, 4.0])]
            self.unused = [T([9.0, 9.0])]

    m = M()
    (m.ws[0] * m.ws[1] * m.ws[1]).sum().backward()
    close(m.ws[0].grad, [9.0, 16.0])
    close(m.ws[1].grad, [6.0, 16.0])
    assert m.unused[0].grad is None


def test_modules_in_a_list_attribute_receive_gradients(rng):
    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(3, 4), nn.Linear(4, 2)]

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    lm.manual_seed(5)
    m = Seq()
    x, t = rng.normal(size=(6, 3)), rng.normal(size=(6, 2))
    (m(T(x)) * T(t)).sum().backward()
    w1, w2 = m.layers[0].weight.numpy(), m.layers[1].weight.numpy()
    np.testing.assert_allclose(m.layers[1].weight.grad.numpy(), t.T @ (x @ w1.T), rtol=1e-10)
    np.testing.assert_allclose(m.layers[1].bias.grad.numpy(), t.sum(0), rtol=1e-10)
    np.testing.assert_allclose(m.layers[0].weight.grad.numpy(), (t @ w2).T @ x, rtol=1e-10)
    np.testing.assert_allclose(m.layers[0].bias.grad.numpy(), (t @ w2).sum(0), rtol=1e-10)


def test_training_parameters_in_a_list_compiled_equals_uncompiled(rng):
    from lemma import optim

    def build():
        m = Stack([np.full((4, 3), 0.1), np.full((2, 4), 0.2)], [np.full(4, 0.5), np.full(2, 0.5)])
        opt = optim.SGD(m.parameters(), lr=0.05)

        def step(x):
            opt.zero_grad()
            loss = (m(x) * m(x)).sum()
            loss.backward()
            opt.step()
            return loss

        return m, step

    x = T(rng.uniform(0.5, 1.5, (5, 3)))
    m1, plain = build()
    m2, traced = build()
    start = [p.numpy() for p in m1.parameters()]
    step = lm.compile(traced, model="test/model", effort="high")
    for _ in range(3):
        np.testing.assert_allclose(step(x).item(), plain(x).item(), rtol=1e-10)
        for p, q in zip(m1.parameters(), m2.parameters()):
            np.testing.assert_allclose(q.numpy(), p.numpy(), rtol=1e-10)
    assert all(not np.array_equal(p.numpy(), s) for p, s in zip(m1.parameters(), start))   # every one of them learned


def test_tensor_appended_to_a_list_attribute_receives_gradients():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ws = [T([1.0, 2.0])]

    m = M()
    m.ws.append(T([3.0, 4.0]))
    assert [n for n, _ in m.named_parameters()] == ["ws.0", "ws.1"]
    (m.ws[0] * m.ws[1]).sum().backward()
    close(m.ws[0].grad, [3.0, 4.0])
    assert m.ws[1].grad is not None
    close(m.ws[1].grad, [1.0, 2.0])


def test_mutation_through_an_external_parameter_list_alias():
    weights = []
    m = nn.Module()
    m.ws = weights
    p = T([2.0, 3.0])
    weights.append(p)
    assert m.ws is weights
    (p * p).sum().backward()  # no call to parameters() or access to the list via the module
    close(p.grad, [4.0, 6.0])
    q = T([4.0, 5.0])
    weights[0] = q
    (q * q).sum().backward()
    close(q.grad, [8.0, 10.0])
    assert m.parameters() == [q]
