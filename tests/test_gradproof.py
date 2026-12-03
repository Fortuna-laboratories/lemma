"""grad.py against a proof: for real losses, Bend derives that the gradients are the derivative.

The accepts show the claim is derived for real losses. The refusals are the
point: break any reverse rule, any row of the derivative table, the scatter,
or the statement itself, and nothing is committed.
"""
from dataclasses import replace
import re

import numpy as np
import pytest

import lemma as lm
from lemma import core, grad, gradcheck, gradproof, nn
from lemma.core import Add, Const, Fn, Mul, Neg, Read, Select, Sum, mul, neg
import lemma.nn.functional as F

from conftest import HAVE_BEND, T

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


@pytest.fixture
def results(monkeypatch):
    """Every verdict `gradproof.check` returns during the test."""
    seen = []
    check = gradproof.check

    def recording(*args, **kwargs):
        seen.append(check(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(gradproof, "check", recording)
    return seen


def derived(result):
    """Bend accepted, and what it accepted is the claim over the two programs."""
    return result.ok and result.claim is not None and "K.value" in result.claim


def classifier():
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)) if hasattr(nn, "Sequential") else None
    x = T([[0.7, -0.5, 0.1], [1.0, 0.3, -0.2], [0.2, 0.9, 0.4]])
    labels = lm.tensor([1, 0, 1])
    if model is None:
        first, second = nn.Linear(3, 4), nn.Linear(4, 2)
        return (first, second), F.cross_entropy(second(first(x).relu()), labels)
    return model, F.cross_entropy(model(x), labels)


def test_a_classifier_loss_is_proved(results):
    model, loss = classifier()
    gradproof.backward(loss)
    assert len(results) == 1 and derived(results[0])
    # the claim is about the two scalars, for every input and every direction
    assert "law same0" in results[0].claim


def test_every_scalar_function_is_proved(results):
    h = nn.Module()
    h.a = T([0.6, 1.1, 1.7, 0.9])
    gradproof.backward((h.a.exp() * h.a.log() + h.a.sqrt() - 1.0 / h.a + (h.a - 1.0).relu()).sum())
    assert derived(results[0])


def test_a_parameter_read_twice_and_a_second_pass_are_proved(results):
    h = nn.Module()
    h.w = T([[0.5, -1.0], [2.0, 0.25]])
    x = T([[1.0, 2.0], [3.0, -1.0]])
    loss = ((x @ h.w) @ h.w * h.w).sum()
    gradproof.backward(loss)
    first = h.w.grad.numpy()
    gradproof.backward(loss)                 # accumulates; the claim is about this pass's gradients
    assert [derived(r) for r in results] == [True, True]
    np.testing.assert_allclose(h.w.grad.numpy(), 2 * first)


def test_label_lookup_and_held_fixed_tensors_are_proved(results):
    h = nn.Module()
    h.x = T([[0.1, 0.4, -0.3], [0.9, -0.2, 0.5]])
    labels = lm.tensor([2, 0])
    gradproof.backward(F.cross_entropy(h.x, labels))     # its row maximum is held fixed
    gradproof.backward((h.x.pick(labels) * T([2.0, -3.0])).sum())
    assert [derived(r) for r in results] == [True, True]


def test_the_gradient_of_a_gradient_is_proved(results):
    h = nn.Module()
    h.a = T([0.5, 1.0, 1.5, 2.0])
    gradproof.backward((h.a * h.a * h.a).sum())
    g = h.a.grad
    h.a.grad = None
    gradproof.backward((g * g).sum())
    assert [derived(r) for r in results] == [True, True]
    np.testing.assert_allclose(h.a.grad.numpy(), 36 * np.array([0.5, 1.0, 1.5, 2.0]) ** 3)


def test_degenerate_losses(results):
    h = nn.Module()
    h.w = T(2.0)
    gradproof.backward(h.w)                  # d w / d w = 1
    assert derived(results[0]) and h.w.grad.item() == 1.0
    gradproof.backward(T([1.0, 2.0]).sum())  # no parameter: nothing to claim
    assert results[1].ok and results[1].claim is None


def test_proved_while_tracing(results):
    model = nn.Linear(2, 1)

    @lm.compile(model="test/model", effort="high")
    def derivative(x):
        gradproof.backward(model(x).relu().sum())
        return model.weight.grad

    x = T([[1.0, 2.0]])
    expected = x.numpy() * (model(x).numpy()[0, 0] > 0)
    np.testing.assert_allclose(derivative(x).numpy(), expected)
    assert len(results) == 1 and derived(results[0])


def test_the_statement_for_a_small_loss(monkeypatch):
    """Pins `gradproof.pair`, the trusted part: the two programs the claim equates."""
    h = nn.Module()
    h.w = T([0.5, -1.0, 2.0])
    x = T([[1.0, 2.0, 3.0], [0.0, 1.0, -1.0]])
    loss = (x * h.w).sum(-1).exp().sum()
    stated = []
    pair = gradproof.pair
    monkeypatch.setattr(gradproof, "pair", lambda *a: stated.append(pair(*a)) or stated[-1])
    gradproof.backward(loss)
    names: dict[str, str] = {}

    def stable(program):
        return re.sub(r"t\d+", lambda m: names.setdefault(m[0], "xwabcdefghijk"[len(names)]), program.text())

    spec, cand = stated[0]
    assert stable(spec) == """\
input x: real[2,3]
input w: real[3]
input d_w: real[3]
def a[v0:2, v1:3] = x[v0, v1] * w[v1]
def b[v0:2] = sum[v1:3](a[v0, v1])
def c[v0:2] = exp(b[v0])
def d[] = sum[v0:2](c[v0])
def d_a[v0:2, v1:3] = x[v0, v1] * d_w[v1]
def d_b[v0:2] = sum[v1:3](d_a[v0, v1])
def d_c[v0:2] = exp(b[v0]) * d_b[v0]
def d_d[] = sum[v0:2](d_c[v0])
def ret[] = d_d[]
output ret
"""
    # the candidate: what the gradient needs of the loss, the reverse pass, gradient times direction
    assert stable(cand) == """\
input x: real[2,3]
input w: real[3]
input d_w: real[3]
def a[v0:2, v1:3] = x[v0, v1] * w[v1]
def b[v0:2] = sum[v1:3](a[v0, v1])
def c[v0:2] = exp(b[v0])
def e[v0:2] = 1.0
def f[v0:2] = e[v0] * exp(b[v0])
def g[v0:2, v1:3] = f[v0]
def h[v0:3] = sum[v1:2](g[v1, v0] * x[v1, v0])
def ret[] = sum[v0:3](h[v0] * d_w[v0])
output ret
"""


def test_a_read_at_a_constant_index_is_proved_from_a_stated_bound(results):
    h = nn.Module()
    h.taps = T([[0.5, -1.0], [2.0, 0.25], [1.5, 0.75]])
    x = T(np.arange(20.0).reshape(2, 5, 2))
    gradproof.backward((x[:, :-2] * h.taps[0] + x[:, 1:-1] * h.taps[1] + x[:, 2:] * h.taps[2]).sum())
    assert derived(results[0])
    # index 1 and index 2 of the three taps: stated, and nothing else of the kind
    stated = sorted(set(re.findall(r"~(below_\d+_\d+):", results[0].claim)))
    assert stated == ["below_1_3", "below_2_3"]


def test_a_transformer_layer_is_proved(results):
    """Attention over a growing prefix, normalization and the MLP, with every weight shared across positions."""
    from examples.transformer import TransformerLayer

    layer = TransformerLayer(4, 2, 6)
    first, second = layer(T(np.linspace(-1.0, 1.0, 16).reshape(2, 2, 4)))
    gradproof.backward(((first * first).sum() + (second * second).sum()))
    assert derived(results[0])
    assert all(p.grad is not None for p in layer.parameters())


def test_a_read_that_needs_a_bound_is_refused_not_checked_otherwise():
    h = nn.Module()
    h.a = T(np.arange(8.0).reshape(2, 4))
    with pytest.raises(gradproof.Unproved, match="in-bounds"):
        gradproof.backward((h.a.flatten() * T(np.arange(8.0))).sum())
    assert h.a.grad is None


# -- refusals ---------------------------------------------------------------------------


def refused(loss, parameters):
    with pytest.raises(gradproof.Unproved) as caught:
        gradproof.backward(loss)
    assert all(p.grad is None for p in parameters)
    return caught.value.result


def mutant(kind):
    """`grad.adjoints` with one rule wrong."""
    def adjoints(e, seed, binders, want, out):
        if isinstance(e, (Const, core.Rand)):
            return
        if isinstance(e, Read):
            if e.tensor in want:
                out.append((e, seed, binders))
        elif isinstance(e, Add):
            adjoints(e.a, seed, binders, want, out)
            adjoints(e.b, neg(seed) if kind == "add" else seed, binders, want, out)
        elif isinstance(e, Mul):
            adjoints(e.a, mul(seed, e.b), binders, want, out)
            adjoints(e.b, mul(seed, e.b if kind == "mul" else e.a), binders, want, out)
        elif isinstance(e, Neg):
            adjoints(e.a, seed if kind == "neg" else neg(seed), binders, want, out)
        elif isinstance(e, Fn):
            adjoints(e.a, seed if kind == "fn" else mul(seed, grad._dfn(e.name, e.a)), binders, want, out)
        elif isinstance(e, Sum):
            adjoints(e.init, seed, binders, want, out)
            adjoints(e.body, mul(seed, Const(2.0)) if kind == "sum" else seed, binders + ((e.var, e.size),), want, out)
        elif isinstance(e, Select):
            a, b = Select(e.i, e.j, seed, core.ZERO), Select(e.i, e.j, core.ZERO, seed)
            adjoints(e.a, b if kind == "select" else a, binders, want, out)
            adjoints(e.b, a if kind == "select" else b, binders, want, out)
        else:
            raise TypeError(e)
    return adjoints


def every_rule():
    """A loss whose definitions use every node of the calculus on the way to a parameter.
    The selection comes from differentiating through an earlier gradient of a label lookup."""
    h = nn.Module()
    h.w = T([[0.5, -1.0, 0.3], [2.0, 0.25, -0.7]])
    x = T([[1.0, 2.0], [0.5, 3.0], [-1.0, 1.5]])
    labels = lm.tensor([2, 0])
    picked = h.w.pick(labels)
    (picked * picked).sum().backward()
    g = h.w.grad
    h.w.grad = None
    scores = (h.w @ x).exp() - h.w.sum(-1)
    return h, (scores * scores).sum() + (g * g).sum() + F.cross_entropy(h.w, labels)


def test_the_loss_used_for_the_refusals_is_proved(results):
    h, loss = every_rule()
    gradproof.backward(loss)
    assert derived(results[0])


@pytest.mark.parametrize("kind", ["add", "mul", "neg", "fn", "sum", "select"])
def test_a_wrong_reverse_rule_is_refused(monkeypatch, kind):
    h, loss = every_rule()
    monkeypatch.setattr(grad, "adjoints", mutant(kind))
    refused(loss, [h.w])


@pytest.mark.parametrize("name", ["exp", "log", "recip", "sqrt", "relu"])
def test_a_wrong_row_of_the_derivative_table_is_refused(monkeypatch, name):
    h = nn.Module()
    h.a = T([0.6, 1.1, 1.7])
    x = h.a - 0.5
    loss = {"exp": x.exp(), "log": x.log(), "recip": 1.0 / x, "sqrt": x.sqrt(), "relu": x.relu()}[name].sum()
    table = grad._dfn
    monkeypatch.setattr(grad, "_dfn", lambda n, x: Fn("exp", Neg(x)) if n == name else table(n, x))
    result = refused(loss, [h.a])
    assert result.reason == "bend rejected the derivation of the claim"


def test_a_wrong_scatter_is_refused(monkeypatch):
    h, loss = every_rule()
    contribution = grad._contribution

    def shifted(out, gout, read, adj, binders, target):
        # every contribution lands on the right tensor, without its upstream gradient
        return contribution(out, None, read, adj, binders, target)

    monkeypatch.setattr(grad, "_contribution", shifted)
    refused(loss, [h.w])


def test_bend_refuses_a_gradient_that_is_not_the_one_derived(monkeypatch):
    """The derivation is written for what grad.py did. State the claim for a gradient
    that differs in one definition: it is Bend that says no."""
    h, loss = every_rule()
    pair = gradproof.pair

    def doubled(root, cells, updates):
        spec, cand = pair(root, cells, updates)
        shared = {d.name for d in spec.defs}
        victim = next(d for d in cand.defs if d.name not in shared)
        defs = [replace(d, body=Mul(Const(2.0), d.body)) if d is victim else d for d in cand.defs]
        return spec, core.Program(cand.inputs, defs, cand.outputs)

    monkeypatch.setattr(gradproof, "pair", doubled)
    assert refused(loss, [h.w]).reason == "bend rejected the derivation of the claim"


def test_bend_refuses_when_the_definition_of_the_derivative_changes(monkeypatch):
    """The same gradients against a different forward rule (here the product rule
    without its second term) are not a derivative."""
    h, loss = every_rule()
    tangent = gradcheck._tangent

    def wrong(expr, active):
        if isinstance(expr, Mul):
            return core.mul(wrong(expr.a, active), expr.b)
        if isinstance(expr, (Add, Neg, Sum, Select, Fn)):
            fields = {f: wrong(getattr(expr, f), active) for f in ("a", "b", "body", "init")
                      if isinstance(getattr(expr, f, None), core.Expr)}
            if isinstance(expr, Add):
                return core.add(fields["a"], fields["b"])
            if isinstance(expr, Neg):
                return core.neg(fields["a"])
            if isinstance(expr, Sum):
                return Sum(expr.var, expr.size, fields["body"], fields["init"])
            if isinstance(expr, Select):
                return Select(expr.i, expr.j, fields["a"], fields["b"])
            return core.mul(grad._dfn(expr.name, expr.a), fields["a"])
        return tangent(expr, active)

    monkeypatch.setattr(gradcheck, "_tangent", wrong)
    assert refused(loss, [h.w]).reason == "bend rejected the derivation of the claim"
