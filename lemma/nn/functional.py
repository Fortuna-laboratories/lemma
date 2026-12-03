"""Neural-network functions over lemma tensors and their element equations."""

from .. import core
from ..tensor import Tensor, build, fresh
from ..types import checked, einsum


@checked
def _linear[*Bs, I, O](x: Tensor[*Bs, I], weight: Tensor[O, I]) -> Tensor[*Bs, O]:
    return einsum[*Bs, O](weight, x)


@checked
def _affine[*Bs, I, O](x: Tensor[*Bs, I], weight: Tensor[O, I], bias: Tensor[O]) -> Tensor[*Bs, O]:
    return einsum[*Bs, O](x, weight) + bias


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """x @ weight.T + bias, with the weight stored (out, in) as PyTorch stores it."""
    return _linear(x, weight) if bias is None else _affine(x, weight, bias)


def relu(x: Tensor) -> Tensor:
    return x.relu()


def silu(x: Tensor) -> Tensor:
    """x * sigmoid(x)."""
    return x / (1.0 + (-x).exp())


def embedding(weight: Tensor, index: Tensor) -> Tensor:
    """out[*bs, *rest] = weight[index[*bs], *rest]: one entry of the table per index. The table's
    entries are rows (a table of two axes), single numbers, or tensors of any shape."""
    weight._real("embedding")
    if index.kind != "index":
        raise TypeError("embedding needs an index tensor")
    if weight.ndim < 1:
        raise ValueError("embedding: the table has an axis to look up along")
    w, y = weight._v, index._v
    n = index.ndim
    return Tensor(build(index.shape + weight.shape[1:],
                        lambda *i: core.Read(w.name, (core.IRead(y.name, i[:n]), *i[n:])), [w, y]))


def routed_linear(x: Tensor, weight: Tensor, index: Tensor) -> Tensor:
    """A linear layer picked by index from a stack of them, without bias:

        out[*bs, o] = sum over i of weight[index[*bs], o, i] * x[.., i]

    `weight` is stored (layers, out, in). `x` has the axes of `index` and then the features;
    or it lacks the last axis of `index`, and then every pick along that axis reads the same
    row, as the experts chosen for one token all read that token."""
    weight._real("routed_linear")
    x._real("routed_linear")
    if index.kind != "index":
        raise TypeError("routed_linear needs an index tensor")
    if weight.ndim != 3:
        raise ValueError("routed_linear: the weights have three axes (layers, out, in)")
    n = index.ndim
    shared = x.ndim == n
    if x.ndim not in (n, n + 1) or x.shape[:-1] != (index.shape[:-1] if shared else index.shape):
        raise ValueError(f"routed_linear: x of shape {x.shape} does not go with an index of shape {index.shape}")
    if x.shape[-1] != weight.shape[2]:
        raise ValueError(f"routed_linear: x has {x.shape[-1]} features, the layers take {weight.shape[2]}")
    w, y, v = weight._v, index._v, x._v
    k = fresh("a")

    def element(*i):
        row = i[:n - 1] if shared else i[:n]
        return core.Sum(k, weight.shape[2], core.Mul(core.Read(w.name, (core.IRead(y.name, i[:n]), i[n], core.IVar(k))),
                                                     core.Read(v.name, (*row, core.IVar(k)))))

    return Tensor(build(index.shape + (weight.shape[1],), element, [w, y, v]))


def _center_logits(x: Tensor, dim: int) -> Tensor:
    x._real("softmax")
    axis = x._dim(dim)
    v = x._v
    width = x.shape[axis]
    if width == 0:
        raise ValueError("softmax needs a nonempty reduction axis")
    shape = x.shape[:axis] + (1,) + x.shape[axis + 1:]

    def row_max(*i):
        k = fresh("k")
        before, after = i[:axis], i[axis + 1:]
        first = core.Read(v.name, before + (core.IConst(0),) + after)
        term = core.Read(v.name, before + (core.IVar(k),) + after)
        return core.Max(k, width, term, first)

    # Softmax and log-softmax are invariant to any common row shift, so
    # their derivative with respect to the shift is zero, including at ties.
    # Hold it fixed in AD while retaining the data dependency in the trace.
    shift = build(shape, row_max, [v], stop_gradient=True)
    return x - Tensor(shift)


def softmax[*Bs, N](x: Tensor[*Bs, N], dim: int = -1) -> Tensor[*Bs, N]:
    e = _center_logits(x, dim).exp()
    return e / e.sum(dim, keepdim=True)


def log_softmax[*Bs, N](x: Tensor[*Bs, N], dim: int = -1) -> Tensor[*Bs, N]:
    centered = _center_logits(x, dim)
    return centered - centered.exp().sum(dim, keepdim=True).log()


def cross_entropy(logits: Tensor, target: Tensor) -> Tensor:
    """Mean over the batch of -log softmax(logits)[target]."""
    return -log_softmax(logits).pick(target).mean()


def _maximum(a, b):
    # A one-element max reduction with a as its initial value is max(a, b).
    left, right = a._v, b._v
    return Tensor(build(a.shape, lambda *i: core.Max("k", 1, core.Read(right.name, i), core.Read(left.name, i)),
                        [left, right], stop_gradient=True))


def causal_attention_row(query, keys, values):
    """Scaled dot-product attention with max-shifted softmax over the visible prefix."""
    scale = query.shape[-1] ** -0.5
    logits = [(query * key).sum(-1, keepdim=True) * scale for key in keys]
    peak = logits[0]
    for score in logits[1:]:
        peak = _maximum(peak, score)
    exps = [(score - peak).exp() for score in logits]
    total = sum(exps)
    return sum((e / total) * value for e, value in zip(exps, values, strict=True))
