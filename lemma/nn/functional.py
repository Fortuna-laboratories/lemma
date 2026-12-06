"""Neural-network functions over lemma tensors and their element equations."""

import numpy as np

from .. import core
from ..tensor import Tensor, _bidx, _broadcast, build, fresh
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
    a._real("maximum")
    b._real("maximum")
    left, right = a._v, b._v
    shape = _broadcast(left.shape, right.shape)
    def element(*i):
        return core.Max("k", 1, core.Read(right.name, _bidx(i, right.shape)), core.Read(left.name, _bidx(i, left.shape)))
    return Tensor(build(shape, element, [left, right], stop_gradient=True))


def _row(position: Tensor, x: Tensor, what: str):
    """The index tensor that names one row of x, and that row's number as an index expression."""
    if position.kind != "index" or core._size(position.shape) != 1:
        raise TypeError(f"{what} needs an index tensor with one element: the position of a row")
    if x.ndim < 1:
        raise ValueError(f"{what}: the tensor has no rows")
    y = position._v
    if y._data is not None and int(np.asarray(y._data).reshape(-1)[0]) >= x.shape[0]:
        raise IndexError(f"{what}: position {int(np.asarray(y._data).reshape(-1)[0])} is past the {x.shape[0]} rows")
    return y, core.IRead(y.name, (core.IConst(0),) * position.ndim)


def put_row(x: Tensor, position: Tensor, row: Tensor) -> Tensor:
    """x with one row replaced: out[r, *rest] = row[*rest] where r is the position, and
    x[r, *rest] at every other row. A cache of fixed capacity takes one more entry this way.
    `position` is an index tensor with one element, below the number of rows.

    A compiled function that returns one of its arguments updated like this takes that
    argument's storage for the result, so that the row can be written in place: after the
    call the tensor that was passed in gives an error where it is read, and the tensor the
    call returned is the cache. Called eagerly, the argument is left as it was."""
    x._real("put_row")
    row._real("put_row")
    if row.shape != x.shape[1:]:
        raise ValueError(f"put_row: a row of shape {row.shape} into rows of shape {x.shape[1:]}")
    v, r = x._v, row._v
    y, at = _row(position, x, "put_row")
    return Tensor(build(x.shape, lambda *i: core.Select(i[0], at, core.Read(r.name, i[1:]), core.Read(v.name, i)),
                        [v, r, y]))


def sum_upto(x: Tensor, last: Tensor) -> Tensor:
    """out[*rest] = x[0, *rest] + ... + x[last, *rest]: the sum of the rows up to and including
    the one at `last`, an index tensor with one element. Rows after it are not read."""
    x._real("sum_upto")
    v = x._v
    y, at = _row(last, x, "sum_upto")
    count = core.IBin("+", at, core.IConst(1))

    def g(*i):
        k = fresh("k")
        return core.Sum(k, count, core.Read(v.name, (core.IVar(k), *i)))

    return Tensor(build(x.shape[1:], g, [v, y]))


def max_upto(x: Tensor, last: Tensor) -> Tensor:
    """The largest of the rows up to and including the one at `last`, element by element:
    row 0, then the maximum with each of rows 1 .. last. Rows after it are not read."""
    x._real("max_upto")
    v = x._v
    y, at = _row(last, x, "max_upto")

    def g(*i):
        k = fresh("k")
        return core.Max(k, at, core.Read(v.name, (core.IBin("+", core.IVar(k), core.IConst(1)), *i)),
                        core.Read(v.name, (core.IConst(0), *i)))

    return Tensor(build(x.shape[1:], g, [v, y], stop_gradient=True))


def attention_upto(query: Tensor, keys: Tensor, values: Tensor, last: Tensor) -> Tensor:
    """Scaled dot-product attention of one query over the rows 0 .. last of a cache, with the
    max-shifted softmax of `causal_attention_row`. The cache has its rows along the first
    axis and a fixed capacity; rows after `last` hold whatever they hold and are not read."""
    scale = query.shape[-1] ** -0.5
    scores = (query * keys).sum(-1, keepdim=True) * scale
    exps = (scores - max_upto(scores, last)).exp()
    return sum_upto((exps / sum_upto(exps, last)) * values, last)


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
