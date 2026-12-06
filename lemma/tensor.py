"""Tensors: the surface over the core calculus.

Every operation here builds one core `Def` ("element [i, j] of the result
equals ...") and evaluates it on the reference interpreter.  There is no
per-operation gradient and no per-operation kernel: `nn`, `F` and `optim` are
written on top of this file in the same style as user code.
"""
from __future__ import annotations

from contextvars import ContextVar
import itertools
import weakref
from typing import Any

import numpy as np

from . import core
from .core import (IConst, IExpr, IRead, IVar, Read, Const, Fn, Sum, Def, add, mul, neg)

_equations_only = ContextVar("lemma_equations_only", default=False)
_ids = itertools.count()
_TRACE: list["Trace"] = []
PARAMS: "weakref.WeakSet[Tensor]" = weakref.WeakSet()


def fresh(prefix: str = "a") -> str:
    return f"{prefix}{next(_ids)}"


class Value:
    """An immutable tensor value: a definition plus its evaluated elements."""
    __slots__ = ("name", "shape", "kind", "vars", "body", "parents", "_data", "device", "stop_gradient",
                 "moved", "__weakref__")

    def __init__(self, shape, kind, data, vars=None, body=None, parents=None, *, stop_gradient=False,
                 device=None):
        self.name = fresh("t")
        self.shape = tuple(shape)
        self.kind = kind
        self._data = data
        self.device = device        # a gpu.Resident, when a compiled call left the elements on the GPU
        self.moved = None           # the compiled function that took this value's storage for its result
        self.vars = vars
        self.body = body
        self.stop_gradient = stop_gradient
        self.parents = parents or {}
        if _TRACE:
            (_TRACE[-1].values if body is not None else _TRACE[-1].literals).append(self)

    @property
    def data(self):
        """The elements on the host, downloaded the first time they are asked for."""
        if self.moved is not None:
            raise RuntimeError(f"this tensor was passed to {self.moved}, which returned it with a row replaced: "
                               "the call took its storage. Use the tensor that call returned")
        if self._data is None and self.device is not None:
            self._data = self.device.download(self.shape, core.real_dtype())
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def as_def(self) -> Def:
        return Def(self.name, self.vars, self.shape, self.body)

    def detach(self) -> None:
        self.vars = self.body = None
        self.parents = {}


class Trace:
    """Records every value defined while it is active."""
    def __init__(self):
        self.values: list[Value] = []      # defined during the trace
        self.literals: list[Value] = []    # created from data during the trace

    def __enter__(self):
        _TRACE.append(self)
        return self

    def __exit__(self, *exc):
        _TRACE.pop()


def build(shape, fn, parents: list[Value], *, stop_gradient: bool = False) -> Value:
    """Define a real tensor by its element function: fn(*index_vars) -> Expr."""
    shape = tuple(int(s) for s in shape)
    vars = tuple(fresh("a") for _ in shape)
    body = fn(*[IVar(v) for v in vars])
    ps = {p.name: p for p in parents}
    d = Def("_", vars, shape, body)
    data = None if _equations_only.get() else core.evaluate(d, {n: p.data for n, p in ps.items()})
    return Value(shape, "real", data, vars, body, ps, stop_gradient=stop_gradient)


class Tensor[*Axes]:
    """A handle on a value.  Tensors are immutable values; the handle is the
    one mutable thing (`assign`), which is how `opt.step()` updates a model.

    `Tensor[B, T, D]` in an annotation names the axes; it does nothing at
    run time beyond what `lemma.types` checks.
    """
    __slots__ = ("_v", "axes", "grad", "is_param", "__weakref__")

    def __init__(self, value: Value, axes=None):
        self._v = value
        self.axes = axes
        self.grad: Tensor | None = None
        self.is_param = False

    # -- basics -----------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self._v.shape

    @property
    def ndim(self) -> int:
        return len(self._v.shape)

    @property
    def kind(self) -> str:
        return self._v.kind

    def _require_eager_data(self):
        if _TRACE or _equations_only.get():
            raise NotImplementedError("reading tensor values in Python inside @lm.compile is unsupported")

    def __bool__(self):
        return bool(self.item())

    def numpy(self) -> np.ndarray:
        self._require_eager_data()
        return self._v.data.copy()

    def item(self):
        self._require_eager_data()
        if self._v.shape != ():
            raise ValueError("item() needs a scalar")
        return self._v.data.item()

    def __repr__(self):
        self._require_eager_data()
        return f"tensor({np.array2string(self._v.data, precision=4, threshold=20)})"

    def assign(self, other: "Tensor") -> None:
        """Rebind this handle to another value (the desugared form of in-place update)."""
        if other.shape != self.shape or other.kind != self.kind:
            raise ValueError(f"assign: {other.kind}{list(other.shape)} into {self.kind}{list(self.shape)}")
        if _TRACE:
            self._v = other._v           # the tracer needs to see where the value came from
        else:
            # a value of its own, no history; elements left on the GPU stay there
            if other._v.moved is not None:
                other._v.data               # raises: its storage went to the call that updated it
            self._v = Value(other.shape, other.kind, other._v._data, device=other._v.device)

    def _with_axes(self, axes) -> "Tensor":
        return Tensor(self._v, axes)

    def _dim(self, dim) -> int:
        """An axis given as an int or as an axis name from the type annotations."""
        if isinstance(dim, int):
            if not -self.ndim <= dim < self.ndim:
                raise IndexError(f"dim {dim} out of range for {self.ndim} axes")
            return dim % self.ndim
        if self.axes is None or dim not in self.axes:
            raise ValueError(f"axis {dim!r} is not a named axis of this tensor")
        return self.axes.index(dim)

    def _real(self, what: str) -> None:
        if self.kind != "real":
            raise TypeError(f"{what} needs a real tensor, got an index tensor")

    # -- elementwise ------------------------------------------------------
    def _unary(self, f) -> "Tensor":
        self._real("arithmetic")
        v = self._v
        return Tensor(build(v.shape, lambda *i: f(Read(v.name, i)), [v]), self.axes)

    def _binary(self, other, f, swap=False) -> "Tensor":
        self._real("arithmetic")
        if isinstance(other, (int, float)):
            c = Const(float(core.real_dtype()(other)))
            v = self._v
            g = (lambda *i: f(c, Read(v.name, i))) if swap else (lambda *i: f(Read(v.name, i), c))
            return Tensor(build(v.shape, g, [v]), self.axes)
        if not isinstance(other, Tensor):
            return NotImplemented
        other._real("arithmetic")
        a, b = (other, self) if swap else (self, other)
        shape = _broadcast(a.shape, b.shape)
        va, vb = a._v, b._v

        def g(*i):
            return f(Read(va.name, _bidx(i, va.shape)), Read(vb.name, _bidx(i, vb.shape)))

        return Tensor(build(shape, g, [va, vb]), _baxes(a, b, len(shape)))

    def __add__(self, o): return self._binary(o, add)
    def __radd__(self, o): return self._binary(o, add, swap=True)
    def __sub__(self, o): return self._binary(o, lambda x, y: add(x, neg(y)))
    def __rsub__(self, o): return self._binary(o, lambda x, y: add(x, neg(y)), swap=True)
    def __mul__(self, o): return self._binary(o, mul)
    def __rmul__(self, o): return self._binary(o, mul, swap=True)
    def __matmul__(self, other):
        """Dot products and matrix products of vectors and matrices."""
        if not isinstance(other, Tensor):
            return NotImplemented
        if self.ndim not in (1, 2) or other.ndim not in (1, 2):
            raise ValueError("@ supports vectors and matrices")
        left = ["row", "inner"] if self.ndim == 2 else ["inner"]
        right = ["inner", "col"] if other.ndim == 2 else ["inner"]
        return contract([self, other], [left, right], left[:-1] + right[1:])

    def __truediv__(self, o):
        # A division, by a number too: x / 3 is x times the real 1/3, not times the FP32 number
        # nearest it (normalize makes x / 8 the product by 0.125, which is exact).
        return self._binary(o, lambda x, y: mul(x, Fn("recip", y)))
    def __rtruediv__(self, o): return self._binary(o, lambda x, y: mul(x, Fn("recip", y)), swap=True)
    def __neg__(self): return self._unary(neg)
    def __pos__(self):
        self._real("arithmetic")
        return self

    def exp(self): return self._unary(lambda x: Fn("exp", x))
    def log(self): return self._unary(lambda x: Fn("log", x))
    def sqrt(self): return self._unary(lambda x: Fn("sqrt", x))
    def relu(self): return self._unary(lambda x: Fn("relu", x))

    def step(self):
        """1 where the element is above zero, 0 elsewhere."""
        return self._unary(lambda x: Fn("step", x))

    def as_index(self, bound: int) -> "Tensor":
        """These numbers as an index tensor: each rounded to the nearest integer and kept
        inside [0, bound).

        It is the bridge from a number that one compiled function computed to an index
        that another reads, and is not itself compiled or proved: the calculus has no way
        to turn a number into an index. It runs where the numbers are, so a tensor that a
        compiled call left on the GPU is converted there and never comes to the host.
        Whatever the numbers, the indices are inside the axis, which is what a kernel
        that reads at them assumes."""
        self._real("as_index")
        if _TRACE or _equations_only.get():
            raise TypeError("as_index is not part of what gets compiled: call it between two compiled functions")
        if type(bound) is not int or bound < 1:
            raise ValueError("as_index needs the length of the axis the indices will be used on")
        v = self._v
        if v._data is None and v.device is not None:
            from . import gpu
            return Tensor(Value(v.shape, "index", None, device=gpu.as_index(v.device, bound)))
        numbers = np.nan_to_num(v.data, nan=0.0, posinf=bound - 1, neginf=0.0)
        return Tensor(Value(v.shape, "index", np.clip(np.rint(numbers), 0, bound - 1).astype(np.intp)))

    # -- reductions -------------------------------------------------------
    def sum(self, dim=None, keepdim: bool = False) -> "Tensor":
        self._real("sum")
        v = self._v
        dims = list(range(self.ndim)) if dim is None else [self._dim(dim)]
        out_axes = [d for d in range(self.ndim) if d not in dims]
        shape = [1 if d in dims else n for d, n in enumerate(v.shape)] if keepdim else [v.shape[d] for d in out_axes]

        def g(*i):
            ks = {d: fresh("k") for d in dims}
            if keepdim:
                idx = tuple(IVar(ks[d]) if d in dims else i[d] for d in range(self.ndim))
            else:
                it = iter(i)
                idx = tuple(IVar(ks[d]) if d in dims else next(it) for d in range(self.ndim))
            e = Read(v.name, idx)
            for d in reversed(dims):
                e = Sum(ks[d], v.shape[d], e)
            return e

        axes = None
        if self.axes is not None:
            axes = tuple(None if d in dims else a for d, a in enumerate(self.axes)) if keepdim \
                else tuple(self.axes[d] for d in out_axes)
        return Tensor(build(shape, g, [v]), axes)

    def mean(self, dim=None, keepdim: bool = False) -> "Tensor":
        n = core._size(self.shape) if dim is None else self.shape[self._dim(dim)]
        return self.sum(dim, keepdim) / n

    # -- shape ------------------------------------------------------------
    def __getitem__(self, key):
        """Index axes with integers and contiguous slices."""
        keys = key if isinstance(key, tuple) else (key,)
        if len(keys) > self.ndim:
            raise IndexError("too many indices for tensor")
        result = self
        axis = 0
        for item in keys:
            if isinstance(item, slice):
                start, stop, step = item.indices(result.shape[axis])
                if step != 1:
                    raise ValueError("tensor slices require step 1")
                if item != slice(None):
                    result = result.narrow(axis, start, max(0, stop - start))
                axis += 1
            elif type(item) is int:
                result = result.select(axis, item)
            else:
                raise TypeError("tensor indices must be integers or slices")
        return result

    def select(self, dim, index: int) -> "Tensor":
        """Select one position along an axis, removing that axis."""
        self._real("select")
        axis = self._dim(dim)
        size = self.shape[axis]
        if not isinstance(index, int) or not -size <= index < size:
            raise IndexError("select index out of range")
        position = IConst(index % size)
        v = self._v
        axes = None if self.axes is None else self.axes[:axis] + self.axes[axis + 1:]
        shape = self.shape[:axis] + self.shape[axis + 1:]
        return Tensor(build(shape, lambda *i: Read(v.name, i[:axis] + (position,) + i[axis:]), [v]), axes)

    def narrow(self, dim, start: int, length: int) -> "Tensor":
        """Take a contiguous range along an axis."""
        self._real("narrow")
        axis = self._dim(dim)
        size = self.shape[axis]
        if not isinstance(start, int) or not isinstance(length, int):
            raise TypeError("start and length must be integers")
        if start < 0:
            start += size
        if start < 0 or length < 0 or start + length > size:
            raise IndexError("narrow range out of bounds")
        shape = self.shape[:axis] + (length,) + self.shape[axis + 1:]
        v = self._v

        def element(*i):
            index = core.iadd(i[axis], IConst(start))
            return Read(v.name, i[:axis] + (index,) + i[axis + 1:])

        return Tensor(build(shape, element, [v]), self.axes)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        s, e = self._dim(start_dim), self._dim(end_dim)
        groups = [[d] for d in range(s)] + [list(range(s, e + 1))] + [[d] for d in range(e + 1, self.ndim)]
        return regroup(self, groups)

    def unflatten(self, dim, sizes) -> "Tensor":
        """Split one axis into several, row-major: the inverse of `flatten` over those axes."""
        self._real("unflatten")
        axis = self._dim(dim)
        sizes = tuple(int(s) for s in sizes)
        if not sizes or any(s < 1 for s in sizes) or core._size(sizes) != self.shape[axis]:
            raise ValueError(f"unflatten: sizes {list(sizes)} do not multiply to {self.shape[axis]}")
        v = self._v
        shape = self.shape[:axis] + sizes + self.shape[axis + 1:]

        def element(*i):
            merged = core.flat_index(i[axis:axis + len(sizes)], sizes)
            return Read(v.name, i[:axis] + (merged,) + i[axis + len(sizes):])

        return Tensor(build(shape, element, [v]))

    def pick(self, index: "Tensor") -> "Tensor":
        """out[*bs, *js] = self[*bs, index[*bs, *js]]: in-bounds lookups along the last axis, one
        for each element of `index`, whose leading axes are this tensor's other axes."""
        self._real("pick")
        if index.kind != "index":
            raise TypeError("pick needs an index tensor")
        n = self.ndim - 1
        if index.shape[:n] != self.shape[:-1]:
            raise ValueError(f"pick: index shape {index.shape} must begin with {self.shape[:-1]}")
        v, y = self._v, index._v
        return Tensor(build(y.shape, lambda *i: Read(v.name, i[:n] + (IRead(y.name, i),)), [v, y]))


def _broadcast(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    out = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"shapes {a} and {b} do not broadcast")
        out.append(max(x, y))
    return tuple(reversed(out))


def _bidx(i: tuple[IExpr, ...], shape: tuple[int, ...]) -> tuple[IExpr, ...]:
    """Indices of a broadcast operand: right-aligned, size-1 axes read at 0."""
    off = len(i) - len(shape)
    return tuple(IConst(0) if n == 1 else i[off + d] for d, n in enumerate(shape))


def _baxes(a: Tensor, b: Tensor, rank: int):
    if a.axes is None and b.axes is None:
        return None
    out = [None] * rank
    for t in (a, b):
        if t.axes is not None:
            off = rank - t.ndim
            for d, ax in enumerate(t.axes):
                if out[off + d] is None and t.shape[d] != 1:
                    out[off + d] = ax
    return tuple(out)


def regroup(x: Tensor, groups: list[list[int]], axes=None) -> Tensor:
    """Permute and merge axes.  Output axis g is the row-major merge of the
    source axes in groups[g].  Every source axis is used exactly once, so no
    axis is ever lost.  `flatten` and `rearrange` are both this."""
    used = sorted(d for g in groups for d in g)
    if used != list(range(x.ndim)):
        raise ValueError("rearrange must use every axis exactly once")
    v = x._v
    shape = [core._size(v.shape[d] for d in g) for g in groups]

    def f(*i):
        idx: list[IExpr | None] = [None] * x.ndim
        for var, g in zip(i, groups):
            for d, e in zip(g, core.unflat_index(var, tuple(v.shape[d] for d in g))):
                idx[d] = e
        return Read(v.name, tuple(idx))

    return Tensor(build(shape, f, [v]), axes)


def contract(inputs: list[Tensor], in_labels: list[list], out_labels: list, axes=None) -> Tensor:
    """einsum.  An axis absent from the output is summed only if it appears in
    at least two inputs; an axis repeated within one input is rejected."""
    sizes: dict[Any, int] = {}
    count: dict[Any, int] = {}
    for t, labs in zip(inputs, in_labels):
        t._real("einsum")
        if len(labs) != t.ndim:
            raise ValueError(f"einsum: {len(labs)} axis names for a tensor with {t.ndim} axes")
        if len(set(labs)) != len(labs):
            raise ValueError("einsum: an axis is repeated within one input; use an explicit diagonal")
        for lab, n in zip(labs, t.shape):
            if sizes.setdefault(lab, n) != n:
                raise ValueError(f"einsum: axis {lab!r} has sizes {sizes[lab]} and {n}")
            count[lab] = count.get(lab, 0) + 1
    if len(set(out_labels)) != len(out_labels):
        raise ValueError("einsum: an axis is repeated in the output")
    for lab in out_labels:
        if lab not in sizes:
            raise ValueError(f"einsum: output axis {lab!r} is not an input axis")
    summed = [lab for lab in sizes if lab not in out_labels]
    for lab in summed:
        if count[lab] < 2:
            raise ValueError(
                f"einsum: axis {lab!r} appears in one input only and is not in the output; "
                "reduce it explicitly (x.sum(...), x.max(...), x.mean(...))")
    vals = [t._v for t in inputs]

    def f(*i):
        var: dict[Any, IExpr] = dict(zip(out_labels, i))
        ks = {lab: fresh("k") for lab in summed}
        var.update({lab: IVar(k) for lab, k in ks.items()})
        e: core.Expr = core.ONE
        for v, labs in zip(vals, in_labels):
            e = mul(e, Read(v.name, tuple(var[lab] for lab in labs)))
        for lab in reversed(summed):
            e = Sum(ks[lab], sizes[lab], e)
        return e

    return Tensor(build([sizes[lab] for lab in out_labels], f, vals), axes)


# -- creation ---------------------------------------------------------------

_stream = itertools.count()


def manual_seed(seed: int) -> None:
    global _stream
    _stream = itertools.count(seed)


def _shape(shape) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return tuple(int(s) for s in shape)


def rand(*shape) -> Tensor:
    """Uniform in [0, 1).  Element i is a pure function of (stream, i)."""
    shape = _shape(shape)
    stream = next(_stream)
    return Tensor(build(shape, lambda *i: core.Rand(stream, core.flat_index(i, shape)), []))


def zeros(*shape) -> Tensor:
    return Tensor(build(_shape(shape), lambda *i: core.ZERO, []))


def ones(*shape) -> Tensor:
    return Tensor(build(_shape(shape), lambda *i: core.ONE, []))


def tensor(data) -> Tensor:
    """Integers make an index tensor, anything else a real one."""
    a = np.asarray(data)
    if a.dtype.kind in "iu":
        if a.size and a.min() < 0:
            raise ValueError("index tensors hold natural numbers")
        return Tensor(Value(a.shape, "index", a.astype(np.intp)))
    return Tensor(Value(a.shape, "real", a.astype(core.real_dtype())))
