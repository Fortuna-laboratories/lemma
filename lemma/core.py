"""The core calculus: the only thing lemma's proofs are about.

A tensor is a function from indices to scalars.  A `Def` says what element
`[v0, v1, ...]` of a tensor equals, as a scalar expression over other tensors.
A `Program` is a list of such definitions between named inputs and outputs.

There is no evaluation order in here: `Sum` is a reduction over a commutative
monoid, and a `Def` is one equation per element.  The same data structure is
used at two levels:

* the traced program, which is what the surface lowers to;
* the program lifted from CUDA (`lemma.cuda`), where each `__global__` kernel
  becomes one `Def`.  The naive lowering of your code and the LLM's CUDA are
  compared as two programs in this one IR.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math
from dataclasses import dataclass, field
import os
from typing import Iterable

import numpy as np

# --------------------------------------------------------------------------
# Index expressions (natural numbers)
# --------------------------------------------------------------------------


class IExpr:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class IVar(IExpr):
    name: str


@dataclass(frozen=True, slots=True)
class IConst(IExpr):
    value: int


@dataclass(frozen=True, slots=True)
class IBin(IExpr):
    op: str  # '+', '*', '//', '%'
    a: IExpr
    b: IExpr


@dataclass(frozen=True, slots=True)
class IRead(IExpr):
    """An element of an index-valued tensor (class labels and the like)."""
    tensor: str
    idx: tuple[IExpr, ...]


# --------------------------------------------------------------------------
# Scalar expressions (reals)
# --------------------------------------------------------------------------


class Expr:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Const(Expr):
    value: float


@dataclass(frozen=True, slots=True)
class Read(Expr):
    tensor: str
    idx: tuple[IExpr, ...]


@dataclass(frozen=True, slots=True)
class Add(Expr):
    a: Expr
    b: Expr


@dataclass(frozen=True, slots=True)
class Mul(Expr):
    a: Expr
    b: Expr


@dataclass(frozen=True, slots=True)
class Neg(Expr):
    a: Expr


# The unary functions.  Over the reals: recip(x) = 1/x, relu(x) = max(x, 0),
# step(x) = 1 if x > 0 else 0 (so relu'(0) = 0 is pinned here).
FNS = ("exp", "log", "recip", "sqrt", "relu", "step")


@dataclass(frozen=True, slots=True)
class Fn(Expr):
    name: str
    a: Expr


@dataclass(frozen=True, slots=True)
class Reduction(Expr):
    """Fold a bounded index range from an initial value: `var` runs over 0 .. size - 1.

    `size` is a literal, or an index expression over the variables in scope outside the
    reduction: `sum[j: t + 1](...)` adds the first t + 1 terms, a different number for each
    t. It never mentions `var` itself."""
    var: str
    size: "int | IExpr"
    body: Expr
    init: Expr


@dataclass(frozen=True, slots=True)
class Sum(Reduction):
    init: Expr = Const(0.0)


@dataclass(frozen=True, slots=True)
class Max(Reduction):
    """Maximum of init and every body element."""


@dataclass(frozen=True, slots=True)
class Select(Expr):
    """`a` where the two indices are equal, `b` elsewhere."""
    i: IExpr
    j: IExpr
    a: Expr
    b: Expr


@dataclass(frozen=True, slots=True)
class Rand(Expr):
    """Counter-based PRNG: a pure function of (stream, index), uniform in [0, 1)."""
    stream: int
    idx: IExpr


@dataclass(frozen=True, slots=True)
class Prev(Expr):
    """In the step of a recurrence: the row before, at the indices of its other axes."""
    idx: tuple[IExpr, ...]


@dataclass(frozen=True, slots=True)
class Scan(Expr):
    """The whole body of a recurrence, a tensor whose first index counts rows.

    Row 0 is `base`. Row t + 1 is `step`, in which the definition's first variable is t,
    the row before, and `Prev(idx)` is row t at the other indices. In `base` that variable
    is 0. A value carried through a loop of n iterations is such a tensor with n + 1 rows:
    row t is what it held on entry to iteration t, and row n what it held after the loop.

    A `Scan` is never part of a larger expression, and a `Prev` occurs only in a step."""
    base: Expr
    step: Expr


ZERO, ONE = Const(0.0), Const(1.0)


def literal(size) -> "int | IExpr":
    """A reduction's size in its one spelling: an int when it is a constant."""
    return size.value if isinstance(size, IConst) else size


def size_expr(size) -> IExpr:
    """A reduction's size as an index expression."""
    return IConst(size) if isinstance(size, int) else size


def map_size(size, f) -> "int | IExpr":
    """Apply `f` to a size that is an index expression; a literal stays as it is."""
    return size if isinstance(size, int) else literal(f(size))


# Smart constructors.  They only drop additions of 0 and multiplications by
# 0 or 1, so what the surface builds is still exactly what you wrote.
def add(a: Expr, b: Expr) -> Expr:
    if a == ZERO:
        return b
    if b == ZERO:
        return a
    return Add(a, b)


def mul(a: Expr, b: Expr) -> Expr:
    if a == ZERO or b == ZERO:
        return ZERO
    if a == ONE:
        return b
    if b == ONE:
        return a
    return Mul(a, b)


def neg(a: Expr) -> Expr:
    if a == ZERO:
        return ZERO
    if isinstance(a, Neg):
        return a.a
    return Neg(a)


def delta(i: IExpr, j: IExpr) -> Expr:
    return Select(i, j, ONE, ZERO)


def iadd(a: IExpr, b: IExpr) -> IExpr:
    if a == IConst(0):
        return b
    if b == IConst(0):
        return a
    return IBin("+", a, b)


def imul(a: IExpr, b: IExpr) -> IExpr:
    if a == IConst(0) or b == IConst(0):
        return IConst(0)
    if a == IConst(1):
        return b
    if b == IConst(1):
        return a
    return IBin("*", a, b)


# --------------------------------------------------------------------------
# Definitions and programs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Def:
    name: str
    vars: tuple[str, ...]
    shape: tuple[int, ...]
    body: Expr


@dataclass(frozen=True, slots=True)
class Input:
    name: str
    shape: tuple[int, ...]
    kind: str = "real"          # 'real' or 'index'
    bound: int | None = None    # index tensors: every value is in [0, bound)


@dataclass
class Program:
    inputs: list[Input]
    defs: list[Def]
    outputs: list[str]

    def shape_of(self, name: str) -> tuple[int, ...]:
        for i in self.inputs:
            if i.name == name:
                return i.shape
        for d in self.defs:
            if d.name == name:
                return d.shape
        raise KeyError(name)

    def input(self, name: str) -> Input | None:
        for i in self.inputs:
            if i.name == name:
                return i
        return None

    def get(self, name: str) -> Def | None:
        for d in self.defs:
            if d.name == name:
                return d
        return None

    def text(self) -> str:
        return print_program(self)


# --------------------------------------------------------------------------
# Traversal helpers
# --------------------------------------------------------------------------


def subst_i(e: IExpr, m: dict[str, IExpr]) -> IExpr:
    if isinstance(e, IVar):
        return m.get(e.name, e)
    if isinstance(e, IConst):
        return e
    if isinstance(e, IBin):
        return IBin(e.op, subst_i(e.a, m), subst_i(e.b, m))
    if isinstance(e, IRead):
        return IRead(e.tensor, tuple(subst_i(x, m) for x in e.idx))
    raise TypeError(e)


def subst(e: Expr, m: dict[str, IExpr]) -> Expr:
    """Substitute index variables.  Bound variables are assumed distinct from
    the keys of `m` and from the variables of its values (names are fresh)."""
    if isinstance(e, Const):
        return e
    if isinstance(e, Read):
        return Read(e.tensor, tuple(subst_i(x, m) for x in e.idx))
    if isinstance(e, Add):
        return Add(subst(e.a, m), subst(e.b, m))
    if isinstance(e, Mul):
        return Mul(subst(e.a, m), subst(e.b, m))
    if isinstance(e, Neg):
        return Neg(subst(e.a, m))
    if isinstance(e, Fn):
        return Fn(e.name, subst(e.a, m))
    if isinstance(e, Reduction):
        inner = {k: v for k, v in m.items() if k != e.var} if e.var in m else m
        return type(e)(e.var, map_size(e.size, lambda n: subst_i(n, m)), subst(e.body, inner), subst(e.init, m))
    if isinstance(e, Select):
        return Select(subst_i(e.i, m), subst_i(e.j, m), subst(e.a, m), subst(e.b, m))
    if isinstance(e, Rand):
        return Rand(e.stream, subst_i(e.idx, m))
    if isinstance(e, Prev):
        return Prev(tuple(subst_i(x, m) for x in e.idx))
    if isinstance(e, Scan):
        return Scan(subst(e.base, m), subst(e.step, m))
    raise TypeError(e)


def map_reads(e, fr, fi):
    """Rebuild `e`, replacing every Read by fr(read) and every IRead by fi(iread)."""
    def gi(x: IExpr) -> IExpr:
        if isinstance(x, (IVar, IConst)):
            return x
        if isinstance(x, IBin):
            return IBin(x.op, gi(x.a), gi(x.b))
        if isinstance(x, IRead):
            return fi(IRead(x.tensor, tuple(gi(y) for y in x.idx)))
        raise TypeError(x)

    def g(x: Expr) -> Expr:
        if isinstance(x, Const):
            return x
        if isinstance(x, Read):
            return fr(Read(x.tensor, tuple(gi(y) for y in x.idx)))
        if isinstance(x, Add):
            return Add(g(x.a), g(x.b))
        if isinstance(x, Mul):
            return Mul(g(x.a), g(x.b))
        if isinstance(x, Neg):
            return Neg(g(x.a))
        if isinstance(x, Fn):
            return Fn(x.name, g(x.a))
        if isinstance(x, Reduction):
            return type(x)(x.var, map_size(x.size, gi), g(x.body), g(x.init))
        if isinstance(x, Select):
            return Select(gi(x.i), gi(x.j), g(x.a), g(x.b))
        if isinstance(x, Rand):
            return Rand(x.stream, gi(x.idx))
        if isinstance(x, Prev):             # the tensor's own earlier row: not a read of another
            return Prev(tuple(gi(y) for y in x.idx))
        if isinstance(x, Scan):
            return Scan(g(x.base), g(x.step))
        raise TypeError(x)

    return g(e)


def reads_of(e: Expr) -> list[str]:
    """Names of every tensor read in `e` (real and index), in order, with repeats."""
    out: list[str] = []

    def fr(r):
        out.append(r.tensor)
        return r

    def fi(r):
        out.append(r.tensor)
        return r

    map_reads(e, fr, fi)
    return out


def consts_of(e: Expr) -> set[float]:
    out: set[float] = set()

    def g(x):
        if isinstance(x, Const):
            out.add(x.value)
        elif isinstance(x, (Add, Mul)):
            g(x.a); g(x.b)
        elif isinstance(x, (Neg, Fn)):
            g(x.a)
        elif isinstance(x, Reduction):
            g(x.body); g(x.init)
        elif isinstance(x, Select):
            g(x.a); g(x.b)
        elif isinstance(x, Scan):
            g(x.base); g(x.step)
        elif not isinstance(x, (Read, Rand, Prev)):
            raise TypeError(x)

    g(e)
    return out


def ints_of(e: Expr) -> set[int]:
    """Every integer literal in `e`: sum sizes and index constants."""
    out: set[int] = set()

    def gi(x):
        if isinstance(x, IConst):
            out.add(x.value)
        elif isinstance(x, IBin):
            gi(x.a); gi(x.b)
        elif isinstance(x, IRead):
            for y in x.idx:
                gi(y)

    def g(x):
        if isinstance(x, Read):
            for y in x.idx:
                gi(y)
        elif isinstance(x, (Add, Mul)):
            g(x.a); g(x.b)
        elif isinstance(x, (Neg, Fn)):
            g(x.a)
        elif isinstance(x, Reduction):
            if isinstance(x.size, int):
                out.add(x.size)
            else:
                gi(x.size)
            g(x.body); g(x.init)
        elif isinstance(x, Select):
            gi(x.i); gi(x.j); g(x.a); g(x.b)
        elif isinstance(x, Rand):
            gi(x.idx)
        elif isinstance(x, Prev):
            for y in x.idx:
                gi(y)
        elif isinstance(x, Scan):
            g(x.base); g(x.step)
        elif not isinstance(x, Const):
            raise TypeError(x)

    g(e)
    return out


# --------------------------------------------------------------------------
# Canonical form and printing
# --------------------------------------------------------------------------


def canon(d: Def, fold: bool = True) -> Def:
    """Rename variables to v0, v1, ... in binding order.  Two definitions are
    the same equation exactly when their canonical forms are equal.

    `fold` also writes the reciprocal of a power of two as the constant it is. The proof
    obligations (`prove`, `glue`, `autoprove`) pass False: they speak of the programs the
    claim states, constant for constant, and derive 1/c = k from `cm_` where they need it."""
    counter = [0]

    def fresh() -> str:
        counter[0] += 1
        return f"v{counter[0] - 1}"

    def g(x: Expr, m: dict[str, IExpr]) -> Expr:
        if isinstance(x, Reduction):
            init = g(x.init, m)
            v = fresh()
            size = map_size(x.size, lambda n: subst_i(n, m))
            return type(x)(v, size, g(x.body, {**m, x.var: IVar(v)}), init)
        if isinstance(x, Const):
            return x
        if isinstance(x, Read):
            return Read(x.tensor, tuple(subst_i(y, m) for y in x.idx))
        if isinstance(x, Add):
            return Add(g(x.a, m), g(x.b, m))
        if isinstance(x, Mul):
            return Mul(g(x.a, m), g(x.b, m))
        if isinstance(x, Neg):
            return Neg(g(x.a, m))
        if isinstance(x, Fn):
            a = g(x.a, m)
            if fold and x.name == "recip" and isinstance(a, Const) and exact_reciprocal(a.value) is not None:
                return Const(exact_reciprocal(a.value))      # 1/8 is 0.125, the same real
            return Fn(x.name, a)
        if isinstance(x, Select):
            return Select(subst_i(x.i, m), subst_i(x.j, m), g(x.a, m), g(x.b, m))
        if isinstance(x, Rand):
            return Rand(x.stream, subst_i(x.idx, m))
        if isinstance(x, Prev):
            return Prev(tuple(subst_i(y, m) for y in x.idx))
        if isinstance(x, Scan):
            return Scan(g(x.base, m), g(x.step, m))
        raise TypeError(x)

    new_vars = tuple(fresh() for _ in d.vars)
    m = {old: IVar(new) for old, new in zip(d.vars, new_vars)}
    return Def(d.name, new_vars, d.shape, g(d.body, m))


def pi(e: IExpr, prec: int = 0) -> str:
    if isinstance(e, IVar):
        return e.name
    if isinstance(e, IConst):
        return str(e.value)
    if isinstance(e, IRead):
        return f"{e.tensor}[{', '.join(pi(x) for x in e.idx)}]"
    if isinstance(e, IBin):
        p = 1 if e.op == "+" else 2
        s = f"{pi(e.a, p)} {e.op} {pi(e.b, p + 1)}"
        return f"({s})" if p < prec else s
    raise TypeError(e)


def pe(e: Expr, prec: int = 0) -> str:
    if isinstance(e, Const):
        return repr(e.value) if e.value >= 0 else f"({e.value!r})"
    if isinstance(e, Read):
        return f"{e.tensor}[{', '.join(pi(x) for x in e.idx)}]"
    if isinstance(e, Add):
        if isinstance(e.b, Neg):
            s = f"{pe(e.a, 1)} - {pe(e.b.a, 2)}"
        else:
            s = f"{pe(e.a, 1)} + {pe(e.b, 2)}"
        return f"({s})" if prec > 1 else s
    if isinstance(e, Mul):
        if isinstance(e.b, Fn) and e.b.name == "recip":
            s = f"{pe(e.a, 2)} / {pe(e.b.a, 3)}"
        else:
            s = f"{pe(e.a, 2)} * {pe(e.b, 3)}"
        return f"({s})" if prec > 2 else s
    if isinstance(e, Neg):
        return f"-{pe(e.a, 3)}"
    if isinstance(e, Fn):
        return f"{e.name}({pe(e.a)})"
    if isinstance(e, Max):
        return f"max[{e.var}:{pi(size_expr(e.size))}](init={pe(e.init)}, {pe(e.body)})"
    if isinstance(e, Sum):
        head = f"sum[{e.var}:{pi(size_expr(e.size))}]({pe(e.body)})"
        if e.init != ZERO:
            return f"({pe(e.init, 1)} + {head})" if prec > 0 else f"{pe(e.init, 1)} + {head}"
        return head
    if isinstance(e, Select):
        if e.a == ONE and e.b == ZERO:
            return f"delta({pi(e.i)}, {pi(e.j)})"
        return f"select({pi(e.i)} == {pi(e.j)}, {pe(e.a)}, {pe(e.b)})"
    if isinstance(e, Rand):
        return f"rand[{e.stream}]({pi(e.idx)})"
    if isinstance(e, Prev):
        return f"prev[{', '.join(pi(x) for x in e.idx)}]"
    raise TypeError(e)


def print_def(d: Def) -> str:
    c = canon(d)
    args = ", ".join(f"{v}:{n}" for v, n in zip(c.vars, c.shape))
    if isinstance(c.body, Scan):
        # row 0, then every later row from the one before it: `prev` is row v0
        return (f"def {c.name}[{args}] = recur(row 0: {pe(c.body.base)}; "
                f"row {c.vars[0]} + 1: {pe(c.body.step)})")
    return f"def {c.name}[{args}] = {pe(c.body)}"


def print_program(p: Program) -> str:
    lines = []
    for i in p.inputs:
        dims = ",".join(map(str, i.shape))
        b = f" < {i.bound}" if i.bound is not None else ""
        lines.append(f"input {i.name}: {i.kind}[{dims}]{b}")
    lines += [print_def(d) for d in p.defs]
    lines.append("output " + ", ".join(p.outputs))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# The reference interpreter
# --------------------------------------------------------------------------

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def real_dtype():
    """Storage and evaluation precision for real tensors in this process."""
    name = os.environ.get("LEMMA_DTYPE", "float32")
    if name == "float32":
        return np.float32
    if name == "float64":
        return np.float64
    raise ValueError(f"LEMMA_DTYPE must be float32 or float64, got {name!r}")


def rand_uniform(stream: int, idx, *, xp=np) -> np.ndarray:
    """splitmix64 of (stream, index), mapped to [0, 1)."""
    with np.errstate(over="ignore"):
        x = xp.asarray(idx).astype(xp.uint64) + xp.uint64(stream + 1) * xp.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> xp.uint64(30))) * xp.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> xp.uint64(27))) * xp.uint64(0x94D049BB133111EB)
        x = x ^ (x >> xp.uint64(31))
    dtype = real_dtype()
    bits = 24 if dtype is np.float32 else 53
    return (x >> xp.uint64(64 - bits)).astype(dtype) * (1.0 / (1 << bits))


def _elementary(name, x, xp, dtype):
    if name == "recip":
        return xp.divide(1.0, xp.asarray(x, dtype=dtype))
    if name == "relu":
        return xp.maximum(x, 0.0)
    if name == "step":
        return (xp.asarray(x) > 0).astype(dtype)
    if name in ("exp", "log", "sqrt"):
        return getattr(xp, name)(x)
    raise KeyError(name)


def evaluate(d: Def, env: dict[str, np.ndarray], *, xp=np) -> np.ndarray:
    """Evaluate one definition, all elements at once.

    Index variable number `k` (in binding depth) lives on axis `-(k+1)`, so
    values broadcast against each other however many variables they mention.
    """
    dtype = real_dtype()

    def read(name: str, idx, depth: int):
        arr = env[name]
        if arr.dtype.kind == "f" and arr.dtype != dtype:
            arr = arr.astype(dtype)
        if len(idx) != arr.ndim:
            raise ValueError(f"{name} has {arr.ndim} axes, read with {len(idx)} indices")
        vals = tuple(gi(x, depth) for x in idx)
        # Inside a reduction over the first `size` terms, the terms past an element's own
        # size are computed and thrown away: only the terms that count must be in bounds.
        counted = None
        for m in masks:
            counted = m if counted is None else counted & m
        clipped = []
        for v, n in zip(vals, arr.shape):
            v = xp.asarray(v)
            outside = (v < 0) | (v >= n)
            if xp.any(outside if counted is None else outside & counted):
                raise IndexError(f"out-of-bounds read of {name}")
            clipped.append(v if counted is None else xp.clip(v, 0, max(n - 1, 0)))
        vals = tuple(clipped)
        return arr[vals] if vals else arr[()]

    def gi(x: IExpr, depth: int):
        if isinstance(x, IVar):
            return ienv[x.name]
        if isinstance(x, IConst):
            return x.value
        if isinstance(x, IBin):
            a, b = gi(x.a, depth), gi(x.b, depth)
            if x.op == "+":
                return a + b
            if x.op == "*":
                return a * b
            if x.op == "//":
                return a // b
            if x.op == "%":
                return a % b
            raise ValueError(x.op)
        if isinstance(x, IRead):
            return read(x.tensor, x.idx, depth)
        raise TypeError(x)

    def g(x: Expr, depth: int):
        if isinstance(x, Const):
            return dtype(x.value)
        if isinstance(x, Read):
            return read(x.tensor, x.idx, depth)
        if isinstance(x, Add):
            return g(x.a, depth) + g(x.b, depth)
        if isinstance(x, Mul):
            return g(x.a, depth) * g(x.b, depth)
        if isinstance(x, Neg):
            return -g(x.a, depth)
        if isinstance(x, Fn):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                return _elementary(x.name, g(x.a, depth), xp, dtype)
        if isinstance(x, Reduction) and not isinstance(x.size, int):
            # The first `size` terms, a different number for each element in scope: every
            # element is given the terms of the longest one, and its own are picked out.
            init = g(x.init, depth)
            sizes = xp.asarray(gi(x.size, depth))
            if xp.any(sizes < 0):
                raise IndexError("a reduction over a negative number of terms")
            longest = int(sizes.max()) if sizes.size else 0
            if longest == 0:
                return init
            var = xp.arange(longest, dtype=xp.intp).reshape((longest,) + (1,) * depth)
            counted = var < sizes
            saved = ienv.get(x.var)
            ienv[x.var] = var
            masks.append(counted)
            r = xp.asarray(g(x.body, depth + 1), dtype=dtype)
            masks.pop()
            if saved is None:
                del ienv[x.var]
            else:
                ienv[x.var] = saved
            if isinstance(x, Max):
                return xp.fmax(init, xp.fmax.reduce(xp.where(counted, r, -xp.inf), axis=0))
            return init + xp.where(counted, r, dtype(0)).sum(axis=0)
        if isinstance(x, Reduction):
            init = g(x.init, depth)
            if x.size == 0:
                return init                  # no terms: the body is not evaluated
            saved = ienv.get(x.var)
            ienv[x.var] = xp.arange(x.size, dtype=xp.intp).reshape((x.size,) + (1,) * depth)
            r = xp.asarray(g(x.body, depth + 1), dtype=dtype)
            if saved is None:
                del ienv[x.var]
            else:
                ienv[x.var] = saved
            if isinstance(x, Max):
                return xp.fmax(init, xp.fmax.reduce(r, axis=0) if r.ndim == depth + 1 else r)
            if r.ndim == depth + 1 and r.shape[0] == x.size:
                total = r.sum(axis=0)
            elif r.ndim == depth + 1:        # that axis is another variable's, of size 1 here
                total = r[0] * x.size
            else:                            # the body does not mention the variable
                total = r * x.size
            return init + total
        if isinstance(x, Select):
            return xp.where(xp.equal(gi(x.i, depth), gi(x.j, depth)), g(x.a, depth), g(x.b, depth))
        if isinstance(x, Rand):
            return rand_uniform(x.stream, gi(x.idx, depth), xp=xp)
        raise TypeError(x)

    if isinstance(d.body, Scan):
        return _scan(d, env, xp)
    rank = len(d.vars)
    masks: list = []            # which terms count, for each reduction over a varying number of terms being evaluated
    ienv: dict[str, np.ndarray] = {
        v: xp.arange(n, dtype=xp.intp).reshape((n,) + (1,) * k)
        for k, (v, n) in enumerate(zip(d.vars, d.shape))
    }
    r = xp.asarray(g(d.body, rank), dtype=dtype)
    r = xp.broadcast_to(r, tuple(reversed(d.shape)))
    return xp.array(r.transpose(tuple(reversed(range(rank)))), dtype=dtype, order="C")


_PREV = "%prev"      # the row before, while a step is evaluated: no tensor can have this name


def _scan(d: Def, env: dict[str, np.ndarray], xp) -> np.ndarray:
    """A recurrence, row by row: row 0 from its base, each later row from the one before."""
    if not d.vars:
        raise ValueError(f"{d.name}: a recurrence has a row axis")
    t, rest, shape = d.vars[0], d.vars[1:], d.shape[1:]
    out = xp.empty(d.shape, dtype=real_dtype())
    if not d.shape[0]:
        return out
    out[0] = evaluate(Def(d.name, rest, shape, subst(d.body.base, {t: IConst(0)})), env, xp=xp)
    step = _prev_as_read(d.body.step)
    for p in range(d.shape[0] - 1):
        out[p + 1] = evaluate(Def(d.name, rest, shape, subst(step, {t: IConst(p)})), {**env, _PREV: out[p]}, xp=xp)
    return out


def _prev_as_read(e: Expr) -> Expr:
    """A step with every `Prev` written as a read of the row before, for the interpreter."""
    if isinstance(e, Prev):
        return Read(_PREV, e.idx)
    if isinstance(e, (Const, Read, Rand)):
        return e
    if isinstance(e, (Add, Mul)):
        return type(e)(_prev_as_read(e.a), _prev_as_read(e.b))
    if isinstance(e, Neg):
        return Neg(_prev_as_read(e.a))
    if isinstance(e, Fn):
        return Fn(e.name, _prev_as_read(e.a))
    if isinstance(e, Reduction):
        return type(e)(e.var, e.size, _prev_as_read(e.body), _prev_as_read(e.init))
    if isinstance(e, Select):
        return Select(e.i, e.j, _prev_as_read(e.a), _prev_as_read(e.b))
    raise TypeError(e)


def run(p: Program, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run a program on the reference interpreter; returns every tensor."""
    env: dict[str, np.ndarray] = {}
    for i in p.inputs:
        a = np.asarray(inputs[i.name])
        a = a.astype(np.intp if i.kind == "index" else real_dtype())
        if a.shape != i.shape:
            raise ValueError(f"input {i.name}: expected shape {i.shape}, got {a.shape}")
        if i.bound is not None and a.size and (a.min() < 0 or a.max() >= i.bound):
            raise IndexError(f"input {i.name}: values must be in [0, {i.bound})")
        if i.kind == "index" and a.size and a.min() < 0:
            raise IndexError(f"input {i.name}: index values are natural numbers")
        env[i.name] = a
    for d in p.defs:
        env[d.name] = evaluate(d, env)
    return env


# --------------------------------------------------------------------------
# Cost: scalar operations, counted statically
# --------------------------------------------------------------------------


def iupper(e: IExpr, ranges: dict[str, int], bounds: dict | None = None) -> int:
    """The largest value an index expression can take when each variable v is below
    ranges[v] and each index input is below its bound. An estimate from above."""
    if isinstance(e, IVar):
        return max(ranges[e.name] - 1, 0)
    if isinstance(e, IConst):
        return e.value
    if isinstance(e, IBin):
        a, b = iupper(e.a, ranges, bounds), iupper(e.b, ranges, bounds)
        if e.op == "+":
            return a + b
        if e.op == "*":
            return a * b
        if e.op == "//":
            return a // e.b.value if isinstance(e.b, IConst) and e.b.value > 0 else a
        if e.op == "%":
            return min(a, b - 1) if b > 0 else a
        raise ValueError(e.op)
    if isinstance(e, IRead):
        bound = (bounds or {}).get(e.tensor)
        if bound is None:
            raise ValueError(f"index tensor {e.tensor} has no bound")
        return max(bound - 1, 0)
    raise TypeError(e)


def cost_expr(e: Expr, ranges: dict[str, int] | None = None, bounds: dict | None = None) -> int:
    """Scalar operations of one element. A reduction over a varying number of terms is
    counted at its longest."""
    ranges = ranges or {}
    if isinstance(e, (Const,)):
        return 0
    if isinstance(e, (Read, Rand, Prev)):
        return 1
    if isinstance(e, (Add, Mul)):
        return 1 + cost_expr(e.a, ranges, bounds) + cost_expr(e.b, ranges, bounds)
    if isinstance(e, (Neg, Fn)):
        return 1 + cost_expr(e.a, ranges, bounds)
    if isinstance(e, Reduction):
        n = e.size if isinstance(e.size, int) else iupper(e.size, ranges, bounds)
        return cost_expr(e.init, ranges, bounds) + n * (1 + cost_expr(e.body, {**ranges, e.var: n}, bounds))
    if isinstance(e, Select):
        return 1 + cost_expr(e.a, ranges, bounds) + cost_expr(e.b, ranges, bounds)
    raise TypeError(e)


def cost(p: Program) -> int:
    bounds = {i.name: i.bound for i in p.inputs if i.kind == "index"}
    total = 0
    for d in p.defs:
        ranges = dict(zip(d.vars, d.shape))
        if isinstance(d.body, Scan):
            # one row from the base, every other row from a step
            row = int(np.prod(d.shape[1:], dtype=np.int64))
            later = max(d.shape[0] - 1, 0)
            total += row * max(1, cost_expr(d.body.base, ranges, bounds))
            total += later * row * max(1, cost_expr(d.body.step, {**ranges, d.vars[0]: later}, bounds))
        else:
            total += int(np.prod(d.shape, dtype=np.int64)) * max(1, cost_expr(d.body, ranges, bounds))
    return total


# --------------------------------------------------------------------------
# Program surgery
# --------------------------------------------------------------------------


def live(p: Program) -> Program:
    """Drop definitions no output depends on."""
    defs = {d.name: d for d in p.defs}
    keep: set[str] = set()
    stack = list(p.outputs)
    while stack:
        n = stack.pop()
        if n in keep or n not in defs:
            continue
        keep.add(n)
        stack.extend(reads_of(defs[n].body))
    used = set(keep)
    for n in keep:
        used.update(reads_of(defs[n].body))
    used.update(p.outputs)
    return Program(
        [i for i in p.inputs if i.name in used],
        [d for d in p.defs if d.name in keep],
        list(p.outputs),
    )


def _size(shape: Iterable[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def flat_index(idx: tuple[IExpr, ...], shape: tuple[int, ...]) -> IExpr:
    """Row-major: ((i0 * n1 + i1) * n2 + i2) ...; a scalar lives at index 0."""
    if not idx:
        return IConst(0)
    e = idx[0]
    for x, n in zip(idx[1:], shape[1:]):
        e = iadd(imul(e, IConst(n)), x)
    return e


def unflat_index(i: IExpr, shape: tuple[int, ...]) -> tuple[IExpr, ...]:
    """The inverse of flat_index: axis d of flat index i is
    (i // prod(shape[d+1:])) % shape[d].  An axis of size 1 is always 0, the
    `// 1` is dropped, and so is the `%` on the first axis larger than 1."""
    out: list[IExpr] = []
    first = True
    for d, n in enumerate(shape):
        if n == 1:
            out.append(IConst(0))
            continue
        stride = _size(shape[d + 1:])
        e = i if stride == 1 else IBin("//", i, IConst(stride))
        if not first:
            e = IBin("%", e, IConst(n))
        first = False
        out.append(e)
    return tuple(out)


def normalize(p: Program) -> Program:
    """Unit-axis clean-up, applied to every program before it is compared:
    an index into an axis of size 1 is 0, a variable ranging over one value
    is 0, a sum over one value is its body, and `select(i == i, a, b)` is a.
    Constants are the reals they stand for, whatever type wrote them (`real_literal`), and the
    reciprocal of a power of two is the constant it is (`x / 8` is `x * 0.125`; `x / 3` stays a division).
    Index expressions are written as polynomials in one fixed order
    (`ipoly`), by rewrites that hold for every natural number."""
    shapes = {i.name: i.shape for i in p.inputs} | {d.name: d.shape for d in p.defs}
    return Program(list(p.inputs), [normalize_def(d, shapes) for d in p.defs], list(p.outputs))


def exact_reciprocal(c: float) -> float | None:
    """1/c when it is exactly a number, as it is for a power of two; otherwise None."""
    if c == 0 or not np.isfinite(c):
        return None
    m, _ = np.frexp(abs(c))
    if m != 0.5:
        return None
    r = 1.0 / c
    return r if np.isfinite(r) and r != 0 and Fraction(r) * Fraction(c) == 1 else None


def _bfloat16(v: float) -> float:
    """v rounded to bfloat16 (to nearest, ties to even), through float32's bits."""
    bits = int(np.array(v, dtype=np.float32).view(np.uint32))
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(np.array(bits, dtype=np.uint32).view(np.float32))


# Floating types from the narrowest, each as the rounding from a double into it.
_LADDER = (_bfloat16, lambda v: float(np.float16(v)), lambda v: float(np.float32(v)))


@lru_cache(maxsize=65536)
def real_literal(value) -> float:
    """The real a constant stands for, the same whatever floating type held it: the shortest
    decimal that rounds to the same number as `value` in a floating type that holds `value`
    exactly (bfloat16, half or float), or in float when none does (a double, such as Python's
    1 - 0.999). So 0.1 in Python, 0.1f in CUDA (0.100000001490...) and 0.1 in bfloat16
    (0.10009765625) are all 0.1, 0.0010000000000000009 is 0.001, and 1/8 is 0.125.
    Programs carry no number types: a constant is a real, and the precision that wrote it
    down is not part of what it means. Returned as the double nearest that decimal, which
    this function maps to itself."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"constant {value!r} is not a finite real")
    if v == 0.0:
        return 0.0
    best = None
    with np.errstate(over="ignore"):
        for k, rounding in enumerate(_LADDER):
            if rounding(v) != v and k < len(_LADDER) - 1:
                continue                        # this type does not hold the value
            target = rounding(v)
            if not math.isfinite(target) or target == 0.0:
                return v                        # past float's range: the number itself
            for digits in range(1, 18):
                d = float(f"{target:.{digits}g}")
                if rounding(d) == target:
                    if best is None or digits < best[0]:
                        best = (digits, d)
                    break
    return best[1]


def float32_literal(value):
    """Old name of `real_literal`: no constant is rounded to float32 any more."""
    return real_literal(value)


def normalize_def(d: Def, shapes: dict[str, tuple[int, ...]]) -> Def:
    def gi(x: IExpr, m) -> IExpr:
        if isinstance(x, IVar):
            return m.get(x.name, x)
        if isinstance(x, IConst):
            return x
        if isinstance(x, IBin):
            a, b = gi(x.a, m), gi(x.b, m)
            if x.op == "+":
                return iadd(a, b)
            if x.op == "*":
                return imul(a, b)
            if x.op == "//" and b == IConst(1):
                return a
            if x.op == "%" and b == IConst(1):
                return IConst(0)
            if a == IConst(0) and x.op in ("//", "%"):
                return IConst(0)
            return IBin(x.op, a, b)
        if isinstance(x, IRead):
            return IRead(x.tensor, idx(x.tensor, x.idx, m))
        raise TypeError(x)

    def idx(name, es, m):
        return tuple(IConst(0) if n == 1 else gi(e, m) for e, n in zip(es, shapes[name], strict=True))

    def g(x: Expr, m) -> Expr:
        if isinstance(x, Const):
            return Const(real_literal(x.value))
        if isinstance(x, Read):
            return Read(x.tensor, idx(x.tensor, x.idx, m))
        if isinstance(x, Add):
            return add(g(x.a, m), g(x.b, m))
        if isinstance(x, Mul):
            return mul(g(x.a, m), g(x.b, m))
        if isinstance(x, Neg):
            a = g(x.a, m)
            return Const(-a.value) if isinstance(a, Const) else Neg(a)
        if isinstance(x, Fn):
            a = g(x.a, m)
            if x.name == "recip" and isinstance(a, Const) and exact_reciprocal(a.value) is not None:
                return Const(exact_reciprocal(a.value))      # 1/8 is 0.125, the same real
            return Fn(x.name, a)
        if isinstance(x, Reduction):
            # how many terms it has, once the variables that take one value are 0: `v + 1`
            # terms along an axis of one row is one term
            size = map_size(x.size, lambda n: gi(n, m))
            if size == 0:
                return g(x.init, m)                 # no terms: what it starts from
            if isinstance(x, Sum) and size == 1:
                return add(g(x.init, m), g(x.body, {**m, x.var: IConst(0)}))
            inner = {k: v for k, v in m.items() if k != x.var}
            return type(x)(x.var, size, g(x.body, inner), g(x.init, m))
        if isinstance(x, Select):
            i, j = gi(x.i, m), gi(x.j, m)
            if i == j:
                return g(x.a, m)
            if isinstance(i, IConst) and isinstance(j, IConst):
                return g(x.b, m)
            return Select(i, j, g(x.a, m), g(x.b, m))
        if isinstance(x, Rand):
            return Rand(x.stream, gi(x.idx, m))
        if isinstance(x, Prev):             # the row before, at the definition's other axes
            return Prev(tuple(IConst(0) if n == 1 else gi(e, m) for e, n in zip(x.idx, d.shape[1:], strict=True)))
        raise TypeError(x)

    m0 = {v: IConst(0) for v, n in zip(d.vars, d.shape) if n == 1}
    if isinstance(d.body, Scan):
        # The row variable is 0 in the base. In the step it is the row before, which takes
        # one value fewer than the tensor has rows: it is 0 where there are two rows.
        row, rows = d.vars[0], d.shape[0]
        rest = {v: i for v, i in m0.items() if v != row}
        later = {**rest, row: IConst(0)} if rows <= 2 else rest
        body = Scan(g(d.body.base, {**rest, row: IConst(0)}), g(d.body.step, later))
        d = canon(Def(d.name, d.vars, d.shape, body))
        from . import ipoly
        return Def(d.name, d.vars, d.shape, map_index(d.body, ipoly.canon))
    d = canon(Def(d.name, d.vars, d.shape, g(d.body, m0)))
    # One spelling per index polynomial, chosen after the variables have their final names.
    from . import ipoly
    return Def(d.name, d.vars, d.shape, map_index(d.body, ipoly.canon))


def map_index(e: Expr, f) -> Expr:
    """Rebuild `e`, replacing every outermost index expression x by f(x)."""
    if isinstance(e, Const):
        return e
    if isinstance(e, Read):
        return Read(e.tensor, tuple(f(x) for x in e.idx))
    if isinstance(e, (Add, Mul)):
        return type(e)(map_index(e.a, f), map_index(e.b, f))
    if isinstance(e, Neg):
        return Neg(map_index(e.a, f))
    if isinstance(e, Fn):
        return Fn(e.name, map_index(e.a, f))
    if isinstance(e, Reduction):
        return type(e)(e.var, map_size(e.size, f), map_index(e.body, f), map_index(e.init, f))
    if isinstance(e, Select):
        return Select(f(e.i), f(e.j), map_index(e.a, f), map_index(e.b, f))
    if isinstance(e, Rand):
        return Rand(e.stream, f(e.idx))
    if isinstance(e, Prev):
        return Prev(tuple(f(x) for x in e.idx))
    if isinstance(e, Scan):
        return Scan(map_index(e.base, f), map_index(e.step, f))
    raise TypeError(e)
