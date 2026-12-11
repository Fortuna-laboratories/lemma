"""Warps: what a shuffle hands from one lane to another, and the folds that pass through it.

A kernel that calls `__shfl_xor_sync` is read one lane at a time, not as one thread that stands
for all of them. The 32 lanes of a warp are run side by side (`Lockstep`): each lane's integers
are numbers (its lane is a constant, its warp a variable), so its loops and branches are read
as they run, and a shuffle is where the lanes meet. Every lane runs until it reaches a shuffle,
and when all 32 have arrived the shuffle is carried out: lane l gets what lane l ^ k passed.
It is carried out only if the 32 lanes arrive at the same shuffle of the text, in the same
call, with the same constant lane mask and the same warps still running; a lane that has
returned, or that took another path, or that shuffles another number of times, is refused
(CUDA leaves a shuffle that not every named lane executes undefined).

A float that passes through a shuffle is kept as a `Fold`, a maximum or a sum of leaves
that each lane contributed, so that the lanes' different orders of adding agree. A butterfly
adds lane l's value to lane l ^ 1's, then the pair to the pair 2 away, and so on: the leaves
of every lane end up the same set, each exactly once, which the real numbers add or take the
maximum of in any order. A fold is turned back into an expression only when something other
than `max`, `+` and a shuffle uses it (`realize`): a set of leaves that are one formula of
the column, `f(0), f(1), ... f(n - 1)`, becomes the reduction `sum[c: n] f(c)` (or `max`),
checked by putting each column back into the formula; any other set becomes the explicit chain
of additions or maxima. `-infinity` is a maximum with no leaves, the identity of max: it can
start a maximum and nothing else, and a maximum that still has no leaves when it is used is
refused. Nothing here is trusted beyond what it checks: a formula that does not check is read
as the explicit chain, which is the same real number, or refused.
"""
from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass

from . import core
from .clang import Reject
from .core import Add, Const, Expr, Fn, IConst, IVar, Neg

LANES = 32


@dataclass(frozen=True)
class Fold:
    """The maximum (op "max") or the sum (op "sum") of its leaves, a multiset of expressions.
    A maximum of no leaves is -infinity, the identity of max; a sum of none is 0."""
    op: str
    leaves: tuple


@dataclass(frozen=True)
class Shfl:
    """What the lane a shuffle names held: a float, or a fold. `max` and `+` take it as one of their leaves (so
    that a butterfly's sums are folds); any other use of it is the value itself (`realize`)."""
    value: object


@dataclass(frozen=True)
class Reduced:
    """What `cub::BlockReduce<float, N>(storage).Reduce(v, cuda::std::plus<>{}, n)` returns: `expr`, the sum over the
    block's lanes of what each held, which the library gives to thread 0 and to no other thread. It is held as it
    is in a variable or an array of the thread's own and turns into `expr` where the thread is the block's first
    (`kernels._Kernel.unreduce`); read anywhere else, it is refused."""
    expr: Expr


def folded(x) -> bool:
    return isinstance(x, (Fold, Shfl))


def leaves(x, op: str, fail) -> tuple:
    """The terms that `x` is the maximum (op "max") or the sum (op "sum") of."""
    if isinstance(x, Shfl):
        return leaves(x.value, op, fail)
    if isinstance(x, Fold):
        if x.op != op:
            fail(f"a {x.op} (-infinity is the start of a maximum) is used in a {'maximum' if op == 'max' else 'sum'}")
        return x.leaves
    if op == "sum":
        if isinstance(x, Add):
            return leaves(x.a, op, fail) + leaves(x.b, op, fail)
        if x == Const(0.0):
            return ()
    return (x,)


# the most terms one fold may hold: a row of 32768 columns. More is a shuffle repeated until its terms double each time.
MAX_LEAVES = 1 << 15


def combine(op: str, x, y, fail) -> Fold:
    """max(x, y), or x + y, where one of them is a fold or a shuffled value. A maximum counts a term once
    (max(a, a) is a: the same real number), a sum as many times as it is added."""
    both = leaves(x, op, fail) + leaves(y, op, fail)
    if len(both) > MAX_LEAVES:
        fail(f"a value from other lanes would add up more than {MAX_LEAVES} terms (a shuffle in a loop of many "
             "iterations doubles them each time)")
    return Fold(op, tuple(dict.fromkeys(both)) if op == "max" else both)


def chain(op: str, terms: tuple) -> Expr:
    """The terms taken two at a time: a sum as additions, a maximum as `b + relu(a - b)`."""
    out = terms[0]
    for t in terms[1:]:
        out = Add(out, t) if op == "sum" else Add(t, Fn("relu", Add(out, Neg(t))))
    return out


class _Hole:
    """Where the expressions being unified differ in an index constant: the constants, one for each."""
    __slots__ = ("values",)

    def __init__(self, values: tuple):
        self.values = values


class _Part:
    """An expression of the same shape in every one of those unified, with holes in its fields."""
    __slots__ = ("kind", "parts")

    def __init__(self, kind, parts: dict):
        self.kind, self.parts = kind, parts


def unify(items: list):
    """One expression that every item is, up to index constants where they differ (`_Hole`),
    or None where they differ in anything else."""
    first = items[0]
    if all(x == first for x in items[1:]):
        return first
    kind = type(first)
    if any(type(x) is not kind for x in items):
        return None
    if kind is IConst:
        return _Hole(tuple(x.value for x in items))
    if kind is tuple:
        if any(len(x) != len(first) for x in items):
            return None
        parts = [unify([x[k] for x in items]) for k in range(len(first))]
        return None if any(p is None for p in parts) else tuple(parts)
    if dataclasses.is_dataclass(first):
        parts = {}
        for f in dataclasses.fields(first):
            u = unify([getattr(x, f.name) for x in items])
            if u is None:
                return None
            parts[f.name] = u
        return _Part(kind, parts)
    return None


def holes(u) -> list:
    """The holes of a unified expression, in order."""
    if isinstance(u, _Hole):
        return [u]
    if isinstance(u, _Part):
        return [h for v in u.parts.values() for h in holes(v)]
    if isinstance(u, tuple):
        return [h for v in u for h in holes(v)]
    return []


def fill(u, at):
    """The unified expression with every hole replaced by `at`."""
    if isinstance(u, _Hole):
        return at
    if isinstance(u, _Part):
        return u.kind(**{k: fill(v, at) for k, v in u.parts.items()})
    if isinstance(u, tuple):
        return tuple(fill(v, at) for v in u)
    return u


def fill_each(u, at):
    """The unified expression with each hole, in the order of `holes`, replaced by the next of `at`."""
    if isinstance(u, _Hole):
        return next(at)
    if isinstance(u, _Part):
        return u.kind(**{k: fill_each(v, at) for k, v in u.parts.items()})
    if isinstance(u, tuple):
        return tuple(fill_each(v, at) for v in u)
    return u


def _digit(values: tuple):
    """(a, b, u, m) if values[k] = a + b * ((k / u) % m) for every k, with b >= 1, u >= 1 and m >= 2 (a digit of k
    in base m counted from u), or None. The first k where the value changes tells u; the first change tells b."""
    n = len(values)
    a = values[0]
    for u in range(1, n):
        if values[u] != a:
            break
    else:
        return None
    b = values[u] - a
    if b < 1:
        return None
    for m in range(2, n // u + 1):
        if all(values[k] == a + b * ((k // u) % m) for k in range(n)):
            return a, b, u, m
    return None


def by_index(values: list, j: str):
    """One formula in the variable `j` whose value at j = k is values[k], where the values are one formula that
    differs only in index constants (`unify`) and each constant is a digit of k, a + b * ((k / u) % m): the
    arms of `select(j == 0, v0, select(j == 1, v1, ...))` that are one formula of the place the arm is for
    (the row and the half of a row that j counts). The constants are put back as those digits of j, so that the
    result is checked by evaluation here at every k and not read on trust; None if they are not."""
    from . import normal
    n = len(values)
    try:
        # the same reduction in two arms has two names, and an index that adds 0 in one arm has no addition in another
        values = [_padded(normal._rename(v, 0)) for v in values]
    except TypeError:
        return None
    u = unify(list(values))
    if u is None or isinstance(u, (_Hole, tuple)):
        return None
    atoms = []
    for h in holes(u):
        d = _digit(h.values)
        if d is None or len(h.values) != n:
            return None
        a, b, unit, m = d
        digit = IVar(j)
        if unit > 1:
            digit = core.IBin("//", digit, IConst(unit))
        if unit * m < n or n % (unit * m):
            digit = core.IBin("%", digit, IConst(m))
        if b != 1:
            digit = core.IBin("*", IConst(b), digit)
        atoms.append(core.IBin("+", IConst(a), digit) if a else digit)
    # the atoms again, at every k: the check that no digit was read on trust
    for h, atom in zip(holes(u), atoms):
        if any(_ieval(atom, j, k) != h.values[k] for k in range(n)):
            return None
    return fill_each(u, iter(atoms))


def _padded(x):
    """The expression with every index of a read written as a sum with a constant, `i + 0` for `i`: the same
    shape in every arm that reads the same place at another distance."""
    def i(e):
        if isinstance(e, IConst):
            return e
        if isinstance(e, core.IBin) and e.op == "+" and isinstance(e.b, IConst):
            return e
        return core.IBin("+", e, IConst(0))
    if isinstance(x, core.Read):
        return core.Read(x.tensor, tuple(i(k) for k in x.idx))
    if isinstance(x, core.Reduction):
        return type(x)(x.var, x.size, _padded(x.body), _padded(x.init))
    if isinstance(x, (core.Add, core.Mul)):
        return type(x)(_padded(x.a), _padded(x.b))
    if isinstance(x, (core.Neg, core.Fn)):
        return dataclasses.replace(x, a=_padded(x.a))
    if isinstance(x, core.Select):
        return core.Select(x.i, x.j, _padded(x.a), _padded(x.b))
    return x


def _ieval(e, j: str, k: int) -> int:
    """The number an index expression of constants, + * // % and the variable `j` is at j = k."""
    if isinstance(e, IConst):
        return e.value
    if isinstance(e, IVar):
        if e.name != j:
            raise ValueError(e.name)
        return k
    a, b = _ieval(e.a, j, k), _ieval(e.b, j, k)
    return a + b if e.op == "+" else a * b if e.op == "*" else a // b if e.op == "//" else a % b


def columns(terms: tuple, var: str):
    """(formula, n) if the terms are f(0), f(1), ... f(n - 1) in some order for one formula f of
    the variable `var`, which differ in index constants only: each term is the formula with its
    column put in, which is checked here, term by term."""
    n = len(terms)
    u = unify(list(terms))
    if u is None or isinstance(u, (_Hole, tuple)):
        return None
    found = holes(u)
    if not found or any(h.values != found[0].values for h in found) or sorted(found[0].values) != list(range(n)):
        return None
    body = fill(u, IVar(var))
    for term, k in zip(terms, found[0].values):
        if fill(u, IConst(k)) != term:
            return None
    return body, n


def realize(x, fresh, cache: dict, fail) -> Expr:
    """The expression a fold stands for."""
    if isinstance(x, Shfl):
        # the lane a shuffle names held this value when it arrived at the shuffle, and every lane arrived before
        # any went on: what this lane gets is exactly that expression, whatever uses it
        return realize(x.value, fresh, cache, fail)
    if not isinstance(x, Fold):
        return x
    if x.op == "max" and not x.leaves:
        fail("-infinity is the identity of max: it starts a maximum, and no other use is read")
    if not x.leaves:
        return Const(0.0)
    key = (x.op, frozenset(_count(x.leaves).items()))
    if key not in cache:
        cache[key] = _build(x, fresh, fail)
    return cache[key]


def _count(terms: tuple) -> dict:
    out: dict = {}
    for t in terms:
        out[t] = out.get(t, 0) + 1
    return out


def _build(x: Fold, fresh, fail) -> Expr:
    terms = x.leaves
    if len(terms) == 1:
        return terms[0]
    var = fresh()
    found = columns(terms, var)
    if found is None:
        return chain(x.op, terms)
    body, n = found
    if x.op == "sum":
        return core.Sum(var, n, body)
    return core.Max(var, n, body, core.subst(body, {var: IConst(0)}))


@dataclass(frozen=True)
class Meeting:
    """Where a lane is when it shuffles: which shuffle of the text (`shuffle`), reached through which calls
    of `__device__` functions (`calls`: the function, which call it is, and which call site of the text),
    in which iteration of which loops (`loops`), with which warps still running (`warps`). Numbers stand
    for the nodes of the text, so that a refusal can say which is which: the first one met is 1."""
    shuffle: int
    calls: tuple
    loops: tuple
    warps: tuple

    def describe(self) -> str:
        via = ", then ".join(f"{name} (its call {serial}, from call site {site})" for name, serial, site in self.calls)
        where = f"shuffle {self.shuffle} of the text, reached through {via}" if via else f"shuffle {self.shuffle} of the text"
        if self.loops:
            where += ", in " + ", ".join(f"iteration {k} of loop {n}" for n, k in self.loops)
        return where


class _Abort(BaseException):
    """Raised in a lane that is waiting at a shuffle when the others have failed."""


class Lockstep:
    """The lanes of one warp, each running its own program in a thread of its own, one at a time.

    `bodies[l]()` runs lane l. A lane that calls `exchange` stops there; when all of them have
    stopped, the shuffle is carried out and they run on. Only one thread runs at any moment, so
    the lanes share the reader's state the way one thread would."""

    def __init__(self, bodies: list, fail):
        self.n, self.bodies, self.fail = len(bodies), bodies, fail
        self.go = [threading.Semaphore(0) for _ in bodies]
        self.back = threading.Semaphore(0)
        self.state = ["new"] * self.n
        self.posted: list = [None] * self.n
        self.result: list = [None] * self.n
        self.error: list = [None] * self.n
        self.aborted = False
        self.rounds = 0

    def _main(self, lane: int):
        self.go[lane].acquire()
        try:
            if not self.aborted:
                self.bodies[lane]()
                self.state[lane] = "done"
        except _Abort:
            self.state[lane] = "done"
        except BaseException as e:      # noqa: BLE001 (handed to the caller)
            self.error[lane] = e
            self.state[lane] = "failed"
        finally:
            self.back.release()

    def exchange(self, lane: int, key, k: int, value):
        """Lane `lane` shuffles `value` by the lane mask `k`. It gets the value of lane ^ k."""
        self.posted[lane] = (key, k, value)
        self.state[lane] = "waiting"
        self.back.release()
        self.go[lane].acquire()
        if self.aborted:
            raise _Abort()
        self.state[lane] = "running"
        return self.result[lane]

    def run(self):
        old = threading.stack_size()
        threading.stack_size(32 * 1024 * 1024)
        try:
            threads = [threading.Thread(target=self._main, args=(lane,), daemon=True) for lane in range(self.n)]
            for t in threads:
                t.start()
        finally:
            threading.stack_size(old)
        try:
            while True:
                for lane in range(self.n):
                    if self.state[lane] in ("done", "failed"):
                        continue
                    self.go[lane].release()
                    self.back.acquire()
                    if self.state[lane] == "failed":
                        raise self.error[lane]
                waiting = [lane for lane in range(self.n) if self.state[lane] == "waiting"]
                if not waiting:
                    return
                if len(waiting) != self.n:
                    self.fail(f"a lane has returned while {len(waiting)} wait at a shuffle: a shuffle is "
                              "executed by every lane of the warp, or by none")
                (key, k, _), *rest = (self.posted[lane] for lane in range(self.n))
                for lane, p in enumerate(rest, 1):
                    if p[0] != key:
                        self.fail(f"the lanes of a warp reach different shuffles: lane 0 is at {key.describe()} and lane "
                                  f"{lane} at {p[0].describe()}. A shuffle is carried out when the 32 lanes arrive at one "
                                  "call of the text: lanes that run two instructions meet only from sm_70 on, and "
                                  "the result is undefined before it")
                    if p[1] != k:
                        self.fail(f"the lanes of a warp shuffle by different lane masks: lane 0 by {k} and lane {lane} by {p[1]}")
                self.rounds += 1
                for lane in range(self.n):
                    self.result[lane] = Shfl(self.posted[lane ^ k][2])
        finally:
            self.aborted = True
            for lane in range(self.n):
                self.go[lane].release()
            for t in threads:
                t.join(timeout=5)
