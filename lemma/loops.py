"""Lower a function that keeps its loops to tensor equations, once for all iterations.

The flat tracer runs a function and writes one equation per tensor, so a loop of n
iterations becomes n copies of its body. Here the body of a loop is read once, for an
iteration that stands for all of them, and every tensor it computes gets the loop's
counter as one more axis. `for end in range(1, n + 1): outputs.append(f(x[:, :end]))`
becomes tensors with a leading axis `end`, whatever n is, and a sum over the rows seen
so far becomes a sum of `end` terms (`core.Reduction` with a size that is an index
expression). The number of equations no longer depends on the length.

This module proposes equations using the library's tensor operations on one
iteration. For the checked fragment, the compiler requires a Bend proof that
the equations give the same history as the structured source. Other supported
loops use the legacy lowering.

The following constructs can be lowered. Other constructs raise `Unsupported`.

* a loop or comprehension over `range(...)` or over a sequence of rows, whose body
  computes tensors and appends one value to a list that was empty before the loop;
* in such a loop, a name that held a real tensor before the loop and is assigned in its
  body: a value carried from one iteration to the next (`state = 0.5 * state + row`). It
  is read as a recurrence (`core.Scan`), a tensor with a row for every iteration and one
  more: row 0 is what the name held before the loop, row t + 1 is what the body makes of
  row t, and the last row is what it holds after the loop. The loop is the outermost one,
  has a fixed number of iterations, and the update of one carried name does not read
  another;
* a loop whose whole body is `acc = maximum(acc, item)` or `acc = acc + item`, and
  `sum(...)` of a sequence: a maximum or a sum over as many terms as the sequence has;
* sequences of rows: `tuple(...)`/`list(...)` of a comprehension, `zip(..., strict=True)`,
  `seq[k]`, `seq[-1]`, `seq[1:]`, `seq[:k]`;
* a prefix `x[:, :end]` of a tensor, whose length along that axis is `end`: the
  operations that act on each row on its own see the rows of x, and its shape says `end`;
* `x[:, t]` at a loop counter.

A row past the length a sequence or a prefix has at some iteration is computed all
the same, from rows that exist, and nothing reads it: a sum over the rows seen so
far counts only those.

Python cuts a slice short where its sequence ends, and here a slice has the length
that is written. So every slice and every position is shown to fit, at every
iteration, from the bounds of the counters in scope (`_Lower.fits`); one that is not
shown to fit is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import control, core
from .core import IBin, IConst, IVar, Max, Read, Sum
from .tensor import Tensor, Trace, Value, _equations_only, build, fresh


class Unsupported(Exception):
    """The structured function cannot be lowered to tensor equations."""


# -- numbers that depend on loop counters ----------------------------------------------------


class Sym:
    """A natural number that depends on the counters of the loops in scope:
    const + coefficient * counter + ..., all of them natural numbers."""
    __slots__ = ("const", "terms")

    def __init__(self, const: int = 0, terms: tuple = ()):
        self.const = const
        self.terms = tuple(sorted((v, c) for v, c in terms if c))

    def __add__(self, other):
        if isinstance(other, int) and not isinstance(other, bool):
            if self.const + other < 0:
                raise Unsupported("a number that may go below zero")
            return _number(Sym(self.const + other, self.terms))
        if isinstance(other, Sym):
            merged = dict(self.terms)
            for v, c in other.terms:
                merged[v] = merged.get(v, 0) + c
            return _number(Sym(self.const + other.const, tuple(merged.items())))
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, int) and not isinstance(other, bool):
            return self + (-other)
        return NotImplemented

    def __eq__(self, other):
        return isinstance(other, Sym) and (self.const, self.terms) == (other.const, other.terms)

    def __hash__(self):
        return hash((self.const, self.terms))

    def replace(self, var: str, value) -> "int | Sym":
        """This number with one counter given a value."""
        out = Sym(self.const, tuple((v, c) for v, c in self.terms if v != var))
        for v, c in self.terms:
            if v == var:
                for _ in range(c):
                    out = out + value
        return _number(out)

    def expr(self) -> core.IExpr:
        e = None
        for v, c in self.terms:
            term = IVar(v) if c == 1 else IBin("*", IVar(v), IConst(c))
            e = term if e is None else IBin("+", e, term)
        if e is None:
            return IConst(self.const)
        return IBin("+", e, IConst(self.const)) if self.const else e

    def upper(self, ranges: dict[str, int]) -> int:
        """Its largest value when every counter v stays below ranges[v]."""
        return self.const + sum(c * max(ranges[v] - 1, 0) for v, c in self.terms)


def _number(x):
    return x.const if isinstance(x, Sym) and not x.terms else x


def _index(x) -> core.IExpr:
    return IConst(x) if isinstance(x, int) else x.expr()


# -- values ----------------------------------------------------------------------------------


@dataclass(eq=False)
class Scope:
    """One loop being read: its counter, which takes the values 0 .. length - 1. The
    length may depend on the counters of the loops around it; `extent` is its largest value,
    and at least 1, since the tensors of the loop have the counter as an axis."""
    var: str
    extent: int
    parent: "Scope | None"
    length: "int | Sym" = 0

    def chain(self) -> list["Scope"]:
        out, s = [], self
        while s is not None:
            out.append(s)
            s = s.parent
        return out[::-1]


@dataclass(eq=False)
class Ten:
    """A tensor of the iteration being read. `lengths` says how many rows of an axis
    exist, where that is fewer than the axis holds: a prefix `x[:, :end]` is x itself
    with length `end` along axis 1."""
    tensor: Tensor
    lengths: dict = field(default_factory=dict)

    @property
    def shape(self):
        return tuple(self.lengths.get(axis, n) for axis, n in enumerate(self.tensor.shape))


@dataclass(eq=False)
class Seq:
    """A sequence of rows: how many it has, and the row at a position. `kind` is what
    Python holds it in, a list or a tuple: the rows are the same, the value returned is not."""
    length: "int | Sym"
    at: object          # position (int or Sym) -> value
    kind: str = "list"


_INLINE = 100_000               # the nodes a carried value's update may have, written out
_EMPTY = Seq(0, None)           # `[]`, before a loop appends to it
_GONE = object()                # a name whose value belonged to one iteration of a loop that has ended


# -- the lowering ----------------------------------------------------------------------------


class _Lower:
    def __init__(self, program: control.Program, captures: dict):
        self.program = program
        self.captures = captures
        self.scope: Scope | None = None
        self.trace = Trace()
        self.home: dict[str, Scope | None] = {}        # value -> the loop it was computed in
        self.explicit: dict[tuple[str, str], tuple] = {}   # (reader, read) -> the positions in loops that have ended
        self.cache: dict = {}

    # .. scopes ..

    def ranges(self) -> dict[str, int]:
        return {s.var: s.extent for s in (self.scope.chain() if self.scope else [])}

    def open(self, length) -> Scope:
        """Start reading a loop of `length` iterations."""
        self.scope = Scope(fresh("l"), max(self.extent(length), 1), self.scope, length)
        return self.scope

    def fits(self, a, b) -> bool:
        """Whether a <= b at every iteration of the loops in scope. Both are natural numbers
        set by their counters. The least value of b - a is found by taking the counters out
        one by one, innermost first, each at the end of its range where b - a is smallest:
        a counter runs from 0 to its loop's length - 1, and that length depends only on the
        counters of the loops around it."""
        const, coef = 0, {}
        for x, sign in ((b, 1), (a, -1)):
            if isinstance(x, Sym):
                const += sign * x.const
                for v, c in x.terms:
                    coef[v] = coef.get(v, 0) + sign * c
            elif isinstance(x, int) and not isinstance(x, bool):
                const += sign * x
            else:
                return False
        for s in reversed(self.scope.chain() if self.scope else []):
            c = coef.pop(s.var, 0)
            if c >= 0:
                continue                    # smallest where the counter is 0
            if isinstance(s.length, Sym):   # smallest where the counter is length - 1
                const += c * (s.length.const - 1)
                for v, k in s.length.terms:
                    coef[v] = coef.get(v, 0) + c * k
            else:
                const += c * (s.length - 1)
        return not any(coef.values()) and const >= 0

    def close(self) -> None:
        self.scope = self.scope.parent

    def made(self, since: int) -> None:
        """Every tensor defined since then belongs to the loop being read."""
        for v in self.trace.values[since:]:
            self.home.setdefault(v.name, self.scope)

    def new(self, shape, fn, parents) -> Tensor:
        since = len(self.trace.values)
        v = build(shape, fn, parents)
        self.made(since)
        return Tensor(v)

    # .. the row of a loop that has ended, at a position ..

    def row(self, value, scope: Scope, position):
        """`value` was computed in `scope`, for its counter. The same at `position`."""
        if isinstance(value, tuple):
            return tuple(self.row(v, scope, position) for v in value)
        if isinstance(value, Sym):
            return value.replace(scope.var, position)
        if isinstance(value, (int, float)) or value is None:
            return value
        if not isinstance(value, Ten):
            raise Unsupported("a sequence whose rows are not tensors")
        home = self.home.get(value.tensor._v.name)
        if home is not scope:
            if home is not None and scope in home.chain():
                raise Unsupported("a row computed in a loop inside the loop that made the sequence")
            return value                    # computed outside the loop: the same at every position
        key = (value.tensor._v.name, position, id(self.scope))
        if key not in self.cache:
            parent = value.tensor._v
            picked = self.new(parent.shape, lambda *i: Read(parent.name, i), [parent])
            self.explicit[(picked._v.name, parent.name)] = (_index(position),)
            lengths = {axis: n.replace(scope.var, position) if isinstance(n, Sym) else n
                       for axis, n in value.lengths.items()}
            if any(not isinstance(n, Sym) and n != parent.shape[a] for a, n in lengths.items()):
                # at this position the prefix is a fixed number of rows, fewer than the axis
                # holds: dropping the length would read the rows after them
                raise Unsupported("a prefix of fixed length read out of a loop")
            self.cache[key] = Ten(picked, {a: n for a, n in lengths.items() if isinstance(n, Sym)})
        return self.cache[key]

    def built(self, length, scope: Scope, value) -> Seq:
        return Seq(length, lambda position: self.row(value, scope, position))

    def extent(self, length) -> int:
        return length if isinstance(length, int) else length.upper(self.ranges())

    # .. functions and statements ..

    def call(self, fn: control.Function, args: list):
        if len(args) != len(fn.params):
            raise Unsupported(f"{fn.name} is called with {len(args)} arguments")
        result = self.block(fn.body, dict(zip(fn.params, args)))
        return result[0] if result is not None else None

    def block(self, stmts, env: dict):
        for s in stmts:
            if isinstance(s, control.Bind):
                self.bind(s.target, self.expr(s.value, env), env)
            elif isinstance(s, control.Return):
                return (self.expr(s.value, env),)
            elif isinstance(s, control.Fold):
                self.fold(s, env)
            else:
                raise Unsupported(f"a {type(s).__name__.lower()} statement")
        return None

    def bind(self, target, value, env: dict) -> None:
        if isinstance(target, str):
            env[target] = value
            return
        if not isinstance(value, tuple) or len(value) != len(target):
            raise Unsupported("unpacking something that is not a tuple of that many values")
        for t, v in zip(target, value):
            self.bind(t, v, env)

    def fold(self, s: control.Fold, env: dict) -> None:
        if s.otherwise:
            raise Unsupported("a loop with an else clause")
        rows = self.rows_of(self.expr(s.iterable, env))
        if rows is None:
            raise Unsupported("a loop over something that is not a sequence of rows")
        if not isinstance(s.target, str):
            raise Unsupported("a loop that unpacks its item")
        body = s.body
        # `acc = maximum(acc, item)` or `acc = add(acc, item)`: a maximum or a sum over the rows
        if len(body) == 1 and isinstance(body[0], control.Bind) and isinstance(body[0].target, str):
            acc, e = body[0].target, body[0].value
            operands = [(a.op, a.arg) for a in e.args]
            if (e.op in ("maximum", "add") and sorted(operands) == sorted([("local", acc), ("local", s.target)])
                    and acc != s.target and isinstance(env.get(acc), Ten)):
                env[acc] = self.reduce("max" if e.op == "maximum" else "sum", rows, env[acc])
                env[s.target] = _GONE
                return
        # The value at the append supplies the row, including when a carried update follows it.
        assigned = [b.target for b in body if isinstance(b, control.Bind)]
        if len(assigned) != len(body) or not all(isinstance(t, str) for t in assigned):
            raise Unsupported("a loop body that is not a list of plain assignments")
        pushes = [b for b in body if b.value.op == "append"]
        if len(pushes) != 1:
            raise Unsupported("a loop must append one value to a list that was empty before it")
        push, = pushes
        e = push.value
        if not (len(e.args) == 2 and e.args[0].op == "local" and e.args[0].arg == push.target
                and assigned.count(push.target) == 1 and env.get(push.target) is _EMPTY):
            raise Unsupported("a loop must append under the list's own fresh name")
        if s.target in assigned:
            raise Unsupported("a loop that assigns its own item")
        scope = self.open(rows.length)
        inner = dict(env)
        carried: dict[str, Tensor] = {}
        once = []           # in a loop of one iteration: the names that only pass through it
        for name in dict.fromkeys(b.target for b in body if b is not push):
            before = env.get(name)
            if isinstance(before, Ten) and not before.lengths and before.tensor.kind == "real":
                if rows.length == 1:
                    # One iteration carries nothing: it finds what the name held before the
                    # loop, and what it leaves is what the name holds after it.
                    once.append(name)
                    continue
                # It held a tensor before the loop and the body assigns it: every iteration
                # finds in it what the one before left. Inside the loop the name is the row of
                # a recurrence at the loop's counter (`carry`).
                carried[name] = self.carry(before, scope, rows.length)
                inner[name] = Ten(carried[name])
            elif name in inner:
                inner[name] = _GONE          # any other value carried between iterations is not read here
        inner[s.target] = rows.at(Sym(0, ((scope.var, 1),)))
        # The list being built grows by a row an iteration. It is read here once, so inside
        # the body it has no one length or content: reading it there is not read.
        inner[push.target] = _GONE
        for b in body:
            if b is push:
                value = self.expr(e.args[1], inner)    # capture the value at the append
            else:
                self.bind(b.target, self.expr(b.value, inner), inner)
        for name, tensor in carried.items():
            self.settle(name, tensor, inner[name], scope, {t._v.name for t in carried.values()})
        self.close()
        for name in assigned + [s.target]:
            env[name] = _GONE
        for name, tensor in carried.items():
            env[name] = self.row(Ten(tensor), scope, rows.length)      # after the loop: its last row
        for name in once:
            env[name] = self.row(inner[name], scope, 0)
        env[push.target] = self.built(rows.length, scope, value)

    def carry(self, before: Ten, scope: Scope, length) -> Tensor:
        """The tensor for a value carried through the loop being read: a recurrence with the
        loop's counter as its first axis, so that inside the loop the name is its row at the
        counter, the value on entry to that iteration. Its step is written when the body has
        been read (`settle`); until then its body is only its base, the value before the loop."""
        if scope.parent is not None:
            raise Unsupported("a value carried through a loop inside another loop")
        if not isinstance(length, int) or length < 1:
            raise Unsupported("a value carried through a loop whose number of iterations is not fixed")
        v = before.tensor._v
        return self.new(v.shape, lambda *i: Read(v.name, i), [v])

    def settle(self, name: str, tensor: Tensor, after, scope: Scope, others: set) -> None:
        """Write the recurrence of a carried value, now that the body of its loop is read:
        row 0 is what it held before the loop, row t + 1 is what the body made of row t."""
        v = tensor._v
        if (not isinstance(after, Ten) or after.lengths or after.tensor.kind != "real"
                or after.tensor.shape != v.shape):
            raise Unsupported(f"{name} is carried through a loop and does not stay a real tensor of one shape")
        reads: dict = {}
        budget = [_INLINE]
        step = self.inlined(after.tensor._v, tuple(IVar(a) for a in v.vars), scope, v, others, reads, budget)
        v.parents = {**v.parents, **reads}
        v.body = core.Scan(v.body, step)

    def inlined(self, v, idx: tuple, scope: Scope, me, others: set, reads: dict, budget: list):
        """Element `idx` of a tensor of the iteration being read, written out down to the
        tensors made outside the loop and to the row before of the carried tensor `me`.

        A step of a recurrence reads only its own row before and tensors defined before it,
        and the tensors of the iteration are defined after the recurrence, which they read.
        So the step holds their definitions in place of their names."""
        budget[0] -= 1
        if budget[0] < 0:
            raise Unsupported("a carried value with too long an update")
        if v is me:
            return core.Prev(idx)
        if v.name in others:
            raise Unsupported("the update of one carried value reads another")
        home = self.home.get(v.name)
        if home is not scope:
            if home is not None:
                raise Unsupported("a carried value updated from a tensor of another loop")
            reads[v.name] = v
            return Read(v.name, idx)                # made outside every loop: read as it is

        def read(r):
            if (v.name, r.tensor) in self.explicit:
                raise Unsupported("a carried value updated from a row of a sequence or from a reduction over one")
            return self.inlined(v.parents[r.tensor], r.idx, scope, me, others, reads, budget)

        def index_read(r):
            reads[r.tensor] = v.parents[r.tensor]
            return r

        return core.map_reads(core.subst(v.body, dict(zip(v.vars, idx, strict=True))), read, index_read)

    def rows_of(self, x) -> "Seq | None":
        """What a loop runs over: a sequence, or the rows of a tensor along its first axis."""
        if isinstance(x, Seq) and x is not _EMPTY:
            return x
        if isinstance(x, Ten) and x.tensor.ndim >= 1:
            return Seq(x.shape[0], lambda position: self.index(x, position))
        return None

    def mapped(self, targets, rows, body: control.Expr, env: dict) -> Seq:
        rows = self.rows_of(rows)
        if rows is None:
            raise Unsupported("a comprehension over something that is not a sequence of rows")
        scope = self.open(rows.length)
        inner = dict(env)
        self.bind(targets if isinstance(targets, str) else tuple(targets), rows.at(Sym(0, ((scope.var, 1),))), inner)
        value = self.expr(body, inner)
        self.close()
        return self.built(rows.length, scope, value)

    def reduce(self, kind: str, rows: Seq, start: "Ten | None" = None) -> Ten:
        """The sum of the rows, or the maximum of `start` and the rows."""
        if rows is _EMPTY:
            raise Unsupported("a reduction over a list")
        longest = self.extent(rows.length)
        if longest == 0:
            if start is None:
                raise Unsupported("a sum over no rows")
            return start
        scope = self.open(rows.length)
        term = rows.at(Sym(0, ((scope.var, 1),)))
        self.close()
        if not isinstance(term, Ten) or term.lengths or (start is not None and start.lengths):
            raise Unsupported("a reduction over rows that are not plain tensors")
        if self.home.get(term.tensor._v.name) is not scope:
            raise Unsupported("a reduction whose rows do not depend on their position")
        if start is not None and start.tensor.shape != term.tensor.shape:
            raise Unsupported("a maximum of tensors of different shapes")
        size = rows.length if isinstance(rows.length, int) else rows.length.expr()
        t, j = term.tensor._v, scope.var
        if kind == "sum" and start is None:
            total = self.new(t.shape, lambda *i: Sum(j, size, Read(t.name, i)), [t])
        else:
            s = start.tensor._v
            node = Max if kind == "max" else Sum
            total = self.new(t.shape, lambda *i: node(j, size, Read(t.name, i), Read(s.name, i)), [t, s])
        self.explicit[(total._v.name, t.name)] = (IVar(j),)
        return Ten(total)

    # .. expressions ..

    def expr(self, e: control.Expr, env: dict):
        if e.op == "local":
            if e.arg not in env:
                raise Unsupported(f"{e.arg} is read before it is assigned")
            value = env[e.arg]
            if value is _GONE:
                raise Unsupported(f"{e.arg} is carried from one iteration of a loop to the next, or read after its loop")
            return value
        if e.op == "literal":
            return e.arg
        if e.op == "capture":
            return Ten(self.captures[e.arg])
        if e.op == "call":
            return self.call(self.program.functions[e.arg], [self.expr(a, env) for a in e.args])
        if e.op == "map":
            return self.mapped(e.arg, self.expr(e.args[0], env), e.args[1], env)
        return self.apply(e.op, [self.expr(a, env) for a in e.args], e.arg)

    def apply(self, op: str, args: list, kw):
        if op == "pack":
            return tuple(args)
        if op in ("tuple", "list") and len(args) == 1:
            x = args[0]
            if isinstance(x, Seq):
                return x if x is _EMPTY or x.kind == op else Seq(x.length, x.at, op)
            if isinstance(x, tuple):
                return _EMPTY if op == "list" and not x else x
        if op == "range":
            if not 1 <= len(args) <= 2 or not all(isinstance(a, (int, Sym)) for a in args):
                raise Unsupported("a range that is not range(n) or range(a, n)")
            start, stop = (0, args[0]) if len(args) == 1 else args
            if not self.fits(0, start) or not self.fits(start, stop):
                raise Unsupported("a range that is not shown to start before it stops")
            if isinstance(start, Sym):
                end = stop if isinstance(stop, Sym) else Sym(stop)
                terms = dict(end.terms)
                for var, coeff in start.terms:
                    terms[var] = terms.get(var, 0) - coeff
                if end.const < start.const or any(c < 0 for c in terms.values()):
                    raise Unsupported("a range length with a negative affine coefficient")
                length = _number(Sym(end.const-start.const, terms.items()))
            else:
                length = _number(stop + (-start))
            return Seq(length, lambda position: _number(position + start))
        if op == "shape" and len(args) == 1 and isinstance(args[0], Ten):
            return args[0].shape
        if op == "len" and len(args) == 1 and isinstance(args[0], (Seq, tuple)):
            return args[0].length if isinstance(args[0], Seq) else len(args[0])
        if op == "slice":
            return slice(*args)
        if op == "index" and len(args) == 2:
            return self.index(args[0], args[1])
        if op == "zip_strict":
            *rows, strict = args
            if strict is not True or not rows or not all(isinstance(r, Seq) and r is not _EMPTY for r in rows):
                raise Unsupported("a zip that is not zip(sequences..., strict=True)")
            if any(r.length != rows[0].length for r in rows):
                raise Unsupported("a zip of sequences whose lengths are not written the same way")
            return Seq(rows[0].length, lambda position: tuple(r.at(position) for r in rows))
        if op == "builtin_sum" and len(args) == 1 and isinstance(args[0], Seq):
            return self.reduce("sum", args[0])
        if any(isinstance(a, (Seq, tuple, slice)) for a in args):
            raise Unsupported(f"{op} of a sequence")
        if not any(isinstance(a, Ten) for a in args):
            if any(isinstance(a, Sym) for a in args):
                if op == "add" and len(args) == 2:
                    return args[0] + args[1]
                if op == "sub" and len(args) == 2 and isinstance(args[1], int):
                    return args[0] - args[1]
                raise Unsupported(f"{op} of a number set by a loop")
            if kw:
                raise Unsupported(f"{op} of plain numbers")
            return control._apply(op, args, ())         # Python numbers: shapes, scales
        return self.tensors(op, args, kw or ())

    def tensors(self, op: str, args: list, kw: tuple) -> Ten:
        """One of the library's operations on the tensors of this iteration."""
        if any(isinstance(a, Sym) for a in args):
            raise Unsupported(f"{op} of a tensor and a number set by a loop")
        plain = [a.tensor if isinstance(a, Ten) else a for a in args]
        since = len(self.trace.values)
        result = control._apply(op, plain, kw)
        self.made(since)
        if not isinstance(result, Tensor):
            raise Unsupported(f"{op} does not give a tensor")
        return Ten(result, self.lengths(op, args, kw, result))

    def lengths(self, op: str, args: list, kw: tuple, result: Tensor) -> dict:
        """Where a prefix goes through an operation that acts on each of its rows on its
        own, the result is a prefix of the same length. Any other use of one is refused."""
        tagged = [a for a in args if isinstance(a, Ten) and a.lengths]
        if not tagged:
            return {}
        out: dict = {}

        def put(axis, n):
            if out.setdefault(axis, n) != n:
                raise Unsupported("an operation on prefixes of different lengths")

        if op in ("add", "sub", "mul", "div", "maximum"):
            for a in tagged:
                shift = result.ndim - a.tensor.ndim
                for axis, n in a.lengths.items():
                    put(axis + shift, n)
            for a in args:              # the other operand may not hold rows the prefix lacks
                if isinstance(a, Ten):
                    shift = result.ndim - a.tensor.ndim
                    for axis in out:
                        if axis - shift >= 0 and a.tensor.shape[axis - shift] != 1 and (axis - shift) not in a.lengths:
                            raise Unsupported("an operation between a prefix and a whole tensor along the same axis")
            return out
        x = args[0]
        if not isinstance(x, Ten) or len(tagged) != 1 or tagged[0] is not x:
            raise Unsupported(f"{op} with a prefix as an operand")
        if op in ("neg", "sqrt", "exp", "log", "relu", "step"):
            return dict(x.lengths)
        if op in ("linear", "affine", "functional_linear"):
            if x.tensor.ndim - 1 in x.lengths:
                raise Unsupported(f"{op} along a prefix")
            return dict(x.lengths)
        if op in ("sum", "mean"):
            n = len(args) - 1 - len(kw)
            named = dict(zip(kw, args[1 + n:]))
            dim = args[1] if n >= 1 else named.get("dim")
            keepdim = args[2] if n >= 2 else named.get("keepdim", False)
            if not isinstance(dim, int) or isinstance(dim, bool):
                raise Unsupported(f"{op} over every axis of a prefix")
            dim %= x.tensor.ndim
            if dim in x.lengths:
                raise Unsupported(f"{op} along a prefix")
            return {axis if keepdim or axis < dim else axis - 1: n for axis, n in x.lengths.items()}
        raise Unsupported(f"{op} of a prefix")

    # .. indexing ..

    def index(self, x, key):
        if isinstance(x, tuple):
            if isinstance(key, int) and not isinstance(key, bool):
                return x[key]
            raise Unsupported("a tuple indexed by something that is not a constant")
        if isinstance(x, Seq):
            if x is _EMPTY:
                raise Unsupported("an empty list is indexed")
            if isinstance(key, slice):
                if key.step is not None or not (key.start is None or (isinstance(key.start, int) and key.start >= 0)):
                    raise Unsupported("a slice of a sequence that is not seq[a:] or seq[:b]")
                start = key.start or 0
                if key.stop is None:
                    stop = x.length
                elif isinstance(key.stop, (int, Sym)) and not (isinstance(key.stop, int) and key.stop < 0):
                    stop = key.stop
                else:
                    raise Unsupported("a slice of a sequence up to a negative position")
                # Python stops a slice where the sequence does. Here it has the length written,
                # so that length has to be one the sequence has at every iteration.
                if not (self.fits(start, stop) and self.fits(stop, x.length)):
                    raise Unsupported("a slice that is not shown to fit its sequence at every iteration")
                return Seq(_number(stop + (-start)), lambda position: x.at(_number(position + start)))
            if isinstance(key, int) and not isinstance(key, bool) and key < 0:
                if not self.fits(-key, x.length):
                    raise Unsupported("a position counted from the end of a sequence that may be shorter")
                key = _number(x.length + key)
            if isinstance(key, (int, Sym)) and not isinstance(key, bool):
                if not self.fits(key + 1, x.length):
                    raise Unsupported("a position that is not shown to be inside its sequence at every iteration")
                return x.at(key)
            raise Unsupported("a sequence indexed by something that is not a position")
        if not isinstance(x, Ten):
            raise Unsupported("an index into something that is not a tensor, a tuple or a sequence")
        keys = key if isinstance(key, tuple) else (key,)
        if not any(isinstance(k, Sym) or (isinstance(k, slice) and isinstance(k.stop, Sym)) for k in keys) \
                and not x.lengths:
            since = len(self.trace.values)
            result = x.tensor[key]
            self.made(since)
            return Ten(result)
        # One position or one prefix along one axis, the other axes whole.
        whole = slice(None, None, None)
        special = [(axis, k) for axis, k in enumerate(keys) if k != whole]
        if len(special) != 1:
            raise Unsupported("an index that picks along more than one axis of a prefix or at a loop counter")
        axis, k = special[0]
        if axis >= x.tensor.ndim:
            raise Unsupported("too many indices for a tensor")
        if isinstance(k, slice):
            if k.start is not None or k.step is not None or not isinstance(k.stop, (int, Sym)):
                raise Unsupported("a slice of a tensor that is not x[..., :end]")
            if axis in x.lengths:
                raise Unsupported("a prefix of a prefix")
            if isinstance(k.stop, int):
                raise Unsupported("a constant slice of a prefix")
            if not self.fits(k.stop, x.tensor.shape[axis]):
                raise Unsupported("a prefix that is not shown to fit its tensor at every iteration")
            return Ten(x.tensor, {**x.lengths, axis: k.stop})
        if isinstance(k, int) and not isinstance(k, bool):
            if axis not in x.lengths:
                raise Unsupported("a constant index next to a prefix")
            if k < 0:
                if not self.fits(-k, x.lengths[axis]):
                    raise Unsupported("a position counted from the end of a prefix that may be shorter")
                k = _number(x.lengths[axis] + k)
        if not isinstance(k, (int, Sym)) or isinstance(k, bool):
            raise Unsupported("a tensor indexed by something that is not a position")
        if not self.fits(k + 1, x.shape[axis]):
            raise Unsupported("a position that is not shown to be inside its axis at every iteration")
        v, position = x.tensor._v, _index(k)
        shape = v.shape[:axis] + v.shape[axis + 1:]
        picked = self.new(shape, lambda *i: Read(v.name, i[:axis] + (position,) + i[axis:]), [v])
        return Ten(picked, {a if a < axis else a - 1: n for a, n in x.lengths.items() if a != axis})


# -- from the values to a program ------------------------------------------------------------


@dataclass
class Lowered:
    values: list            # every tensor the result depends on, each after the ones it reads
    home: dict              # tensor -> the loop it was computed in (None: outside every loop)
    explicit: dict
    result: Value           # the rows of the result: one tensor, the loop's counter first
    rows: int               # how many tensors the function returns
    leaves: set = field(default_factory=set)    # the tensors that are inputs: defined outside this reading
    literals: set = field(default_factory=set)  # ... and those of them made from constants while it was read

    def definition(self, v: Value, name) -> core.Def:
        """The equation of one tensor, with the counters of its loops as leading axes."""
        mine = self.home[v.name].chain() if self.home.get(v.name) else []

        def read(r):
            parent = self.home.get(r.tensor)
            theirs = parent.chain() if parent else []
            shared = 0
            while shared < min(len(mine), len(theirs)) and mine[shared] is theirs[shared]:
                shared += 1
            ended = self.explicit.get((v.name, r.tensor), ())
            if shared + len(ended) != len(theirs):
                raise Unsupported("a tensor of one loop is read from another")
            return type(r)(name(r.tensor), tuple(IVar(s.var) for s in theirs[:shared]) + tuple(ended) + r.idx)

        body = core.map_reads(v.body, read, read)
        shape = tuple(s.extent for s in mine) + tuple(v.shape)
        if isinstance(v.body, core.Scan):
            # a carried value: the counter of its loop first, and one row more than iterations
            if len(mine) != 1:
                raise Unsupported("a value carried through a loop inside another loop")
            shape = (mine[0].extent + 1,) + tuple(v.shape)
        return core.Def(name(v.name), tuple(s.var for s in mine) + tuple(v.vars), shape, body)


def lower(program: control.Program, args: tuple, captures: dict) -> Lowered:
    """Read the first function of `program` once for all iterations of its loops.
    `args` are the call's arguments (a module argument is None), `captures` the tensors
    its modules hold. Raises `Unsupported` for what is not read here."""
    fn = program.functions[0]
    low = _Lower(program, captures)
    token = _equations_only.set(True)
    try:
        with low.trace:
            result = low.call(fn, [Ten(a) if isinstance(a, Tensor) else a for a in args])
    except (RecursionError, TypeError, ValueError, IndexError, KeyError, AttributeError, NotImplementedError) as e:
        raise Unsupported(f"{type(e).__name__}: {e}") from e
    finally:
        _equations_only.reset(token)
    if not isinstance(result, Seq) or result is _EMPTY or not isinstance(result.length, int) or result.length < 1:
        raise Unsupported("the function does not return a sequence of rows from its outermost loop")
    if result.kind != "tuple":
        # The kernel hands its rows back as a tuple. This is settled here, from the function's
        # own text, because a call that finds proved CUDA does not run the loops to see.
        raise Unsupported("the function returns its rows in a list, not as tuple(...)")
    # The rows of the result: the value its outermost loop appended, for every counter.
    scope = low.open(result.length)       # a whole number, checked above
    token = _equations_only.set(True)
    try:
        with low.trace:
            row = result.at(Sym(0, ((scope.var, 1),)))
            if isinstance(row, Ten) and low.home.get(row.tensor._v.name) is not scope:
                # An invariant row (e.g. the seed of a one-step exclusive
                # scan) is still returned once per iteration.
                v = row.tensor._v
                row = Ten(low.new(v.shape, lambda *i: Read(v.name, i), [v]), row.lengths)
    finally:
        _equations_only.reset(token)
        low.close()
    if not isinstance(row, Ten) or row.lengths or row.tensor.kind != "real":
        raise Unsupported("the rows the function returns are not plain real tensors")
    # Everything the rows depend on, back to the tensors this reading did not define:
    # the arguments, the tensors the modules hold and literals. Those are the inputs.
    defined = {v.name for v in low.trace.values}
    order, seen, leaves = [], set(), set()
    stack = [(row.tensor._v, False)]
    while stack:
        v, done = stack.pop()
        if done:
            order.append(v)
            continue
        if v.name in seen:
            continue
        seen.add(v.name)
        if v.name not in defined:
            leaves.add(v.name)
            order.append(v)
            continue
        stack.append((v, True))
        for name in dict.fromkeys(core.reads_of(v.body)):
            stack.append((v.parents[name], False))
    return Lowered(order, low.home, low.explicit, row.tensor._v, result.length, leaves,
                   {v.name for v in low.trace.literals})
