"""The claim for a pair of row loops. Trusted.

`claim(spec, cand)` prints two structured programs as `bend/Loop.bend` data
and states that they return the same rows for every input length, under the
meaning `Loop.run` gives them. Nothing else about the pair is trusted: the
alignment and invariant hints only help `loop_glue` write a proof.

The printer is one constructor per IR node. What it cannot print faithfully
it refuses (`Unsupported`), and the structured gate then derives no claim:

  shape     one function, no calls and no captures: a prologue, one
            `for j in range(lo, N + c - d)`, then `return tuple(history)`
  values    a local is a tensor or a history, never both. Tensors are rows
            `x[:, i]`, window sums `x[:, a:b].sum(1)`, and their sums,
            differences and negations, so every tensor has x's row shape and
            no operation can fail on a shape
  aliasing  a history is created by `h = []`, changed only by `h.append(e)`
            under its own name, and read only by the final `tuple(h)`. No
            second name can reach it
  totality  every row read is in range for every N that reaches it, every
            window stays inside the input or is clamped as Python clamps it,
            and a tensor local is assigned on every path before it is read.
            These are checked here with exact intervals in N and j

Assumed of the caller, as the model: the first argument is a real tensor of
rank 3 and N is its middle axis. Equality is over the reals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import control
from .control import Bind, Expr, Fold, If, Return
from .source import Unsupported

MAX = 2 ** 16      # literals are printed in unary

HYPS = [
    ("add_assoc", "@x: V -> @y: V -> @z: V -> {add(add(x, y), z) == add(x, add(y, z)) : V}"),
    ("add_comm", "@x: V -> @y: V -> {add(x, y) == add(y, x) : V}"),
    ("add_zero", "@x: V -> {add(x, zero) == x : V}"),
    ("add_neg", "@x: V -> {add(x, neg(x)) == zero : V}"),
]
MODEL = [("V", "Data"), ("add", "V -> V -> V"), ("neg", "V -> V"), ("zero", "V"), ("row", "Nat -> V")]
MODEL_ARGS = ", ".join(f"~{a}" for a, _ in MODEL)
GUARDS = {"gt": 0, "ge": 1, "lt": 2, "le": 3, "eq": 4, "ne": 5}

_NONE = Expr("literal")
_FULL = Expr("slice", (_NONE, _NONE, _NONE))
_EMPTY = Expr("list", (Expr("pack"),))


def _fail(why):
    raise Unsupported(f"outside the row-loop fragment: {why}")


def _nat(e, what):
    """A literal natural number, exactly."""
    if e.op != "literal" or e.args or type(e.arg) is not int or not 0 <= e.arg < MAX:
        _fail(f"{what} is not a small natural literal")
    return e.arg


# The printed program, also read by the proof writer. Expressions are tuples:
# ("get", slot) ("row", idx) ("win", idx, width) ("add", a, b) ("sub", a, b) ("neg", a),
# with idx = ("at", c) ("up", c) ("down", c). Statements:
# ("new", slot) ("let", slot, e) ("clamp", slot, lo, hi) ("push", slot, e) ("if", code, k, yes, no).
@dataclass
class Loop:
    pre: list
    lo: int
    plus: int
    minus: int
    body: list
    out: int
    tensors: dict[str, int] = field(default_factory=dict)
    histories: dict[str, int] = field(default_factory=dict)
    var: str = ""
    x: str = ""


class _Reader:
    def __init__(self, program: control.Program):
        if not isinstance(program, control.Program) or not program.functions:
            _fail("not a structured program")
        fn = program.functions[0]
        if not fn.params or len(set(fn.params)) != len(fn.params):
            _fail("the entry function needs distinct parameters, the input first")
        self.fn, self.x, self.params = fn, fn.params[0], set(fn.params)
        self.tensors: dict[str, int] = {}
        self.histories: dict[str, int] = {}
        self.var = None             # the loop variable, inside the loop
        self.lo = self.stop = 0     # j ranges over [lo, N + stop - 1]

    # -- N and positions -----------------------------------------------------------------

    def length(self, e):
        return (e.op == "index" and e.arg is None and len(e.args) == 2 and e.args[1] == Expr("literal", arg=1)
                and type(e.args[1].arg) is int
                and e.args[0] == Expr("shape", (Expr("local", arg=self.x),)))

    def end(self, e):
        """N plus and minus literals, as (sum of the added, sum of the subtracted), or None."""
        if self.length(e):
            return 0, 0
        if e.op in ("add", "sub") and e.arg is None and len(e.args) == 2:
            a, b = e.args
            if b.op == "literal" and (left := self.end(a)) is not None:
                c = _nat(b, "the range end offset")
                return (left[0] + c, left[1]) if e.op == "add" else (left[0], left[1] + c)
            if e.op == "add" and a.op == "literal" and (right := self.end(b)) is not None:
                return right[0] + _nat(a, "the range end offset"), right[1]
        return None

    def offset(self, e):
        """An index as (relative to j?, signed offset)."""
        if e.op == "literal":
            return False, _nat(e, "an index")
        if self.var is None:
            _fail("an index outside the loop must be a literal")
        j = Expr("local", arg=self.var)
        if e == j:
            return True, 0
        if e.op in ("add", "sub") and e.arg is None and len(e.args) == 2:
            a, b = e.args
            if a == j:
                return True, _nat(b, "an index offset") * (1 if e.op == "add" else -1)
            if b == j and e.op == "add":
                return True, _nat(a, "an index offset")
        _fail("an index must be a literal or the loop variable plus or minus a literal")

    def position(self, e, least, *, end):
        """Print one position and check 0 <= p < N (or <= N for a window end)."""
        relative, d = self.offset(e)
        slack = 1 if end else 0
        if relative:
            if self.lo + d < 0 or self.stop - 1 + d > slack - 1:
                _fail("a position may leave the input")
            return (("up", d) if d >= 0 else ("down", -d)), d
        if d + 1 - slack > least:
            _fail("a literal position may leave the input")
        return ("at", d), d

    # -- expressions -----------------------------------------------------------------------

    def slice_of_x(self, e):
        """x[:, a:b] -> (a, b) as IR, or None."""
        if (e.op == "index" and e.arg is None and len(e.args) == 2 and e.args[0] == Expr("local", arg=self.x)
                and e.args[1].op == "pack" and e.args[1].arg is None and len(e.args[1].args) == 2
                and e.args[1].args[0] == _FULL):
            key = e.args[1].args[1]
            if key.op == "slice" and key.arg is None and len(key.args) == 3 and key.args[2] == _NONE:
                return key.args[0], key.args[1]
        return None

    def window(self, e):
        """x[:, a:b].sum(1) -> (a, b) as IR, or None."""
        if e.op == "sum" and e.arg == () and len(e.args) == 2 and e.args[1] == Expr("literal", arg=1) \
                and type(e.args[1].arg) is int:
            return self.slice_of_x(e.args[0])
        return None

    def expr(self, e, defined, least):
        if not isinstance(e, Expr):
            _fail("not an expression")
        if e.op == "local" and not e.args:
            if e.arg not in self.tensors or e.arg not in defined:
                _fail(f"{e.arg!r} is not a tensor local assigned on every path to this read")
            return ("get", self.tensors[e.arg])
        if e.op in ("add", "sub") and e.arg is None and len(e.args) == 2:
            return (e.op, self.expr(e.args[0], defined, least), self.expr(e.args[1], defined, least))
        if e.op == "neg" and e.arg is None and len(e.args) == 1:
            return ("neg", self.expr(e.args[0], defined, least))
        window = self.window(e)
        if window is not None:
            a, b = window
            if b == _NONE:
                _fail("a window needs an explicit end")
            start = Expr("literal", arg=0) if a == _NONE else a
            if self.offset(start)[0] != self.offset(b)[0]:
                _fail("a window's ends must both be literals or both follow the loop variable")
            lo, d1 = self.position(start, least, end=True)
            _, d2 = self.position(b, least, end=True)
            return ("win", lo, max(0, d2 - d1))
        if (e.op == "index" and e.arg is None and len(e.args) == 2 and e.args[0] == Expr("local", arg=self.x)
                and e.args[1].op == "pack" and e.args[1].arg is None and len(e.args[1].args) == 2
                and e.args[1].args[0] == _FULL and e.args[1].args[1].op != "slice"):
            return ("row", self.position(e.args[1].args[1], least, end=False)[0])
        _fail(f"{e.op} is not a row, a window sum, or their sum, difference or negation")

    # -- statements ------------------------------------------------------------------------

    def bind(self, s, defined, least, *, top):
        if not isinstance(s, Bind) or type(s.target) is not str:
            _fail("expected an assignment to one name")
        name, e = s.target, s.value
        if name in self.params or name == self.var:
            _fail(f"{name!r} is a parameter or the loop variable")
        if not isinstance(e, Expr):
            _fail("not an expression")
        if e == _EMPTY:
            if not top or name in self.histories or name in self.tensors:
                _fail(f"history {name!r} must be created once, before the loop and outside any branch")
            self.histories[name] = len(self.histories)
            return ("new", self.histories[name])
        if e.op == "append":
            if not (e.arg is None and len(e.args) == 2 and e.args[0] == Expr("local", arg=name)
                    and name in self.histories):
                _fail("an append must extend a history under its own name")
            return ("push", self.histories[name], self.expr(e.args[1], defined, least))
        if name in self.histories:
            _fail(f"history {name!r} is rebound")
        window = self.window(e)
        slot = self.tensors.setdefault(name, len(self.tensors))
        if window is not None and all(k == _NONE or k.op == "literal" for k in window) and window[1] != _NONE:
            lo = 0 if window[0] == _NONE else _nat(window[0], "a window start")
            stmt = ("clamp", slot, lo, _nat(window[1], "a window end"))
        else:
            stmt = ("let", slot, self.expr(e, defined, least))
        defined.add(name)
        return stmt

    def guard(self, e):
        if e.op not in GUARDS or e.arg is not None or len(e.args) != 2 or not self.length(e.args[0]):
            _fail("a branch must compare x.shape[1] with a literal")
        return GUARDS[e.op], _nat(e.args[1], "a guard bound")

    def prologue(self, stmts, defined, least, *, top):
        out = []
        for s in stmts:
            if isinstance(s, If):
                code, k = self.guard(s.guard)
                # What each branch knows about N: a lower bound, exactly.
                yes = {0: k + 1, 1: k, 4: k}.get(code, 0)
                no = {2: k, 3: k + 1, 5: k}.get(code, 0)
                a, b = set(defined), set(defined)
                out.append(("if", code, k, self.prologue(s.body, a, max(least, yes), top=False),
                            self.prologue(s.otherwise, b, max(least, no), top=False)))
                defined.clear()
                defined.update(a & b)
            else:
                out.append(self.bind(s, defined, least, top=top))
        return out

    def loop(self) -> Loop:
        body = self.fn.body
        folds = [i for i, s in enumerate(body) if isinstance(s, Fold)]
        if len(folds) != 1 or folds[0] != len(body) - 2 or not isinstance(body[-1], Return):
            _fail("expected a prologue, one loop, and a return")
        fold, defined = body[-2], set()
        pre = self.prologue(body[:-2], defined, 0, top=True)
        it = fold.iterable
        if (type(fold.target) is not str or fold.otherwise or fold.target in self.params
                or fold.target in self.tensors or fold.target in self.histories
                or not isinstance(it, Expr) or it.op != "range" or it.arg is not None or len(it.args) not in (1, 2)):
            _fail("expected `for j in range(...)` over a fresh variable, with no else")
        self.lo = _nat(it.args[0], "the range start") if len(it.args) == 2 else 0
        end = self.end(it.args[-1])
        if end is None or max(end) >= MAX:
            _fail("the range must end at x.shape[1] plus and minus literals")
        plus, minus = end
        self.stop = plus - minus
        self.var = fold.target
        # The body runs only when N + stop > lo.
        least = max(0, self.lo + 1 - self.stop)
        inside = set(defined)
        steps = [self.bind(s, inside, least, top=False) for s in fold.body]
        self.var = None
        ret = body[-1].value
        if not (isinstance(ret, Expr) and ret.op == "tuple" and ret.arg is None and len(ret.args) == 1
                and ret.args[0].op == "local" and not ret.args[0].args and ret.args[0].arg in self.histories):
            _fail("expected `return tuple(history)`")
        return Loop(pre, self.lo, plus, minus, steps, self.histories[ret.args[0].arg],
                    dict(self.tensors), dict(self.histories), fold.target, self.x)


def read(program: control.Program) -> Loop:
    """The program as row-loop data, or Unsupported."""
    return _Reader(program).loop()


def _n(k):
    return f"{k}n"


def _idx(i):
    return f"L.{i[0].capitalize()}{{{_n(i[1])}}}"


def _exp(e):
    kind = e[0]
    if kind == "get":
        return f"L.Get{{{_n(e[1])}}}"
    if kind == "row":
        return f"L.Row{{{_idx(e[1])}}}"
    if kind == "win":
        return f"L.Win{{{_idx(e[1])}, {_n(e[2])}}}"
    if kind == "neg":
        return f"L.Neg{{{_exp(e[1])}}}"
    return f"L.{kind.capitalize()}{{{_exp(e[1])}, {_exp(e[2])}}}"


def _block(stmts):
    out = "L.Stop{}"
    for s in reversed(stmts):
        kind = s[0]
        if kind == "new":
            out = f"L.New{{{_n(s[1])}, {out}}}"
        elif kind == "let":
            out = f"L.Let{{{_n(s[1])}, {_exp(s[2])}, {out}}}"
        elif kind == "clamp":
            out = f"L.Clamp{{{_n(s[1])}, {_n(s[2])}, {_n(s[3])}, {out}}}"
        elif kind == "push":
            out = f"L.Push{{{_n(s[1])}, {_exp(s[2])}, {out}}}"
        else:
            out = f"L.If{{{_n(s[1])}, {_n(s[2])}, {_block(s[3])}, {_block(s[4])}, {out}}}"
    return out


@dataclass
class Claim:
    text: str           # CLAIM.bend: the whole trusted statement for this pair
    sides: tuple        # the two printed programs, for the proof writer
    law: str = "same"


def claim(spec: control.Program, cand: control.Program) -> Claim:
    """The statement the structured gate proves for this pair, and nothing less.

    For every model of the rows of x and every length n, the two programs
    return the same rows. It is a function of the two programs only.
    """
    sides = (read(spec), read(cand))
    if spec.functions[0].params != cand.functions[0].params:
        _fail("the entry parameters differ")
    out = ["# Generated by lemma. This file is the claim. Nothing else is trusted about this pair.",
           "import Base", "import ./Loop.bend as L", ""]
    for tag, side, what in zip("AB", sides, ("reference", "candidate")):
        out.append(f"# {what}: loop variable {side.var}, tensor slots {side.tensors!r}, history slots {side.histories!r}")
        out += [f"def pre{tag}() -> L.Block:", f"  {_block(side.pre)}", "",
                f"def body{tag}() -> L.Block:", f"  {_block(side.body)}", "",
                f"def prog{tag}() -> L.Prog:",
                f"  L.Prog{{pre{tag}(), {_n(side.lo)}, {_n(side.plus)}, {_n(side.minus)}, body{tag}(), {_n(side.out)}}}", ""]
    out.append("law same:")
    out += [f"  for ~{a}: {ty}" for a, ty in MODEL + HYPS]
    out.append("  for +n: Nat")
    out.append(f"  {{L.run({MODEL_ARGS}, progA(), n) == L.run({MODEL_ARGS}, progB(), n) : L.Hist<V>}}")
    return Claim("\n".join(out) + "\n", sides)
