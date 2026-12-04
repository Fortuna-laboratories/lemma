"""The Bend side: state the claim, check the proof.

What an accept means, for flat programs. `claim(spec, cand)` prints the two
programs as `bend/Kernel.bend` data and states that every output has the same
`Kernel.value` in both. `check` accepts only if Bend derives that statement.
The laws the gate obeys:

  K1  extensionality (`Kernel.ext`): an expression's value depends only on
      the tensors it reads.
  K2  prefix independence (`Kernel.climb`): later definitions cannot change
      earlier ones.
  K3  the DAG theorem (`Kernel.solves`): evaluating the definitions in order
      solves the program's equation system, so "any tensors that satisfy the
      equations" is never an empty assumption.
      K1-K3 are proved in Bend, once, for every program and every model.
  G1  the claim is a function of the two programs: no proof, lemma, hint or
      search strategy can change it (`claim`, `_Reifier`).
  G2  no accept without Bend's verdict on the claim. Verbatim equations, cut
      points, dead code and inlining are how a proof is found (`laws`,
      `glue`); Bend checks that they yield the claim, per pair.
  G3  what the kernel cannot mean is refused, not approximated: unbound index
      variables, wrong arity, literals that are not natural numbers, an empty
      maximum, constants that are not finite reals (`_Reifier`).
  G4  the model: every line of `AXIOMS` holds in the real numbers, and the
      generated hypotheses hold for this program's own sizes and index bounds.
      They are: `lt_` (an index input stays below its bound), `sz_` (a size
      is the product of two others); only for a candidate that sums in
      blocks of b terms, or that takes the remainder of a variable by the
      length b of one of its sums without also taking its quotient, `dm_b`:
      for r < b, position c * b + r has quotient c and remainder r by b
      (so r % b is r, at c = 0); and, only for programs
      that take an index apart by b, `qr_b`: a number is its quotient by b
      times b plus its remainder (`_hypotheses`, `_block_lengths`,
      `_remainder_lengths`, `_digit_bases`). A gradient
      claim (`gradproof`) also states `below_c_n`, that literal index c is
      inside an axis of literal size n, for the reads its programs make at a
      constant index (`_claim`).

In Kernel.bend a real tensor, an input or one a program defines, is read at
a list of indices, one for each axis, so it may have any number of axes. The
obligations name inputs and cut tensors the same way (`t(id, [indices])`).
An index input is read at two indices and has at most two axes.

Trusted: Kernel.bend's definitions, Prelude.bend, `_Reifier`, `AXIOMS`, and
Bend's checker (run with --check-only). Assumed of the caller: reads are in
bounds and index arithmetic fits a machine integer, which the tracer and the
CUDA lifter establish for what they produce.

Equality is over the reals, stated abstractly.  Scalars are an opaque type R
with opaque operations, and a law may use only the hypotheses in `AXIOMS`:
the commutative ring laws, and a few facts about exp, log and 1/x that hold
in the reals (with 1/0 read as 0).  Float constants are opaque, sizes are
opaque natural numbers, sqrt has no laws at all.  Nothing here is about
floating point: a proof says nothing on rounding, overflow or NaN, and the
reference interpreter's inf at 1/0 is not the model's 0.

Structured programs. One fragment derives a claim in the same sense: two
row loops (`loop_claim`, `bend/Loop.bend`, `row_loops` below). The claim
prints both programs as Loop.bend data and states that `Loop.run` returns
the same rows for every input length; `Loop.align`, the loop-induction law,
is proved in Bend once; `loop_glue` is the untrusted derivation. Trusted
there: Loop.bend's definitions, the printer `loop_claim`, the four group
hypotheses in `loop_claim.HYPS`, and Bend's checker. The structured gate is
not closed by this: a pair with no derivation falls through to the routes
below, which can still accept it without a claim.

Routes that do not derive a claim and leave `Result.claim` empty: the
fixed-shape route (`_finite`), where Python evaluates both programs before
Bend sees them; control-flow graph simulation (`control_proof`); and every
loop-invariant pair outside the row-loop fragment (`relational`), where
Python evaluates both programs symbolically. LEMMA_STRICT=1 refuses all
three.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import control, core
from .core import (Add, Const, Def, Expr, Fn, IBin, IConst, IExpr, IRead, IVar, Mul, Neg, Program,
                   Read, Select, Sum)

HERE = os.path.dirname(os.path.abspath(__file__))
FN_CODE = {name: k for k, name in enumerate(core.FNS)}   # exp log recip sqrt relu step

PRE = [
    ("R", "Data"),
    ("add", "R -> R -> R"),
    ("mul", "R -> R -> R"),
    ("neg", "R -> R"),
    ("fn", "Nat -> R -> R"),                       # fn(0n..5n) = exp log recip sqrt relu step
    ("c", "Nat -> R"),                             # c(0n) = 0, c(1n) = 1, the rest: float constants
    ("t", "Nat -> +List<Nat> -> R"),               # t(id, [i0, ..]): a real tensor's element, one index per axis
    ("ix", "Nat -> Nat -> Nat -> Nat"),            # ix(id, i0, i1): an index tensor's element
    ("io", "Nat -> Nat -> Nat -> Nat"),            # io(0n, a, b) = a / b, io(1n, a, b) = a % b
    ("n", "Nat -> Nat"),                           # n(id): a size
]
PRE_DECL = ", ".join(f"~{a}: {ty}" for a, ty in PRE)
PRE_ARGS = ", ".join(f"~{a}" for a, _ in PRE)

# The whole trusted theory.  Each line holds in the real numbers, reading
# recip(0) as 0, step(x) as [x > 0], relu(x) as max(x, 0) and Pos(x) as x > 0.
AXIOMS = [
    ("add_assoc", "@x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}"),
    ("add_comm", "@x: R -> @y: R -> {add(x, y) == add(y, x) : R}"),
    ("add_zero", "@x: R -> {add(x, c(0n)) == x : R}"),
    ("add_neg", "@x: R -> {add(x, neg(x)) == c(0n) : R}"),
    ("mul_assoc", "@x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}"),
    ("mul_comm", "@x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}"),
    ("mul_one", "@x: R -> {mul(x, c(1n)) == x : R}"),
    ("distrib", "@x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}"),
    ("exp_add", "@x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}"),
    ("log_exp", "@x: R -> {fn(1n, fn(0n, x)) == x : R}"),
    ("recip_mul", "@x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}"),
    ("recip_recip", "@x: R -> {fn(2n, fn(2n, x)) == x : R}"),
    ("relu_step", "@x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}"),
    ("Pos", "R -> Type"),
    ("pos_exp", "@x: R -> Pos(fn(0n, x))"),
    ("pos_add", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))"),
    ("pos_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))"),
    ("pos_recip", "@x: R -> Pos(x) -> Pos(fn(2n, x))"),
    ("recip_cancel", "@x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}"),
    ("log_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}"),
    # every size is at least 1
    ("np", "Nat -> Nat"),
    ("n_succ", "@i: Nat -> {n(i) == 1n+np(i) : Nat}"),
]


class Unsupported(Exception):
    pass


@dataclass
class Laws:
    text: str                       # LAWS.bend
    names: list[str]                # laws a proof must fill, as eq_<tensor>
    identical: list[str]            # claimed tensors whose kernel is the spec's equation verbatim
    params: list[str]               # the parameter list every proof def takes (before the index variables)
    vars: dict[str, list[str]] = field(default_factory=dict)
    declarations: list[tuple[str, str]] = field(default_factory=list)
    proof_header: str = ""


def _nat(k: int) -> str:
    return f"{k}n"


class _Emitter:
    def __init__(self, spec: Program, cand: Program, cuts=False):
        self.spec, self.cand = spec, cand
        spec_shapes = {d.name: d.shape for d in spec.defs}
        self.claimed = [d.name for d in cand.defs if d.name in spec.outputs or
                        (cuts and spec_shapes.get(d.name) == d.shape)]
        self.temps = {d.name for d in cand.defs} - set(self.claimed)
        reals = [i.name for i in spec.inputs if i.kind == "real"] + self.claimed
        self.tid = {name: k for k, name in enumerate(reals)}
        self.xid = {i.name: k for k, i in enumerate(i for i in spec.inputs if i.kind == "index")}
        consts: set[float] = set()
        ints: set[int] = set()
        for d in spec.defs + cand.defs:
            consts |= core.consts_of(d.body)
            ints |= core.ints_of(d.body)
        for i in spec.inputs:
            if i.bound is not None:
                ints.add(i.bound)
        if any(v < 0 for v in ints):
            # n_succ says every size is at least 1; a negative literal would make it false.
            raise Unsupported("negative integer literal")
        self.cid = {0.0: 0, 1.0: 1}
        for v in sorted(consts - {0.0, 1.0}):
            self.cid[v] = len(self.cid)
        self.sid = {v: k for k, v in enumerate(sorted(ints - {0}))}
        for value in spec.inputs:
            if value.name in self.xid and len(value.shape) > 2:
                raise Unsupported(f"{value.name} has {len(value.shape)} axes; an index input has at most 2")

    def i(self, e: IExpr) -> str:
        if isinstance(e, IVar):
            return e.name
        if isinstance(e, IConst):
            return "0n" if e.value == 0 else f"n({_nat(self.sid[e.value])})"
        if isinstance(e, IBin):
            a, b = self.i(e.a), self.i(e.b)
            if e.op == "+":
                return f"Nat.add({a}, {b})"
            if e.op == "*":
                return f"Nat.mul({a}, {b})"
            return f"io({'0n' if e.op == '//' else '1n'}, {a}, {b})"
        if isinstance(e, IRead):
            idx = [self.i(x) for x in e.idx] + ["0n"] * (2 - len(e.idx))
            return f"ix({_nat(self.xid[e.tensor])}, {', '.join(idx)})"
        raise TypeError(e)

    def e(self, x: Expr, side: str) -> str:
        if isinstance(x, Const):
            return f"c({_nat(self.cid[x.value])})"
        if isinstance(x, Read):
            return self.read(x.tensor, [self.i(y) for y in x.idx], side)
        if isinstance(x, (Add, Mul, Select)):
            return self.operation(x, self.e(x.a, side), self.e(x.b, side))
        if isinstance(x, (Neg, Fn)):
            return self.operation(x, self.e(x.a, side))
        if isinstance(x, core.Reduction):
            return (f"P.sum(~R, ~{self.combine(x)}, ~({self.e(x.init, side)}), ~(+{x.var} => {self.e(x.body, side)}), "
                    f"{self.i(IConst(x.size))})")
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    def read(self, name: str, idx: list[str], side: str) -> str:
        if name in self.tid:
            return f"t({_nat(self.tid[name])}, [{', '.join(idx)}])"
        return f"{side}_{name}({', '.join([PRE_ARGS] + idx)})"

    @staticmethod
    def combine(x: core.Reduction) -> str:
        # Over the reals max(a,b) = b + relu(a-b). CUDA uses fmaxf directly.
        return "(+a => +b => add(b, fn(4n, add(a, neg(b)))))" if isinstance(x, core.Max) else "add"

    def operation(self, x: Expr, a: str, b: str | None = None) -> str:
        if isinstance(x, Add):
            return f"add({a}, {b})"
        if isinstance(x, Mul):
            return f"mul({a}, {b})"
        if isinstance(x, Neg):
            return f"neg({a})"
        if isinstance(x, Fn):
            return f"fn({_nat(FN_CODE[x.name])}, {a})"
        if isinstance(x, Select):
            return f"P.sel(~R, Nat.is_eq({self.i(x.i)}, {self.i(x.j)}), {a}, {b})"
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    def define(self, d: Def, side: str) -> str:
        d = core.canon(d)
        args = "".join(f", +{v}: Nat" for v in d.vars)
        return f"def {side}_{d.name}({PRE_DECL}{args}) -> R:\n  {self.e(d.body, side)}\n"


def _validate_names(p: Program, side: str) -> None:
    available = {i.name for i in p.inputs}
    if len(available) != len(p.inputs):
        raise Unsupported(f"the {side} declares duplicate inputs")
    defined = set()
    for d in p.defs:
        if d.name in available:
            raise Unsupported(f"the {side} redefines {d.name}")
        for name in core.reads_of(d.body):
            if name not in available:
                raise Unsupported(f"the {side} reads {name} before it is defined in {d.name}")
        available.add(d.name)
        defined.add(d.name)
    if len(set(p.outputs)) != len(p.outputs):
        raise Unsupported(f"the {side} declares duplicate outputs")
    for name in p.outputs:
        if name not in defined:
            raise Unsupported(f"the {side} does not compute {name}")


def laws(spec: Program, cand: Program, *, cuts=False) -> Laws:
    """State pointwise equivalence of normalized, well-typed tensor IR.

    The tracer and CUDA lifter establish expression typing and index bounds.
    Direct IR callers must supply that same invariant. Here we also check
    the interfaces and definition order used to compose the tensor laws.
    """
    return _laws(*_proof_programs(spec, cand), cuts=cuts)


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_INDEX_LIMIT = 2 ** 62      # every index value stays far inside a machine integer


def _wellformed(p: Program, side: str) -> None:
    """Refuse a program the reference interpreter would not run on every valid input.

    Checked on the whole program, dead definitions included, before anything is
    proved. Names are plain identifiers, every variable is bound, every read has
    the tensor's rank and is in bounds for all index values, no index can
    overflow, and literals are what they say. Index ranges are exact intervals:
    variables range over boxes and the index operators are monotone."""
    def fail(why):
        raise Unsupported(f"the {side} is not well-formed: {why}")

    def natural(v, what, least=0):
        if type(v) is not int or not least <= v < MAX_LITERAL:
            fail(f"{what} {v!r} is not a natural number in [{least}, 2^31)")
        return v

    shape, kind, bound = {}, {}, {}
    for i in p.inputs:
        if type(i.name) is not str or not _NAME.match(i.name) or i.name in shape:
            fail(f"input name {i.name!r}")
        if i.kind not in ("real", "index") or (i.kind == "index" and len(i.shape) > 2):
            fail(f"input {i.name} has kind {i.kind!r} and {len(i.shape)} axes")
        if i.bound is not None and (i.kind != "index" or type(i.bound) is not int or not 0 < i.bound < MAX_LITERAL):
            fail(f"input {i.name} has bound {i.bound!r}")
        shape[i.name] = tuple(natural(n, f"axis of {i.name}") for n in i.shape)
        kind[i.name], bound[i.name] = i.kind, i.bound

    def span(e, env):
        """The interval of an index expression, or None inside an empty range."""
        if isinstance(e, IVar):
            if e.name not in env:
                fail(f"index variable {e.name} is not bound")
            return env[e.name]
        if isinstance(e, IConst):
            v = natural(e.value, "index literal")
            return v, v
        if isinstance(e, IBin):
            a, b = span(e.a, env), span(e.b, env)
            if a is None or b is None:
                return None
            if e.op == "+":
                r = a[0] + b[0], a[1] + b[1]
            elif e.op == "*":
                r = a[0] * b[0], a[1] * b[1]
            elif e.op in ("//", "%"):
                if b[0] < 1:
                    fail(f"{core.pi(e)} may divide by zero")
                r = (a[0] // b[1], a[1] // b[0]) if e.op == "//" else (0, min(a[1], b[1] - 1))
            else:
                fail(f"unknown index operator {e.op!r}")
            if r[1] >= _INDEX_LIMIT:
                fail(f"{core.pi(e)} may overflow")
            return r
        if isinstance(e, IRead):
            if kind.get(e.tensor) != "index":
                fail(f"{e.tensor} is not an index input")
            if not inside(e.tensor, e.idx, env):
                return None
            return 0, (bound[e.tensor] or _INDEX_LIMIT) - 1
        fail(f"unknown index expression {type(e).__name__}")

    def inside(tensor, idx, env):
        if len(idx) != len(shape[tensor]):
            fail(f"{tensor} has {len(shape[tensor])} axes, read with {len(idx)} indices")
        live = True
        for i, n in zip(idx, shape[tensor]):
            r = span(i, env)
            if r is None:
                live = False
            elif r[1] >= n:
                fail(f"{tensor}[{', '.join(core.pi(x) for x in idx)}] may read index {r[1]} of an axis of size {n}")
        return live

    def walk(x, env):
        if isinstance(x, Const):
            if type(x.value) not in (int, float) or x.value != x.value or abs(x.value) == float("inf"):
                fail(f"constant {x.value!r} is not a finite real")
        elif isinstance(x, Read):
            if kind.get(x.tensor, "real") != "real" or x.tensor not in shape:
                fail(f"{x.tensor} is not a real tensor defined before it is read")
            inside(x.tensor, x.idx, env)
        elif isinstance(x, (Add, Mul)):
            walk(x.a, env), walk(x.b, env)
        elif isinstance(x, Neg):
            walk(x.a, env)
        elif isinstance(x, Fn):
            if x.name not in FN_CODE:
                fail(f"unknown function {x.name!r}")
            walk(x.a, env)
        elif type(x) in (Sum, core.Max):
            # An empty maximum has no value: the interpreter and the model disagree on it.
            size = natural(x.size, "reduction size", 1 if isinstance(x, core.Max) else 0)
            walk(x.init, env)
            walk(x.body, {**env, x.var: (0, size - 1) if size else None})
        elif isinstance(x, Select):
            span(x.i, env), span(x.j, env)
            walk(x.a, env), walk(x.b, env)
        else:
            fail(f"{type(x).__name__} has no meaning in the kernel")

    for d in p.defs:
        if type(d.name) is not str or not _NAME.match(d.name) or d.name in shape:
            fail(f"definition name {d.name!r}")
        if len(d.vars) != len(d.shape) or len(set(d.vars)) != len(d.vars):
            fail(f"{d.name} needs one distinct index variable per axis")
        sizes = tuple(natural(n, f"axis of {d.name}") for n in d.shape)
        walk(d.body, {v: (0, n - 1) if n else None for v, n in zip(d.vars, sizes)})
        shape[d.name] = sizes


def _proof_programs(spec, cand, *, source=None):
    _validate_names(spec, "spec")
    _validate_names(cand, "candidate")
    if set(spec.inputs) != set(cand.inputs):
        raise Unsupported("the candidate input declarations differ from the spec")
    if spec.outputs != cand.outputs:
        raise Unsupported("the candidate outputs differ from the spec")
    _wellformed(spec, "spec")
    _wellformed(cand, "candidate")
    # Keep the declared input interface, including unused inputs. Unreachable
    # intermediates have no bearing on the returned tensors.
    # A source certificate covers the full list of host definitions, including unused locals.
    return (
        Program(spec.inputs, spec.defs if source is not None else core.live(spec).defs, spec.outputs),
        Program(cand.inputs, core.live(cand).defs, cand.outputs),
    )


def _source_pair(spec, cand, source):
    spec, cand = _proof_programs(spec, cand, source=source)
    if source is not None:
        from . import dense_claim
        spec, source = dense_claim.comparison(spec, cand, source)
    return spec, cand, source


def _hypotheses(em, spec):
    """What a law may assume about the model: the axioms, and the facts about
    this program's own sizes and index inputs that hold on every valid input."""
    hyps = list(AXIOMS)
    for i in spec.inputs:
        if i.kind == "index" and i.bound is not None:
            if i.bound <= 0:
                # ix is a total function in Bend. A global bound ix(...) < 0
                # cannot describe an empty index tensor.
                raise Unsupported(f"cannot state a nonpositive index bound for {i.name}")
            hyps.append((f"lt_{i.name}",
                         f"@i0: Nat -> @i1: Nat -> {{Nat.is_lt(ix({_nat(em.xid[i.name])}, i0, i1), "
                         f"n({_nat(em.sid[i.bound])})) == True{{}} : Bool}}"))
    sizes = sorted(em.sid)
    for a in sizes:
        for b in sizes:
            for c2 in sizes:
                if 1 < b <= c2 and a == b * c2:
                    hyps.append((f"sz_{a}_{b}_{c2}",
                                 f"{{n({_nat(em.sid[a])}) == Nat.mul(n({_nat(em.sid[b])}), n({_nat(em.sid[c2])})) : Nat}}"))
    for b in sorted(_block_lengths(em.cand) | _remainder_lengths(em.cand, em.sid)):
        # Position c * b + r of a sum taken b terms at a time: its quotient by b is the
        # block c and its remainder is r. Stated only for a candidate that sums that way,
        # or that takes a variable's remainder by the length of one of its sums on its
        # own, as a padded tile does (at c = 0 it says that r % b is r for r < b).
        size = f"n({_nat(em.sid[b])})"
        at = f"Nat.add(Nat.mul(c, {size}), r)"
        hyps.append((f"dm_{b}",
                     f"@c: Nat -> @r: Nat -> {{Nat.is_lt(r, {size}) == True{{}} : Bool}} -> "
                     f"{{io(0n, {at}, {size}) == c : Nat}} & {{io(1n, {at}, {size}) == r : Nat}}"))
    for b in sorted(_digit_bases(spec) | _digit_bases(em.cand)):
        # Division with remainder: k is (k / b) * b + k % b. Stated only where an index is
        # taken apart by b: it is what joins a tensor laid out in those digits back together.
        size = f"n({_nat(em.sid[b])})"
        hyps.append((f"qr_{b}",
                     f"@k: Nat -> {{Nat.add(Nat.mul(io(0n, k, {size}), {size}), io(1n, k, {size})) == k : Nat}}"))
    return hyps


def _digit_bases(p: Program) -> set[int]:
    """The constants b by which `p` takes both a quotient and a remainder of an index."""
    seen: dict[str, set[int]] = {"//": set(), "%": set()}

    def gi(i):
        if isinstance(i, IBin):
            if i.op in seen and isinstance(i.b, IConst) and i.b.value > 1:
                seen[i.op].add(i.b.value)
            gi(i.a), gi(i.b)
        elif isinstance(i, IRead):
            for x in i.idx:
                gi(x)
        return i

    for d in p.defs:
        core.map_index(d.body, gi)
    return seen["//"] & seen["%"]


def _block_lengths(p: Program) -> set[int]:
    """The lengths b of the sums in `p` whose terms are read at a position `c * b + r`,
    r being the sum's own variable."""
    found: set[int] = set()

    def has(i, b, r) -> bool:
        if isinstance(i, IBin):
            if (i.op == "+" and i.b == IVar(r) and isinstance(i.a, IBin) and i.a.op == "*"
                    and isinstance(i.a.a, IVar) and i.a.b == IConst(b)):
                return True
            return has(i.a, b, r) or has(i.b, b, r)
        if isinstance(i, IRead):
            return any(has(x, b, r) for x in i.idx)
        return False

    def walk(x, sums):
        if isinstance(x, Read):
            for b, r in sums:
                if any(has(i, b, r) for i in x.idx):
                    found.add(b)
        elif isinstance(x, (Add, Mul, Select)):
            walk(x.a, sums), walk(x.b, sums)
        elif isinstance(x, (Neg, Fn)):
            walk(x.a, sums)
        elif isinstance(x, core.Reduction):
            walk(x.init, sums)
            walk(x.body, sums + [(x.size, x.var)] if isinstance(x, Sum) else sums)

    for d in p.defs:
        walk(d.body, [])
    return found


def _remainder_lengths(p: Program, sizes) -> set[int]:
    """The lengths b of the sums in `p`, where a definition of `p` also takes the remainder
    by b of one of its variables on its own: not next to that variable's quotient by b,
    which is an index taken apart into two digits (`qr_b`). b is one of the program's sizes."""
    sums: set[int] = set()
    taken: set[int] = set()

    def walk(x):
        if isinstance(x, (Add, Mul, Select)):
            walk(x.a), walk(x.b)
        elif isinstance(x, (Neg, Fn)):
            walk(x.a)
        elif isinstance(x, core.Reduction):
            if isinstance(x, Sum):
                sums.add(x.size)
            walk(x.init), walk(x.body)

    for d in p.defs:
        seen: dict[str, set] = {"//": set(), "%": set()}

        def gi(i):
            if isinstance(i, IBin):
                if i.op in seen and isinstance(i.a, IVar) and isinstance(i.b, IConst) and i.b.value > 1:
                    seen[i.op].add((i.a.name, i.b.value))
                gi(i.a), gi(i.b)
            elif isinstance(i, IRead):
                for x in i.idx:
                    gi(x)
            return i

        core.map_index(d.body, gi)
        taken |= {b for _, b in seen["%"] - seen["//"]}
        walk(d.body)
    return {b for b in sums & taken if b in sizes}


@dataclass(frozen=True, slots=True)
class Folded(Read):
    """In a candidate definition, a copy of the definition of a tensor the candidate
    claims, at an index: the CUDA stored a value and used it again. The obligations read
    the tensor there; `term` is what the candidate wrote. Untrusted: the glue proves
    `term` equal to the read, from the candidate's own equation for that tensor."""
    term: Expr = Const(0.0)


def fold(defs: list[Def], claimed) -> dict[str, Expr]:
    """For each definition of `defs` (canonical, in order), its body with every copy of an
    earlier claimed definition, instantiated at indices that are this definition's own
    variables or constants inside the claimed tensor, replaced by a `Folded` read."""
    claimed = set(claimed)
    patterns: list[Def] = []
    out = {}
    for d in defs:
        ranges = dict(zip(d.vars, d.shape))
        out[d.name] = _fold(d.body, patterns, ranges) if patterns else d.body
        if d.name in claimed and not isinstance(d.body, (Read, Const)):
            patterns.append(d)
    return out


def _fold(x: Expr, patterns: list[Def], ranges: dict[str, int]) -> Expr:
    for p in patterns:
        sub: dict[str, IExpr] = {}
        if _match(p.body, x, set(p.vars), sub, {}, ranges) and len(sub) == len(p.vars):
            ok = all(sub[v].value < n if isinstance(sub[v], IConst) else ranges[sub[v].name] <= n
                     for v, n in zip(p.vars, p.shape))
            if ok:
                return Folded(p.name, tuple(sub[v] for v in p.vars), x)
    if isinstance(x, (Add, Mul)):
        return type(x)(_fold(x.a, patterns, ranges), _fold(x.b, patterns, ranges))
    if isinstance(x, Neg):
        return Neg(_fold(x.a, patterns, ranges))
    if isinstance(x, Fn):
        return Fn(x.name, _fold(x.a, patterns, ranges))
    if isinstance(x, Select):
        return Select(x.i, x.j, _fold(x.a, patterns, ranges), _fold(x.b, patterns, ranges))
    if isinstance(x, core.Reduction):
        return type(x)(x.var, x.size, _fold(x.body, patterns, ranges), _fold(x.init, patterns, ranges))
    return x


def _match(p: Expr, x: Expr, holes: set, sub: dict, alpha: dict, ranges: dict) -> bool:
    """Does `x` equal `p` with its free variables `holes` replaced by `sub`? Each hole takes
    a free variable of the definition being folded (a key of `ranges`) or a constant."""
    if type(p) is not type(x):
        return False
    if isinstance(p, Const):
        return p.value == x.value
    if isinstance(p, Read):
        return (p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha, ranges) for a, b in zip(p.idx, x.idx)))
    if isinstance(p, (Add, Mul)):
        return _match(p.a, x.a, holes, sub, alpha, ranges) and _match(p.b, x.b, holes, sub, alpha, ranges)
    if isinstance(p, Neg):
        return _match(p.a, x.a, holes, sub, alpha, ranges)
    if isinstance(p, Fn):
        return p.name == x.name and _match(p.a, x.a, holes, sub, alpha, ranges)
    if isinstance(p, Select):
        return (_match_i(p.i, x.i, holes, sub, alpha, ranges) and _match_i(p.j, x.j, holes, sub, alpha, ranges)
                and _match(p.a, x.a, holes, sub, alpha, ranges) and _match(p.b, x.b, holes, sub, alpha, ranges))
    if isinstance(p, core.Reduction):
        return (p.size == x.size and _match(p.init, x.init, holes, sub, alpha, ranges)
                and _match(p.body, x.body, holes, sub, {**alpha, p.var: x.var}, ranges))
    return False


def _match_i(p: IExpr, x: IExpr, holes: set, sub: dict, alpha: dict, ranges: dict) -> bool:
    if isinstance(p, IVar):
        if p.name in alpha:
            return x == IVar(alpha[p.name])
        if p.name not in holes:
            return False
        if not (isinstance(x, IConst) or (isinstance(x, IVar) and x.name in ranges and x.name not in alpha.values())):
            return False
        if p.name in sub:
            return sub[p.name] == x
        sub[p.name] = x
        return True
    if type(p) is not type(x):
        return False
    if isinstance(p, IConst):
        return p.value == x.value
    if isinstance(p, IBin):
        return (p.op == x.op and _match_i(p.a, x.a, holes, sub, alpha, ranges)
                and _match_i(p.b, x.b, holes, sub, alpha, ranges))
    if isinstance(p, IRead):
        return (p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha, ranges) for a, b in zip(p.idx, x.idx)))
    return False


def _laws(spec, cand, *, cuts=False):
    em = _Emitter(spec, cand, cuts)
    sdefs = {d.name: d for d in spec.defs}
    cdefs = {d.name: d for d in cand.defs}
    for name in em.claimed:
        if cdefs[name].shape != sdefs[name].shape:
            raise Unsupported(f"{name} has shape {cdefs[name].shape}, the spec says {sdefs[name].shape}")

    # A same-spelled private read alone says nothing about its producer.
    shared = set(em.tid) | set(em.xid)
    verbatim = set()
    for d in cand.defs:
        if (d.name in sdefs and core.canon(d) == core.canon(sdefs[d.name])
                and all(n in shared or n in verbatim for n in core.reads_of(d.body))):
            verbatim.add(d.name)
    identical = [n for n in em.claimed if n in verbatim]
    todo = [n for n in em.claimed if n not in identical]

    out = ["# Generated by lemma.  The claim: the candidate computes what the spec computes.",
           "import Base", "import ./Prelude.bend as P", ""]
    out.append("# real tensors, as t(id, [i0, ..]):")
    out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.tid.items()]
    if em.xid:
        out.append("# index tensors, as ix(id, i0, i1):")
        out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.xid.items()]
    out.append("# constants, as c(id):   " + ",  ".join(f"{k}n = {v!r}" for v, k in em.cid.items()))
    out.append("# sizes, as n(id):       " + ",  ".join(f"{k}n = {v}" for v, k in em.sid.items()))
    out.append("# functions, as fn(id, x): " + ",  ".join(f"{k}n = {name}" for name, k in FN_CODE.items()))
    out.append("# io(0n, a, b) = a / b,  io(1n, a, b) = a % b")
    out.append("")
    out.append("# The spec's tensors that the candidate does not have (S_) and the laws' left sides.")
    for d in spec.defs:
        if d.name not in em.claimed or d.name in todo:
            out.append(em.define(d, "S"))
    out.append("# The candidate's temporaries (C_) and the laws' right sides. Where the candidate")
    out.append("# recomputes a tensor it claims, the right side reads that tensor (`fold`).")
    canonical = [core.canon(d) for d in cand.defs]
    folded = fold(canonical, em.claimed)
    for d in canonical:
        if d.name in em.temps or d.name in todo:
            out.append(em.define(Def(d.name, d.vars, d.shape, folded[d.name]), "C"))

    hyps = _hypotheses(em, spec)
    params = [a for a, _ in PRE] + [a for a, _ in hyps]

    vars: dict[str, list[str]] = {}
    for name in todo:
        d = core.canon(sdefs[name])
        vars[name] = list(d.vars)
        out.append(f"law eq_{name}:")
        out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
        out += [f"  for +{v}: Nat" for v in d.vars]
        args = ", ".join([PRE_ARGS] + list(d.vars))
        out.append(f"  {{S_{name}({args}) == C_{name}({args}) : R}}")
        out.append("")
    return Laws("\n".join(out) + "\n", [f"eq_{n}" for n in todo], identical, params, vars, PRE + hyps,
                proof_header=_CUTS_MARK if cuts else "")


# --------------------------------------------------------------------------
# The claim
# --------------------------------------------------------------------------
#
# Everything above states proof obligations: convenient intermediate
# equations, chosen by Python. None of it is trusted. What the gate asserts
# is below: the two programs, printed as `Kernel.bend` data, compute the same
# outputs under the meaning `Kernel.value` gives them. A proof is accepted
# only if Bend derives that statement from it.

FAMILY = "Nat -> +List<Nat> -> R"    # real tensors by number: inputs t(id, [indices]), definitions d(place, [indices])
MAX_LITERAL = 2 ** 31


@dataclass
class Claim:
    text: str                           # CLAIM.bend: the whole trusted statement for this pair
    names: list[str]                    # one law per output, same<k>
    hyps: list[tuple[str, str]]         # what the model may be assumed to satisfy
    place: dict[str, dict[str, int]]    # side -> tensor -> distance from the top of system()
    vars: dict[str, list[str]]          # law -> its index variables
    outputs: list[str]


class _Reifier:
    """Print a program as Kernel.bend data. This is the trusted translation:
    one constructor per IR node, names resolved to positions, nothing else."""

    def __init__(self, em: _Emitter, program: Program, base: int):
        self.em, self.program, self.base = em, program, base
        self.kind = {i.name: i.kind for i in program.inputs}
        self.rank = {i.name: len(i.shape) for i in program.inputs}
        self.at: dict[str, int] = {}    # definitions seen so far -> absolute position

    def fail(self, d, why):
        raise Unsupported(f"{d.name}: {why}")

    def index(self, d, e, scope) -> str:
        if isinstance(e, IVar):
            if e.name not in scope:
                self.fail(d, f"index variable {e.name} is not bound")
            return f"K.IVar{{{_nat(scope.index(e.name))}}}"
        if isinstance(e, IConst):
            if type(e.value) is not int or not 0 <= e.value < MAX_LITERAL:
                self.fail(d, f"index literal {e.value!r} is not a natural number below 2^31")
            return "K.IZero{}" if e.value == 0 else f"K.ISize{{{_nat(self.em.sid[e.value])}}}"
        if isinstance(e, IBin):
            a, b = self.index(d, e.a, scope), self.index(d, e.b, scope)
            if e.op == "+":
                return f"K.IAdd{{{a}, {b}}}"
            if e.op == "*":
                return f"K.IMul{{{a}, {b}}}"
            if e.op in ("//", "%"):
                return f"K.IOp{{{'0n' if e.op == '//' else '1n'}, {a}, {b}}}"
            self.fail(d, f"unknown index operator {e.op!r}")
        if isinstance(e, IRead):
            if self.kind.get(e.tensor) != "index":
                self.fail(d, f"{e.tensor} is not an index input")
            return f"K.IRead{{{_nat(self.em.xid[e.tensor])}, {self.pair(d, e.tensor, e.idx, scope)}}}"
        self.fail(d, f"unknown index expression {type(e).__name__}")

    def pair(self, d, tensor, idx, scope) -> str:
        """The two indices an index input is read at; an axis it lacks is read at zero."""
        if len(idx) != self.rank[tensor]:
            self.fail(d, f"{tensor} has {self.rank[tensor]} axes, read with {len(idx)} indices")
        if len(idx) > 2:
            self.fail(d, f"{tensor} has {len(idx)} axes; an index input has at most 2")
        return ", ".join([self.index(d, i, scope) for i in idx] + ["K.IZero{}"] * (2 - len(idx)))

    def listed(self, d, tensor, idx, scope) -> str:
        """The indices a real tensor is read at: one for each of its axes, as a K.IList."""
        if len(idx) != self.rank[tensor]:
            self.fail(d, f"{tensor} has {self.rank[tensor]} axes, read with {len(idx)} indices")
        out = "K.INil{}"
        for i in reversed(idx):
            out = f"K.ICons{{{self.index(d, i, scope)}, {out}}}"
        return out

    def expr(self, d, x, scope, here) -> str:
        if isinstance(x, Const):
            if type(x.value) not in (int, float) or x.value != x.value or abs(x.value) == float("inf"):
                self.fail(d, f"constant {x.value!r} is not a finite real")
            return f"K.Const{{{_nat(self.em.cid[x.value])}}}"
        if isinstance(x, Read):
            if x.tensor in self.at:
                return f"K.Local{{{_nat(here - 1 - self.at[x.tensor])}, {self.listed(d, x.tensor, x.idx, scope)}}}"
            if self.kind.get(x.tensor) != "real":
                self.fail(d, f"{x.tensor} is not a real tensor defined before this point")
            return f"K.Input{{{_nat(self.em.tid[x.tensor])}, {self.listed(d, x.tensor, x.idx, scope)}}}"
        if isinstance(x, (Add, Mul)):
            return f"K.{type(x).__name__}{{{self.expr(d, x.a, scope, here)}, {self.expr(d, x.b, scope, here)}}}"
        if isinstance(x, Neg):
            return f"K.Neg{{{self.expr(d, x.a, scope, here)}}}"
        if isinstance(x, Fn):
            if x.name not in FN_CODE:
                self.fail(d, f"unknown function {x.name!r}")
            return f"K.Fn{{{_nat(FN_CODE[x.name])}, {self.expr(d, x.a, scope, here)}}}"
        if isinstance(x, core.Reduction) and type(x) in (Sum, core.Max):
            least = 1 if isinstance(x, core.Max) else 0     # an empty maximum has no value
            if type(x.size) is not int or not least <= x.size < MAX_LITERAL:
                self.fail(d, f"reduction over {x.size!r} elements")
            return (f"K.{type(x).__name__}{{{self.index(d, IConst(x.size), scope)}, "
                    f"{self.expr(d, x.init, scope, here)}, {self.expr(d, x.body, [x.var] + scope, here)}}}")
        if isinstance(x, Select):
            return (f"K.Sel{{{self.index(d, x.i, scope)}, {self.index(d, x.j, scope)}, "
                    f"{self.expr(d, x.a, scope, here)}, {self.expr(d, x.b, scope, here)}}}")
        self.fail(d, f"{type(x).__name__} cannot be stated in the claim")

    def defs(self) -> list[str]:
        out = []
        for k, d in enumerate(self.program.defs):
            if len(d.vars) != len(d.shape) or len(set(d.vars)) != len(d.vars):
                self.fail(d, "a definition needs one distinct index variable per axis")
            if d.name in self.at or d.name in self.kind:
                self.fail(d, "defined twice")
            out.append(self.expr(d, d.body, list(d.vars), self.base + k))
            self.at[d.name] = self.base + k
            self.rank[d.name] = len(d.shape)
        return out


def claim(spec: Program, cand: Program, *, source=None) -> Claim:
    """The statement the flat gate proves for this pair, and nothing less.

    system() holds the spec's definitions with the candidate's stacked on top,
    all reading the same inputs. For every output and every index, the spec's
    tensor and the candidate's tensor have the same Kernel.value, in every
    model of the real numbers that satisfies the hypotheses. It depends on the
    two programs only: not on the proof, the lemmas, or how the proof is found.
    """
    if source is not None:
        from . import python_claim
        python_claim.backend(source).validate(source, spec)
    spec, cand, source = _source_pair(spec, cand, source)
    return _claim(spec, cand, source=source)


def _claim(spec, cand, below=(), *, source=None):
    """`below` asks for one more kind of model fact, used by gradient claims only
    (`gradproof`): for a pair (c, n) of this pair's own literals with c < n, the fact
    that index c is inside an axis of size n. It is checked here before it is stated."""
    em = _Emitter(spec, cand)
    for i in spec.inputs:
        if i.kind not in ("real", "index") or (i.kind == "index" and len(i.shape) > 2):
            raise Unsupported(f"input {i.name} cannot be stated in the claim")
    bodies = _Reifier(em, spec, 0).defs()
    second = _Reifier(em, cand, len(spec.defs))
    bodies += second.defs()
    total = len(bodies)
    place = {"S": {d.name: total - 1 - k for k, d in enumerate(spec.defs)},
             "C": {d.name: total - 1 - len(spec.defs) - k for k, d in enumerate(cand.defs)}}
    hyps = _hypotheses(em, spec)
    for small, size in sorted(set(below)):
        if type(small) is not int or type(size) is not int or not 0 < small < size or size not in em.sid:
            raise Unsupported(f"cannot state that {small!r} is below {size!r}")
        hyps.append((f"below_{small}_{size}",
                     f"{{Nat.is_lt(n({_nat(em.sid[small])}), n({_nat(em.sid[size])})) == True{{}} : Bool}}"))

    out = ["# Generated by lemma. This file is the claim. Nothing else is trusted about this pair.",
           "import Base", "import ./Kernel.bend as K", ""]
    if source is not None:
        from . import python_claim
        backend = python_claim.backend(source)
        out[3:3] = backend.FLAT_IMPORTS + backend.extra_imports(source)
        out.extend(backend.declarations(source, spec, bodies[:len(spec.defs)], em.sid))
    out.append("# real inputs, as K.Input{id, ..}:    " +
               ",  ".join(f"{k}n = {i.name}{list(i.shape)}" for i in spec.inputs if i.kind == "real"
                          for k in [em.tid[i.name]]))
    if em.xid:
        out.append("# index inputs, as K.IRead{id, ..}:   " +
                   ",  ".join(f"{k}n = {name}" for name, k in em.xid.items()))
    out.append("# constants, as K.Const{id}:          " + ",  ".join(f"{k}n = {v!r}" for v, k in em.cid.items()))
    out.append("# sizes, as K.ISize{id}:              " + ",  ".join(f"{k}n = {v}" for v, k in em.sid.items()))
    out.append("# functions, as K.Fn{id, x}:          " + ",  ".join(f"{k}n = {name}" for name, k in FN_CODE.items()))
    out.append("")
    out.append("# The spec's definitions, then the candidate's on top. Newest first: K.Local{back, at}")
    out.append("# reads the definition `back` places below at the indices `at`, and")
    out.append("# K.value(.., system(), back, [indices]) reads from the top.")
    out.append("def system() -> K.Defs:")
    labels = [f"spec {d.name}" for d in spec.defs] + [f"candidate {d.name}" for d in cand.defs]
    first = len(spec.defs) if source is not None else 0
    for k in reversed(range(first, total)):
        out.append(f"  # {total - 1 - k}n: {labels[k]}")
        out.append(f"  K.Def{{{bodies[k]},")
    tail = "compiled()" if source is not None else "K.End{}"
    out.append("  " + tail + "}" * (total - first))
    out.append("")

    names, vars = [], {}
    shapes = {d.name: d.shape for d in spec.defs}
    for k, name in enumerate(spec.outputs):
        if shapes[name] != cand.shape_of(name):
            raise Unsupported(f"{name} has shape {cand.shape_of(name)}, the spec says {shapes[name]}")
        vs = [f"v{j}" for j in range(len(shapes[name]))]
        idx = "[" + ", ".join(vs) + "]"
        law = f"same{k}"
        names.append(law)
        vars[law] = vs
        out.append(f"# output {name}")
        out.append(f"law {law}:")
        out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
        out += [f"  for +{v}: Nat" for v in vs]
        out.append(f"  {{K.value({PRE_ARGS}, system(), {_nat(place['S'][name])}, {idx}) == "
                   f"K.value({PRE_ARGS}, system(), {_nat(place['C'][name])}, {idx}) : R}}")
        out.append("")
    if source is not None:
        out.extend(backend.source_theorem(source, hyps, place["C"]["ret"]))
    return Claim("\n".join(out), names, hyps, place, vars, list(spec.outputs))


def skeleton(l: Laws) -> str:
    """A PROOF.bend with every law left open."""
    out = ["import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L", ""]
    for name in l.names:
        vs = l.vars[name[3:]]
        out.append(f"def L.{name}({', '.join(l.params + vs)}):")
        out.append("  ?TODO")
        out.append("")
    return l.proof_header + "\n".join(out)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


@dataclass
class Result:
    ok: bool
    reason: str
    laws: list[str] = field(default_factory=list)
    identical: list[str] = field(default_factory=list)
    output: str = ""
    certificate: str | None = None  # accepted, automatically generated proof
    obligations: Laws | None = field(default=None, repr=False)  # the intermediate equations proved
    claim: str | None = field(default=None, repr=False)  # CLAIM.bend Bend derived: the two programs' own values agree
    auxiliary_files: dict[str, str] = field(default_factory=dict, repr=False)


def bend_binary() -> str | None:
    return os.environ.get("LEMMA_BEND") or shutil.which("bend") or (
        os.path.expanduser("~/.bend/bin/bend") if os.path.exists(os.path.expanduser("~/.bend/bin/bend")) else None)


@lru_cache(maxsize=64)
def check_generated(filename, source, dependencies, bend, timeout):
    """Check a regenerated structural certificate with its exact library sources."""
    if not bend:
        return False, "Bend is not installed"
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-proof-") as directory:
            path = Path(directory)
            (path / filename).write_text(source)
            for name, contents in dependencies:
                (path / name).write_text(contents)
            result = subprocess.run([bend, filename, "--verdict"], cwd=path, capture_output=True,
                                    text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    log = (result.stdout + result.stderr).strip()
    return result.returncode == 0 and "ALL PROOFS CHECK" in log and "SOME PROOFS FAIL" not in log, log


_ALLOWED_IMPORTS = {"import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L"}


def screen(proof: str, allowed=None, needs="import ./LAWS.bend as L") -> str | None:
    """Refuse a proof file that could pass without proving: open goals,
    unchecked recursion, foreign code, or imports of anything but the laws."""
    allowed = _ALLOWED_IMPORTS if allowed is None else allowed
    code = "\n".join(line.split("#", 1)[0] for line in proof.splitlines())
    if "?" in code:
        return "the proof has open goals or unchecked defs (`?`)"
    if "@unsafe" in code:
        return "the proof uses @unsafe"
    if '"' in code or "'" in code:
        return "the proof contains string or foreign-import syntax"
    if re.search(r"\bdef\s+[Mm]ain\b", code) or re.search(r"\bdo\s", code) or re.search(r"\bIO\b", code):
        return "the proof defines a main or uses IO; a proof only proves"
    for line in code.splitlines():
        s = " ".join(line.split())
        if s.startswith("import") and s not in allowed:
            return f"the proof may not `{s}`"
        if re.match(r"\s*(law|type)\b", line):
            pass   # helper laws and types are fine: they are checked like everything else
    if needs not in {" ".join(l.split()) for l in code.splitlines()}:
        return f"the proof does not {needs}"
    return None


_CUTS_MARK = "# lemma: intermediate proof steps\n"


def _symbolic(spec, cand, obligations, cuts, lemmas, timeout, source=None):
    from . import autoprove

    try:
        generated = autoprove.synthesize(spec, cand, obligations, cuts=cuts)
    except (Unsupported, RecursionError) as e:
        return Result(False, str(e), obligations.names, obligations.identical, obligations=obligations)
    generated = obligations.proof_header + generated
    result = _checked(obligations, generated, lemmas, timeout, (spec, cand), cuts, source)
    if result.ok:
        result.certificate = generated
    elif result.reason == "bend rejected the proof":
        location = re.search(r"^Location: L\.(\w+)\s*$", result.output, re.M)
        if location and location[1] in result.laws:
            result.reason += f" of {location[1]}"
    return result


def _finite(l, proof, lemmas, timeout):
    """The fixed-shape route. Python evaluates both programs to one expression
    DAG and Bend checks equations between its nodes, so the claim is not
    derived: `Result.claim` stays None and LEMMA_STRICT refuses the accept."""
    if not l.names:
        return Result(False, "no output elements to compare", [], [])
    return _checked(l, proof, lemmas, timeout)


def _source_verdict(source, spec, bodies, sizes, timeout):
    from . import python_claim

    backend = python_claim.backend(source)
    text = backend.kernel_claim(source, spec, bodies, sizes)
    deps = tuple((name, (Path(HERE) / "bend" / name).read_text()) for name in backend.SOURCE_LIBRARIES)
    entry = backend.KERNEL_ENTRY
    ok, output = check_generated(entry, text, deps, bend_binary(), timeout)
    if "Use --verdict for mathematical validity" in output:
        return Result(False, "the checker returned only the main typecheck for the Python source", output=output)
    if not ok:
        return Result(False, "BendTT rejected the Python frontend derivation", output=output)
    return Result(True, backend.VERDICT, claim=text, output=output, auxiliary_files={entry: text, **dict(deps)})


def _flat_source_files(backend, source, spec, bodies, sizes):
    files = {name: (Path(HERE) / "bend" / name).read_text() for name in backend.FLAT_LIBRARIES}
    files[backend.FLAT_ENTRY] = backend.flat_claim(source, spec, bodies, sizes)
    return files


def check_frontend(source, spec: Program, *, timeout: float = 600) -> Result:
    """Validate a shape specialization and its source-to-execution-IR certificate."""
    from . import python_claim

    if bend_binary() is None:
        return Result(False, "bend is not installed")
    try:
        backend = python_claim.backend(source)
        backend.validate(source, spec)
        _validate_names(spec, "spec")
        _wellformed(spec, "spec")
        emitter = _Emitter(spec, spec)
        bodies = _Reifier(emitter, spec, 0).defs()
        checked = _source_verdict(source, spec, bodies, emitter.sid, timeout)
        if not checked.ok:
            return checked
        files = checked.auxiliary_files
        files.update(_flat_source_files(backend, source, spec, bodies, emitter.sid))
        with tempfile.TemporaryDirectory(prefix="lemma-src-") as tmp:
            for name, content in files.items():
                (Path(tmp) / name).write_text(content)
            ok, output = _bend(tmp, backend.FLAT_ENTRY, timeout)
    except (Unsupported, RecursionError) as e:
        return Result(False, f"unsupported: {e}")
    except subprocess.TimeoutExpired:
        return Result(False, "bend timed out")
    except OSError as e:
        return Result(False, f"could not check frontend: {e}")
    if not ok:
        return Result(False, "Bend rejected the embedding into flat IR", output=output)
    checked.reason += " and Bend verified lowering to the flat execution IR"
    checked.claim = files[backend.FLAT_ENTRY]
    return checked


def check(spec: Program | control.Program | control.Graph,
          cand: Program | control.Program | control.Graph,
          proof: str | None = None, lemmas: str | None = None,
          timeout: float = 600, *, invariant=None, source=None) -> Result:
    """Prove output equivalence, or replay a certificate against regenerated laws.

    `Result.claim` is set when Bend derived the pair's own claim: `claim` for
    flat programs (the accept then rests on Kernel.bend, the printer in
    `_Reifier` and Bend), `loop_claim.claim` for two row loops (Loop.bend, the
    printer in `loop_claim` and Bend).
    With a captured Python tensor `source`, the spec must be the exact result of
    Bend's lowering. The checked claim also equates its source semantics to the
    candidate and only flat derivations can be accepted.
    Other accepts rest on Python having translated the programs faithfully
    into what Bend checked. LEMMA_STRICT=1 refuses those.
    """
    if source is not None:
        from . import python_claim
        if not isinstance(spec, Program) or not isinstance(cand, Program) or invariant is not None:
            return Result(False, "the Python tensor frontend requires a flat candidate")
        if lemmas is not None:
            bad = screen(lemmas, {"import Base", "import ./Prelude.bend as P"}, needs="import Base")
            if bad:
                return Result(False, bad)
        try:
            python_claim.backend(source).validate(source, spec)
        except Unsupported as e:
            return Result(False, f"unsupported: {e}")
    return strict(_check(spec, cand, proof, lemmas, timeout, invariant, source))


def strict(result: Result) -> Result:
    """Under LEMMA_STRICT=1, an accept that did not derive a claim is a refusal."""
    if result.ok and result.claim is None and os.environ.get("LEMMA_STRICT", "0") not in ("", "0"):
        return Result(False, f"LEMMA_STRICT: accepted only through a translated claim ({result.reason})",
                      result.laws, result.identical, result.output, obligations=result.obligations)
    return result


def _check(spec, cand, proof, lemmas, timeout, invariant, source=None) -> Result:
    from . import control_proof, pointwise

    if invariant is not None:
        from . import relational
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return relational.check(spec, cand, invariant, proof=proof, timeout=timeout)

    structured = (control.Program, control.Graph)
    if isinstance(spec, structured) or isinstance(cand, structured):
        if not isinstance(spec, structured) or not isinstance(cand, structured):
            return Result(False, "control flow requires two structured programs")
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return control_proof.check(spec, cand, proof, timeout)

    try:
        spec, cand, source = _source_pair(spec, cand, source)
        public = _laws(spec, cand)
        private = {d.name for d in spec.defs} - set(spec.outputs)
        has_cuts = any(d.name in private for d in cand.defs)
        if proof is not None:
            if proof.startswith(pointwise.MARK):
                if source is not None:
                    return Result(False, "a Python source claim requires a flat derivation")
                return _finite(pointwise.Problem(spec, cand).laws, proof, lemmas, timeout)
            if proof.startswith(_CUTS_MARK):
                return _checked(_laws(spec, cand, cuts=True), proof, lemmas, timeout, (spec, cand), True, source)
            replay = _checked(public, proof, lemmas, timeout, (spec, cand), source=source)
            if not replay.ok and has_cuts and replay.reason == "bend rejected the proof":
                # Older modular certificates predate the proof-method header.
                legacy = _checked(_laws(spec, cand, cuts=True), proof, lemmas, timeout, (spec, cand), True, source)
                if legacy.ok:
                    return legacy
            return replay
        if not public.names:
            return _checked(public, "", lemmas, timeout, (spec, cand), source=source)

        deadline = time.monotonic() + timeout

        def remaining():
            return max(0.0, deadline - time.monotonic())

        result = _symbolic(spec, cand, public, False, lemmas, remaining(), source)
        if result.ok or result.reason in ("bend is not installed", "bend timed out"):
            return result
        if has_cuts:
            # Optional helper claims can split a large proof. A failed
            # correspondence never becomes a reason to reject the candidate.
            modular = _symbolic(spec, cand, _laws(spec, cand, cuts=True), True, lemmas, remaining(), source)
            if modular.ok:
                return modular
        if source is not None:
            return result
        try:
            finite = pointwise.Problem(spec, cand)
            generated = finite.certificate()
        except (Unsupported, RecursionError) as e:
            result.output = (result.output + "\n" + str(e)).strip()
            return result
        checked = _finite(finite.laws, generated, lemmas, remaining())
        if checked.ok:
            checked.certificate = generated
        return checked
    except (Unsupported, RecursionError) as e:
        return Result(False, f"unsupported: {e}")


ROW_MARK = "# lemma: row-loop derivation\n"
_ROW_IMPORTS = {"import Base", "import ./Loop.bend as L", "import ./LoopLemmas.bend as LL", "import ./CLAIM.bend as C"}
_ROW_LIBRARIES = ("Loop.bend", "LoopLemmas.bend")


def row_loops(spec, cand, hints, proof: str | None = None, timeout: float = 600) -> Result | None:
    """The structured gate that derives a claim, for two row loops.

    `loop_claim.claim(spec, cand)` prints the two programs as Loop.bend data
    and states that they return the same rows for every input length. The
    accept is Bend's: it must derive that statement from the proof, which
    `loop_glue` writes from the proposal's hints or the caller replays.
    Returns None when the pair is outside the fragment or no derivation is
    found, so that the caller can fall back; a replayed derivation that Bend
    rejects is a refusal.
    """
    from . import loop_claim, loop_glue, source

    replay = proof is not None
    if replay and not proof.startswith(ROW_MARK):
        return None
    try:
        stated = loop_claim.claim(spec, cand)
    except source.Unsupported as e:
        return Result(False, f"unsupported: {e}") if replay else None
    if not replay:
        try:
            proof = ROW_MARK + loop_glue.derive(stated, hints)
        except (source.Unsupported, RecursionError, KeyError, TypeError, AttributeError, AssertionError):
            return None
    bad = screen(proof, _ROW_IMPORTS, "import ./CLAIM.bend as C")
    if bad or bend_binary() is None:
        return Result(False, bad or "bend is not installed") if replay else None
    files = {"CLAIM.bend": stated.text, "GLUE.bend": proof}
    for name in _ROW_LIBRARIES:
        with open(os.path.join(HERE, "bend", name)) as f:
            files[name] = f.read()
    with tempfile.TemporaryDirectory(prefix="lemma-") as tmp:
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        try:
            ok, text = _bend(tmp, "GLUE.bend", timeout)
        except subprocess.TimeoutExpired:
            return Result(False, "bend timed out") if replay else None
        except OSError as e:
            return Result(False, f"could not run Bend: {e}") if replay else None
    if not ok:
        return Result(False, "bend rejected the derivation of the claim", [stated.law], output=text) if replay else None
    del files["GLUE.bend"]
    return Result(True, "row-loop induction", [stated.law], output=text, certificate=proof, claim=stated.text,
                  auxiliary_files=files)


def _bend(tmp, entry, timeout):
    r = subprocess.run([bend_binary(), entry, "--check-only"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    text = (r.stdout + r.stderr).strip()
    return r.returncode == 0 and "ALL PROOFS CHECK" in r.stdout and "SOME PROOFS FAIL" not in text, text


_STUB = "import Base\nimport ./LAWS.bend as L\n"


def _checked(l: Laws, proof: str, lemmas, timeout, pair=None, cuts=False, source=None) -> Result:
    """Accept only on Bend's word.

    With `pair`, the two programs: Bend must derive their claim (`claim`) from
    the proof. The laws `l` are then only stepping stones, and the reasoning
    that picked them (verbatim equations, cut points, dead code) is checked,
    not trusted. Without `pair`, Bend checks the laws alone and the caller
    answers for what they mean.
    """
    stated = _claim(*pair, source=source) if pair else None
    if l.names:
        if not proof.strip():
            return Result(False, f"no PROOF.bend ({len(l.names)} laws to prove)", l.names, l.identical)
        bad = screen(proof)
        if bad:
            return Result(False, bad, l.names, l.identical)
        defined = set(re.findall(r"^def L\.(\w+)\(", proof, re.M))
        missing = [n for n in l.names if n not in defined]
        if missing:
            return Result(False, f"no proof of {', '.join(missing)}", l.names, l.identical)
    elif not pair:
        return Result(False, "nothing to check", [], l.identical)
    files = {"LAWS.bend": l.text, "PROOF.bend": proof if l.names else _STUB}
    entry = "PROOF.bend"
    if pair:
        from . import glue
        files["CLAIM.bend"] = stated.text
        derivation = glue.flat(*pair, l, stated, cuts=cuts)
        if source is not None:
            from . import python_claim
            backend = python_claim.backend(source)
            derivation = backend.GLUE_IMPORTS + derivation + backend.compose(stated, source)
        files["GLUE.bend"] = derivation
        entry = "GLUE.bend"
    if bend_binary() is None:
        return Result(False, "bend is not installed", l.names, l.identical)
    with tempfile.TemporaryDirectory(prefix="lemma-") as tmp:
        libraries = ["Prelude.bend", "Kernel.bend"]
        if source is not None:
            # check() also serves direct callers that have not passed through check_frontend().
            spec, cand = pair
            emitter = _Emitter(spec, cand)
            source, spec = backend.raw_source(source, spec, emitter.sid)
            bodies = _Reifier(emitter, spec, 0).defs()
            try:
                checked = _source_verdict(source, spec, bodies, emitter.sid, timeout)
            except subprocess.TimeoutExpired:
                return Result(False, "bend timed out")
            except OSError as e:
                return Result(False, f"could not check frontend: {e}")
            if not checked.ok:
                return checked
            files.update(checked.auxiliary_files)
            files.update(_flat_source_files(backend, source, spec, bodies, emitter.sid))
        if lemmas is None:
            libraries.append("Lemmas.bend")
        else:
            files["Lemmas.bend"] = lemmas
        for name in libraries:
            files[name] = (Path(HERE) / "bend" / name).read_text()
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        try:
            # --check-only: check the file and its imports, run nothing
            ok, text = _bend(tmp, entry, timeout)
            if not ok and pair and l.names:
                # Say which half failed: the proof of the laws, or the step from the laws to the claim.
                proved, detail = _bend(tmp, "PROOF.bend", timeout)
                if not proved:
                    return Result(False, "bend rejected the proof", l.names, l.identical, detail, obligations=l)
        except subprocess.TimeoutExpired:
            return Result(False, "bend timed out", l.names, l.identical)
        except OSError as e:
            return Result(False, f"could not run Bend: {e}", l.names, l.identical)
    if not ok:
        reason = "bend rejected the derivation of the claim" if pair else "bend rejected the proof"
        return Result(False, reason, l.names, l.identical, text, obligations=l)
    reason = "ALL PROOFS CHECK" if l.names else "every output is the spec's equation verbatim"
    return Result(True, reason, l.names, l.identical, text, obligations=l, claim=stated.text if pair else None,
                  auxiliary_files=files if source is not None else {})
