"""Test grad.py against a proof: Bend derives that one pass's gradients are the derivative.

The gradient rules are proved once, for every expression, in bend/Grad.bend
(`reverse` for the rules of `grad.adjoints`, `scatter` for the rule of
`grad._contribution`). Those theorems are about the rules as written in Bend.
This module is the other half, used by the test suite only: it takes the
gradients the Python in grad.py actually produced for a loss and has Bend
derive that they are the derivative. Nothing here runs when a model runs.

The statement, for one backward pass. Give every parameter p a direction
d_p, a tensor of p's shape that may hold anything. Then

    the derivative of the loss along the directions
        ==  the sum over parameters p and elements a of  grad_p[a] * d_p[a]

The left side is computed by the forward rules (`gradcheck._tangent`): the
derivative of a sum is the sum of the derivatives, of a product a'b + ab', of
f(x) it is f'(x) x', with f' from the table there. The right side reads the
gradients `grad.py` produced. Both sides are tensor programs over the same
inputs, so the statement is an ordinary flat claim (`prove.claim`): the two
scalars have the same `Kernel.value` for every value of every input, the
directions included. Since the directions are arbitrary, this fixes every
element of every gradient.

The left side is the definition of the derivative, so what an accept means
rests on `pair` and `gradcheck._tangent` being that definition, as it does on
everything a flat claim rests on (`prove`). One kind of model fact is stated
by these claims only: `below_c_n`, that the literal index c is inside an axis
of literal size n, for the reads the two programs make at a constant index
(`prove._claim` checks it before stating it).

`_Derivation` writes the proof by replaying the reverse rules one definition
at a time, from a record `grad.backward` keeps for it (`Trace`). It gives up,
and the test fails, on a tensor between a parameter and the loss that is read
at a computed index (`flatten`, `rearrange`, a slice with a range), on a
random tensor computed from other tensors, and on a maximum.

`conformance` is the second test: on sample expressions, what `grad.adjoints`
and `gradcheck._tangent` return is, by computation alone, what `back` and
`tangent` of Grad.bend give.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass

from . import algebra, core, gradcheck, prove
from .core import (Add, Const, Def, Expr, Fn, IBin, IConst, IRead, IVar, Input, Mul, Neg, ONE, Program, Read,
                   Select, Sum, ZERO)
from .prove import Unsupported


# --------------------------------------------------------------------------
# The statement (trusted)
# --------------------------------------------------------------------------

def _has_rand(e) -> bool:
    if isinstance(e, core.Rand):
        return True
    return any(_has_rand(y) for f in ("a", "b", "body", "init")
               if isinstance(y := getattr(e, f, None), Expr))


def pairing(grad_name: str, vars, shape, direction: str) -> Expr:
    """sum over every element a of  grad[a] * direction[a]."""
    idx = tuple(IVar(v) for v in vars)
    body: Expr = Mul(Read(grad_name, idx), Read(direction, idx))
    for v, n in reversed(list(zip(vars, shape, strict=True))):
        body = Sum(v, n, body)
    return body


def pair(root, cells, updates) -> tuple[Program, Program] | None:
    """The two programs whose outputs the claim equates, or None when the loss
    does not depend on any parameter and no gradient was produced.

    spec: the loss's definitions, then for each one that depends on a parameter
    its derivative by the forward rules, reading the direction `d_<p>` wherever
    a parameter p is read. Output: the derivative of the loss.
    candidate: the definitions of the produced gradients, then the sum over
    parameters of gradient times direction. Output: that sum.
    """
    inputs: dict[str, Input] = {}
    forward: list[Def] = []
    tangents: list[Def] = []
    active: dict[str, bool] = {}

    def leaf(v):
        if v.kind not in ("real", "index"):
            raise Unsupported(f"a tensor of kind {v.kind!r} cannot be stated in the claim")
        inputs[v.name] = Input(v.name, v.shape, v.kind)

    def visit(v) -> bool:
        if v.name in active:
            return active[v.name]
        active[v.name] = False
        if v.name in cells:                         # a parameter: the independent variable
            leaf(v)
            inputs["d_" + v.name] = Input("d_" + v.name, v.shape)
            active[v.name] = True
        elif v.body is None:
            leaf(v)
        elif _has_rand(v.body):
            if v.parents:
                raise Unsupported("a random tensor computed from other tensors cannot be stated in the claim")
            leaf(v)                                 # any values at all: the claim holds for each
        else:
            if v.kind != "real":
                raise Unsupported("a computed index tensor cannot be stated in the claim")
            reads = {name for name, parent in v.parents.items() if visit(parent)}
            forward.append(v.as_def())
            if reads and not v.stop_gradient:
                try:
                    body = gradcheck._tangent(v.body, reads)
                except (TypeError, ValueError) as e:
                    raise Unsupported(f"no forward rule: {e}") from e
                tangents.append(Def("d_" + v.name, v.vars, v.shape, body))
                active[v.name] = True
        return active[v.name]

    depends = visit(root)
    if not depends and not updates:
        return None
    seen = set(active)
    defined = {d.name for d in forward}
    backward: list[Def] = []
    needed: set[str] = set()                        # the loss's definitions the gradients read

    def gather(v):
        if v.name in seen:
            if v.name in defined:
                needed.add(v.name)
            return
        seen.add(v.name)
        if v.name in cells or v.body is None:
            leaf(v)
            return
        if v.kind != "real" or _has_rand(v.body):
            raise Unsupported("a gradient reads a tensor that cannot be stated in the claim")
        for parent in v.parents.values():
            gather(parent)
        backward.append(v.as_def())

    total: Expr = ZERO
    for name, g in updates.items():
        p = cells[name]._v
        if name not in inputs:
            leaf(p)
            seen.add(name)
        if "d_" + name not in inputs:
            inputs["d_" + name] = Input("d_" + name, p.shape)
        if g.shape != p.shape or g.kind != "real":
            raise Unsupported(f"a gradient of shape {list(g.shape)} for a parameter of shape {list(p.shape)}")
        gather(g)
        vars = g.vars if g.vars is not None else tuple(f"q{k}" for k in range(len(g.shape)))
        total = core.add(total, pairing(g.name, vars, p.shape, "d_" + name))

    by_name = {d.name: d for d in forward}
    stack = list(needed)
    while stack:                                    # and what those read in turn
        for name in core.reads_of(by_name[stack.pop()].body):
            if name in by_name and name not in needed:
                needed.add(name)
                stack.append(name)
    derivative = Read("d_" + root.name, ()) if depends else ZERO
    spec_defs = forward + tangents + [Def("ret", (), (), derivative)]
    cand_defs = [d for d in forward if d.name in needed] + backward + [Def("ret", (), (), total)]
    from .compiler import _bounds
    declared = _bounds(list(inputs.values()), spec_defs + backward)
    return Program(declared, spec_defs, ["ret"]), Program(list(declared), cand_defs, ["ret"])


def constant_reads(spec: Program, cand: Program) -> set[tuple[int, int]]:
    """(c, n) for every read either program makes at a literal index c > 0 of an axis of
    size n. The claim states c < n for each (`prove._claim` checks it first): a read at a
    constant index scatters its gradient to that one element, which must exist."""
    shape = {i.name: i.shape for i in spec.inputs}
    found: set[tuple[int, int]] = set()

    def note(read):
        for e, n in zip(read.idx, shape.get(read.tensor, ())):
            if isinstance(e, IConst) and e.value > 0:
                found.add((e.value, n))
        return read

    for program in (spec, cand):
        for d in program.defs:
            core.map_reads(d.body, note, lambda r: r)
            shape[d.name] = d.shape
    return found


# --------------------------------------------------------------------------
# The derivation (not trusted)
# --------------------------------------------------------------------------

@dataclass
class Trace:
    """What `grad.backward` did, for the proof writer to replay."""
    steps: list           # (value, renamed vars, renamed body, upstream gradient or None, [(read, adj, binders, contribution)])
    totals: dict          # tensor -> (the contributions added up, their sum)

    def __init__(self):
        self.steps, self.totals = [], {}


@dataclass(frozen=True, slots=True)
class _Box(Expr):
    """An expression the ring tactic must treat as one atom."""
    x: Expr


@dataclass(frozen=True, slots=True)
class _Hole(Expr):
    pass


@dataclass(frozen=True, slots=True)
class _Var(Expr):
    """A scalar parameter of a lemma, standing for an atom of a ring identity."""
    name: str


_HOLE = _Hole()
_RING = "~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib"
_LEFT = "~(+x => Lem.zero_add(~R, ~add, ~(c(0n)), ~add_comm, ~add_zero, x))"


def _box(x: Expr) -> Expr:
    """`x` as an atom, leaving visible what the smart constructors look at."""
    if x in (ZERO, ONE):
        return x
    if isinstance(x, Neg):
        return Neg(_box(x.a))
    return _Box(x)


def _lst(items) -> Expr:
    out: Expr = ZERO
    for k, x in enumerate(items):
        out = x if k == 0 else Add(out, x)
    return out


def _nest(order, body: Expr) -> Expr:
    for v, n in reversed(list(order)):
        body = Sum(v, n, body)
    return body


def _free_i(e, bound, out):
    if isinstance(e, IVar):
        if e.name not in bound:
            out.add(e.name)
    elif isinstance(e, IBin):
        _free_i(e.a, bound, out), _free_i(e.b, bound, out)
    elif isinstance(e, IRead):
        for x in e.idx:
            _free_i(x, bound, out)


def _free(x, bound=frozenset(), out=None) -> set:
    out = set() if out is None else out
    if isinstance(x, _Box):
        _free(x.x, bound, out)
    elif isinstance(x, Read):
        for i in x.idx:
            _free_i(i, bound, out)
    elif isinstance(x, (Add, Mul)):
        _free(x.a, bound, out), _free(x.b, bound, out)
    elif isinstance(x, (Neg, Fn)):
        _free(x.a, bound, out)
    elif isinstance(x, core.Reduction):
        _free(x.init, bound, out), _free(x.body, bound | {x.var}, out)
    elif isinstance(x, Select):
        _free_i(x.i, bound, out), _free_i(x.j, bound, out)
        _free(x.a, bound, out), _free(x.b, bound, out)
    return out


class _Reader(prove._Emitter):
    """Render an expression with every tensor as an opaque name: the spec's
    copy of a definition where it has one, the candidate's otherwise."""

    def __init__(self, spec, cand, claim):
        super().__init__(spec, cand)
        self.place = claim.place
        self.texts: dict = {}

    def read(self, name, idx, side):
        s, c = self.place["S"], self.place["C"]
        if side == "C" and name in c:
            return f"d({c[name]}n, [{', '.join(idx)}])"
        if name in s:
            return f"d({s[name]}n, [{', '.join(idx)}])"
        if name in c:
            return f"d({c[name]}n, [{', '.join(idx)}])"
        return f"t({self.tid[name]}n, [{', '.join(idx)}])"

    def e(self, x, side):
        if isinstance(x, _Box):
            return self.e(x.x, side)
        if isinstance(x, _Hole):
            return "u"
        if isinstance(x, _Var):
            return x.name
        key = (x, side)
        text = self.texts.get(key)
        if text is None:
            text = self.texts[key] = super().e(x, side)
        return text


class _Chain:
    """a == b == c == ...: one proof of the first equals the last."""

    def __init__(self, w, start):
        self.w, self.start, self.cur, self.proof = w, start, start, None

    def to(self, nxt, p):
        w = self.w
        if p is not None:
            if self.proof is None:
                self.proof = p
            else:
                self.proof = f"Equal.trans(R, {w.r(self.start)}, {w.r(self.cur)}, {w.r(nxt)}, {self.proof}, {p})"
                if len(self.proof) > 3000:
                    self.proof = w.lemma(self.start, nxt, self.proof)
        self.cur = nxt
        return self

    def within(self, context, a, b, p):
        """Rewrite `a` to `b` inside the current term, which is context(a)."""
        return self.to(context(b), self.w.cong(context, a, b, p))


class _Derivation:
    def __init__(self, spec, cand, claim, trace, root, cells, updates):
        self.spec, self.cand, self.claim = spec, cand, claim
        self.trace, self.root, self.cells, self.updates = trace, root, cells, updates
        self.em = _Reader(spec, cand, claim)
        self.sdefs = {d.name: d for d in spec.defs}
        self.cdefs = {d.name: d for d in cand.defs}
        self.active = ({n[2:] for n in self.sdefs if n.startswith("d_")} |
                       {i.name[2:] for i in spec.inputs if i.name.startswith("d_")})
        hyps = "".join(f", ~{a}: {ty}" for a, ty in claim.hyps)
        self.hyps = {a for a, _ in claim.hyps}
        self.decl = (f"{prove.PRE_DECL}{hyps}, ~d: {prove.FAMILY}, "
                     f"~eqs: @+k: Nat -> K.Holds({prove.PRE_ARGS}, ~d, C.system(), k, 0n)")
        self.args = prove.PRE_ARGS + "".join(f", ~{a}" for a, _ in claim.hyps) + ", ~d, ~eqs"
        self.out: list[str] = []
        self.agreed: dict[str, str] = {}
        self.unfolded: dict[str, str] = {}
        self.zero: dict[str, str] = {}      # tensors whose derivative is zero -> the lemma that says so

    # -- terms ---------------------------------------------------------------------------

    def r(self, x, side="M") -> str:
        return self.em.e(x, side)

    def size(self, n: int) -> str:
        return self.em.i(IConst(n))

    def lemma(self, lhs, rhs, body, side=("M", "M")) -> str:
        """State `lhs == rhs` as its own definition and return the call that proves it."""
        vars = sorted(_free(lhs) | _free(rhs))
        name = f"step{len(self.out)}"
        binders = "".join(f", +{v}: Nat" for v in vars)
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{self.r(lhs, side[0])} == {self.r(rhs, side[1])} : R}}:\n"
                        f"  {body}\n")
        return f"{name}({', '.join([self.args] + vars)})"

    def trans(self, a, b, c, p, q):
        if p is None:
            return q
        if q is None:
            return p
        return f"Equal.trans(R, {self.r(a)}, {self.r(b)}, {self.r(c)}, {p}, {q})"

    def sym(self, a, b, p):
        """From a proof of a == b, one of b == a."""
        return None if p is None else f"Equal.sym(R, {self.r(a)}, {self.r(b)}, {p})"

    def cong(self, context, a, b, p):
        if p is None:
            return None
        return f"Equal.cong(R, R, u => {self.r(context(_HOLE))}, {self.r(a)}, {self.r(b)}, {p})"

    def ring(self, lhs, rhs):
        """Equal by the commutative ring laws, the boxed subterms being atoms."""
        if self.r(lhs) == self.r(rhs):
            return None
        # Proved once over scalar parameters and then applied to the atoms, so that the
        # size of the atoms does not multiply the length of the proof.
        atoms: dict[Expr, _Var] = {}

        def abstract(x):
            if isinstance(x, _Box):
                x = x.x
            elif x in (ZERO, ONE):
                return x
            elif isinstance(x, (Add, Mul)):
                return type(x)(abstract(x.a), abstract(x.b))
            elif isinstance(x, Neg):
                return Neg(abstract(x.a))
            if x not in atoms:
                atoms[x] = _Var(f"x{len(atoms)}")
            return atoms[x]

        left, right = abstract(lhs), abstract(rhs)
        body = algebra.proof(left, right, self.r)
        if body is None:
            raise Unsupported("a ring identity of the derivation was not found")
        name = f"ring{len(self.out)}"
        binders = "".join(f", +{v.name}: R" for v in atoms.values())
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{self.r(left)} == {self.r(right)} : R}}:\n  {body}\n")
        return f"{name}({', '.join([self.args] + [self.r(x) for x in atoms])})"

    def sum_cong(self, var, n, f, g, p):
        """Sum(var, f) == Sum(var, g) from f == g."""
        if p is None:
            return None
        return (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{var} => {self.r(f)}), ~(+{var} => {self.r(g)}), "
                f"~(+{var} => {p}), {self.size(n)})")

    def under(self, order, f, g, p):
        """nest(order, f) == nest(order, g) from f == g."""
        for v, n in reversed(list(order)):
            if p is None:
                return None
            if len(p) > 3000:
                p = self.lemma(f, g, p)
            p = self.sum_cong(v, n, f, g, p)
            f, g = Sum(v, n, f), Sum(v, n, g)
        return p

    def each(self, before, after, proofs):
        """lst(before) == lst(after), item by item."""
        ch = _Chain(self, _lst(before))
        cur = list(before)
        for k, (b, a, p) in enumerate(zip(before, after, proofs, strict=True)):
            def context(u, k=k, cur=tuple(cur)):
                return _lst(cur[:k] + (u,) + cur[k + 1:])
            ch.within(context, b, a, p)
            cur[k] = a
        return ch.proof

    def join(self, ch, left, right):
        """The chain stands at lst(left) + lst(right); bring it to lst(left + right)."""
        both = left + right
        boxed = lambda xs: _lst([_Box(x) for x in xs])
        ch.to(_lst(both), self.ring(Add(boxed(left), boxed(right)), boxed(both)))
        return both

    def sum_list(self, var, n, items):
        """Sum(var, lst(items)) == lst([Sum(var, x)]): the sum of a list, term by term."""
        outs = [Sum(var, n, x) for x in items]
        if not items:
            return outs, f"Lem.sum_zero(~R, ~add, ~(c(0n)), ~add_zero, {self.size(n)})"
        if len(items) == 1:
            return outs, None
        head, last = items[:-1], items[-1]
        split = (f"Lem.sum_add(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
                 f"~(+{var} => {self.r(_lst(head))}), ~(+{var} => {self.r(last)}), {self.size(n)})")
        _, rest = self.sum_list(var, n, head)
        ch = _Chain(self, Sum(var, n, _lst(items)))
        ch.to(Add(Sum(var, n, _lst(head)), outs[-1]), split)
        ch.within(lambda u: Add(u, outs[-1]), Sum(var, n, _lst(head)), _lst(outs[:-1]), rest)
        return outs, ch.proof

    def nest_list(self, order, items):
        """nest(order, lst(items)) == lst([nest(order, x)])."""
        order = list(order)
        ch = _Chain(self, _nest(order, _lst(items)))
        for k in reversed(range(len(order))):
            v, n = order[k]
            outs, p = self.sum_list(v, n, items)
            ch.to(_nest(order[:k], _lst(outs)), self.under(order[:k], Sum(v, n, _lst(items)), _lst(outs), p))
            items = outs
        return items, ch.proof

    def swap(self, order, pos, body):
        """Exchange the sums at pos and pos + 1 of nest(order, body)."""
        (i, ni), (j, nj) = order[pos], order[pos + 1]
        rest = _nest(order[pos + 2:], body)
        p = (f"Lem.sum_swap(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
             f"~(+{i} => +{j} => {self.r(rest)}), {self.size(ni)}, {self.size(nj)})")
        return self.under(order[:pos], Sum(i, ni, Sum(j, nj, rest)), Sum(j, nj, Sum(i, ni, rest)), p)

    def reorder(self, ch, order, target, body):
        """The chain stands at nest(order, body); bring it to nest(target, body)."""
        order = list(order)
        for k, want in enumerate(target):
            at = order.index(want)
            while at > k:
                p = self.swap(order, at - 1, body)
                order[at - 1], order[at] = order[at], order[at - 1]
                ch.to(_nest(order, body), p)
                at -= 1
        return order

    # -- the two copies of the loss's definitions ----------------------------------------

    def switch(self, x, a, b, leaf):
        """x read as `a` equals x read as `b`; leaf(read) proves it for one tensor read."""
        em = self.em
        if isinstance(x, Read):
            return leaf(x)
        if isinstance(x, (Neg, Fn)):
            p = self.switch(x.a, a, b, leaf)
            if p is None:
                return None
            return f"Equal.cong(R, R, u => {em.operation(x, 'u')}, {em.e(x.a, a)}, {em.e(x.a, b)}, {p})"
        if isinstance(x, (Add, Mul, Select)):
            pa, pb = self.switch(x.a, a, b, leaf), self.switch(x.b, a, b, leaf)
            xa, ya, xb, yb = em.e(x.a, a), em.e(x.a, b), em.e(x.b, a), em.e(x.b, b)
            first = f"Equal.cong(R, R, u => {em.operation(x, 'u', xb)}, {xa}, {ya}, {pa})"
            second = f"Equal.cong(R, R, u => {em.operation(x, ya, 'u')}, {xb}, {yb}, {pb})"
            if pa is None or pb is None:
                return None if pa is pb else first if pb is None else second
            return (f"Equal.trans(R, {em.operation(x, xa, xb)}, {em.operation(x, ya, xb)}, "
                    f"{em.operation(x, ya, yb)}, {first}, {second})")
        if isinstance(x, core.Reduction):
            pi, pb = self.switch(x.init, a, b, leaf), self.switch(x.body, a, b, leaf)
            if pi is None and pb is None:
                return None
            return (f"K.sum_ext(~R, ~{em.combine(x)}, ~({em.e(x.init, a)}), ~({em.e(x.init, b)}), "
                    f"~(+{x.var} => {em.e(x.body, a)}), ~(+{x.var} => {em.e(x.body, b)}), "
                    f"~({pi or '{==}'}), ~(+{x.var} => {pb or '{==}'}), {em.i(IConst(x.size))})")
        return None

    def equation(self, side, name, idx) -> str:
        return f"eqs({self.claim.place[side][name]}n)([{', '.join(idx)}])"

    def call(self, lemma, read) -> str:
        return f"{lemma}({', '.join([self.args] + [self.em.i(i) for i in read.idx])})"

    def agree(self, d: Def):
        """The spec's copy of a definition equals the candidate's copy of it."""
        def leaf(read):
            return self.call(self.agreed[read.tensor], read) if read.tensor in self.agreed else None

        vars = list(d.vars)
        here = Read(d.name, tuple(IVar(v) for v in vars))
        lhs, rhs = self.r(here, "M"), self.r(here, "C")
        a, b = self.r(d.body, "M"), self.r(d.body, "C")
        back = f"Equal.sym(R, {rhs}, {b}, {self.equation('C', d.name, vars)})"
        p = self.switch(d.body, "M", "C", leaf)
        rest = back if p is None else f"Equal.trans(R, {a}, {b}, {rhs}, {p}, {back})"
        body = f"Equal.trans(R, {lhs}, {a}, {rhs}, {self.equation('S', d.name, vars)}, {rest})"
        name = f"agree{len(self.agreed)}"
        binders = "".join(f", +{v}: Nat" for v in vars)
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{lhs} == {rhs} : R}}:\n  {body}\n")
        self.agreed[d.name] = name

    def unfold(self, d: Def):
        """A candidate tensor equals its definition, the loss's tensors read as the spec's copies."""
        def leaf(read):
            if read.tensor not in self.agreed:
                return None
            idx = [self.em.i(i) for i in read.idx]
            mine, theirs = self.em.read(read.tensor, idx, "C"), self.em.read(read.tensor, idx, "M")
            return f"Equal.sym(R, {theirs}, {mine}, {self.call(self.agreed[read.tensor], read)})"

        vars = list(d.vars)
        here = self.r(Read(d.name, tuple(IVar(v) for v in vars)), "C")
        a, b = self.r(d.body, "C"), self.r(d.body, "M")
        eq, p = self.equation("C", d.name, vars), self.switch(d.body, "C", "M", leaf)
        body = eq if p is None else f"Equal.trans(R, {here}, {a}, {b}, {eq}, {p})"
        name = f"unfold{len(self.unfolded)}"
        binders = "".join(f", +{v}: Nat" for v in vars)
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{here} == {b} : R}}:\n  {body}\n")
        self.unfolded[d.name] = name

    def unfolding(self, name, idx) -> str:
        """The proof that candidate tensor `name` at `idx` equals its definition there."""
        return f"{self.unfolded[name]}({', '.join([self.args] + [self.em.i(i) for i in idx])})"

    # -- one expression: the seed times its derivative, as a list of pushed seeds ----------

    def tangent(self, e):
        return gradcheck._tangent(e, self.active)

    def push(self, e, s):
        """The reads `grad.adjoints(e, s)` finds, each as  adjoint * derivative of the read
        under the sums around it, and a proof that  s * derivative(e)  is their sum."""
        from . import grad

        T = self.tangent(e)
        ch = _Chain(self, Mul(s, T))
        bs = _box(s)
        if isinstance(e, Read) and e.tensor in self.active:
            return [Mul(s, Read("d_" + e.tensor, e.idx))], None
        if isinstance(e, (Const, Read)):
            return [], self.ring(Mul(bs, ZERO), ZERO)
        if isinstance(e, Add):
            ta, tb = self.tangent(e.a), self.tangent(e.b)
            (la, pa), (lb, pb) = self.push(e.a, s), self.push(e.b, s)
            ch.to(Add(Mul(s, ta), Mul(s, tb)),
                  self.ring(Mul(bs, core.add(_box(ta), _box(tb))), Add(Mul(bs, _box(ta)), Mul(bs, _box(tb)))))
            ch.within(lambda u: Add(u, Mul(s, tb)), Mul(s, ta), _lst(la), pa)
            ch.within(lambda u: Add(_lst(la), u), Mul(s, tb), _lst(lb), pb)
            return self.join(ch, la, lb), ch.proof
        if isinstance(e, Mul):
            ta, tb = self.tangent(e.a), self.tangent(e.b)
            sa, sb = core.mul(s, e.b), core.mul(s, e.a)
            (la, pa), (lb, pb) = self.push(e.a, sa), self.push(e.b, sb)
            a, b = _box(e.a), _box(e.b)
            ch.to(Add(Mul(sa, ta), Mul(sb, tb)),
                  self.ring(Mul(bs, core.add(core.mul(_box(ta), b), core.mul(a, _box(tb)))),
                            Add(Mul(core.mul(bs, b), _box(ta)), Mul(core.mul(bs, a), _box(tb)))))
            ch.within(lambda u: Add(u, Mul(sb, tb)), Mul(sa, ta), _lst(la), pa)
            ch.within(lambda u: Add(_lst(la), u), Mul(sb, tb), _lst(lb), pb)
            return self.join(ch, la, lb), ch.proof
        if isinstance(e, Neg):
            ta, sn = self.tangent(e.a), core.neg(s)
            items, p = self.push(e.a, sn)
            ch.to(Mul(sn, ta), self.ring(Mul(bs, core.neg(_box(ta))), Mul(core.neg(bs), _box(ta))))
            return items, ch.to(_lst(items), p).proof
        if isinstance(e, Fn):
            ta, slope = self.tangent(e.a), grad._dfn(e.name, e.a)
            sf = core.mul(s, slope)
            items, p = self.push(e.a, sf)
            ch.to(Mul(sf, ta), self.ring(Mul(bs, core.mul(_box(slope), _box(ta))),
                                        Mul(core.mul(bs, _box(slope)), _box(ta))))
            return items, ch.to(_lst(items), p).proof
        if type(e) is Sum:
            ti, tb = self.tangent(e.init), self.tangent(e.body)
            (li, pi), (lb, pb) = self.push(e.init, s), self.push(e.body, s)
            n = self.size(e.size)
            scaled = Sum(e.var, e.size, Mul(s, tb))
            ch.to(Add(Mul(s, ti), scaled),
                  f"GL.scal_sum_init(~R, ~add, ~mul, ~(c(0n)), ~add_assoc, ~add_zero, ~distrib, "
                  f"~({self.r(s)}), ~({self.r(ti)}), ~(+{e.var} => {self.r(tb)}), {n})")
            ch.within(lambda u: Add(u, scaled), Mul(s, ti), _lst(li), pi)
            listed = Sum(e.var, e.size, _lst(lb))
            ch.within(lambda u: Add(_lst(li), u), scaled, listed, self.sum_cong(e.var, e.size, Mul(s, tb), _lst(lb), pb))
            outs, p = self.sum_list(e.var, e.size, lb)
            ch.within(lambda u: Add(_lst(li), u), listed, _lst(outs), p)
            return self.join(ch, li, outs), ch.proof
        if isinstance(e, Select):
            ta, tb = self.tangent(e.a), self.tangent(e.b)
            sa, sb = Select(e.i, e.j, s, ZERO), Select(e.i, e.j, ZERO, s)
            (la, pa), (lb, pb) = self.push(e.a, sa), self.push(e.b, sb)
            ch.to(Add(Mul(sa, ta), Mul(sb, tb)),
                  f"GL.sel_split(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, ~add_neg, "
                  f"~distrib, ~mul_comm, {self.r(s)}, {self.r(ta)}, {self.r(tb)}, "
                  f"Nat.is_eq({self.em.i(e.i)}, {self.em.i(e.j)}))")
            ch.within(lambda u: Add(u, Mul(sb, tb)), Mul(sa, ta), _lst(la), pa)
            ch.within(lambda u: Add(_lst(la), u), Mul(sb, tb), _lst(lb), pb)
            return self.join(ch, la, lb), ch.proof
        raise Unsupported(f"no reverse rule for {type(e).__name__}")

    # -- one read: its contribution tensor, paired with the read tensor's derivative --------

    def below(self, e, n: int) -> str:
        """A proof that index `e` is less than `n`."""
        if isinstance(e, IRead):
            declared = self.spec.input(e.tensor)
            if declared is not None and declared.bound == n and f"lt_{e.tensor}" in self.hyps:
                idx = [self.em.i(x) for x in e.idx] + ["0n"] * (2 - len(e.idx))
                return f"lt_{e.tensor}({', '.join(idx)})"
        if e == IConst(0) and n > 0:
            k = self.em.sid[n]
            return f"GL.zero_lt(~(n({k}n)), ~(np({k}n)), ~(n_succ({k}n)))"
        if isinstance(e, IConst) and f"below_{e.value}_{n}" in self.hyps:
            return f"below_{e.value}_{n}"
        raise Unsupported(f"the read at index {core.pi(e)} of an axis of size {n} needs an in-bounds fact "
                          "the model does not state yet")

    def paired(self, c, target) -> Expr:
        return pairing(c.name, c.vars, c.shape, "d_" + target)

    def contribution(self, order, upstream, read, adj, c):
        """pairing(c) == nest(order, weight * derivative of the read), where `order` is the
        definition's own variables and then the sums around the read, and weight is the
        upstream gradient times the adjoint."""
        order = list(order)
        sizes = dict(order)
        target_shape = c.shape
        matched: dict[str, str] = {}        # loop variable -> the contribution's axis variable
        deltas = []                         # (index, axis variable, axis size)
        axes = []                           # the pairing's sums, with matched axes under the loop variable's name
        for e, am, n in zip(read.idx, c.vars, target_shape, strict=True):
            if isinstance(e, IVar) and e.name in sizes and e.name not in matched and sizes[e.name] == n:
                matched[e.name] = am
                axes.append((e.name, n))
            else:
                deltas.append((e, am, n))
                axes.append((am, n))
        weight = adj if upstream is None else core.mul(upstream, adj)
        loose = [(v, n) for v, n in order if v not in matched]

        # what grad._contribution must have written, with matched axes renamed back
        rename = {v: IVar(a) for v, a in matched.items()}
        written = core.subst(adj, rename)
        if upstream is not None:
            written = core.mul(core.subst(upstream, rename), written)
        for e, am, _ in deltas:
            written = Select(core.subst_i(e, rename), IVar(am), written, ZERO)
        if _nest(loose, written) != c.body:
            raise Unsupported("a contribution is not what the reverse rule writes")

        at = tuple(IVar(v) for v, _ in axes)            # the pairing's own element, renamed
        direction = Read("d_" + read.tensor, at)
        body = weight
        for e, am, _ in deltas:
            body = Select(e, IVar(am), body, ZERO)
        start = _nest(axes, Mul(Read(c.name, at), direction))
        ch = _Chain(self, start)

        # the contribution's own equation, under the pairing's sums
        opened = Mul(_nest(loose, body), direction)
        ch.to(_nest(axes, opened),
              self.under(axes, Mul(Read(c.name, at), direction), opened,
                         self.cong(lambda u: Mul(u, direction), Read(c.name, at), _nest(loose, body),
                                   self.unfolding(c.name, at))))

        # the derivative goes inside the contribution's sums and choices
        def inside(x, sums, picks):
            if sums:
                (v, n), rest = sums[0], sums[1:]
                moved, p = inside(x.body, rest, picks)
                first = (f"GL.sum_scal({_RING}, ~mul_comm, ~({self.r(direction)}), ~(+{v} => {self.r(x.body)}), "
                         f"{self.size(n)})")
                mid = Sum(v, n, Mul(x.body, direction))
                return Sum(v, n, moved), self.trans(Mul(x, direction), mid, Sum(v, n, moved), first,
                                                    self.sum_cong(v, n, Mul(x.body, direction), moved, p))
            if picks:
                moved, p = inside(x.a, sums, picks - 1)
                first = (f"GL.sel_mul({_RING}, ~mul_comm, {self.r(x.a)}, {self.r(direction)}, "
                         f"Nat.is_eq({self.em.i(x.i)}, {self.em.i(x.j)}))")
                mid = Select(x.i, x.j, Mul(x.a, direction), ZERO)
                after = Select(x.i, x.j, moved, ZERO)
                return after, self.trans(Mul(x, direction), mid, after, first,
                                         self.cong(lambda u: Select(x.i, x.j, u, ZERO), Mul(x.a, direction), moved, p))
            return Mul(x, direction), None

        moved, p = inside(_nest(loose, body), loose, len(deltas))
        ch.to(_nest(axes, moved), self.under(axes, opened, moved, p))

        # one-hot axes, outermost choice first: move the axis's sum innermost and collapse it
        sums = axes + loose
        inner = Mul(weight, direction)
        for k in reversed(range(len(deltas))):
            e, am, n = deltas[k]
            term = inner
            for e2, am2, _ in deltas[:k + 1]:
                term = Select(e2, IVar(am2), term, ZERO)
            at_k = sums.index((am, n))
            last = sums[:at_k] + sums[at_k + 1:] + [(am, n)]
            sums = self.reorder(ch, sums, last, term)
            picked = core.subst(term.a, {am: e})
            p = (f"GL.sum_pick(~R, ~add, ~(c(0n)), {_LEFT}, ~add_zero, ~(+{am} => {self.r(term.a)}), "
                 f"{self.em.i(e)}, {self.size(n)}, {self.below(e, n)})")
            sums = sums[:-1]
            ch.to(_nest(sums, picked), self.under(sums, Sum(am, n, term), picked, p))
            inner = core.subst(inner, {am: e})
        final = Mul(weight, Read("d_" + read.tensor, read.idx))
        if inner != final:
            raise Unsupported("a contribution does not read back as the reverse rule's term")
        self.reorder(ch, sums, order, final)
        return start, _nest(order, final), ch.proof

    # -- one definition ----------------------------------------------------------------------

    def zeros(self, order):
        """nest(order, 0) == 0."""
        order = list(order)
        ch = _Chain(self, _nest(order, ZERO))
        for k in reversed(range(len(order))):
            v, n = order[k]
            p = f"Lem.sum_zero(~R, ~add, ~(c(0n)), ~add_zero, {self.size(n)})"
            ch.to(_nest(order[:k], ZERO), self.under(order[:k], Sum(v, n, ZERO), ZERO, p))
        return ch.proof

    def vanish(self, order, weight, read):
        """nest(order, weight * derivative of the read) == 0, for a read whose derivative is zero."""
        direction = Read("d_" + read.tensor, read.idx)
        known = f"{self.zero[read.tensor]}({', '.join([self.args] + [self.em.i(i) for i in read.idx])})"
        point = _Chain(self, Mul(weight, direction))
        point.within(lambda u: Mul(weight, u), direction, ZERO, known)
        point.to(ZERO, self.ring(Mul(_box(weight), ZERO), ZERO))
        ch = _Chain(self, _nest(order, Mul(weight, direction)))
        ch.to(_nest(order, ZERO), self.under(order, Mul(weight, direction), ZERO, point.proof))
        return ch.to(ZERO, self.zeros(order)).proof

    def derivative(self, v, vars, body, found):
        """derivative(v)[vars] == the list `grad.adjoints` finds, as a chain from the left side."""
        dv = Read("d_" + v.name, tuple(IVar(x) for x in vars))
        T = self.tangent(body)
        items, p = self.push(body, ONE)
        for (read, adj, binders, _), x in zip(found, items, strict=True):
            if x != _nest(binders, Mul(adj, Read("d_" + read.tensor, read.idx))):
                raise Unsupported("the replayed reverse rule differs from the recorded one")
        point = _Chain(self, dv)
        point.to(T, self.equation("S", "d_" + v.name, list(vars)))
        point.to(Mul(ONE, T), self.sym(Mul(ONE, T), T,
                                       f"Lem.zero_add(~R, ~mul, ~(c(1n)), ~mul_comm, ~mul_one, {self.r(T)})"))
        point.to(_lst(items), p)
        return dv, items, point

    def still(self, v, vars, body, found):
        """A definition all of whose reads have zero derivative: its own derivative is zero."""
        dv, items, point = self.derivative(v, vars, body, found)
        proofs = [self.vanish(list(binders), adj, read) for read, adj, binders, _ in found]
        nothing = [ZERO] * len(items)
        point.to(_lst(nothing), self.each(items, nothing, proofs))
        point.to(ZERO, self.ring(_lst(nothing), ZERO))
        name = f"still{len(self.zero)}"
        binders = "".join(f", +{x}: Nat" for x in vars)
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{self.r(dv)} == c(0n) : R}}:\n"
                        f"  {point.proof or '{==}'}\n")
        self.zero[v.name] = name

    def step(self, v, vars, body, gout, found):
        """sum over v's elements of  upstream * derivative(v)
               == the sum of the pairings of the contributions v makes,
        leaving out the reads whose derivative is zero."""
        order = list(zip(vars, v.shape, strict=True))
        idx = tuple(IVar(x) for x in vars)
        dv, items, point = self.derivative(v, vars, body, found)
        if gout is None:
            start, weighted, whole = dv, items, point
        else:
            G = Read(gout.name, idx)
            start = Mul(G, dv)
            whole = _Chain(self, start)
            whole.within(lambda u: Mul(G, u), dv, _lst(items), point.proof)
            spread = [Mul(G, x) for x in items]
            whole.to(_lst(spread), self.ring(Mul(_Box(G), _lst([_Box(x) for x in items])),
                                             _lst([Mul(_Box(G), _Box(x)) for x in items])))
            weighted, proofs = [], []
            for (read, adj, binders, _), x in zip(found, items):
                y, q = self.scale(G, adj, Read("d_" + read.tensor, read.idx), list(binders))
                weighted.append(y), proofs.append(q)
            whole.to(_lst(weighted), self.each(spread, weighted, proofs))
        ch = _Chain(self, _nest(order, start))
        ch.to(_nest(order, _lst(weighted)), self.under(order, start, _lst(weighted), whole.proof))
        split, p = self.nest_list(order, weighted)
        ch.to(_lst(split), p)
        reached, pairs, proofs = [], [], []
        for (read, adj, binders, c), z in zip(found, split):
            upstream = None if gout is None else Read(gout.name, idx)
            everything = order + list(binders)
            if read.tensor in self.zero:
                weight = adj if upstream is None else core.mul(upstream, adj)
                reached.append(ZERO)
                proofs.append(self.vanish(everything, weight, read))
                continue
            pairing_, term, q = self.contribution(everything, upstream, read, adj, c)
            if term != z:
                raise Unsupported("a contribution does not match its term")
            reached.append(self.paired(c, read.tensor))
            pairs.append((read.tensor, c, self.paired(c, read.tensor)))
            proofs.append(self.sym(pairing_, z, q))
        ch.to(_lst(reached), self.each(split, reached, proofs))
        kept = [x for _, _, x in pairs]
        ch.to(_lst(kept), self.ring(_lst([x if x == ZERO else _Box(x) for x in reached]), _lst([_Box(x) for x in kept])))
        return pairs, self.lemma(_nest(order, start), _lst(kept), ch.proof or "{==}")

    def scale(self, G, adj, direction, binders):
        """G * nest(binders, adj * direction) == nest(binders, (G * adj) * direction)."""
        if binders:
            (v, n), rest = binders[0], binders[1:]
            inner = _nest(rest, Mul(adj, direction))
            moved, p = self.scale(G, adj, direction, rest)
            first = f"GL.scal_sum({_RING}, ~({self.r(G)}), ~(+{v} => {self.r(inner)}), {self.size(n)})"
            mid = Sum(v, n, Mul(G, inner))
            return Sum(v, n, moved), self.trans(Mul(G, Sum(v, n, inner)), mid, Sum(v, n, moved), first,
                                                self.sum_cong(v, n, Mul(G, inner), moved, p))
        weight = core.mul(G, adj)
        a, g, dd = _box(adj), _Box(G), _Box(direction)
        return Mul(weight, direction), self.ring(Mul(g, Mul(a, dd)), Mul(core.mul(g, a), dd))

    def summed(self, target, parts, whole):
        """pairing(whole) == the sum of the pairings of `parts`, where whole adds them up."""
        order = list(zip(whole.vars, whole.shape, strict=True))
        idx = tuple(IVar(x) for x in whole.vars)
        direction = Read("d_" + target, idx)
        reads = [Read(c.name, idx) for c in parts]
        if _lst(reads) != whole.body:
            raise Unsupported("a total is not the sum of its contributions")
        ch = _Chain(self, Mul(Read(whole.name, idx), direction))
        ch.within(lambda u: Mul(u, direction), Read(whole.name, idx), _lst(reads), self.unfolding(whole.name, idx))
        terms = [Mul(x, direction) for x in reads]
        ch.to(_lst(terms), self.ring(Mul(_lst([_Box(x) for x in reads]), _Box(direction)),
                                     _lst([Mul(_Box(x), _Box(direction)) for x in reads])))
        start = _nest(order, Mul(Read(whole.name, idx), direction))
        top = _Chain(self, start)
        top.to(_nest(order, _lst(terms)), self.under(order, Mul(Read(whole.name, idx), direction), _lst(terms), ch.proof))
        split, p = self.nest_list(order, terms)
        top.to(_lst(split), p)
        return self.lemma(start, _lst(split), top.proof or "{==}")

    # -- the whole pass ----------------------------------------------------------------------

    def text(self) -> str:
        claim, trace, root = self.claim, self.trace, self.root
        for d in self.cand.defs:                    # a topological order
            if d.name == "ret":
                continue
            if d.name in claim.place["S"]:
                self.agree(d)
            else:
                self.unfold(d)
        self.unfold(self.cdefs["ret"])
        loss = Read("d_" + root.name, ()) if root.name in self.active else ZERO
        # A definition none of whose reads leads to a parameter has derivative zero, and the
        # reverse pass's work on it is dead: no gradient reads it. Inputs side first.
        for v, vars, body, _, found in reversed(trace.steps):
            if all(read.tensor in self.zero for read, _, _, _ in found):
                self.still(v, vars, body, found)
        ch = _Chain(self, Read("ret", ()))
        ch.to(loss, self.equation("S", "ret", []))
        gathered = self.cdefs["ret"].body

        if root.name in self.cells:                 # d p / d p = 1
            one = self.updates[root.name]
            term = Mul(Read(one.name, ()), loss)
            if one.body != ONE or gathered != term:
                raise Unsupported("the gradient of a parameter with respect to itself is not one")
            ch.to(Mul(ONE, loss), self.sym(Mul(ONE, loss), loss,
                                           f"Lem.zero_add(~R, ~mul, ~(c(1n)), ~mul_comm, ~mul_one, {self.r(loss)})"))
            ch.within(lambda u: Mul(u, loss), ONE, Read(one.name, ()),
                      self.sym(Read(one.name, ()), ONE, self.unfolding(one.name, ())))
        elif root.name in self.zero:
            ch.to(ZERO, f"{self.zero[root.name]}({self.args})")
            if gathered != ZERO:
                raise Unsupported("gradients for a loss whose derivative is zero")
        elif root.name in self.active:
            frontier: list[tuple[str, Expr]] = []   # (the tensor read, the contribution's pairing)

            def consume(target, pieces, upstream):
                """The chain's frontier loses the pairings into `target`: they are
                pairing(upstream). Returns the frontier's other terms."""
                mine = [x for t, x in frontier if t == target]
                rest = [x for t, x in frontier if t != target]
                if [self.paired(c, target) for c in pieces] != mine:
                    raise Unsupported("the contributions to a tensor are not the recorded ones")
                boxed = lambda xs: _lst([_Box(x) for x in xs])
                ch.to(Add(_lst(rest), _lst(mine)),
                      self.ring(boxed([x for _, x in frontier]), Add(boxed(rest), boxed(mine))))
                whole = self.paired(upstream, target)
                if len(pieces) > 1:
                    recorded, total = trace.totals[target]
                    if recorded != pieces or total is not upstream:
                        raise Unsupported("a total does not add up the recorded contributions")
                    ch.within(lambda u: Add(_lst(rest), u), _lst(mine), whole,
                              self.sym(whole, _lst(mine), self.summed(target, pieces, upstream)))
                elif whole != _lst(mine):
                    raise Unsupported("a tensor's gradient is not its one contribution")
                return rest, whole

            contributions: dict[str, list] = {}
            for v, vars, body, gout, found in trace.steps:
                if v.name in self.zero:
                    continue
                if v is root:
                    if gout is not None or frontier:
                        raise Unsupported("the loss is not the first definition of the reverse pass")
                    made, p = self.step(v, vars, body, None, found)
                    ch.to(_lst([x for _, _, x in made]), p)
                else:
                    rest, whole = consume(v.name, contributions.get(v.name, []), gout)
                    made, p = self.step(v, vars, body, gout, found)
                    pairs = [x for _, _, x in made]
                    ch.within(lambda u: Add(_lst(rest), u), whole, _lst(pairs), p)
                    frontier[:] = [(t, x) for t, x in frontier if t != v.name]
                    boxed = lambda xs: _lst([_Box(x) for x in xs])
                    ch.to(_lst(rest + pairs), self.ring(Add(boxed(rest), boxed(pairs)), boxed(rest + pairs)))
                for target, c, x in made:
                    frontier.append((target, x))
                    contributions.setdefault(target, []).append(c)

            # what is left reads parameters: group it by parameter, in the candidate's order
            groups, wholes = [], []
            for name, g in self.updates.items():
                pieces = contributions.get(name, [])
                groups.append([self.paired(c, name) for c in pieces])
                wholes.append(self.paired(g, name))
            if sorted(t for t, _ in frontier) != sorted(n for n, g in zip(self.updates, groups) for _ in g):
                raise Unsupported("a contribution reaches a tensor that is neither consumed nor a parameter")
            boxed = lambda xs: _lst([_Box(x) for x in xs])
            ch.to(_lst([_lst(g) for g in groups]),
                  self.ring(boxed([x for _, x in frontier]), _lst([boxed(g) for g in groups])))
            proofs = []
            for (name, g), group, whole in zip(self.updates.items(), groups, wholes):
                pieces = contributions.get(name, [])
                if len(pieces) > 1:
                    recorded, total = trace.totals[name]
                    if recorded != pieces or total is not g:
                        raise Unsupported("a total does not add up the recorded contributions")
                    proofs.append(self.sym(whole, _lst(group), self.summed(name, pieces, g)))
                else:
                    if whole != _lst(group):
                        raise Unsupported("a parameter's gradient is not its one contribution")
                    proofs.append(None)
            ch.to(_lst(wholes), self.each([_lst(g) for g in groups], wholes, proofs))
            if _lst(wholes) != gathered:
                raise Unsupported("the candidate does not pair the recorded gradients")
        elif gathered != ZERO:
            raise Unsupported("gradients for a loss that depends on no parameter")

        back = f"Equal.sym(R, {self.r(Read('ret', ()), 'C')}, {self.r(gathered)}, {self.unfolded['ret']}({self.args}))"
        lhs, rhs = self.r(Read("ret", ())), self.r(Read("ret", ()), "C")
        body = back if ch.proof is None else f"Equal.trans(R, {lhs}, {self.r(gathered)}, {rhs}, {ch.proof}, {back})"
        self.out.append(f"def whole({self.decl}) -> {{{lhs} == {rhs} : R}}:\n  {body}\n")

        head = ["# Generated by lemma. Not trusted: Bend checks that this derives CLAIM.bend.",
                "import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K",
                "import ./Lemmas.bend as Lem", "import ./GradLemmas.bend as GL", "import ./CLAIM.bend as C", ""]
        params = [a for a, _ in prove.PRE + claim.hyps]
        ground = prove.PRE_ARGS + "".join(f", ~{a}" for a, _ in claim.hyps)
        value = f"~(+j => +a => K.value({prove.PRE_ARGS}, C.system(), j, a))"
        solved = f"~(+k => K.solves({prove.PRE_ARGS}, C.system(), k))"
        (law,) = claim.names
        self.out.append(f"def C.{law}({', '.join(params)}):\n  whole({ground}, {value}, {solved})\n")
        return "\n".join(head + self.out)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------

LIBRARIES = ("Prelude.bend", "Kernel.bend", "Lemmas.bend", "GradLemmas.bend")


def check(root, cells, updates, trace, timeout: float = 600) -> prove.Result:
    """Accept only if Bend derives the claim of `pair(root, cells, updates)`."""
    try:
        programs = pair(root, cells, updates)
        if programs is None:
            return prove.Result(True, "the loss depends on no parameter")
        spec, cand = programs
        # Every definition stays in the claim, read or not: the derivation names them all.
        for program, side in ((spec, "spec"), (cand, "candidate")):
            prove._validate_names(program, side)
            prove._wellformed(program, side)
        claim = prove._claim(spec, cand, constant_reads(spec, cand))
    except (Unsupported, RecursionError) as e:
        return prove.Result(False, f"unsupported: {e}")
    try:
        derivation = _Derivation(spec, cand, claim, trace, root, cells, updates).text()
    except (Unsupported, RecursionError) as e:
        return prove.Result(False, f"unsupported: {e}")
    except (KeyError, IndexError, ValueError, TypeError) as e:
        # The writer replays grad.py's record. A record it cannot follow is a pass it cannot prove.
        return prove.Result(False, f"unsupported: the reverse pass does not replay ({type(e).__name__}: {e})")
    if prove.bend_binary() is None:
        return prove.Result(False, "bend is not installed")
    with tempfile.TemporaryDirectory(prefix="lemma-grad-") as tmp:
        for name in LIBRARIES:
            shutil.copy(os.path.join(prove.HERE, "bend", name), tmp)
        for name, text in (("CLAIM.bend", claim.text), ("GRAD.bend", derivation)):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        keep = os.environ.get("LEMMA_GRAD_KEEP")
        if keep:
            shutil.copytree(tmp, keep, dirs_exist_ok=True)
        try:
            import subprocess
            ok, output = prove._bend(tmp, "GRAD.bend", timeout)
        except subprocess.TimeoutExpired:
            return prove.Result(False, "bend timed out")
        except OSError as e:
            return prove.Result(False, f"could not run Bend: {e}")
    if not ok:
        return prove.Result(False, "bend rejected the derivation of the claim", output=output)
    return prove.Result(True, "ALL PROOFS CHECK", list(claim.names), output=output, certificate=derivation,
                        claim=claim.text)


class Unproved(RuntimeError):
    """Bend did not derive that the gradients are the derivative of the loss."""

    def __init__(self, reason, result):
        super().__init__(f"the gradients were not proved: {reason}")
        self.result = result


def backward(loss) -> prove.Result:
    """`loss.backward()`, committing the gradients only if Bend derives their claim.
    For tests of grad.py: it is not part of the surface and nothing calls it at run time."""
    from . import grad
    verdict = []

    def gate(root, cells, updates, trace):
        verdict.append(check(root, cells, updates, trace))
        if not verdict[-1].ok:
            raise Unproved(verdict[-1].reason, verdict[-1])

    grad.backward(loss, _gate=gate)
    return verdict[-1]


# --------------------------------------------------------------------------
# grad.py against bend/Grad.bend
# --------------------------------------------------------------------------
#
# Grad.bend proves the rules as Bend writes them (`back`). This prints what the
# Python rules do on sample expressions and has Bend check, by computation alone,
# that it is what `back` and `tangent` give: the seed each read receives from
# `grad.adjoints`, and the derivative `gradcheck._tangent` builds.

def samples() -> list[Def]:
    """Expressions that between them use every node and every row of the table. No 0 or
    1 constants and no double negation: the Python constructors drop those, `back` does not."""
    i, j, k = IVar("v0"), IVar("v1"), IVar("k")
    x, y = Read("x", (i, j)), Read("y", (i, j))
    lab = IRead("lab", (i,))
    dot = Sum("k", 4, Mul(Read("x", (i, k)), Read("w", (k,))))
    bodies = [Add(x, y), Mul(x, y), Neg(Mul(x, y)), dot, Select(i, j, x, y),
              Mul(Read("x", (i, lab)), Read("w", (lab,))),
              Add(Mul(Fn("exp", dot), Neg(y)), Select(lab, j, Mul(x, x), Fn("relu", y)))]
    # step is left out: its slope is the constant 0, which the Python product drops.
    bodies += [Fn(name, Mul(x, y)) for name in core.FNS if name != "step"]
    return [Def(f"e{n}", ("v0", "v1"), (3, 4), body) for n, body in enumerate(bodies)]


def conformance(defs=None) -> str:
    """CONFORM.bend: for each sample, `G.back` equals what `grad.adjoints` returns, and
    `G.tangent` equals `gradcheck._tangent`. Every proof is `{==}`."""
    from . import grad
    defs = samples() if defs is None else defs
    real = ["x", "y", "w", "seed"]
    shapes = {"x": (3, 4), "y": (3, 4), "w": (4,), "seed": ()}
    inputs = ([Input(n, shapes[n]) for n in real] + [Input("d_" + n, shapes[n]) for n in real]
              + [Input("lab", (3,), "index", 4)])
    half = Def("half", (), (), Const(0.5))
    program = Program(inputs, defs + [half], [d.name for d in defs])
    em = prove._Emitter(program, Program(inputs, [], []))
    reify = prove._Reifier(em, program, 0)
    direction = f"~(+k => +a => t(Nat.add({len(real)}n, k), a))"
    model = f"{prove.PRE_ARGS}, ~(c({em.cid[0.5]}n)), ~t, {direction}, {direction}"
    seed = Read("seed", ())
    want = set(real)

    def expected(e, found):
        """`back`'s shape, with the seeds taken from what `grad.adjoints` found, in its order."""
        if isinstance(e, Const):
            return "c(0n)"
        if isinstance(e, Read):
            read, adj, _ = found.pop(0)
            if read != e:
                raise Unsupported("grad.adjoints visits the reads in another order")
            return f"mul({em.e(adj, 'S')}, {em.e(Read('d_' + e.tensor, e.idx), 'S')})"
        if isinstance(e, (Neg, Fn)):
            return expected(e.a, found)
        if isinstance(e, (Add, Mul, Select)):
            a = expected(e.a, found)
            return f"add({a}, {expected(e.b, found)})"
        if type(e) is Sum:
            init = expected(e.init, found)
            return (f"add({init}, P.sum(~R, ~add, ~(c(0n)), ~(+{e.var} => {expected(e.body, found)}), "
                    f"{em.i(IConst(e.size))}))")
        raise Unsupported(f"no sample rule for {type(e).__name__}")

    out = ["# Generated by lemma: what grad.py computes on sample expressions, against bend/Grad.bend.",
           "import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K", "import ./Grad.bend as G", ""]
    for d in defs:
        found: list = []
        grad.adjoints(d.body, seed, (), want, found)
        tree = reify.expr(d, d.body, list(d.vars), 0)
        rules = expected(d.body, found)
        if found:
            raise Unsupported("grad.adjoints found a read the expression does not have")
        forward = em.e(gradcheck._tangent(d.body, want), "S")
        binders = f"{prove.PRE_DECL}, +v0: Nat, +v1: Nat"
        out.append(f"# {core.pe(d.body)}")
        out.append(f"def reverse_{d.name}({binders}) -> {{G.back({model}, {tree}, {em.e(seed, 'S')}, [v0, v1]) == {rules} : R}}:\n"
                   f"  {{==}}\n")
        out.append(f"def forward_{d.name}({binders}) -> {{G.tangent({model}, {tree}, [v0, v1]) == {forward} : R}}:\n"
                   f"  {{==}}\n")
    return "\n".join(out)


def conforms(timeout: float = 600) -> prove.Result:
    """Does Bend accept `conformance()`?"""
    try:
        text = conformance()
    except (Unsupported, KeyError) as e:        # a rule that does something the samples have no words for
        return prove.Result(False, f"unsupported: {e}")
    with tempfile.TemporaryDirectory(prefix="lemma-grad-") as tmp:
        for name in LIBRARIES + ("Grad.bend",):
            shutil.copy(os.path.join(prove.HERE, "bend", name), tmp)
        with open(os.path.join(tmp, "CONFORM.bend"), "w") as f:
            f.write(text)
        ok, output = prove._bend(tmp, "CONFORM.bend", timeout)
    return prove.Result(ok, "ALL PROOFS CHECK" if ok else "grad.py does not compute what Grad.bend proves", output=output,
                        certificate=text)
