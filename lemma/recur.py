"""Untrusted. Recurrences in the proof search: closed forms, and recurrences in lockstep.

A recurrence (`core.Scan`) has no body to unfold: row t + 1 is a step over row t. Where
its step only adds a term to the row before, `prev + e`, every row has a closed form: the
base plus the first t terms, `base + sum[j: t](e at j)`. The obligations then read the
recurrence as that plain definition, and two more laws say that the closed form satisfies
the recurrence's own equations: its row 0 is the base, and its row t + 1 is the step over
its row t. From those `glue` proves, by induction on the row, that the recurrence equals
its closed form at every row. A mistake here can only lose a proof: Bend checks the
laws, and the induction from the kernel's equations to them.

A recurrence without a closed form can still be the spec's own, written another way: a
running filter in the function, a float carried through a loop in the CUDA. Then the two
are taken to agree row for row (`pair`). The candidate's is given the spec's name, which
makes it a tensor both programs have, and its law is two laws: the bases are equal, and
the steps are equal when both read the same row before. `glue` proves from those, again by
induction on the row, that the two tensors are equal at every row.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import core
from .core import Add, Def, Expr, IVar, Prev, Program, Scan, Sum


@dataclass(frozen=True)
class Closed:
    body: Expr          # the recurrence as a plain definition over its own variables
    term: Expr          # what a step adds: row t + 1 is row t plus this, t being the row variable
    next: Expr | None = None    # row t + 1 of the closed form as Bend computes it from row t


def _swap(e, kind):
    """(a, b) and (b, a) for a binary node of this kind, else nothing."""
    return [(e.a, e.b), (e.b, e.a)] if isinstance(e, kind) else []


def has(p: Program) -> bool:
    return any(isinstance(d.body, Scan) for d in p.defs)


def _mentions_prev(e: Expr) -> bool:
    found = []

    def g(x):
        if isinstance(x, Prev):
            found.append(x)
        elif isinstance(x, (Add, core.Mul, core.Select)):
            g(x.a), g(x.b)
        elif isinstance(x, (core.Neg, core.Fn)):
            g(x.a)
        elif isinstance(x, core.Reduction):
            g(x.init), g(x.body)

    g(e)
    return bool(found)


def _summands(e: Expr) -> list[Expr]:
    return _summands(e.a) + _summands(e.b) if isinstance(e, Add) else [e]


def closed(d: Def, program: Program | None = None) -> Closed | None:
    """The closed form of a recurrence, or None. Three steps have one:

    * the row before plus terms that do not read it (a running sum): the base plus the
      first t terms;
    * the larger of the row before and a term, `e + relu(prev - e)` (a running maximum):
      the maximum of the base and the first t terms;
    * the row before scaled by exp(r[t] - X), plus exp(E - X) times g, where r is a running
      maximum of the same program and X its step at row t, which is r[t + 1] (a running
      sum rescaled as its maximum grows, as an online softmax keeps it): the sum over the
      first t terms of exp(E_j - r[t]) times g_j, from a base of zero. That holds whatever r
      is: the exponentials of r cancel."""
    if not isinstance(d.body, Scan) or not d.vars:
        return None
    row, rest = d.vars[0], d.vars[1:]
    here = Prev(tuple(IVar(v) for v in rest))
    j = f"{row}'"                                # no variable of the IR is spelled like this
    step, base = d.body.step, d.body.base
    # a running maximum
    for e, r in _swap(step, Add):
        if (isinstance(r, core.Fn) and r.name == "relu" and r.a == Add(here, core.Neg(e))
                and not _mentions_prev(e) and not _mentions_prev(base)):
            body = core.Max(j, IVar(row), core.subst(e, {row: IVar(j)}), base)
            return Closed(body, e, core.Add(e, core.Fn("relu", core.Add(body, core.Neg(e)))))
    rescaled = _rescaled(d, program, row, here) if program is not None else None
    if rescaled is not None:
        return rescaled
    terms = _summands(d.body.step)
    if terms.count(here) != 1:
        return None
    added = [x for x in terms if x != here]
    if not added or any(_mentions_prev(x) for x in added) or _mentions_prev(d.body.base):
        return None
    term = added[0]
    for x in added[1:]:
        term = Add(term, x)
    body = Sum(j, IVar(row), core.subst(term, {row: IVar(j)}), d.body.base)
    return Closed(body, term, Add(body, term))


def _rescaled(d: Def, program: Program, row: str, here: Prev) -> Closed | None:
    """The third kind of `closed`."""
    if d.body.base != core.ZERO:
        return None
    rest = [i for i in here.idx]
    for scaled, added in _swap(d.body.step, Add):
        for prev, factor in _swap(scaled, core.Mul):
            if prev != here or not (isinstance(factor, core.Fn) and factor.name == "exp"):
                continue
            for top, lower in _swap(factor.a, Add):
                if not (isinstance(lower, core.Neg) and isinstance(top, core.Read)):
                    continue
                r = program.get(top.tensor) if top.tensor in {x.name for x in program.defs} else None
                if r is None or not isinstance(r.body, Scan) or top.idx != (IVar(row), *rest):
                    continue
                grows = closed(r)
                if grows is None or not isinstance(grows.body, core.Max) or len(r.vars) != len(d.vars):
                    continue
                # X: the maximum's step at row t, over its row t
                renamed = {a: IVar(b) for a, b in zip(r.vars, d.vars)}
                x = over_row(core.subst(r.body.step, renamed), lambda idx: core.Read(r.name, (IVar(row), *idx)))
                if lower.a != x:
                    continue
                g = _scaled_term(added, x)
                if g is None or _mentions_prev(added):
                    continue
                exponent, weight = g
                j = f"{row}'"
                at_j = {row: IVar(j)}
                term = core.Fn("exp", Add(core.subst(exponent, at_j), core.Neg(top)))
                if weight is not None:
                    term = core.Mul(term, core.subst(weight, at_j))
                body = Sum(j, IVar(row), term)
                # one row on: the maximum's row t + 1 is X by computation, and the sum has one
                # term more, at t
                grown = core.map_reads(body, lambda q: x if q == top else q, lambda q: q)
                return Closed(body, added, Add(grown, added))
    return None


def _scaled_term(e: Expr, x: Expr):
    """(E, g) where e is exp(E - x) * g, or (E, None) where it is exp(E - x)."""
    candidates = [(e, None)] + [(a, b) for a, b in _swap(e, core.Mul)]
    for f, g in candidates:
        if isinstance(f, core.Fn) and f.name == "exp":
            for top, lower in _swap(f.a, Add):
                if lower == core.Neg(x) and not isinstance(top, core.Neg):
                    return top, g
    return None


def pair(spec: Program, cand: Program) -> dict[str, str]:
    """Candidate recurrence -> the spec recurrence it is taken to follow row for row: the
    first of the same shape that has no closed form either and is not yet taken."""
    free = [d for d in spec.defs if isinstance(d.body, Scan) and closed(d, spec) is None]
    used = {d.name for d in cand.defs} | {i.name for i in cand.inputs}
    pairs: dict[str, str] = {}
    for d in cand.defs:
        if not isinstance(d.body, Scan) or closed(d, cand) is not None:
            continue
        for s in free:
            if s.shape == d.shape and (s.name == d.name or s.name not in used):
                pairs[d.name] = s.name
                free.remove(s)
                break
    return {mine: theirs for mine, theirs in pairs.items()}


def rename(p: Program, names: dict[str, str]) -> Program:
    """`p` with some of its definitions under other names."""
    if all(a == b for a, b in names.items()):
        return p

    def read(r):
        return replace(r, tensor=names.get(r.tensor, r.tensor))

    defs = [Def(names.get(d.name, d.name), d.vars, d.shape, core.map_reads(d.body, read, lambda r: r))
            for d in p.defs]
    return Program(list(p.inputs), defs, [names.get(o, o) for o in p.outputs])


def over_row(e: Expr, row) -> Expr:
    """A step with every `Prev(idx)` replaced by `row(idx)`."""
    if isinstance(e, Prev):
        return row(e.idx)
    if isinstance(e, (core.Const, core.Read)):
        return e
    if isinstance(e, (Add, core.Mul)):
        return type(e)(over_row(e.a, row), over_row(e.b, row))
    if isinstance(e, (core.Neg, core.Fn)):
        return replace(e, a=over_row(e.a, row))
    if isinstance(e, core.Reduction):
        return replace(e, init=over_row(e.init, row), body=over_row(e.body, row))
    if isinstance(e, core.Select):
        return replace(e, a=over_row(e.a, row), b=over_row(e.b, row))
    raise TypeError(e)


def flatten(p: Program) -> tuple[Program, dict[str, Def]]:
    """`p` with every recurrence that has a closed form written as that plain definition,
    and those recurrences as they were, by name."""
    solved: dict[str, Def] = {}
    defs = []
    for d in p.defs:
        form = closed(d, p)
        if form is None:
            defs.append(d)
        else:
            solved[d.name] = d
            defs.append(Def(d.name, d.vars, d.shape, form.body))
    return Program(list(p.inputs), defs, list(p.outputs)), solved
