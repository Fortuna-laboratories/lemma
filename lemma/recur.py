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

from collections import deque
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
    # a running maximum written as the maximum of one term from the row before, as XLA
    # writes max(prev, e): the same fold, by computation
    if (isinstance(step, core.Max) and step.size == 1 and step.init == here
            and not _mentions_prev(step.body) and step.var not in _free_vars(step.body)
            and not _mentions_prev(base)):
        e = step.body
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
                if r is None or not isinstance(r.body, Scan) or len(top.idx) != len(r.vars):
                    continue
                # the maximum is read at row t and at axes of this recurrence (it may have
                # fewer: an output row has a column the maximum has not)
                if top.idx[0] != IVar(row) or not all(isinstance(i, IVar) and i in rest for i in top.idx[1:]):
                    continue
                grows = closed(r)
                if grows is None or not isinstance(grows.body, core.Max):
                    continue
                # X: the maximum's step at row t, over its row t
                renamed = dict(zip(r.vars, top.idx))
                try:
                    x = over_row(_fresh_binders(core.subst(r.body.step, renamed), set(d.vars)),
                                 lambda idx: core.Read(r.name, (IVar(row), *idx)))
                except TypeError:
                    continue
                if not _same(lower.a, x):
                    continue
                x = lower.a                      # as this recurrence spells it
                g = _scaled_term(added, x)
                if g is None or _mentions_prev(added):
                    continue
                exponent, weight, tile = g
                j = f"{row}'"
                at_j = {row: IVar(j)}
                term = core.Fn("exp", Add(core.subst(exponent, at_j), core.Neg(top)))
                if weight is not None:
                    term = core.Mul(term, core.subst(weight, at_j))
                if tile is not None:
                    # a tile of terms each step: the closed form sums, over the tiles before
                    # row t, each tile's terms
                    term = Sum(tile.var, core.map_size(tile.size, lambda n: core.subst_i(n, at_j)),
                               term)
                body = Sum(j, IVar(row), term)
                # one row on: the maximum's row t + 1 is its closed form one row on, X as Bend
                # computes it (`e + relu(m - e)`, whichever way the step writes the maximum),
                # and the sum has one term more, at t
                e = _fresh_binders(core.subst(grows.term, renamed), set(d.vars))
                x_next = Add(e, core.Fn("relu", Add(top, core.Neg(e))))
                grown = core.map_reads(body, lambda q: x_next if q == top else q, lambda q: q)
                return Closed(body, added, Add(grown, _replace(added, x, x_next)))
    return None


def _scaled_term(e: Expr, x: Expr):
    """(E, g, None) where e is exp(E - x) * g, or (E, None, None) where it is exp(E - x); and
    (E, g, tile) where e is a sum from zero, `tile`, of such terms over a tile of positions
    that x does not depend on, E and g then reading the tile's variable."""
    if isinstance(e, Sum) and e.init == core.ZERO and e.var not in _free_vars(x):
        inner = _scaled_term(e.body, x)
        if inner is not None and inner[2] is None:
            return inner[0], inner[1], e
        return None
    candidates = [(e, None)] + [(a, b) for a, b in _swap(e, core.Mul)]
    for f, g in candidates:
        if isinstance(f, core.Fn) and f.name == "exp":
            for top, lower in _swap(f.a, Add):
                if isinstance(lower, core.Neg) and _same(lower.a, x) and not isinstance(top, core.Neg):
                    return top, g, None
    return None


def _free_vars(e) -> set:
    """The index variables an expression reads that it does not bind."""
    out: set = set()

    def iv(i, bound):
        if isinstance(i, IVar):
            if i.name not in bound:
                out.add(i.name)
        elif isinstance(i, core.IBin):
            iv(i.a, bound), iv(i.b, bound)
        elif isinstance(i, core.IRead):
            for k in i.idx:
                iv(k, bound)

    def g(x, bound):
        if isinstance(x, (core.Read, Prev)):
            for k in x.idx:
                iv(k, bound)
        elif isinstance(x, (Add, core.Mul, core.Select)):
            g(x.a, bound), g(x.b, bound)
            if isinstance(x, core.Select):
                iv(x.i, bound), iv(x.j, bound)
        elif isinstance(x, (core.Neg, core.Fn)):
            g(x.a, bound)
        elif isinstance(x, core.Reduction):
            if isinstance(x.size, core.IExpr):
                iv(x.size, bound)
            g(x.init, bound)
            g(x.body, bound | {x.var})

    g(e, frozenset())
    return out


def _fresh_binders(e: Expr, taken: set) -> Expr:
    """`e` with every variable it binds renamed away from `taken`."""
    counter = [0]

    def fresh():
        while True:
            counter[0] += 1
            v = f"b'{counter[0]}"
            if v not in taken:
                return v

    def g(x, m):
        if isinstance(x, core.Reduction):
            v = fresh()
            return type(x)(v, x.size, g(x.body, {**m, x.var: IVar(v)}), g(x.init, m))
        if isinstance(x, core.Read):
            return core.Read(x.tensor, tuple(core.subst_i(i, m) for i in x.idx))
        if isinstance(x, Prev):
            return Prev(tuple(core.subst_i(i, m) for i in x.idx))
        if isinstance(x, (Add, core.Mul)):
            return type(x)(g(x.a, m), g(x.b, m))
        if isinstance(x, (core.Neg, core.Fn)):
            return replace(x, a=g(x.a, m))
        if isinstance(x, core.Const):
            return x
        raise TypeError(x)
    return g(e, {})


def _replace(e: Expr, old: Expr, new: Expr) -> Expr:
    """`e` with each occurrence of `old` (up to the names of its binders) as `new`."""
    if _same(e, old):
        return new
    if isinstance(e, (Add, core.Mul)):
        return type(e)(_replace(e.a, old, new), _replace(e.b, old, new))
    if isinstance(e, (core.Neg, core.Fn)):
        return replace(e, a=_replace(e.a, old, new))
    if isinstance(e, core.Reduction):
        return replace(e, init=_replace(e.init, old, new), body=_replace(e.body, old, new))
    if isinstance(e, core.Select):
        return replace(e, a=_replace(e.a, old, new), b=_replace(e.b, old, new))
    return e


def _same(a: Expr, b: Expr, vars_=None) -> bool:
    """`a` and `b` are the same expression up to the names of the variables they bind."""
    if a == b:
        return True
    if vars_ is None:
        vars_ = sorted(_free_vars(a) | _free_vars(b))
    shape = tuple(1 for _ in vars_)
    return core.canon(Def("_", tuple(vars_), shape, a)) == core.canon(Def("_", tuple(vars_), shape, b))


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


def reshape(spec: Program, cand: Program, pairs: dict[str, str]) -> dict[str, tuple]:
    """Candidate recurrence -> (the spec recurrence it follows row for row, the spec's index
    as expressions of the candidate's, over variables w1, w2, ...), for recurrences laid out
    differently: a scan inside a shard_map carries each device's block, (step, device,
    column), where the spec's is over (step, column). The map is found by matching the two
    bases; a wrong one only loses the proof."""
    free = [d for d in spec.defs if isinstance(d.body, Scan) and closed(d, spec) is None
            and d.name not in pairs.values()]
    used = {d.name for d in cand.defs} | {i.name for i in cand.inputs}
    found: dict[str, tuple] = {}
    for d in cand.defs:
        if not isinstance(d.body, Scan) or d.name in pairs or closed(d, cand) is not None:
            continue
        dc = core.canon(d)
        w = [f"w{k}" for k in range(1, len(dc.vars))]
        mine = core.subst(dc.body.base, {dc.vars[0]: core.IConst(0),
                                         **{v: IVar(x) for v, x in zip(dc.vars[1:], w)}})
        for s in free:
            if s.shape[0] != d.shape[0] or s.name in used or _size(s.shape[1:]) != _size(d.shape[1:]):
                continue
            sc = core.canon(s)
            theirs = core.subst(sc.body.base, {sc.vars[0]: core.IConst(0)})
            holes, sub = set(sc.vars[1:]), {}
            if _match(theirs, mine, holes, sub, {}) and set(sub) == holes:
                found[d.name] = (s.name, tuple(sub[h] for h in sc.vars[1:]), len(w))
                free.remove(s)
                break
    return found


ALIGN_BUDGET = 20_000        # node visits per call: a structural guess, not a proof


def align(spec: Program, cand: Program, taken=(), budget: int = ALIGN_BUDGET) -> dict[str, str]:
    """Candidate tensor -> the spec tensor it computes, matched by structure from the
    paired outputs. Each pair is only a proposal that Bend must prove. `taken` names
    tensors already paired as recurrences."""
    taken = set(taken)
    left = [budget]

    def spend() -> bool:
        if left[0] <= 0:
            return False
        left[0] -= 1
        return True

    sdefs, cdefs = {d.name: d for d in spec.defs}, {d.name: d for d in cand.defs}
    inputs = {i.name for i in spec.inputs}
    mine: dict[str, str] = {}            # spec name -> candidate name
    theirs: dict[str, str] = {}          # candidate name -> spec name
    queue: deque = deque()

    def usable(d):
        return not isinstance(d.body, Scan)

    def propose(sn, cn):
        if (sn not in sdefs or cn not in cdefs or sn in mine or cn in theirs
                or sn in taken or cn in taken or not usable(sdefs[sn]) or not usable(cdefs[cn])):
            return False
        mine[sn], theirs[cn] = cn, sn
        queue.append((sn, cn))
        return True

    def size_eq(a, b, alpha):
        sub = {k: IVar(v) for k, v in alpha.items()}
        return core.subst_i(core.size_expr(a), sub) == core.size_expr(b)

    def walk(a: Expr, b: Expr, alpha: dict[str, str]) -> int:
        if not spend():
            return 0
        if isinstance(a, core.Read) and isinstance(b, core.Read):
            if a.tensor in inputs or b.tensor in inputs:
                return 1 if a.tensor == b.tensor else 0
            return 1 if propose(a.tensor, b.tensor) else 0
        if type(a) is not type(b):
            return 0
        if isinstance(a, core.Const):
            return 1 if a.value == b.value else 0
        if isinstance(a, (Add, core.Mul)):
            best = None
            for swap in (False, True):
                saved = (dict(mine), dict(theirs), deque(queue))
                score = walk(a.a, b.b if swap else b.a, alpha)
                score += walk(a.b, b.a if swap else b.b, alpha)
                mine.clear()
                mine.update(saved[0])
                theirs.clear()
                theirs.update(saved[1])
                queue.clear()
                queue.extend(saved[2])
                if best is None or score > best[0]:
                    best = (score, swap)
            score, swap = best
            walk(a.a, b.b if swap else b.a, alpha)
            walk(a.b, b.a if swap else b.b, alpha)
            return score
        if isinstance(a, (core.Neg, core.Fn)):
            if getattr(a, "name", None) != getattr(b, "name", None):
                return 0
            return walk(a.a, b.a, alpha)
        if isinstance(a, core.Reduction):
            if type(a) is not type(b) or not size_eq(a.size, b.size, alpha):
                return 0
            inner = {**alpha, a.var: b.var}
            return walk(a.init, b.init, alpha) + walk(a.body, b.body, inner)
        if isinstance(a, core.Select):
            return walk(a.a, b.a, alpha) + walk(a.b, b.b, alpha)
        return 0

    def token(name, side):
        if name in inputs:
            return ("i", name)
        if side == "S":
            return ("m", mine[name]) if name in mine else ("s", name)
        return ("m", name) if name in theirs else ("c", name)

    def key(e: Expr, side: str, bound: dict[str, str], depth: int = 0):
        if not spend():
            return ("budget",)
        if isinstance(e, core.Read):
            return ("r", token(e.tensor, side))
        if isinstance(e, core.Const):
            return ("k", e.value)
        if isinstance(e, (Add, core.Mul)):
            return (type(e).__name__, frozenset((key(e.a, side, bound, depth),
                                                key(e.b, side, bound, depth))))
        if isinstance(e, (core.Neg, core.Fn)):
            return (type(e).__name__, getattr(e, "name", None), key(e.a, side, bound, depth))
        if isinstance(e, core.Reduction):
            sub = {k: IVar(v) for k, v in bound.items()}
            size = core.subst_i(core.size_expr(e.size), sub)
            inner = {**bound, e.var: f"v{depth}"}
            return (type(e).__name__, size, key(e.init, side, bound, depth),
                    key(e.body, side, inner, depth + 1))
        if isinstance(e, core.Select):
            return ("sel", key(e.a, side, bound, depth), key(e.b, side, bound, depth))
        if isinstance(e, Prev):
            return ("prev",)
        return (type(e).__name__,)

    def forward() -> int:
        added = 0
        for s in spec.defs:
            if left[0] <= 0:
                return added
            if s.name in mine or s.name in taken or not usable(s):
                continue
            for c in cand.defs:
                if left[0] <= 0:
                    return added
                if c.name in theirs or c.name in taken or not usable(c) or c.shape != s.shape:
                    continue
                sb = {v: f"a{k}" for k, v in enumerate(s.vars)}
                cb = {v: f"a{k}" for k, v in enumerate(c.vars)}
                if key(s.body, "S", sb) == key(c.body, "C", cb):
                    propose(s.name, c.name)
                    added += 1
                    break
        return added

    for a, b in zip(spec.outputs, cand.outputs, strict=True):
        propose(a, b)
    while left[0] > 0:
        while queue and left[0] > 0:
            sn, cn = queue.popleft()
            walk(sdefs[sn].body, cdefs[cn].body, dict(zip(sdefs[sn].vars, cdefs[cn].vars)))
        if not forward():
            break
    return {cn: sn for sn, cn in mine.items()
            if sdefs[sn].shape == cdefs[cn].shape
            and sn not in spec.outputs and cn not in cand.outputs}


def _size(shape) -> int:
    out = 1
    for n in shape:
        out *= n
    return out


def _match(p, x, holes, sub, alpha) -> bool:
    """x is p with each hole (an index variable of p) read as one index expression of x."""
    if isinstance(p, core.IExpr) or isinstance(x, core.IExpr):
        return _match_i(p, x, holes, sub, alpha)
    if type(p) is not type(x):
        return False
    if isinstance(p, core.Const):
        return p == x
    if isinstance(p, core.Read):
        return (p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha) for a, b in zip(p.idx, x.idx)))
    if isinstance(p, (core.Add, core.Mul)):
        return _match(p.a, x.a, holes, sub, alpha) and _match(p.b, x.b, holes, sub, alpha)
    if isinstance(p, (core.Neg, core.Fn)):
        return getattr(p, "name", None) == getattr(x, "name", None) and _match(p.a, x.a, holes, sub, alpha)
    if isinstance(p, core.Reduction):
        if p.size != x.size:
            return False
        inner = {**alpha, p.var: x.var}
        return _match(p.init, x.init, holes, sub, alpha) and _match(p.body, x.body, holes, sub, inner)
    return False


def _match_i(p, x, holes, sub, alpha) -> bool:
    if isinstance(p, IVar) and p.name in holes:
        if p.name in sub:
            return sub[p.name] == x
        sub[p.name] = x
        return True
    if isinstance(p, IVar):
        return isinstance(x, IVar) and alpha.get(p.name, p.name) == x.name
    if isinstance(p, core.IConst):
        return p == x
    if isinstance(p, core.IBin):
        return (isinstance(x, core.IBin) and p.op == x.op and _match_i(p.a, x.a, holes, sub, alpha)
                and _match_i(p.b, x.b, holes, sub, alpha))
    if isinstance(p, core.IRead):
        return (isinstance(x, core.IRead) and p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha) for a, b in zip(p.idx, x.idx)))
    return False


def at(f: tuple, idx) -> tuple:
    """The spec's index for the candidate's index idx (its axes after the row), by the map f
    of `reshape`."""
    return tuple(core.subst_i(e, {f"w{k}": i for k, i in enumerate(idx, 1)}) for e in f)


def rename(p: Program, names: dict[str, str], maps: dict | None = None) -> Program:
    """`p` with some of its definitions under other names. With `maps` (new name -> the map
    of `reshape`), a read of such a definition is read at the spec's index."""
    if all(a == b for a, b in names.items()) and not maps:
        return p

    def read(r):
        new = names.get(r.tensor, r.tensor)
        if maps and new in maps and r.tensor in names:
            f, _ = maps[new]
            return replace(r, tensor=new, idx=(r.idx[0], *at(f, r.idx[1:])))
        return replace(r, tensor=new)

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
