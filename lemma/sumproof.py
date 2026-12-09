"""Instantiate checked reduction identities on unfolded, alpha-aligned IR."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import fields, is_dataclass, replace

from . import core, normal, prove
from .core import IBin, IConst, IRead


def _initialized_sum(s, other, em):
    if not isinstance(other, core.Add):
        return None
    zero_sum = replace(s, init=core.ZERO)
    usual = core.Add(zero_sum, s.init)
    swapped = core.Add(s.init, zero_sum)
    if other != usual and other != swapped:
        return None
    size = em.i(core.size_expr(s.size))
    body = em.e(s.body, "S")
    init = em.e(s.init, "S")
    term = (f"Lem.sum_init(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
            f"~(+{s.var} => {body}), {size}, {init})")
    if other == usual:
        return term
    commute = f"add_comm({em.e(zero_sum, 'S')}, {init})"
    return f"Equal.trans(R, {em.e(s, 'S')}, {em.e(usual, 'S')}, {em.e(other, 'S')}, {term}, {commute})"


def _selected_sum(s, other, em):
    """For an in-range label, a one-hot sum equals its single nonzero term."""
    if s.init != core.ZERO:
        return None
    body = s.body
    if isinstance(body, core.Select):
        sel = body
        factor = None
    elif isinstance(body, core.Mul) and isinstance(body.a, core.Select):
        sel, factor = body.a, body.b
    elif isinstance(body, core.Mul) and isinstance(body.b, core.Select):
        sel, factor = body.b, body.a
    else:
        return None
    loop = core.IVar(s.var)
    if sel.j == loop:
        label = sel.i
        lemma_name = "bounded_sum_select"
    elif sel.i == loop:
        label = sel.j
        lemma_name = "bounded_sum_select_rev"
    else:
        return None
    if sel.b != core.ZERO or not isinstance(label, core.IRead):
        return None
    inp = em.spec.input(label.tensor)
    if inp is None or inp.kind != "index" or inp.bound != s.size:
        return None
    # The label and the selected value are fixed throughout this fold. When the
    # loop index occurs in either, the bounded-lookup lemma does not apply.
    bound_var = {s.var: core.IConst(0)}
    if core.subst_i(label, bound_var) != label:
        return None
    value = sel.a
    value_when = f"P.sel(~R, flag, {em.e(sel.a, 'S')}, c(0n))"
    miss = "{==}"
    if factor is not None:
        x = em.e(factor, "S")
        ring = "~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib"
        if body.a is sel:
            value = core.Mul(sel.a, factor)
            value_when = f"mul({value_when}, {x})"
            miss = f"Lem.zero_mul({ring}, ~mul_comm, {x})"
        else:
            value = core.Mul(factor, sel.a)
            value_when = f"mul({x}, {value_when})"
            miss = f"Lem.mul_zero({ring}, {x})"
    if value != other or core.subst(value, bound_var) != value:
        return None
    idx = [em.i(i) for i in label.idx] + ["0n"] * (2 - len(label.idx))
    bound = f"lt_{label.tensor}({', '.join(idx)})"
    size = em.i(core.size_expr(s.size))
    return (f"Lem.{lemma_name}(~R, ~add, ~(c(0n)), ~add_comm, ~add_zero, "
            f"~(flag => {value_when}), ~({miss}), {size}, {em.i(label)}, {bound})")


def _scaled_sum(s, other, em):
    if s.init != core.ZERO or not isinstance(other, core.Mul):
        return None
    factor, unscaled = other.a, other.b
    if not isinstance(unscaled, core.Sum):
        return None
    if s != replace(unscaled, body=core.Mul(factor, unscaled.body)):
        return None
    if core.subst(factor, {s.var: core.IConst(0)}) != factor:
        return None

    size = em.i(core.size_expr(s.size))
    body = em.e(unscaled.body, "S")
    scale = em.e(factor, "S")
    return (f"Lem.sum_scale(~R, ~add, ~mul, ~neg, ~(c(0n)), "
            f"~add_assoc, ~add_zero, ~add_neg, ~distrib, "
            f"~(+{s.var} => {body}), {size}, {scale})")


def proof(left: core.Expr, right: core.Expr, emitter: prove._Emitter) -> str | None:
    """Apply a checked identity to a sum."""
    for s, other, reverse in ((left, right, False), (right, left, True)):
        if not isinstance(s, core.Sum):
            continue
        term = (_initialized_sum(s, other, emitter) or _selected_sum(s, other, emitter)
                or _scaled_sum(s, other, emitter))
        if term is not None:
            if reverse:
                return f"Equal.sym(R, {emitter.e(s, 'S')}, {emitter.e(other, 'S')}, {term})"
            return term
    return None


def unrolled(left, right, axes, prover):
    """Prove a small fixed sum equal to its explicitly added terms."""
    for s, other, reverse in ((left, right, False), (right, left, True)):
        if isinstance(s, (core.Sum, core.Add)) and isinstance(other, core.Add):
            term = _unrolled_among(s, other, axes, prover)
            if term is None and isinstance(s, core.Sum):
                term = _unrolled_sum(s, other, axes, prover)
            if term is not None:
                return prover.sym(s, other, term) if reverse else term
    return None


def _unrolled_among(x, other, axes, prover):
    """`x` is a sum over a literal number of terms N, or that sum added to other terms; `other`
    is the same terms written out at the literal positions 0 .. N - 1, in any order and
    grouping: a kernel whose loops nvcc unrolled, a sum over 128 hidden units written as
    eight unrolled blocks of 16 next to the bias. Each literal is its value (`lit_`), so
    the sum at the numeral N computes to its terms at numerals, and those are the terms at
    the program's literals one by one; then the two sides are the same terms in another
    order (`Lem.sum_permutation`). Every prefix and step is a local definition, so the
    proof grows with N, not with N squared. Return the proof of {x == other}, or None."""
    sums = [t for t in normal._summands(x)
            if isinstance(t, core.Sum) and isinstance(t.size, int) and 2 <= t.size <= prove.LITERALS]
    if len(sums) != 1:
        return None
    s = sums[0]
    n = s.size
    source = [t for t in normal._summands(x) if t is not s and t != core.ZERO]
    if s.init != core.ZERO:
        source.append(s.init)
    target = [t for t in normal._summands(other) if t != core.ZERO]
    # fail fast: the written-out side has one term for each position and each other term
    if len(target) != len(source) + n:
        return None
    if any(f"lit_{i}" not in prover.known for i in range(1, n + 1)):
        return None
    depth = int(s.var[1:]) if s.var[:1] == "j" and s.var[1:].isdigit() else None
    hole = "UNROLLED_INDEX"

    def at(index):
        """The term at `index`, its own binders named as the other side names them."""
        term = core.subst(s.body, {s.var: index})
        return term if depth is None else normal._rename(term, depth)

    terms = [at(core.IConst(i)) for i in range(n)]
    if Counter(terms + source) != Counter(target):
        return None
    em, render = prover.emitter, prover.render
    template = render(at(core.IVar(hole)))
    body, init = render(s.body), render(s.init)
    fun = f"~(+{s.var} => {body})"
    # the sum at the numeral n computes to num_n; num_k is prefix p_k with its terms at
    # numerals, step e_k proves {num_k == p_k}
    lines = [f"+uo_p0 = {init}", "+uo_n0 = uo_p0"]
    previous = None
    for i in range(n):
        raw, opaque = template.replace(hole, f"{i}n"), render(terms[i])
        lines.append(f"+uo_p{i + 1} = add(uo_p{i}, {opaque})")
        lines.append(f"+uo_n{i + 1} = add(uo_n{i}, {raw})")
        prefix = None if previous is None else (
            f"Equal.cong(R, R, u => add(u, {raw}), uo_n{i}, uo_p{i}, {previous})")
        element = None
        if raw != opaque:
            if template.replace(hole, em.i(core.IConst(i))) != opaque:
                return None
            lit = f"Equal.sym(Nat, {em.i(core.IConst(i))}, {i}n, lit_{i})"
            element = (f"Equal.cong(Nat, R, h => add(uo_p{i}, {template.replace(hole, 'h')}), "
                       f"{i}n, {em.i(core.IConst(i))}, {lit})")
        if prefix is None and element is None:
            step = None
        elif prefix is None:
            step = element
        elif element is None:
            step = prefix
        else:
            step = (f"Equal.trans(R, uo_n{i + 1}, add(uo_p{i}, {raw}), uo_p{i + 1}, {prefix}, {element})")
        if step is not None:
            lines.append(f"+uo_e{i + 1} = {step}")
            previous = f"uo_e{i + 1}"
    whole = f"P.sum(~R, ~add, ~({init}), {fun}, {n}n)"
    size = (f"Equal.cong(Nat, R, uo_m => P.sum(~R, ~add, ~({init}), {fun}, uo_m), "
            f"{em.i(core.IConst(n))}, {n}n, lit_{n})")
    # {s == p_n}: to the numeral n, by computation to num_n, then term by term
    unrolled_s = size if previous is None else f"Equal.trans(R, {render(s)}, {whole}, uo_p{n}, {size}, {previous})"
    # the side with the sum written out, in its own grouping
    plain = s.init
    for t in terms:
        plain = core.Add(plain, t)

    def replaced(e):
        if e is s:
            return plain
        if isinstance(e, core.Add):
            return core.Add(replaced(e.a), replaced(e.b))
        return e

    def context(e):
        """`e` as Bend text with the sum `s` as the hole u."""
        if e is s:
            return "u"
        if isinstance(e, core.Add):
            return f"add({context(e.a)}, {context(e.b)})"
        return render(e)

    expanded = replaced(x)
    lift = unrolled_s if x is s else (
        f"Equal.cong(R, R, u => {context(x)}, {render(s)}, uo_p{n}, {unrolled_s})")
    order = _sum_permutation(expanded, other, render)
    if order is None:
        return None
    lines.append(f"+uo_lift = {lift}")
    lines.append(f"+uo_order = {order}")
    lines.append(f"Equal.trans(R, {render(x)}, {render(expanded)}, {render(other)}, uo_lift, uo_order)")
    return prover.named(x, other, axes, "\n  ".join(lines))


def _unrolled_sum(s, other, axes, prover):
    if not isinstance(s.size, int) or not 2 <= s.size <= prove.SMALL:
        return None
    if any(f"lit_{i}" not in prover.known for i in range(1, s.size + 1)):
        return None

    terms = [core.subst(s.body, {s.var: core.IConst(i)}) for i in range(s.size)]
    prefixes = [s.init]
    for term in terms:
        prefixes.append(core.Add(prefixes[-1], term))
    plain = prefixes[-1]
    render = prover.render
    order = _sum_permutation(plain, other, render)
    if order is None:
        return None

    body, init = render(s.body), render(s.init)

    def fold(count):
        return f"P.sum(~R, ~add, ~({init}), ~(+{s.var} => {body}), {count})"

    # The literal-size sum computes one term at a time. Rewrite each new
    # concrete index to the corresponding opaque literal in the claim.
    hole = "UNROLLED_INDEX"
    template = render(core.subst(s.body, {s.var: core.IVar(hole)}))
    unfolded = "{==}"  # a one-term prefix computes directly at index 0
    for i in range(1, s.size):
        concrete, opaque = f"{i}n", prover.emitter.i(core.IConst(i))
        raw = template.replace(hole, concrete)
        before, after = render(prefixes[i]), render(prefixes[i + 1])
        prefix = (f"Equal.cong(R, R, sum_prefix => add(sum_prefix, {raw}), "
                  f"{fold(concrete)}, {before}, {unfolded})")
        index = f"Equal.sym(Nat, {opaque}, {concrete}, lit_{i})"
        element = (f"Equal.cong(Nat, R, {s.var} => add({before}, {body}), "
                   f"{concrete}, {opaque}, {index})")
        unfolded = (f"Equal.trans(R, {fold(f'{i + 1}n')}, add({before}, {raw}), "
                    f"{after}, {prefix}, {element})")

    opaque, concrete = prover.emitter.i(core.IConst(s.size)), f"{s.size}n"
    size = (f"Equal.cong(Nat, R, sum_count => {fold('sum_count')}, "
            f"{opaque}, {concrete}, lit_{s.size})")
    expanded = f"Equal.trans(R, {render(s)}, {fold(concrete)}, {render(plain)}, {size}, {unfolded})"
    regrouped = prover.named(plain, other, axes, order)
    return f"Equal.trans(R, {render(s)}, {render(plain)}, {render(other)}, {expanded}, {regrouped})"


def _sum_permutation(left, right, render):
    source = [term for term in normal._summands(left) if term != core.ZERO]
    target = [term for term in normal._summands(right) if term != core.ZERO]
    if len(source) != len(target):
        return None

    positions = defaultdict(deque)
    for index, term in enumerate(target):
        positions[term].append(index)
    order = []
    for term in source:
        matching = positions.get(term)
        if not matching:
            return None
        order.append(matching.popleft())

    # Count the terms later in the source that come before this one in the
    # target. Bend rebuilds the target list by inserting from the end.
    ranks = [sum(later < position for later in order[i + 1:]) for i, position in enumerate(order)]
    indices = "[" + ", ".join(f"{rank}n" for rank in ranks) + "]"

    def tree(expr):
        if isinstance(expr, core.Add):
            return f"Lem.SumPlus{{{tree(expr.a)}, {tree(expr.b)}}}"
        if expr == core.ZERO:
            return "Lem.SumZero{}"
        return f"Lem.SumAtom{{{render(expr)}}}"

    return (f"Lem.sum_permutation(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
            f"{tree(left)}, {tree(right)}, {indices}, {{==}})")


# -- reductions of a few terms against the terms written out ------------------------------

WRITTEN_OUT_NODES = 4096     # nodes of a written-out side (`written_out`)
WRITTEN_OUT_SEARCH = 2000    # its own proof search budget
# Nodes (`_nodes`) of both written-out sides together that go to the normalizer. Its rewriting
# is not counted against the search budget and grows much faster than the terms: the kernels
# this is for (unrolled max.f32 chains, nvcc's written-out sums, a 3 x 3 stencil) stay below
# 2,200, while a Mamba step written out is over 5,500 and takes minutes, where it otherwise
# proves in 2 s (tests/test_recurrent_blocks.py).
WRITTEN_OUT_NORMALIZED = 4000


def _nodes(x) -> int:
    """Nodes of an expression tree (its index expressions included)."""
    seen, stack = 0, [x]
    while stack:
        y = stack.pop()
        if isinstance(y, tuple):
            stack.extend(y)
        elif is_dataclass(y):
            seen += 1
            stack.extend(getattr(y, f.name) for f in fields(y))
    return seen


class _GiveUp(Exception):
    pass


def _literals(x) -> set:
    """Every nonzero literal of `x`: in its indices and as the size of a reduction."""
    out = set()

    def gi(i):
        if isinstance(i, IConst):
            if i.value:
                out.add(i.value)
        elif isinstance(i, IBin):
            gi(i.a)
            gi(i.b)
        elif isinstance(i, IRead):
            for y in i.idx:
                gi(y)

    def g(e):
        if isinstance(e, core.Read):
            for y in e.idx:
                gi(y)
        elif isinstance(e, (core.Add, core.Mul)):
            g(e.a)
            g(e.b)
        elif isinstance(e, (core.Neg, core.Fn)):
            g(e.a)
        elif isinstance(e, core.Select):
            gi(e.i)
            gi(e.j)
            g(e.a)
            g(e.b)
        elif isinstance(e, core.Reduction):
            if isinstance(e.size, int):
                if e.size:
                    out.add(e.size)
            else:
                gi(e.size)
            g(e.body)
            g(e.init)

    g(x)
    return out


def _short(x, small) -> bool:
    """Does `x` hold a reduction over a literal in `small`?"""
    if isinstance(x, core.Reduction):
        return (isinstance(x.size, int) and x.size in small) or _short(x.body, small) or _short(x.init, small)
    if isinstance(x, (core.Add, core.Mul, core.Select)):
        return _short(x.a, small) or _short(x.b, small)
    if isinstance(x, (core.Neg, core.Fn)):
        return _short(x.a, small)
    return False


class _Unfold:
    """The side as Bend computes it once its literals in `small` are numerals: every
    reduction over one of them written out, numeral arithmetic in indices done, a select
    between two numerals decided. `made` collects the numerals the computation produces."""

    def __init__(self, small, opaque):
        self.small, self.opaque = small, opaque
        self.made: set = set()
        self.nodes = 0

    def numeral(self, v):
        if v in self.opaque:
            raise _GiveUp(f"{v} is both a computed numeral and an opaque literal")
        if v:
            self.made.add(v)
        return IConst(v)

    def literal(self, i) -> bool:
        return isinstance(i, IConst) and (i.value == 0 or i.value in self.small or i.value in self.made)

    def i(self, e):
        if isinstance(e, IBin):
            a, b = self.i(e.a), self.i(e.b)
            if e.op in ("+", "*") and self.literal(a) and self.literal(b):
                return self.numeral(a.value + b.value if e.op == "+" else a.value * b.value)
            if e.op == "+" and a == IConst(0):
                return b                    # Nat.add(0n, b) is b, by computation
            return IBin(e.op, a, b)
        if isinstance(e, IRead):
            return IRead(e.tensor, tuple(self.i(y) for y in e.idx))
        return e

    def __call__(self, x):
        self.nodes += 1
        if self.nodes > WRITTEN_OUT_NODES:
            raise _GiveUp("the written-out side is too large")
        if isinstance(x, core.Read):
            return core.Read(x.tensor, tuple(self.i(y) for y in x.idx))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(self(x.a), self(x.b))
        if isinstance(x, core.Neg):
            return core.Neg(self(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, self(x.a))
        if isinstance(x, core.Select):
            i, j = self.i(x.i), self.i(x.j)
            if self.literal(i) and self.literal(j):
                return self(x.a) if i == j else self(x.b)
            return core.Select(i, j, self(x.a), self(x.b))
        if isinstance(x, core.Reduction):
            if not (isinstance(x.size, int) and x.size in self.small):
                size = core.map_size(x.size, self.i)
                return type(x)(x.var, size, self(x.body), self(x.init))
            acc = self(x.init)
            for k in range(x.size):
                term = self(core.subst(x.body, {x.var: self.numeral(k)}))
                if isinstance(x, core.Max):
                    acc = core.Add(term, core.Fn("relu", core.Add(acc, core.Neg(term))))   # the combiner
                else:
                    acc = core.Add(acc, term)
            return acc
        return x


def _plain(x):
    """`x` with every index a + 0 written a."""
    def i(e):
        if isinstance(e, IBin):
            a, b = i(e.a), i(e.b)
            return a if e.op == "+" and b == IConst(0) else IBin(e.op, a, b)
        if isinstance(e, IRead):
            return IRead(e.tensor, tuple(i(y) for y in e.idx))
        return e

    def g(x):
        if isinstance(x, core.Read):
            return core.Read(x.tensor, tuple(i(y) for y in x.idx))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(g(x.a), g(x.b))
        if isinstance(x, core.Neg):
            return core.Neg(g(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, g(x.a))
        if isinstance(x, core.Select):
            return core.Select(i(x.i), i(x.j), g(x.a), g(x.b))
        if isinstance(x, core.Reduction):
            return type(x)(x.var, core.map_size(x.size, i), g(x.body), g(x.init))
        return x
    return g(x)


class _numerals:
    """While open, the prover prints the literals in `concrete` as numerals and `hole` as
    `lit_hole`, with a render cache of its own."""

    def __init__(self, prover, concrete, hole=None):
        self.prover, self.concrete, self.hole = prover, frozenset(concrete), hole

    def __enter__(self):
        em = self.prover.emitter
        self.saved = em.concrete, em.hole, self.prover.rendered
        em.concrete, em.hole, self.prover.rendered = self.concrete, self.hole, {}

    def __exit__(self, *exc):
        em = self.prover.emitter
        em.concrete, em.hole, self.prover.rendered = self.saved
        return False


def _to_numerals(prover, x, small):
    """A proof of {x == x with its literals in `small` as numerals : R}, or None if `x`
    has none: one congruence on `lit_v` for each literal v."""
    em, proof, done = prover.emitter, None, set()
    with _numerals(prover, ()):
        first = prover.render(x)
    before = first
    for v in sorted(small):
        with _numerals(prover, done, hole=v):
            context = prover.render(x)
        if "lit_hole" not in context:
            continue
        done.add(v)
        with _numerals(prover, done):
            after = prover.render(x)
        step = f"Equal.cong(Nat, R, lit_hole => {context}, n({prove._nat(em.sid[v])}), {prove._nat(v)}, lit_{v})"
        proof = step if proof is None else f"Equal.trans(R, {first}, {before}, {after}, {proof}, {step})"
        before = after
    return proof


def _written_out(left, right, axes, prover) -> str | None:
    original = left, right
    em = prover.emitter
    small = {v for v in _literals(left) | _literals(right)
             if v <= prove.SMALL and f"lit_{v}" in prover.known and v in em.sid}
    if not (_short(left, small) or _short(right, small)):
        return None
    # first the usual normal form, with the sizes still opaque: indices rejoined (`qr_`, `qq_`)
    checkpoint = len(prover.helpers)
    normalizer = normal._Normalizer(prover, expand=False)
    left, nl = normalizer.norm(left, list(axes))
    right, nr = normalizer.norm(right, list(axes))
    lits = _literals(left) | _literals(right)
    small = {v for v in lits if v <= prove.SMALL and f"lit_{v}" in prover.known and v in em.sid}
    unfold = _Unfold(small, lits - small)
    try:
        wl, wr = unfold(left), unfold(right)
    except _GiveUp:
        del prover.helpers[checkpoint:]
        return None
    pl, pr = _plain(wl), _plain(wr)
    if _nodes(pl) + _nodes(pr) > WRITTEN_OUT_NORMALIZED:
        del prover.helpers[checkpoint:]
        return None
    concrete = small | unfold.made
    with _numerals(prover, concrete):
        middle = normal.proof(pl, pr, axes, prover)
        fix_l = prover._expr_index_eq(wl, pl) if middle is not None else None
        fix_r = prover._expr_index_eq(wr, pr) if middle is not None else None
        if middle is None or fix_l is None or fix_r is None:
            del prover.helpers[checkpoint:]
            return None
        text = {k: prover.render(v) for k, v in (("wl", wl), ("pl", pl), ("pr", pr), ("wr", wr))}
    to_l, to_r = _to_numerals(prover, left, small), _to_numerals(prover, right, small)
    a, b = prover.render(original[0]), prover.render(original[1])
    ln, rn = prover.render(left), prover.render(right)
    # the left side, in normal form -> (numerals) ~ wl (computation) -> pl -> pr -> wr ~ (numerals)
    # the right side in normal form -> the right side
    chain = [(ln, nl), (text["wl"], to_l), (text["pl"], None if fix_l == "{==}" else fix_l),
             (text["pr"], None if middle == "{==}" else middle),
             (text["wr"], None if fix_r == "{==}" else f"Equal.sym(R, {text['wr']}, {text['pr']}, {fix_r})"),
             (rn, None if to_r is None else f"Equal.sym(R, {rn}, {text['wr']}, {to_r})"),
             (b, None if nr is None else f"Equal.sym(R, {b}, {rn}, {nr})")]
    out, here = None, a
    for there, step in chain:
        if step is None:
            # the same term by computation: Bend evaluates both sides of the next step
            here = there
            continue
        out = step if out is None else f"Equal.trans(R, {a}, {here}, {there}, {out}, {step})"
        here = there
    return out or "{==}"


def written_out(left, right, axes, prover) -> str | None:
    """A proof of {left == right : R} through both sides written out, or None.

    A kernel writes a short reduction out term by term: nvcc unrolls a row maximum into a chain
    of `max.f32` (each the one-term maximum max[k:1](init=a, b)), a sum of sums into one long
    addition, a maximum's start into the sum it starts from. The spec keeps the reduction. In
    Bend a reduction over a numeral computes: `P.sum(add, z, f, 3n)` is
    add(add(add(z, f(0n)), f(1n)), f(2n)), and for a maximum `add` is the combiner
    b + relu(a - b). Only the claim's sizes are opaque, `n(id)`; `lit_v` says which numeral
    each one is.

    So each side is taken, by congruence on `lit_v`, to the same text with its small literals
    as numerals. That text is, by computation, the side with every reduction over a numeral
    written out (`_Unfold`); Bend checks the step by evaluating both. Indices a + 0 that the
    writing out leaves are a (`Lem.add_zero_r`). The two written-out sides then go to the
    ordinary normalizer (`normal.proof`), still with numerals.

    Nothing here is trusted: the result is a proof term that Bend checks.
    Tried once per law, last, with a search budget of its own."""
    checkpoint, remaining = len(prover.helpers), prover.remaining
    prover.remaining = WRITTEN_OUT_SEARCH
    try:
        found = _written_out(left, right, axes, prover)
    except (prove.Unsupported, RecursionError, KeyError):
        found = None
    finally:
        prover.remaining = remaining
    if found is None:
        del prover.helpers[checkpoint:]
    return found
