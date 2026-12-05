"""Instantiate checked reduction identities on unfolded, alpha-aligned IR."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import replace

from . import core, normal, prove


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
        if isinstance(s, core.Sum) and isinstance(other, core.Add):
            term = _unrolled_sum(s, other, axes, prover)
            if term is not None:
                return prover.sym(s, other, term) if reverse else term
    return None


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
