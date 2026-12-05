"""Instantiate checked reduction identities on unfolded, alpha-aligned IR."""
from __future__ import annotations

from dataclasses import replace

from . import core, prove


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
