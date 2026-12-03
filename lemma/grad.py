"""Reverse-mode differentiation, as transformation rules on the core calculus.

There are no per-operation gradients.  One rule covers every definition
`out[i...] = body`: for each read `T[e...]` inside `body`,

    dT[a...] += sum over i..., k...  of  [e == a] * dout[i...] * d body / d read

where k... are the sum variables around the read.  An index that is a plain
variable is then substituted away (`sum_k [k == a] f(k) = f(a)`); any other
index (a label lookup, a constant) stays as an explicit `[e == a]`.

Conventions pinned here: relu'(x) = step(x), so relu'(0) = 0.
"""
from __future__ import annotations

from . import core
from .core import (Add, Const, Expr, Fn, IVar, Mul, Neg, Rand, Read, Select, Sum, add, mul, neg)
from .tensor import PARAMS, Tensor, Value, build, fresh


def _dfn(name: str, x: Expr) -> Expr:
    if name == "exp":
        return Fn("exp", x)
    if name == "log":
        return Fn("recip", x)
    if name == "recip":
        r = Fn("recip", x)
        return neg(mul(r, r))
    if name == "sqrt":
        return mul(Const(0.5), Fn("recip", Fn("sqrt", x)))
    if name == "relu":
        return Fn("step", x)
    if name == "step":
        return core.ZERO
    raise ValueError(name)


def adjoints(e: Expr, seed: Expr, binders: tuple, want: set[str], out: list) -> None:
    """Collect (read, d result / d read, enclosing sum binders) for wanted tensors."""
    if isinstance(e, (Const, Rand)):
        return
    if isinstance(e, Read):
        if e.tensor in want:
            out.append((e, seed, binders))
    elif isinstance(e, Add):
        adjoints(e.a, seed, binders, want, out)
        adjoints(e.b, seed, binders, want, out)
    elif isinstance(e, Mul):
        adjoints(e.a, mul(seed, e.b), binders, want, out)
        adjoints(e.b, mul(seed, e.a), binders, want, out)
    elif isinstance(e, Neg):
        adjoints(e.a, neg(seed), binders, want, out)
    elif isinstance(e, Fn):
        adjoints(e.a, mul(seed, _dfn(e.name, e.a)), binders, want, out)
    elif isinstance(e, Sum):
        adjoints(e.init, seed, binders, want, out)
        adjoints(e.body, seed, binders + ((e.var, e.size),), want, out)
    elif isinstance(e, Select):
        adjoints(e.a, Select(e.i, e.j, seed, core.ZERO), binders, want, out)
        adjoints(e.b, Select(e.i, e.j, core.ZERO, seed), binders, want, out)
    else:
        raise TypeError(e)


def _contribution(out: Value, gout: Value | None, read: Read, adj: Expr, binders: tuple, target: Value) -> Value:
    """One term of d target, from one read of `target` inside `out`'s definition."""
    def f(*a):
        summed = dict(zip(out.vars, out.shape)) | dict(binders)
        m: dict[str, core.IExpr] = {}
        deltas = []
        for e, am, n in zip(read.idx, a, target.shape):
            if isinstance(e, IVar) and e.name in summed and e.name not in m and summed[e.name] == n:
                m[e.name] = am
            else:
                deltas.append((e, am))
        body = core.subst(adj, m)
        if gout is not None:
            body = mul(Read(gout.name, tuple(m.get(v, IVar(v)) for v in out.vars)), body)
        for e, am in deltas:
            body = Select(core.subst_i(e, m), am, body, core.ZERO)
        for v, n in reversed([(v, n) for v, n in summed.items() if v not in m]):
            body = Sum(v, n, body)
        return body

    parents = dict(out.parents)
    if gout is not None:
        parents[gout.name] = gout
    # the adjoint may read any tensor `out` reads, plus dout
    return build(target.shape, f, list(parents.values()))


def _rename(e: Expr, vars: tuple[str, ...]) -> tuple[Expr, tuple[str, ...], dict]:
    """Give a definition's variables fresh names, so substitution can't capture."""
    m = {v: IVar(fresh("g")) for v in vars}

    def g(x: Expr) -> Expr:
        if isinstance(x, Sum):
            v = fresh("g")
            m[x.var] = IVar(v)
            return Sum(v, x.size, g(x.body), g(x.init))
        if isinstance(x, (Add, Mul)):
            return type(x)(g(x.a), g(x.b))
        if isinstance(x, Neg):
            return Neg(g(x.a))
        if isinstance(x, Fn):
            return Fn(x.name, g(x.a))
        if isinstance(x, Select):
            return Select(core.subst_i(x.i, m), core.subst_i(x.j, m), g(x.a), g(x.b))
        return core.subst(x, m)

    body = g(e)
    return body, tuple(m[v].name for v in vars), m


class Unproved(RuntimeError):
    """Bend did not derive that the gradients are the derivative of the loss."""

    def __init__(self, reason, result):
        super().__init__(f"the gradients were not proved: {reason}")
        self.result = result


def backward(loss: Tensor, *, check: bool = False, prove: bool = False) -> None:
    """Accumulate d loss / d p into p.grad for every parameter p the loss depends on.

    A parameter is a tensor held by an `nn.Module`. With check=True, compare
    two forward directional derivatives before committing the new gradients.
    With prove=True, commit them only if Bend proves that they are the
    derivative of the loss (`lemma.gradproof`); a refusal raises `Unproved`.
    """
    if loss.shape != () or loss.kind != "real":
        raise ValueError("backward() needs a real scalar")
    from .nn import _refresh_list_parameters
    _refresh_list_parameters()
    cells: dict[str, Tensor] = {}
    for p in PARAMS:
        if cells.setdefault(p._v.name, p) is not p:
            raise RuntimeError("two parameters hold the same value, so their gradients cannot be told apart; "
                               "to tie weights, store the same Tensor in both places")

    # which values lie on a path from a parameter to the loss
    order: list[Value] = []
    needs: dict[str, bool] = {}

    def visit(v: Value) -> bool:
        if v.name in needs:
            return needs[v.name]
        if v.name in cells:
            needs[v.name] = True
            return True
        needs[v.name] = False
        if v.body is None or v.stop_gradient:
            return False
        r = False
        for p in v.parents.values():
            r = visit(p) or r
        needs[v.name] = r
        if r:
            order.append(v)
        return r

    root = loss._v
    if check:
        from .gradcheck import check_backward
    trace = None
    if prove:
        from . import gradproof
        trace = gradproof.Trace()

    def proved(updates):
        if prove:
            result = gradproof.check(root, cells, updates, trace)
            if not result.ok:
                raise Unproved(result.reason, result)
    if root.name in cells:                       # d p / d p = 1
        p = cells[root.name]
        one = Tensor(build((), lambda: core.ONE, []))
        if check:
            check_backward(root, cells, {root.name: one._v})
        proved({root.name: one._v})
        p.grad = one if p.grad is None else p.grad + one
        return
    if not visit(root):
        if check:
            check_backward(root, cells, {})
        proved({})
        return
    want = {n for n, b in needs.items() if b}
    values = {v.name: v for v in order}
    for v in order:
        values.update(v.parents)

    grads: dict[str, list[Value]] = {}

    def total(name: str) -> Value | None:
        gs = grads.get(name)
        if not gs:
            return None
        if len(gs) == 1:
            return gs[0]

        def f(*i):
            e: Expr = core.ZERO
            for g in gs:
                e = add(e, Read(g.name, i))
            return e

        s = build(gs[0].shape, f, gs)
        if trace is not None:
            trace.totals[name] = (list(gs), s)
        grads[name] = [s]
        return s

    for v in reversed(order):
        gout = None if v is root else total(v.name)
        if v is not root and gout is None:
            continue
        body, vars, _ = _rename(v.body, v.vars)
        shadow = Value.__new__(Value)
        shadow.name, shadow.shape, shadow.kind = v.name, v.shape, v.kind
        shadow.vars, shadow.body, shadow.parents, shadow.data = vars, body, v.parents, v.data
        found: list = []
        adjoints(body, core.ONE, (), want, found)
        made = []
        for read, adj, binders in found:
            target = values[read.tensor]
            contribution = _contribution(shadow, gout, read, adj, binders, target)
            grads.setdefault(read.tensor, []).append(contribution)
            made.append((read, adj, binders, contribution))
        if trace is not None:
            trace.steps.append((v, vars, body, gout, made))

    updates = {name: total(name) for name in grads if name in cells}
    if check:
        check_backward(root, cells, updates)
    proved(updates)
    for name, g in updates.items():
        p = cells[name]
        t = Tensor(g)
        p.grad = t if p.grad is None else p.grad + t


Tensor.backward = backward
