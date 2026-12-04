"""Generate Bend certificates directly from the two tensor IR programs."""
from __future__ import annotations

from dataclasses import replace
import os
import re

from . import core, prove


# How many nodes one definition may unfold to before the proof writer gives up. Unfolding is
# how a claim is derived when the candidate names no tensor of the spec; a deep program
# unfolds to a large tree, and a larger tree only costs time. LEMMA_UNFOLD overrides it.
UNFOLD = int(os.environ.get("LEMMA_UNFOLD", 4_000_000))


class _Expander:
    """Inline private definitions, keeping inputs and shared tensors opaque as in laws()."""

    def __init__(self, program: core.Program, emitter: prove._Emitter):
        self.private = {d.name: d for d in program.defs if d.name not in emitter.tid}
        self.remaining = 0

    def expand(self, d: core.Def) -> core.Expr:
        self.remaining = UNFOLD
        env = {name: core.IVar(f"v{i}") for i, name in enumerate(d.vars)}
        return self._expr(d.body, env, 0)

    def _visit(self):
        # A small DAG of fused temporaries can unfold to an exponential tree.
        self.remaining -= 1
        if self.remaining < 0:
            raise prove.Unsupported("IR unfolding budget exceeded")

    def _index(self, x, env):
        self._visit()
        if isinstance(x, core.IVar):
            if x.name in env:
                # The replacement is already in the caller's scope. Count its
                # size, too, since substituting it several times duplicates it.
                return self._index(env[x.name], {})
            return x
        if isinstance(x, core.IBin):
            return core.IBin(x.op, self._index(x.a, env), self._index(x.b, env))
        if isinstance(x, core.IRead):
            return core.IRead(x.tensor, tuple(self._index(i, env) for i in x.idx))
        return x

    def _expr(self, x, env, depth):
        self._visit()
        if isinstance(x, core.Read):
            idx = tuple(self._index(i, env) for i in x.idx)
            d = self.private.get(x.tensor)
            if d is None:
                return core.Read(x.tensor, idx)
            return self._expr(d.body, dict(zip(d.vars, idx, strict=True)), depth)
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(self._expr(x.a, env, depth), self._expr(x.b, env, depth))
        if isinstance(x, (core.Neg, core.Fn)):
            return replace(x, a=self._expr(x.a, env, depth))
        if isinstance(x, core.Reduction):
            # Binding depth gives alpha-equivalent sums the same name even if
            # their siblings were reordered. v0, ... are reserved for free axes.
            var = f"j{depth}"
            body = self._expr(x.body, {**env, x.var: core.IVar(var)}, depth + 1)
            size = core.map_size(x.size, lambda n: self._index(n, env))
            return type(x)(var, size, body, self._expr(x.init, env, depth))
        if isinstance(x, core.Select):
            return core.Select(self._index(x.i, env), self._index(x.j, env),
                               self._expr(x.a, env, depth), self._expr(x.b, env, depth))
        if isinstance(x, core.Const):
            return x
        raise prove.Unsupported(f"cannot unfold {type(x).__name__}")


class _Prover:
    def __init__(self, emitter: prove._Emitter, laws: prove.Laws):
        self.emitter = emitter
        self.laws = laws
        self.helpers = []
        self.remaining = 0
        self.rendered: dict = {}
        # What is known about the index variables in scope: var -> (bound, name of the premise
        # that it is below the bound). The law's own variables are inside their axes when the
        # law says so; a reduction's variable is below its length inside `Lem.sum_cong_below`.
        self.facts: dict[str, tuple] = {}
        self.premises: list[tuple[str, str]] = []      # (name, type), in binding order
        self.pins_only = False

    def render(self, x):
        # The expanded terms only read opaque tensors, common to both sides.
        text = self.rendered.get(x)
        if text is None:
            text = self.rendered[x] = self.emitter.e(x, "S")
        return text

    def _term(self, left, right, axes):
        """Give a subproof a name if Bend rewrites need their own definition."""
        body = self.body(left, right, axes)
        if body is None or ("\n" not in body and len(body) < 1024):
            return body
        return self.named(left, right, axes, body)

    def named(self, left, right, axes, body, premise=None):
        """State `left == right` as its own definition, proved by `body`. A `premise`
        (name, type, evidence) is one more argument, for a proof that takes a fact apart."""
        name = f"subproof{len(self.helpers)}"
        binders = [f"~{p}: {ty}" for p, ty in self.laws.declarations]
        binders.extend(f"+{v}: Nat" for v in axes)
        args = [f"~{p}" for p in self.laws.params] + list(axes)
        for p, ty in self.premises:
            binders.append(f"+{p}: {ty}")
            args.append(p)
        if premise is not None:
            binders.append(f"{premise[0]}: {premise[1]}")
            args.append(premise[2])
        claim = f"{{{self.render(left)} == {self.render(right)} : R}}"
        self.helpers.append(f"def {name}({', '.join(binders)}) -> {claim}:\n  {body}\n")
        return f"{name}({', '.join(args)})"

    def spend(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise prove.Unsupported("proof search budget exceeded")

    def body(self, left, right, axes):
        from . import algebra, normal, sumproof

        self.spend()
        if left == right:
            return "{==}"
        term = sumproof.proof(left, right, self.emitter)
        if term is not None:
            return term
        if type(left) is type(right):
            # Try rewriting under the common operation first. A failed
            # decomposition may still be solved by regrouping the whole term.
            checkpoint = len(self.helpers)
            result = self._congruence(left, right, axes)
            if result is not None:
                return result
            del self.helpers[checkpoint:]
        return algebra.proof(left, right, self.render) or normal.proof(left, right, axes, self)

    def _congruence(self, left, right, axes):
        if isinstance(left, core.Reduction):
            if (left.size, left.init) != (right.size, right.init):
                return None
            var = left.var   # both sides have been alpha-renamed at this depth
            proof = self._term(left.body, right.body, axes + [var])
            if proof is None:
                return None
            size = self.emitter.i(core.size_expr(left.size))
            return (f"Lem.sum_cong(~R, ~{self.emitter.combine(left)}, ~({self.render(left.init)}), "
                    f"~(+{var} => {self.render(left.body)}), ~(+{var} => {self.render(right.body)}), "
                    f"~(+{var} => {proof}), {size})")
        if isinstance(left, core.Fn) and left.name != right.name:
            return None
        if isinstance(left, core.Select) and (left.i, left.j) != (right.i, right.j):
            return None
        if isinstance(left, (core.Neg, core.Fn)):
            children = ["a"]
        elif isinstance(left, (core.Add, core.Mul, core.Select)):
            children = ["a", "b"]
        else:
            return None

        term = None
        current = left
        args = [self.render(getattr(left, field)) for field in children]
        for i, field in enumerate(children):
            after = getattr(right, field)
            if getattr(current, field) == after:
                continue
            subproof = self._term(getattr(current, field), after, axes)
            if subproof is None:
                return None
            context = self.emitter.operation(left, *[("u" if j == i else a) for j, a in enumerate(args)])
            dest = replace(current, **{field: after})
            step = f"Equal.cong(R, R, u => {context}, {args[i]}, {self.render(after)}, {subproof})"
            if term is None:
                term = step
            else:
                term = (f"Equal.trans(R, {self.render(left)}, {self.render(current)}, "
                        f"{self.render(dest)}, {term}, {step})")
            current = dest
            args[i] = self.render(after)
        return term


    # -- the last term of a sum of a + 1 terms ----------------------------------------------

    def peeled(self, left, right, axes):
        """A second try at `left == right`, after writing each sum of a + 1 terms as the sum
        of its first a terms plus the term at a. A kernel that carries a running value adds
        one term to what it had, where the spec sums the first t + 1 terms again. Needs the
        value of the literal 1 (`lit_1`). The shorter sums are then read once more for
        variables that their new bounds leave only 0 to be (`_pinned`)."""
        if "lit_1" not in self._known():
            return None
        a, pa = self.peel(left)
        b, pb = self.peel(right)
        if pa is None and pb is None:
            return None
        saved, self.pins_only = self.pins_only, True
        try:
            a0, qa = self.strip(a, axes)
            b0, qb = self.strip(b, axes)
        finally:
            self.pins_only = saved
        middle = self.body(a0, b0, axes) if a0 != b0 else None
        if middle is None and a0 != b0:
            return None
        return self.chain([left, a, a0, b0, b, right],
                          [pa, qa, middle, self.sym(b, b0, qb), self.sym(right, b, pb)])

    def sym(self, a, b, p):
        """From a proof of {a == b}, one of {b == a}; None stays None (the same term)."""
        return None if p is None else f"Equal.sym(R, {self.render(a)}, {self.render(b)}, {p})"

    def chain(self, terms, proofs):
        """A proof of {terms[0] == terms[-1]} from proofs of each step; a step whose proof is
        None is between two spellings of one term. None if every step is."""
        last, out, right = terms[-1], None, terms[-1]
        for left, p in zip(reversed(terms[:-1]), reversed(proofs)):
            if p is None:
                continue
            out = p if out is None else (f"Equal.trans(R, {self.render(left)}, {self.render(right)}, "
                                         f"{self.render(last)}, {p}, {out})")
            right = left
        return out

    def peel(self, x):
        """`x` with every sum of a + 1 terms outside other reductions peeled, and a proof of
        {x == new : R}, or (x, None)."""
        em = self.emitter
        if isinstance(x, core.Sum) and _plus_one_size(x.size):
            a = x.size.a
            fewer = core.Sum(x.var, core.literal(a), x.body, x.init)
            new = core.Add(fewer, core.subst(x.body, {x.var: a}))
            one, at = em.i(core.IConst(1)), em.i(a)
            size = (f"Equal.trans(Nat, Nat.add({at}, {one}), Nat.add({at}, 1n), 1n+{at}, "
                    f"Equal.cong(Nat, Nat, u => Nat.add({at}, u), {one}, 1n, lit_1), Lem.add_one_r({at}))")
            # at 1 + a terms the sum unfolds, by computation, to the sum of a terms plus the term at a
            return new, (f"Equal.cong(Nat, R, m => P.sum(~R, ~add, ~({self.render(x.init)}), "
                         f"~(+{x.var} => {self.render(x.body)}), m), Nat.add({at}, {one}), 1n+{at}, {size})")
        if isinstance(x, (core.Neg, core.Fn)):
            a, p = self.peel(x.a)
            if p is None:
                return x, None
            return replace(x, a=a), (f"Equal.cong(R, R, u => {em.operation(x, 'u')}, {self.render(x.a)}, "
                                     f"{self.render(a)}, {p})")
        if isinstance(x, (core.Add, core.Mul, core.Select)):
            a, pa = self.peel(x.a)
            b, pb = self.peel(x.b)
            if pa is None and pb is None:
                return x, None
            xa, xb, ya, yb = self.render(x.a), self.render(x.b), self.render(a), self.render(b)
            mid, new = replace(x, a=a), replace(x, a=a, b=b)
            first = None if pa is None else f"Equal.cong(R, R, u => {em.operation(x, 'u', xb)}, {xa}, {ya}, {pa})"
            second = None if pb is None else f"Equal.cong(R, R, u => {em.operation(x, ya, 'u')}, {xb}, {yb}, {pb})"
            if first is None or second is None:
                return new, first or second
            return new, f"Equal.trans(R, {self.render(x)}, {self.render(mid)}, {self.render(new)}, {first}, {second})"
        return x, None

    # -- remainders that are no-ops where they are read -------------------------------------

    def strip(self, x, axes):
        """Rewrite every index `y % b` in `x` whose y is below b where it is read (`lo_b`) to y.
        Return the new expression and a proof of {x == new : R}, or None when nothing changed."""
        em = self.emitter
        if isinstance(x, core.Read):
            current, proof = x, None
            for axis in range(len(x.idx)):
                while True:
                    hit = self._pinned(current.idx[axis])
                    if hit is None and not self.pins_only:
                        hit = self._joined(current.idx[axis]) or self._remainder(current.idx[axis])
                    if hit is None:
                        break
                    old, plain, equal = hit
                    hole = core.Read(current.tensor, current.idx[:axis] + (_put(current.idx[axis], old, core.IVar("u")),)
                                     + current.idx[axis + 1:])
                    # 0 * c and 0 + y left behind are read by Bend as they compute
                    dest = core.Read(current.tensor, current.idx[:axis] + (_computed(_put(current.idx[axis], old, plain)),)
                                     + current.idx[axis + 1:])
                    step = f"Equal.cong(Nat, R, u => {self.render(hole)}, {em.i(old)}, {em.i(plain)}, {equal})"
                    proof = step if proof is None else (f"Equal.trans(R, {self.render(x)}, {self.render(current)}, "
                                                        f"{self.render(dest)}, {proof}, {step})")
                    current = dest
            return current, proof
        if isinstance(x, (core.Neg, core.Fn)):
            a, p = self.strip(x.a, axes)
            if p is None:
                return x, None
            new = replace(x, a=a)
            hole = em.operation(x, "u")
            return new, f"Equal.cong(R, R, u => {hole}, {self.render(x.a)}, {self.render(a)}, {p})"
        if isinstance(x, (core.Add, core.Mul, core.Select)):
            a, pa = self.strip(x.a, axes)
            b, pb = self.strip(x.b, axes)
            if pa is None and pb is None:
                return x, None
            xa, xb, ya, yb = self.render(x.a), self.render(x.b), self.render(a), self.render(b)
            mid = replace(x, a=a)
            new = replace(x, a=a, b=b)
            first = None if pa is None else f"Equal.cong(R, R, u => {em.operation(x, 'u', xb)}, {xa}, {ya}, {pa})"
            second = None if pb is None else f"Equal.cong(R, R, u => {em.operation(x, ya, 'u')}, {xb}, {yb}, {pb})"
            if first is None or second is None:
                return new, first or second
            return new, (f"Equal.trans(R, {self.render(x)}, {self.render(mid)}, {self.render(new)}, {first}, {second})")
        if isinstance(x, core.Reduction):
            init, pi = self.strip(x.init, axes)
            var = x.var
            size = em.i(core.size_expr(x.size))
            below = f"below_{var}"
            self.facts[var] = (core.size_expr(x.size), below)
            self.premises.append((below, f"{{Nat.is_lt({var}, {size}) == True{{}} : Bool}}"))
            try:
                body, p = self.strip(x.body, axes + [var])
                if p is not None and ("\n" in p or len(p) >= 1024):
                    p = self.named(x.body, body, axes + [var], p)
            finally:
                self.premises.pop()
                del self.facts[var]
            started = replace(x, init=init)
            first = None if pi is None else (
                f"Equal.cong(R, R, u => P.sum(~R, ~{em.combine(x)}, ~(u), ~(+{var} => {self.render(x.body)}), {size}), "
                f"{self.render(x.init)}, {self.render(init)}, {pi})")
            if p is None:
                return started, first
            new = replace(started, body=body)
            rest = self._terms(started, new, var, size, below, p)
            if first is None:
                return new, rest
            return new, f"Equal.trans(R, {self.render(x)}, {self.render(started)}, {self.render(new)}, {first}, {rest})"
        return x, None

    def _terms(self, x, new, var, size, below, p):
        """x and new differ in their terms only, by p (which may use that var is below size)."""
        em = self.emitter
        if re.search(rf"\b{below}\b", p):
            return (f"Lem.sum_cong_below(~R, ~{em.combine(x)}, ~({self.render(x.init)}), "
                    f"~(+{var} => {self.render(x.body)}), ~(+{var} => {self.render(new.body)}), "
                    f"{size}, (+{var} => +{below} => {p}))")
        return (f"Lem.sum_cong(~R, ~{em.combine(x)}, ~({self.render(x.init)}), "
                f"~(+{var} => {self.render(x.body)}), ~(+{var} => {self.render(new.body)}), "
                f"~(+{var} => {p}), {size})")

    def _remainder(self, i):
        """An occurrence `y % b` in the index i with y provably below b: (it, y, proof of {it == y : Nat})."""
        if isinstance(i, core.IBin):
            if (i.op == "%" and isinstance(i.b, core.IConst) and f"lo_{i.b.value}" in self._known()):
                # 0 * c + y is y by computation: Bend reads both the same way
                y = _computed(i.a)
                lt = self._below(y, i.b.value)
                if lt is not None:
                    return i, y, f"lo_{i.b.value}({self.emitter.i(i.a)}, {lt})"
            return self._remainder(i.a) or self._remainder(i.b)
        return None

    def _pinned(self, i):
        """A variable in the index i that its bounds leave only 0 to be: (it, 0, proof of {it == 0n})."""
        if isinstance(i, core.IVar):
            zero = self._zero(i)
            return None if zero is None else (i, core.IConst(0), zero)
        if isinstance(i, core.IBin):
            return self._pinned(i.a) or self._pinned(i.b)
        return None

    def _zero(self, v):
        """{v == 0n : Nat} when v is below 1, or below a variable that is below 2."""
        if v.name not in self.facts:
            return None
        bound, premise = self.facts[v.name]
        lt1 = None
        if bound == core.IConst(1):
            lt1 = self._literal_bound(v.name, 1, premise)
        elif isinstance(bound, core.IVar) and bound.name in self.facts:
            outer, second = self.facts[bound.name]
            if outer == core.IConst(2):
                lt2 = self._literal_bound(bound.name, 2, second)
                if lt2 is not None:
                    lt1 = f"Lem.lt_pred({v.name}, {bound.name}, 1n, {premise}, {lt2})"
        return None if lt1 is None else f"Lem.lt_one_zero({v.name}, {lt1})"

    def _literal_bound(self, v, b, premise):
        """From {is_lt(v, n(b)) == True}, {is_lt(v, bn) == True} by `lit_b`."""
        if f"lit_{b}" not in self._known():
            return None
        nb = self.emitter.i(core.IConst(b))
        turn = f"Equal.cong(Nat, Bool, u => Nat.is_lt({v}, u), {nb}, {b}n, lit_{b})"
        return (f"Equal.trans(Bool, Nat.is_lt({v}, {b}n), Nat.is_lt({v}, {nb}), True{{}}, "
                f"Equal.sym(Bool, Nat.is_lt({v}, {nb}), Nat.is_lt({v}, {b}n), {turn}), {premise})")

    def _joined(self, i):
        """An occurrence (y / b) * b + y % b in the index i: (it, y, proof of {it == y : Nat}) by `qr_b`."""
        from . import normal
        found = normal._joined(i)
        if found is None or f"qr_{found[2]}" not in self._known():
            return None
        old, y, b, quotient_first = found
        em = self.emitter
        equal = f"qr_{b}({em.i(y)})"
        if not quotient_first:               # spelled y % b + (y / b) * b
            times = core.IBin("*", core.IBin("//", y, core.IConst(b)), core.IConst(b))
            rest = core.IBin("%", y, core.IConst(b))
            standard = core.IBin("+", times, rest)
            equal = (f"Equal.trans(Nat, {em.i(old)}, {em.i(standard)}, {em.i(y)}, "
                     f"Lem.add_comm({em.i(rest)}, {em.i(times)}), {equal})")
        return old, y, equal

    def _known(self):
        return {name for name, _ in self.laws.declarations}

    def _below(self, x, b, depth=0):
        """A proof of {Nat.is_lt(x, n(b)) == True{} : Bool} from the facts in scope, or None."""
        if depth > 8:
            return None
        em = self.emitter
        nb = em.i(core.IConst(b))
        known = self._known()
        if isinstance(x, core.IConst) and 0 < x.value < b and f"lit_{x.value}" in known and f"lit_{b}" in known:
            # two literals: their values decide it
            c, nc = x.value, em.i(x)
            first = f"Equal.cong(Nat, Bool, u => Nat.is_lt(u, {nb}), {nc}, {c}n, lit_{c})"
            second = f"Equal.cong(Nat, Bool, u => Nat.is_lt({c}n, u), {nb}, {b}n, lit_{b})"
            both = (f"Equal.trans(Bool, Nat.is_lt({nc}, {nb}), Nat.is_lt({c}n, {nb}), Nat.is_lt({c}n, {b}n), "
                    f"{first}, {second})")
            return f"Equal.trans(Bool, Nat.is_lt({nc}, {nb}), Nat.is_lt({c}n, {b}n), True{{}}, {both}, {{==}})"
        if x == core.IConst(0):
            # every size is at least 1 (`n_succ`)
            k = prove._nat(em.sid[b])
            turn = (f"Equal.cong(Nat, Bool, u => Nat.is_lt(0n, u), 1n+np({k}), {nb}, "
                    f"Equal.sym(Nat, {nb}, 1n+np({k}), n_succ({k})))")
            return f"Equal.sym(Bool, True{{}}, Nat.is_lt(0n, {nb}), {turn})"
        if isinstance(x, core.IVar) and x.name in self.facts:
            bound, premise = self.facts[x.name]
            if bound == core.IConst(b):
                return premise
            if isinstance(bound, core.IVar):
                inner = self._below(bound, b, depth + 1)
                if inner is not None:
                    return f"Lem.lt_lt_trans({x.name}, {bound.name}, {nb}, {premise}, {inner})"
                return None
            # below w + 1, with w below b: below b
            if _plus_one(bound) and "lit_1" in known:
                inner = self._below(bound.a, b, depth + 1)
                if inner is None:
                    return None
                w = em.i(bound.a)
                plain = (f"Equal.trans(Bool, Nat.is_lt({x.name}, Nat.add({w}, 1n)), Nat.is_lt({x.name}, {em.i(bound)}), "
                         f"True{{}}, Equal.cong(Nat, Bool, u => Nat.is_lt({x.name}, u), Nat.add({w}, 1n), {em.i(bound)}, "
                         f"{self._one_back(w)}), {premise})")
                return f"Lem.lt_below_add_one({x.name}, {w}, {nb}, {plain}, {inner})"
            return None
        # y + 1 below b, with y below some w that is below b: 1 + y is below 1 + w, so below b
        if _plus_one(x) and "lit_1" in known and isinstance(x.a, core.IVar) and x.a.name in self.facts:
            y = x.a.name
            bound, premise = self.facts[y]
            if not isinstance(bound, core.IVar):
                return None
            inner = self._below(bound, b, depth + 1)
            if inner is None:
                return None
            # premise: {is_lt(y, w) == True}, which is {is_lt(1 + y, 1 + w) == True} by computation
            succ = f"Lem.lt_below_succ(1n+{y}, {bound.name}, {nb}, {premise}, {inner})"
            back = (f"Equal.cong(Nat, Bool, u => Nat.is_lt(u, {nb}), Nat.add({y}, 1n), {em.i(x)}, "
                    f"{self._one_back(y)})")
            via = (f"Equal.trans(Bool, Nat.is_lt(Nat.add({y}, 1n), {nb}), Nat.is_lt(1n+{y}, {nb}), True{{}}, "
                   f"Equal.cong(Nat, Bool, u => Nat.is_lt(u, {nb}), Nat.add({y}, 1n), 1n+{y}, Lem.add_one_r({y})), {succ})")
            return (f"Equal.trans(Bool, Nat.is_lt({em.i(x)}, {nb}), Nat.is_lt(Nat.add({y}, 1n), {nb}), True{{}}, "
                    f"Equal.sym(Bool, Nat.is_lt(Nat.add({y}, 1n), {nb}), Nat.is_lt({em.i(x)}, {nb}), {back}), {via})")
        return None

    def _one_back(self, w):
        """{Nat.add(w, 1n) == Nat.add(w, n(1)) : Nat}, from `one`."""
        one = self.emitter.i(core.IConst(1))
        return f"Equal.cong(Nat, Nat, u => Nat.add({w}, u), 1n, {one}, Equal.sym(Nat, {one}, 1n, lit_1))"


def _closed_form_law(name: str, laws: prove.Laws, s: _Expander, c: _Expander, prover: _Prover) -> str:
    """The proof that a closed form satisfies an equation of its recurrence (`recur`,
    `prove._laws`): `rec<side>_<tensor>_base` or `rec<side>_<tensor>_step`."""
    from . import recur

    side, part = name[3], name.rsplit("_", 1)[1]
    tensor = name[5:-len(part) - 1]
    d = core.canon(laws.solved[(side, tensor)])
    form = recur.closed(d)
    if form is None:
        raise prove.Unsupported(f"{tensor} has no closed form")
    if part == "base":
        return "{==}"               # a sum of no terms is what it starts from, by computation
    row, rest = d.vars[0], d.vars[1:]
    expander = s if side == "S" else c
    prover.facts, prover.premises = {}, []

    def over(e):
        """The step, read over the closed form's own row."""
        if isinstance(e, core.Prev):
            return core.subst(form.body, dict(zip(rest, e.idx, strict=True)))
        if isinstance(e, (core.Const, core.Read)):
            return e
        if isinstance(e, (core.Add, core.Mul)):
            return type(e)(over(e.a), over(e.b))
        if isinstance(e, (core.Neg, core.Fn)):
            return replace(e, a=over(e.a))
        if isinstance(e, core.Reduction):
            return replace(e, init=over(e.init), body=over(e.body))
        if isinstance(e, core.Select):
            return replace(e, a=over(e.a), b=over(e.b))
        raise prove.Unsupported(f"cannot read {type(e).__name__} over a closed form")

    # One row on, the closed form is itself plus the term at the row: Bend computes that.
    left = expander.expand(core.Def(tensor, d.vars, d.shape, core.Add(form.body, form.term)))
    right = expander.expand(core.Def(tensor, d.vars, d.shape, over(d.body.step)))
    if left == right:
        return "{==}"
    return prover.body(left, right, list(d.vars)) or "{==}"


def _lockstep_law(name: str, laws: prove.Laws, s: _Expander, c: _Expander, prover: _Prover) -> str:
    """The proof of `eq_<tensor>_base` or `eq_<tensor>_step` for two recurrences in lockstep
    (`recur.pair`): equal bases, and equal steps over the same row before."""
    from . import recur

    part = name.rsplit("_", 1)[1]
    tensor = name[3:-len(part) - 1]
    sides = []
    prover.facts, prover.premises = {}, []
    for expander, d in zip((s, c), laws.lockstep[tensor]):
        d = core.canon(d)
        row = d.vars[0]
        if part == "base":
            body = core.subst(d.body.base, {row: core.IConst(0)})
        else:
            body = recur.over_row(d.body.step, lambda idx, row=row: core.Read(tensor, (core.IVar(row), *idx)))
        sides.append(expander.expand(core.Def(tensor, d.vars, d.shape, body)))
        axes = list(d.vars)
    left, right = sides
    if left == right:
        return "{==}"
    return prover.body(left, right, axes) or "{==}"


def _computed(i):
    """i with 0 * c written 0 and 0 + y written y: Nat.mul and Nat.add compute on their
    first argument, so Bend reads both the same way."""
    if isinstance(i, core.IBin):
        a, b = _computed(i.a), _computed(i.b)
        if i.op == "*" and a == core.IConst(0):
            return a
        if i.op == "+" and a == core.IConst(0):
            return b
        return core.IBin(i.op, a, b)
    return i


def _plus_one_size(size) -> bool:
    return (isinstance(size, core.IBin) and size.op == "+" and size.b == core.IConst(1))


def _plus_one(i):
    return isinstance(i, core.IBin) and i.op == "+" and i.b == core.IConst(1) and isinstance(i.a, core.IVar)


def _put(i, old, new):
    """The index i with the occurrences of `old` replaced by `new`."""
    if i == old:
        return new
    if isinstance(i, core.IBin):
        return core.IBin(i.op, _put(i.a, old, new), _put(i.b, old, new))
    return i


def synthesize(spec: core.Program, cand: core.Program, laws: prove.Laws, *, cuts=False) -> str:
    """Construct a certificate for every outstanding IR equation, or report the open goal.

    The caller must pass the result to prove.check(), which independently
    regenerates the claims from spec and cand and asks Bend to check the proof.
    """
    if laws.flat is not None:
        from . import recur
        # as the obligations read the two programs: a recurrence in lockstep under the spec's
        # name, common to both, and the others as their closed forms
        em = prove._Emitter(spec, recur.rename(cand, {old: new for new, old in laws.renamed.items()}), cuts,
                            also=set(laws.lockstep))
        spec, cand = laws.flat
    else:
        em = prove._Emitter(spec, cand, cuts)
    s, c = _Expander(spec, em), _Expander(cand, em)
    prover = _Prover(em, laws)
    definitions = []
    for name in laws.names:
        prover.remaining = 2048
        if name in laws.binders:
            try:
                body = (_closed_form_law if name.startswith("rec") else _lockstep_law)(name, laws, s, c, prover)
            except (RecursionError, prove.Unsupported) as e:
                reason = "IR nesting too deep" if isinstance(e, RecursionError) else str(e)
                raise prove.Unsupported(f"{name}: {reason}") from e
            definitions.append(f"def L.{name}({', '.join(laws.params + laws.binders[name])}):\n  {body}\n")
            continue
        tensor = name.removeprefix("eq_")
        axes = laws.vars[tensor]
        inside = laws.bounds.get(tensor, [])
        shape = spec.get(tensor).shape
        prover.facts = {v: (core.IConst(size), p) for v, size, (p, _) in zip(axes, shape, inside)}
        prover.premises = list(inside)
        try:
            left = s.expand(spec.get(tensor))
            right = c.expand(cand.get(tensor))
            plain, stripped = prover.strip(right, axes)
            # the spec side only has its pinned variables written 0 (`_pinned`)
            prover.pins_only = True
            try:
                base, pinned = prover.strip(left, axes)
            finally:
                prover.pins_only = False
            body = prover.body(base, plain, axes)
            if body is None and base != plain:
                body = prover.peeled(base, plain, axes)
            if pinned is not None:
                body = (f"Equal.trans(R, {prover.render(left)}, {prover.render(base)}, {prover.render(plain)}, "
                        f"{pinned}, {body or '{==}'})")
            if stripped is not None:
                # left == plain by the search, plain == right where every remainder is a no-op
                back = f"Equal.sym(R, {prover.render(right)}, {prover.render(plain)}, {stripped})"
                body = back if body is None else (f"Equal.trans(R, {prover.render(left)}, {prover.render(plain)}, "
                                                  f"{prover.render(right)}, {body}, {back})")
        except (RecursionError, prove.Unsupported) as e:
            reason = "IR nesting too deep" if isinstance(e, RecursionError) else str(e)
            raise prove.Unsupported(f"{name}: {reason}") from e
        if body is None:
            # Substitution can expose computations (e.g. select(0 == 0))
            # that Bend reduces itself. Only the checker can accept this step.
            body = "{==}"
        definitions.append(f"def L.{name}({', '.join(laws.params + axes + [p for p, _ in inside])}):\n  {body}\n")
    header = ["import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem",
              "import ./LAWS.bend as L", ""]
    return "\n".join(header + prover.helpers + definitions)
