"""Generate Bend certificates directly from the two tensor IR programs."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import os
import re

from . import core, normal, prove
from .core import IBin, IConst, IVar


# How many nodes one definition may unfold to before the proof writer gives up. Unfolding is
# how a claim is derived when the candidate names no tensor of the spec; a deep program
# unfolds to a large tree, and a larger tree only costs time. LEMMA_UNFOLD overrides it.
UNFOLD = int(os.environ.get("LEMMA_UNFOLD", 4_000_000))
# How many steps the proof search may take for one equation before it reports the goal open.
# A candidate that names no tensor of the spec (a JAX one, say) is one equation for the whole
# output, which can need more. LEMMA_SEARCH overrides it; a refusal then takes longer.
SEARCH = int(os.environ.get("LEMMA_SEARCH", 2048))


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
        self.failed_normalizations: set = set()
        self.unchanged_normalization_leaves: dict = {}
        # What is known about the index variables in scope: var -> (bound, name of the premise
        # that it is below the bound). The law's own variables are inside their axes when the
        # law says so; a reduction's variable is below its length inside `Lem.sum_cong_below`.
        self.facts: dict[str, tuple] = {}
        self.premises: list[tuple[str, str]] = []      # (name, type), in binding order
        self.known = set(laws.params)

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
        from . import algebra, sumproof

        self.spend()
        if left == right:
            return "{==}"
        term = sumproof.proof(left, right, self.emitter) or sumproof.unrolled(left, right, axes, self)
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
        return (self.lanes(left, right, axes)
                or algebra.proof(left, right, self.render) or self._normalize(left, right, axes)
                or self.blocked(left, right, axes) or self.appended(left, right, axes)
                or self.shifted_one(left, right, axes) or self.exchanged(left, right, axes))

    # -- a value chosen lane by lane ----------------------------------------------------------

    def lanes(self, left, right, axes):
        """`left == right` where one side chooses among b values by one index i,
        select(i == 0, a0, select(i == 1, a1, ... a(b-1))): what a store of b cells at once
        (a float2, an int4) leaves, lane k of the store holding value k. i is below b
        (`_below`: a remainder by b, `ml_b`, or a variable inside its axis), so it is one of
        0 to b - 1, and the other side is shown equal to each value in turn, read with i
        being that lane's number (`Lem.sel_split`, `Lem.eq_true`); in the last lane i is
        none of the others (`Lem.ge_step`, `Lem.lt_last`). Where i is the remainder y % b
        of a variable y, the other side is first read at y = (y / b) * b + y % b (`qr_b`).
        Needs the values of the literals 1 to b (`lit_`)."""
        chain, other, turned = right, left, False
        found = _lane_chain(chain)
        if found is None:
            chain, other, turned = left, right, True
            found = _lane_chain(chain)
        if found is None:
            return None
        i, arms = found
        b, em, known = len(arms), self.emitter, self.known
        if any(f"lit_{k}" not in known for k in range(1, b + 1)):
            return None
        below = self._below(i, b)
        if below is None:
            return None
        u, at_i = "lane", em.i(i)
        lit = [em.i(core.IConst(k)) for k in range(b)]
        if isinstance(i, core.IVar):
            def read(k, equal):
                """{other == other with i being k : R}, from `equal`: {i == k : Nat}."""
                hole, there = core.subst(other, {i.name: core.IVar(u)}), core.subst(other, {i.name: core.IConst(k)})
                return there, f"Equal.cong(Nat, R, {u} => {self.render(hole)}, {at_i}, {lit[k]}, {equal})"
        elif (isinstance(i, core.IBin) and i.op == "%" and isinstance(i.a, core.IVar) and i.b == core.IConst(b)
              and f"qr_{b}" in known):
            y = i.a.name
            blocks = core.IBin("*", core.IBin("//", i.a, i.b), i.b)
            whole = core.IBin("+", blocks, i)
            apart = core.subst(other, {y: whole})
            split = (f"Equal.cong(Nat, R, {u} => {self.render(core.subst(other, {y: core.IVar(u)}))}, {y}, "
                     f"{em.i(whole)}, Equal.sym(Nat, {em.i(whole)}, {y}, qr_{b}({y})))")

            def read(k, equal):
                hole = core.subst(other, {y: core.IBin("+", blocks, core.IVar(u))})
                there = core.subst(other, {y: core.IBin("+", blocks, core.IConst(k))})
                step = f"Equal.cong(Nat, R, {u} => {self.render(hole)}, {at_i}, {lit[k]}, {equal})"
                return there, self.chain([other, apart, there], [split, step])
        else:
            return None

        def lane(k, equal):
            """{other == arms[k] : R} where i is k."""
            there, moved = read(k, equal)
            rest = None if there == arms[k] else self._term(there, arms[k], axes)
            if rest is None and there != arms[k]:
                return None
            return self.chain([other, there, arms[k]], [moved, rest]) or "{==}"

        def number(k, text):
            """{i == k : Nat} with k as the programs write it, from the same of the numeral k."""
            if k == 0:
                return text
            return f"Equal.trans(Nat, {at_i}, {k}n, {lit[k]}, {text}, Equal.sym(Nat, {lit[k]}, {k}n, lit_{k}))"

        self.lane_count = n = getattr(self, "lane_count", 0) + 1
        hits, misses = [f"hit{n}_{k}" for k in range(b)], [f"miss{n}_{k}" for k in range(b)]
        # the last lane: i is not below 0, nor 0, so not below 1, ... not below b - 1; and below b
        above = f"Lem.lt_zero({at_i})"
        for k in range(b - 1):
            differs = misses[k]
            if k:
                differs = (f"Equal.trans(Bool, Nat.is_eq({at_i}, {k}n), Nat.is_eq({at_i}, {lit[k]}), False{{}}, "
                           f"Equal.cong(Nat, Bool, {u} => Nat.is_eq({at_i}, {u}), {k}n, {lit[k]}, "
                           f"Equal.sym(Nat, {lit[k]}, {k}n, lit_{k})), {differs})")
            above = f"Lem.ge_step({at_i}, {k}n, {above}, {differs})"
        inside = self._literal_bound(at_i, b, below)
        proof = lane(b - 1, number(b - 1, f"Lem.lt_last({at_i}, {b - 1}n, {inside}, {above})"))
        rest = arms[b - 1]
        for k in reversed(range(b - 1)):
            if proof is None:
                return None
            hit = lane(k, f"Lem.eq_true({at_i}, {lit[k]}, {hits[k]})")
            if hit is None:
                return None
            here = core.Select(i, core.IConst(k), arms[k], rest)
            proof = (f"Lem.sel_split(~R, Nat.is_eq({at_i}, {lit[k]}), {self.render(arms[k])}, {self.render(rest)}, "
                     f"{self.render(other)}, {hits[k]} => {hit}, {misses[k]} => {proof})")
            rest = here
        if proof is None or rest != chain:
            return None
        return self.sym(other, chain, proof) if turned else proof

    def exchanged(self, left, right, axes):
        """Sums nested the other way round on each side: sum over k of (sum over j of f) * g
        against sum over j of h * (sum over k of e), as in (a @ b) @ c against a @ (b @ c).
        Each side becomes one double sum (`double`), and the left one is exchanged."""
        a, b = self.double(left, axes), self.double(right, axes)
        if a is None or b is None:
            return None
        (outer, pa), (other, pb) = a, b
        if (outer.size, outer.body.size) != (other.body.size, other.size):
            return None
        k, j, term = outer.var, outer.body.var, outer.body.body
        swapped = normal._rename(core.Sum(j, outer.body.size, core.Sum(k, outer.size, term)),
                                 normal._Normalizer.depth(axes))
        rest = self.body(swapped, other, axes)
        if rest is None:
            return None
        em = self.emitter
        swap = (f"Lem.sum_swap(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
                f"~(+{k} => +{j} => {self.render(term)}), {em.i(core.size_expr(outer.size))}, "
                f"{em.i(core.size_expr(outer.body.size))})")
        proof = self.chain([left, outer, swapped, other, right], [pa, swap, rest, self.sym(right, other, pb)])
        return self.named(left, right, axes, proof)

    def double(self, s, axes):
        """`s` is a sum from zero whose term is a product holding one sum from zero: the
        double sum with the other factors moved into the inner one (`sum_scale`), and the
        proof. None for any other `s`."""
        from . import algebra

        if not (isinstance(s, core.Sum) and s.init == core.ZERO and isinstance(s.size, int)):
            return None
        factors = normal._factors(s.body)
        sums = [i for i, x in enumerate(factors)
                if isinstance(x, core.Sum) and x.init == core.ZERO and isinstance(x.size, int)]
        if len(sums) != 1 or len(factors) < 2:
            return None
        inner = factors[sums[0]]
        k = normal._product(factors[:sums[0]] + factors[sums[0] + 1:])
        grouped = core.Mul(k, inner)
        regroup = None
        if grouped != s.body:
            steps = algebra.proof(s.body, grouped, self.render)
            if steps is None:
                return None
            regroup = self.named(s.body, grouped, axes + [s.var], steps)
        moved = core.Sum(inner.var, inner.size, core.Mul(k, inner.body))
        em = self.emitter
        scale = (f"Lem.sum_scale(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, "
                 f"~(+{inner.var} => {self.render(inner.body)}), {em.i(core.size_expr(inner.size))}, "
                 f"{self.render(k)})")
        term = self.chain([s.body, grouped, moved], [regroup, self.sym(moved, grouped, scale)])
        p = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{s.var} => {self.render(s.body)}), "
             f"~(+{s.var} => {self.render(moved)}), ~(+{s.var} => {term}), {em.i(core.size_expr(s.size))})")
        return core.Sum(s.var, s.size, moved), p

    def _normalize(self, left, right, axes):
        key = (left, right, tuple(axes), self.normalization_scope())
        if key in self.failed_normalizations:
            return None
        result = normal.proof(left, right, axes, self)
        if result is None:
            self.failed_normalizations.add(key)
        return result

    def normalization_scope(self):
        return tuple(sorted(self.facts.items())), tuple(self.premises)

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
        if isinstance(left, core.Read):
            # the same tensor read at indices that are equal as numbers (`_nat_eq`)
            return self._expr_index_eq(left, right)
        if isinstance(left, core.Select) and (left.i, left.j) != (right.i, right.j):
            return self._condition_congruence(left, right, axes)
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


    def _condition_congruence(self, left, right, axes):
        """`left == right`, two selects whose conditions compare indices that are equal as
        numbers (`_nat_eq`: the digits of one spelled the other way, a sum in another order):
        the condition is moved to the right's, then the two arms are proved as usual."""
        em = self.emitter
        p_i = _nat_eq(em, left.i, right.i, self.known)
        p_j = _nat_eq(em, left.j, right.j, self.known)
        if p_i is None or p_j is None:
            return None
        a, b = self.render(left.a), self.render(left.b)
        mid, moved = replace(left, i=right.i), replace(left, i=right.i, j=right.j)
        proof = None
        if p_i != "{==}":
            proof = (f"Equal.cong(Nat, R, u => P.sel(~R, Nat.is_eq(u, {em.i(left.j)}), {a}, {b}), "
                     f"{em.i(left.i)}, {em.i(right.i)}, {p_i})")
        if p_j != "{==}":
            step = (f"Equal.cong(Nat, R, u => P.sel(~R, Nat.is_eq({em.i(right.i)}, u), {a}, {b}), "
                    f"{em.i(left.j)}, {em.i(right.j)}, {p_j})")
            proof = step if proof is None else (f"Equal.trans(R, {self.render(left)}, {self.render(mid)}, "
                                                f"{self.render(moved)}, {proof}, {step})")
        if moved == right:
            return proof
        rest = self._congruence(moved, right, axes)
        if rest is None:
            return None
        if proof is None:
            return rest
        return f"Equal.trans(R, {self.render(left)}, {self.render(moved)}, {self.render(right)}, {proof}, {rest})"

    # -- the last term of a sum of a + 1 terms ----------------------------------------------

    def peeled(self, left, right, axes):
        """A second try at `left == right`, after writing each sum of a + 1 terms as the sum
        of its first a terms plus the term at a. A kernel that carries a running value adds
        one term to what it had, where the spec sums the first t + 1 terms again. Needs the
        value of the literal 1 (`lit_1`). The shorter sums are then read once more for
        variables that their new bounds leave only 0 to be (`_pinned`)."""
        if "lit_1" not in self.known:
            return None
        a, pa = self.peel(left)
        b, pb = self.peel(right)
        if pa is None and pb is None:
            return None
        a0, qa = self.strip(a, axes)
        b0, qb = self.strip(b, axes)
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

    # -- a sum whose first terms were added up somewhere else ---------------------------------

    def appended(self, left, right, axes):
        """`whole == part`, where `whole` is a sum of N terms from zero and `part` starts at
        the sum of the first M of those terms (either as a sum's `init` or as `start + tail`)
        and adds the n terms after them, N being n + M."""
        candidates = []
        for w_cand, p_cand, fl in ((left, right, False), (right, left, True)):
            if not (isinstance(w_cand, core.Sum) and w_cand.init == core.ZERO):
                continue
            if isinstance(p_cand, core.Sum) and p_cand.init != core.ZERO:
                candidates.append((w_cand, p_cand, p_cand.init, p_cand, None, fl))
            elif isinstance(p_cand, core.Add):
                if isinstance(p_cand.b, core.Sum) and p_cand.b.init == core.ZERO:
                    candidates.append((w_cand, p_cand, p_cand.a, p_cand.b, "lr", fl))
                if isinstance(p_cand.a, core.Sum) and p_cand.a.init == core.ZERO:
                    candidates.append((w_cand, p_cand, p_cand.b, p_cand.a, "rl", fl))
        for whole, part, start, tail_sum, from_add, flipped in candidates:
            proof = self._try_appended(whole, part, start, tail_sum, from_add, axes)
            if proof is not None:
                if flipped:
                    proof = f"Equal.sym(R, {self.render(whole)}, {self.render(part)}, {proof})"
                return self.named(left, right, axes, proof)
        return None

    def _try_appended(self, whole, part, start, tail_sum, from_add, axes):
        em, j, r = self.emitter, whole.var, tail_sum.var
        total, count = core.size_expr(whole.size), core.size_expr(tail_sum.size)

        def at(i):
            return core.subst(whole.body, {j: i})

        zero = "~(c(0n))"
        for offset in _offsets(tail_sum.body, r):
            shifted = at(IBin("+", offset, IVar(r)))
            body_eq = self._expr_index_eq(shifted, tail_sum.body)
            if body_eq is None:
                continue
            m, n = em.i(offset), em.i(count)
            sizes = self._quotient_and_remainder(count, offset, total)
            if sizes is None:
                continue
            first = core.Sum(j, core.literal(offset), whole.body)
            f = f"~(+{j} => {self.render(whole.body)})"
            if start == first:
                prefix = None
            else:
                prefix = self.body(first, start, axes) or self._split_and_match(first, start, at, f, axes)
                if prefix is None:
                    continue
            tail = f"P.sum(~R, ~add, {zero}, ~(+{r} => {self.render(shifted)}), {n})"
            rest = self.render(core.Sum(r, tail_sum.size, tail_sum.body))
            w, t, i, p = self.render(whole), self.render(first), self.render(start), self.render(part)
            e1 = f"P.sum(~R, ~add, {zero}, {f}, Nat.add({n}, {m}))"
            steps = [(e1, f"Equal.sym(R, {e1}, {w}, Equal.cong(Nat, R, m => P.sum(~R, ~add, {zero}, {f}, m), "
                          f"Nat.add({n}, {m}), {em.i(total)}, {sizes}))"),
                     (f"add({t}, {tail})", f"Lem.sum_append(~R, ~add, {zero}, ~add_assoc, ~add_zero, {f}, {m}, {n})")]
            if prefix is not None:
                steps.append((f"add({i}, {tail})", f"Equal.cong(R, R, u => add(u, {tail}), {t}, {i}, {prefix})"))
            if body_eq != "{==}":
                terms = (f"Lem.sum_cong(~R, ~add, {zero}, ~(+{r} => {self.render(shifted)}), "
                         f"~(+{r} => {self.render(tail_sum.body)}), ~(+{r} => {body_eq}), {n})")
                steps.append((f"add({i}, {rest})", f"Equal.cong(R, R, u => add({i}, u), {tail}, {rest}, {terms})"))
            if from_add == "rl":
                steps.append((p, f"add_comm({i}, {rest})"))
            elif from_add is None:
                steps.append((f"add({rest}, {i})", f"add_comm({i}, {rest})"))
                init = (f"Lem.sum_init(~R, ~add, {zero}, ~add_assoc, ~add_comm, ~add_zero, "
                        f"~(+{r} => {self.render(tail_sum.body)}), {n}, {i})")
                steps.append((p, f"Equal.sym(R, {p}, add({rest}, {i}), {init})"))
            here, proof = steps[0]
            for there, step in steps[1:]:
                proof = f"Equal.trans(R, {w}, {here}, {there}, {proof}, {step})"
                here = there
            return proof
        return None

    def _split_and_match(self, first, start, at, f, axes):
        """Split a block-sized sum `Sum(a * b, f)` into `Sum(a, Sum(b, f(c*b + r)))`, then
        recursively prove that equal to a multi-level `start` (e.g. 2-level prefix or 3-deep blocks)."""
        size = core.size_expr(first.size)
        if not (isinstance(size, IBin) and size.op == "*"):
            return None
        if not (isinstance(start, core.Add) or (isinstance(start, core.Sum) and isinstance(start.body, core.Sum))):
            return None
        a, b = size.a, size.b
        j = first.var
        inner_var = f"j{int(j[1:]) + 1}" if j.startswith("j") and j[1:].isdigit() else f"{j}_in"
        inner = core.Sum(inner_var, core.literal(b), at(IBin("+", IBin("*", IVar(j), b), IVar(inner_var))))
        split1 = core.Sum(j, core.literal(a), inner)
        em = self.emitter
        p_split = f"Lem.sum_split(~R, ~add, ~(c(0n)), ~add_assoc, ~add_zero, {f}, {em.i(a)}, {em.i(b)})"
        p_rest = self.body(split1, start, axes)
        if p_rest is None:
            return None
        return f"Equal.trans(R, {self.render(first)}, {self.render(split1)}, {self.render(start)}, {p_split}, {p_rest})"

    def blocked(self, left, right, axes):
        """`whole == nested`, where `whole` is one sum from zero and `nested` is a double sum
        from zero over blocks (direct, size-commuted, factored via `sz_*` / `mul_distrib_r`,
        or loop-swapped via `Lem.sum_swap`)."""
        for whole, nested, flipped in ((left, right, False), (right, left, True)):
            if not (isinstance(whole, core.Sum) and whole.init == core.ZERO
                    and isinstance(nested, core.Sum) and nested.init == core.ZERO
                    and isinstance(nested.body, core.Sum) and nested.body.init == core.ZERO):
                continue
            proof = self._try_blocked(whole, nested, axes)
            if proof is not None:
                if flipped:
                    proof = f"Equal.sym(R, {self.render(whole)}, {self.render(nested)}, {proof})"
                return self.named(left, right, axes, proof)
        return None

    def _try_blocked(self, whole, nested, axes):
        em, j = self.emitter, whole.var
        inner = nested.body
        o, i = nested.var, inner.var
        N = core.size_expr(whole.size)
        a, b = core.size_expr(nested.size), core.size_expr(inner.size)
        zero = "~(c(0n))"
        wb = whole.body
        if (isinstance(wb, core.Reduction) and wb.var in (o, i)
                and isinstance(inner.body, core.Reduction) and inner.body.var not in (o, i, j)):
            nv = inner.body.var
            wb = replace(wb, var=nv, body=core.subst(wb.body, {wb.var: IVar(nv)}))
        f = f"~(+{j} => {self.render(wb)})"

        def at(idx):
            return core.subst(wb, {j: idx})

        # Path A: direct sum_split(a, b) where N == a * b (possibly via mul_comm / sz_* / mul_distrib_r)
        size_eq = _nat_eq(em, N, IBin("*", a, b), self.known)
        if size_eq is not None:
            expected = at(IBin("+", IBin("*", IVar(o), b), IVar(i)))
            inner_eq = self._expr_index_eq(expected, inner.body)
            if inner_eq is not None:
                a_s, b_s = em.i(a), em.i(b)
                w_s = self.render(whole)
                e1 = f"P.sum(~R, ~add, {zero}, {f}, Nat.mul({a_s}, {b_s}))"
                split_term = core.Sum(o, nested.size, core.Sum(i, inner.size, expected))
                e2 = self.render(split_term)
                steps = []
                if size_eq != "{==}":
                    steps.append((e1, f"Equal.cong(Nat, R, m => P.sum(~R, ~add, {zero}, {f}, m), {em.i(N)}, Nat.mul({a_s}, {b_s}), {size_eq})"))
                steps.append((e2, f"Lem.sum_split(~R, ~add, {zero}, ~add_assoc, ~add_zero, {f}, {a_s}, {b_s})"))
                if inner_eq != "{==}":
                    e3 = self.render(nested)
                    in_cong = (f"Lem.sum_cong(~R, ~add, {zero}, ~(+{i} => {self.render(expected)}), "
                               f"~(+{i} => {self.render(inner.body)}), ~(+{i} => {inner_eq}), {b_s})")
                    out_cong = (f"Lem.sum_cong(~R, ~add, {zero}, ~(+{o} => {self.render(split_term.body)}), "
                                f"~(+{o} => {self.render(inner)}), ~(+{o} => {in_cong}), {a_s})")
                    steps.append((e3, out_cong))
                here, proof = steps[0]
                for there, step in steps[1:]:
                    proof = f"Equal.trans(R, {w_s}, {here}, {there}, {proof}, {step})"
                    here = there
                return proof

        # Path B: swapped sums — N == b * a, sum_split(b, a) then Lem.sum_swap(b, a)
        size_eq_sw = _nat_eq(em, N, IBin("*", b, a), self.known)
        if size_eq_sw is not None:
            expected_sw = at(IBin("+", IBin("*", IVar(i), a), IVar(o)))
            inner_eq_sw = self._expr_index_eq(expected_sw, inner.body)
            if inner_eq_sw is not None:
                a_s, b_s = em.i(a), em.i(b)
                w_s = self.render(whole)
                e1 = f"P.sum(~R, ~add, {zero}, {f}, Nat.mul({b_s}, {a_s}))"
                pre_swap = core.Sum(i, inner.size, core.Sum(o, nested.size, expected_sw))
                post_swap = core.Sum(o, nested.size, core.Sum(i, inner.size, expected_sw))
                e2, e3 = self.render(pre_swap), self.render(post_swap)
                g_lam = f"~(+{i} => +{o} => {self.render(expected_sw)})"
                steps = []
                if size_eq_sw != "{==}":
                    steps.append((e1, f"Equal.cong(Nat, R, m => P.sum(~R, ~add, {zero}, {f}, m), {em.i(N)}, Nat.mul({b_s}, {a_s}), {size_eq_sw})"))
                steps.append((e2, f"Lem.sum_split(~R, ~add, {zero}, ~add_assoc, ~add_zero, {f}, {b_s}, {a_s})"))
                steps.append((e3, f"Lem.sum_swap(~R, ~add, {zero}, ~add_assoc, ~add_comm, ~add_zero, {g_lam}, {b_s}, {a_s})"))
                if inner_eq_sw != "{==}":
                    e4 = self.render(nested)
                    in_cong = (f"Lem.sum_cong(~R, ~add, {zero}, ~(+{i} => {self.render(expected_sw)}), "
                               f"~(+{i} => {self.render(inner.body)}), ~(+{i} => {inner_eq_sw}), {b_s})")
                    out_cong = (f"Lem.sum_cong(~R, ~add, {zero}, ~(+{o} => {self.render(post_swap.body)}), "
                                f"~(+{o} => {self.render(inner)}), ~(+{o} => {in_cong}), {a_s})")
                    steps.append((e4, out_cong))
                here, proof = steps[0]
                for there, step in steps[1:]:
                    proof = f"Equal.trans(R, {w_s}, {here}, {there}, {proof}, {step})"
                    here = there
                return proof
        return None

    def _expr_index_eq(self, lhs, rhs):
        """Proof of {lhs == rhs : R} when both expressions have identical structure and differ
        only in index expressions provably equal by `_nat_eq`; or None."""
        if lhs == rhs:
            return "{==}"
        if type(lhs) is not type(rhs):
            return None
        em = self.emitter
        if isinstance(lhs, core.Read):
            if lhs.tensor != rhs.tensor or len(lhs.idx) != len(rhs.idx):
                return None
            cur, proof = lhs, None
            for ax in range(len(lhs.idx)):
                if cur.idx[ax] == rhs.idx[ax]:
                    continue
                p_idx = _nat_eq(em, cur.idx[ax], rhs.idx[ax], self.known)
                if p_idx is None:
                    return None
                hole = core.Read(cur.tensor, cur.idx[:ax] + (IVar("u"),) + cur.idx[ax + 1:])
                dest = core.Read(cur.tensor, cur.idx[:ax] + (rhs.idx[ax],) + cur.idx[ax + 1:])
                step = f"Equal.cong(Nat, R, u => {self.render(hole)}, {em.i(cur.idx[ax])}, {em.i(rhs.idx[ax])}, {p_idx})"
                proof = step if proof is None else (
                    f"Equal.trans(R, {self.render(lhs)}, {self.render(cur)}, {self.render(dest)}, {proof}, {step})"
                )
                cur = dest
            return proof or "{==}"
        if isinstance(lhs, core.Reduction):
            if lhs.var != rhs.var or lhs.size != rhs.size:
                return None
            p_init = self._expr_index_eq(lhs.init, rhs.init)
            p_body = self._expr_index_eq(lhs.body, rhs.body)
            if p_init is None or p_body is None:
                return None
            comb = em.combine(lhs)
            sz = em.i(core.size_expr(lhs.size))
            if p_init == "{==}":
                return (f"Lem.sum_cong(~R, ~{comb}, ~({self.render(lhs.init)}), ~(+{lhs.var} => {self.render(lhs.body)}), "
                        f"~(+{lhs.var} => {self.render(rhs.body)}), ~(+{lhs.var} => {p_body}), {sz})")
            return (f"Lem.sum_ext(~R, ~{comb}, ~({self.render(lhs.init)}), ~({self.render(rhs.init)}), "
                    f"~(+{lhs.var} => {self.render(lhs.body)}), ~(+{lhs.var} => {self.render(rhs.body)}), "
                    f"~({p_init}), ~(+{lhs.var} => {p_body}), {sz})")
        if isinstance(lhs, core.Fn) and lhs.name != rhs.name:
            return None
        if isinstance(lhs, core.Select) and (lhs.i, lhs.j) != (rhs.i, rhs.j):
            return None
        if isinstance(lhs, (core.Neg, core.Fn)):
            p = self._expr_index_eq(lhs.a, rhs.a)
            if p is None:
                return None
            return f"Equal.cong(R, R, u => {em.operation(lhs, 'u')}, {self.render(lhs.a)}, {self.render(rhs.a)}, {p})"
        if isinstance(lhs, (core.Add, core.Mul, core.Select)):
            pa = self._expr_index_eq(lhs.a, rhs.a)
            pb = self._expr_index_eq(lhs.b, rhs.b)
            if pa is None or pb is None:
                return None
            mid = replace(lhs, a=rhs.a)
            sa = None if pa == "{==}" else f"Equal.cong(R, R, u => {em.operation(lhs, 'u', self.render(lhs.b))}, {self.render(lhs.a)}, {self.render(rhs.a)}, {pa})"
            sb = None if pb == "{==}" else f"Equal.cong(R, R, u => {em.operation(lhs, self.render(rhs.a), 'u')}, {self.render(lhs.b)}, {self.render(rhs.b)}, {pb})"
            if sa is None:
                return sb or "{==}"
            if sb is None:
                return sa
            return f"Equal.trans(R, {self.render(lhs)}, {self.render(mid)}, {self.render(rhs)}, {sa}, {sb})"
        return None

    def shifted_one(self, left, right, axes):
        """A reduction starting one term later than another (`Lem.sum_shift_one`):
        `P.sum(combine, init_l, r => f(r + 1), m) == P.sum(combine, init_r, j => f(j), n)`
        where `1 + m == n` and `combine(init_r, f(0)) == init_l`."""
        if not (isinstance(left, core.Reduction) and type(left) is type(right)):
            return None
        for shifted, whole, flipped in ((left, right, False), (right, left, True)):
            proof = self._try_shift_one(shifted, whole, axes)
            if proof is not None:
                if flipped:
                    proof = f"Equal.sym(R, {self.render(shifted)}, {self.render(whole)}, {proof})"
                return self.named(left, right, axes, proof)
        return None

    def _try_shift_one(self, shifted, whole, axes):
        if "lit_1" not in self.known:
            return None
        em, j, r = self.emitter, whole.var, shifted.var
        sl, sr = core.size_expr(shifted.size), core.size_expr(whole.size)
        sl_s, sr_s = em.i(sl), em.i(sr)
        n1 = em.i(IConst(1))
        if sr == IBin("+", sl, IConst(1)):
            to_1n = f"Equal.cong(Nat, Nat, u => Nat.add({sl_s}, u), {n1}, 1n, lit_1)"
            sr_to_succ = f"Equal.trans(Nat, {sr_s}, Nat.add({sl_s}, 1n), 1n+{sl_s}, {to_1n}, Lem.add_one_r({sl_s}))"
            size_eq = f"Equal.sym(Nat, {sr_s}, 1n+{sl_s}, {sr_to_succ})"
        elif sr == IBin("+", IConst(1), sl):
            sr_to_succ = f"Equal.cong(Nat, Nat, u => Nat.add(u, {sl_s}), {n1}, 1n, lit_1)"
            size_eq = f"Equal.sym(Nat, {sr_s}, 1n+{sl_s}, {sr_to_succ})"
        elif isinstance(sl, IConst) and isinstance(sr, IConst) and sr.value == sl.value + 1:
            if sl.value == 0:
                size_eq = f"Equal.sym(Nat, {sr_s}, 1n, lit_1)"
            elif f"lit_{sl.value}" in self.known and f"lit_{sr.value}" in self.known:
                step1 = f"Equal.cong(Nat, Nat, u => 1n+u, {sl_s}, {sl.value}n, lit_{sl.value})"
                step2 = f"Equal.sym(Nat, {sr_s}, {sr.value}n, lit_{sr.value})"
                size_eq = f"Equal.trans(Nat, 1n+{sl_s}, {sr.value}n, {sr_s}, {step1}, {step2})"
            else:
                return None
        else:
            return None

        def at(i):
            return core.subst(whole.body, {j: i})

        if shifted.body == at(IBin("+", IVar(r), IConst(1))):
            idx_l = f"Nat.add({r}, {n1})"
            idx_eq = (f"Equal.trans(Nat, {idx_l}, Nat.add({r}, 1n), 1n+{r}, "
                      f"Equal.cong(Nat, Nat, u => Nat.add({r}, u), {n1}, 1n, lit_1), Lem.add_one_r({r}))")
        elif shifted.body == at(IBin("+", IConst(1), IVar(r))):
            idx_l = f"Nat.add({n1}, {r})"
            idx_eq = f"Equal.cong(Nat, Nat, u => Nat.add(u, {r}), {n1}, 1n, lit_1)"
        else:
            return None

        f0 = at(IConst(0))
        f0_s = self.render(f0)
        init_l_s, init_r_s = self.render(shifted.init), self.render(whole.init)
        if isinstance(whole, core.Sum):
            base = self.body(core.Add(whole.init, f0), shifted.init, axes)
            if base is None:
                f0_c = core.map_index(f0, _computed)
                init_l_c = core.map_index(shifted.init, _computed)
                base = self.body(core.Add(whole.init, f0_c), init_l_c, axes)
            if base is None:
                return None
        elif isinstance(whole, core.Max):
            idem = (f"Lem.max_idem(~R, ~add, ~mul, ~neg, ~fn, ~(c(0n)), ~add_assoc, ~add_comm, "
                    f"~add_zero, ~add_neg, ~mul_comm, ~distrib, ~relu_step, {f0_s})")
            if whole.init == f0 and shifted.init == f0:
                base = idem
            else:
                f0_c = core.map_index(f0, _computed)
                init_r_c = core.map_index(whole.init, _computed)
                init_l_c = core.map_index(shifted.init, _computed)
                pr = "{==}" if init_r_c == f0_c else self.body(whole.init, f0, axes)
                pl = "{==}" if f0_c == init_l_c else self.body(f0, shifted.init, axes)
                if pr is None or pl is None:
                    return None
                c_rf = f"add({f0_s}, fn(4n, add({init_r_s}, neg({f0_s}))))"
                c_ff = f"add({f0_s}, fn(4n, add({f0_s}, neg({f0_s}))))"
                s1 = f"Equal.cong(R, R, u => add({f0_s}, fn(4n, add(u, neg({f0_s})))), {init_r_s}, {f0_s}, {pr})"
                base = (f"Equal.trans(R, {c_rf}, {c_ff}, {init_l_s}, {s1}, "
                        f"Equal.trans(R, {c_ff}, {f0_s}, {init_l_s}, {idem}, {pl}))")
        else:
            return None

        comb = em.combine(whole)
        k = "moved"
        f_body_k = self.render(at(IVar(k)))
        f_lam = f"(+{k} => {f_body_k})"
        e0 = self.render(shifted)
        e1 = f"P.sum(~R, ~{comb}, ~({init_l_s}), ~(+{r} => ({f_lam})(1n+{r})), {sl_s})"
        e2 = f"P.sum(~R, ~{comb}, ~({init_r_s}), ~{f_lam}, 1n+{sl_s})"
        e3 = self.render(whole)
        pointwise = f"Equal.cong(Nat, R, {k} => {f_body_k}, {idx_l}, 1n+{r}, {idx_eq})"
        p1 = (f"Lem.sum_cong(~R, ~{comb}, ~({init_l_s}), ~(+{r} => {self.render(shifted.body)}), "
              f"~(+{r} => ({f_lam})(1n+{r})), ~(+{r} => {pointwise}), {sl_s})")
        p2 = f"Lem.sum_shift_one(~R, ~{comb}, ~({init_l_s}), ~({init_r_s}), ~{f_lam}, ~({base}), {sl_s})"
        p3 = f"Equal.cong(Nat, R, m => P.sum(~R, ~{comb}, ~({init_r_s}), ~{f_lam}, m), 1n+{sl_s}, {sr_s}, {size_eq})"
        return f"Equal.trans(R, {e0}, {e1}, {e3}, {p1}, Equal.trans(R, {e1}, {e2}, {e3}, {p2}, {p3}))"

    def _quotient_and_remainder(self, count, offset, total):
        """A proof of {count + offset == total : Nat} by repeatedly collapsing matching
        `(y // b) * b` + `y % b == y` pairs (`qr_b`) up to addition AC."""
        em = self.emitter
        cur_expr = IBin("+", count, offset)
        cur_leaves = _nat_add_leaves(cur_expr)
        proof = None
        start_s = em.i(cur_expr)
        while True:
            found = None
            for idx_rem, t in enumerate(cur_leaves):
                if isinstance(t, IBin) and t.op == "%" and isinstance(t.b, IConst) and f"qr_{t.b.value}" in self.known:
                    qb = IBin("*", IBin("//", t.a, t.b), t.b)
                    for idx_qb, u in enumerate(cur_leaves):
                        if idx_qb != idx_rem and u == qb:
                            found = (idx_qb, idx_rem, t.a, t.b, qb, t)
                            break
                if found is not None:
                    break
            if found is None:
                break
            idx_qb, idx_rem, y, b, qb, rem = found
            rest = [x for k, x in enumerate(cur_leaves) if k not in (idx_qb, idx_rem)]
            pair = IBin("+", qb, rem)
            reordered = pair if not rest else _build_add([pair, *rest])
            reduced = y if not rest else _build_add([y, *rest])
            p_ac = _nat_add_eq(em, cur_expr, reordered)
            if p_ac is None:
                return None
            qr = f"qr_{b.value}({em.i(y)})"
            if not rest:
                p_qr = qr
            else:
                rest_s = em.i(_build_add(rest))
                p_qr = f"Equal.cong(Nat, Nat, u => Nat.add(u, {rest_s}), {em.i(pair)}, {em.i(y)}, {qr})"
            step = p_qr if p_ac == "{==}" else (
                f"Equal.trans(Nat, {em.i(cur_expr)}, {em.i(reordered)}, {em.i(reduced)}, {p_ac}, {p_qr})"
            )
            proof = step if proof is None else (
                f"Equal.trans(Nat, {start_s}, {em.i(cur_expr)}, {em.i(reduced)}, {proof}, {step})"
            )
            cur_expr = reduced
            cur_leaves = _nat_add_leaves(cur_expr)
        if proof is None:
            return None
        p_end = _nat_add_eq(em, cur_expr, total)
        if p_end is None:
            return None
        if p_end == "{==}":
            return proof
        return f"Equal.trans(Nat, {start_s}, {em.i(cur_expr)}, {em.i(total)}, {proof}, {p_end})"

    # -- remainders that are no-ops where they are read -------------------------------------

    def strip(self, x, axes):
        """Rewrite every index `y % b` in `x` whose y is below b where it is read (`lo_b`) to y.
        Return the new expression and a proof of {x == new : R}, or None when nothing changed."""
        em = self.emitter
        if isinstance(x, core.Read):
            current, proof = x, None
            for axis in range(len(x.idx)):
                while True:
                    index = current.idx[axis]
                    hit = self._pinned(index) or normal.join_digits(index, em, self.known) or self._remainder(index)
                    if hit is None:
                        break
                    old, plain, equal = hit
                    new_index = _computed(normal._replace(index, old, plain))
                    if new_index == index:
                        raise prove.Unsupported("index rewrite made no progress")
                    hole_index = normal._replace(index, old, core.IVar("u"))
                    hole = core.Read(current.tensor, current.idx[:axis] + (hole_index,) + current.idx[axis + 1:])
                    dest = core.Read(current.tensor, current.idx[:axis] + (new_index,) + current.idx[axis + 1:])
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
            if i.op == "%" and isinstance(i.b, core.IConst) and f"lo_{i.b.value}" in self.known:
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
        if f"lit_{b}" not in self.known:
            return None
        nb = self.emitter.i(core.IConst(b))
        turn = f"Equal.cong(Nat, Bool, u => Nat.is_lt({v}, u), {nb}, {b}n, lit_{b})"
        return (f"Equal.trans(Bool, Nat.is_lt({v}, {b}n), Nat.is_lt({v}, {nb}), True{{}}, "
                f"Equal.sym(Bool, Nat.is_lt({v}, {nb}), Nat.is_lt({v}, {b}n), {turn}), {premise})")

    def _below(self, x, b, depth=0):
        """A proof of {Nat.is_lt(x, n(b)) == True{} : Bool} from the facts in scope, or None."""
        if depth > 8:
            return None
        em = self.emitter
        nb = em.i(core.IConst(b))
        known = self.known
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
        if (isinstance(x, core.IBin) and x.op == "%" and x.b == core.IConst(b) and f"ml_{b}" in known):
            return f"ml_{b}({em.i(x.a)})"           # a remainder by b is below b
        if (isinstance(x, core.IBin) and x.op == "//" and isinstance(x.b, core.IConst)
                and f"dl_{x.b.value}_{b}" in known and b * x.b.value in em.sid):
            # below b * k, the quotient by k is below b
            inner = self._below(x.a, b * x.b.value, depth + 1)
            return None if inner is None else f"dl_{x.b.value}_{b}({em.i(x.a)}, {inner})"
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
    # the recurrences of the same program as they were: a rescaled sum reads a running maximum
    mine = core.Program([], [core.canon(x) for (s_, _), x in laws.solved.items() if s_ == side], [])
    form = recur.closed(d, mine)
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

    # One row on, the closed form as Bend computes it from its row t (`Closed.next`).
    left = expander.expand(core.Def(tensor, d.vars, d.shape, form.next))
    right = expander.expand(core.Def(tensor, d.vars, d.shape, over(d.body.step)))
    if left == right:
        return "{==}"
    computed, back = _max_of_one(right, prover)
    if back is None:
        return prover.body(left, right, list(d.vars)) or "{==}"
    if recur._same(left, computed):
        return back
    there = prover.body(left, computed, list(d.vars))
    if there is None:
        return "{==}"
    r = prover.render
    return f"Equal.trans(R, {r(left)}, {r(computed)}, {r(right)}, {there}, {back})"


def _max_of_one(right, prover):
    """A running maximum written as the maximum of one term from the row before, as XLA
    writes max(m, e) (`recur`): a maximum over n(1) terms is the one over 1n (`lit_1`),
    which computes to e + relu(m - e). Return `right` with every such maximum written so,
    and the proof that it equals `right`; or (right, None)."""
    if "lit_1" not in prover.known:
        return right, None
    k = "one_"
    found = []

    def walk(e, size):
        if isinstance(e, core.Max) and e.size == 1:
            found.append(e)
            body = core.subst(walk(e.body, size), {e.var: core.IConst(0)})
            init = walk(e.init, size)
            if size is None:
                return core.Add(body, core.Fn("relu", core.Add(init, core.Neg(body))))
            return replace(e, size=size, init=init, body=walk(e.body, size))
        if isinstance(e, (core.Add, core.Mul)):
            return type(e)(walk(e.a, size), walk(e.b, size))
        if isinstance(e, (core.Neg, core.Fn)):
            return replace(e, a=walk(e.a, size))
        if isinstance(e, core.Reduction):
            return replace(e, init=walk(e.init, size), body=walk(e.body, size))
        if isinstance(e, core.Select):
            return replace(e, a=walk(e.a, size), b=walk(e.b, size))
        return e

    computed = walk(right, None)
    if not found:
        return right, None
    over_k = prover.render(walk(right, core.IVar(k)))
    n1 = prover.emitter.i(core.IConst(1))
    # {right at 1n == right at n(1)}: the left side computes to `computed`
    return computed, f"Equal.cong(Nat, R, {k} => {over_k}, 1n, {n1}, Equal.sym(Nat, {n1}, 1n, lit_1))"


def _lockstep_law(name: str, laws: prove.Laws, s: _Expander, c: _Expander, prover: _Prover) -> str:
    """The proof of `eq_<tensor>_base` or `eq_<tensor>_step` for two recurrences in lockstep
    (`recur.pair`): equal bases, and equal steps over the same row before."""
    from . import recur

    part = name.rsplit("_", 1)[1]
    tensor = name[3:-len(part) - 1]
    sides = []
    prover.facts, prover.premises = {}, []
    mapped = laws.maps.get(tensor)
    pair = prove.lockstep_pair(*laws.lockstep[tensor], mapped)
    for side, expander, d in zip("SC", (s, c), pair):
        row = d.vars[0]
        # the row before, at the spec's index: the candidate's mapped, where laid out otherwise
        f = mapped[0] if side == "C" and mapped is not None else None
        if part == "base":
            body = core.subst(d.body.base, {row: core.IConst(0)})
        else:
            body = recur.over_row(d.body.step, lambda idx, row=row, f=f: core.Read(
                tensor, (core.IVar(row), *(recur.at(f, idx) if f is not None else idx))))
        sides.append(expander.expand(core.Def(tensor, d.vars, d.shape, body)))
        axes = list(d.vars)
    left, right = sides
    if left == right:
        return "{==}"
    return prover.body(left, right, axes) or "{==}"


def _lane_chain(x):
    """(i, [a0, ... a(b-1)]) when x is select(i == 0, a0, select(i == 1, a1, ... a(b-1))) for
    one index i and b >= 2 values; None for any other expression."""
    if not (isinstance(x, core.Select) and x.j == core.IConst(0)):
        return None
    i, arms = x.i, []
    while isinstance(x, core.Select) and x.i == i and x.j == core.IConst(len(arms)):
        arms.append(x.a)
        x = x.b
    return i, arms + [x]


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
        prover.remaining = SEARCH
        prover.failed_normalizations.clear()
        prover.unchanged_normalization_leaves.clear()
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
            lhs, left_step = prover.strip(left, axes)
            rhs, right_step = prover.strip(right, axes)
            body = prover.body(lhs, rhs, axes)
            if body is None and lhs != rhs:
                body = prover.peeled(lhs, rhs, axes)
            if left_step is not None:
                body = (f"Equal.trans(R, {prover.render(left)}, {prover.render(lhs)}, {prover.render(rhs)}, "
                        f"{left_step}, {body or '{==}'})")
            if right_step is not None:
                back = f"Equal.sym(R, {prover.render(right)}, {prover.render(rhs)}, {right_step})"
                body = back if body is None else (f"Equal.trans(R, {prover.render(left)}, {prover.render(rhs)}, "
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


def _nat_add_leaves(e) -> list:
    if isinstance(e, IBin) and e.op == "+":
        return _nat_add_leaves(e.a) + _nat_add_leaves(e.b)
    return [e]


def _build_add(leaves: list):
    """Build a right-nested `IBin('+', ...)` tree matching `_right_str`."""
    out = leaves[-1]
    for item in reversed(leaves[:-1]):
        out = IBin("+", item, out)
    return out


def _right_str(strs: list[str]) -> str:
    out = strs[-1]
    for s in reversed(strs[:-1]):
        out = f"Nat.add({s}, {out})"
    return out


def _nat_trans(a: str, b: str, c: str, p1: str | None, p2: str | None) -> str | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    return f"Equal.trans(Nat, {a}, {b}, {c}, {p1}, {p2})"


def _nat_to_right(em, e) -> tuple[list, str | None]:
    """Flatten `e` into a right-nested `Nat.add` spine, returning `(leaves, proof)`."""
    if not (isinstance(e, IBin) and e.op == "+"):
        return [e], None
    la, pa = _nat_to_right(em, e.a)
    lb, pb = _nat_to_right(em, e.b)
    sa_orig, sb_orig = em.i(e.a), em.i(e.b)
    sa_list = [em.i(x) for x in la]
    sb_list = [em.i(x) for x in lb]
    ra, rb = _right_str(sa_list), _right_str(sb_list)
    start = f"Nat.add({sa_orig}, {sb_orig})"
    cur, p = start, None
    if pa is not None:
        nxt = f"Nat.add({ra}, {sb_orig})"
        step = f"Equal.cong(Nat, Nat, u => Nat.add(u, {sb_orig}), {sa_orig}, {ra}, {pa})"
        p = _nat_trans(start, cur, nxt, p, step)
        cur = nxt
    if pb is not None:
        nxt = f"Nat.add({ra}, {rb})"
        step = f"Equal.cong(Nat, Nat, u => Nat.add({ra}, u), {sb_orig}, {rb}, {pb})"
        p = _nat_trans(start, cur, nxt, p, step)
        cur = nxt

    def assoc_append(xs: list[str]) -> str | None:
        if len(xs) == 1:
            return None
        head, tail = xs[0], xs[1:]
        r_tail = _right_str(tail)
        r_app = _right_str(tail + sb_list)
        s1 = f"Lem.add_assoc_nat({head}, {r_tail}, {rb})"
        s2 = assoc_append(tail)
        if s2 is None:
            return s1
        mid = f"Nat.add({head}, Nat.add({r_tail}, {rb}))"
        end = f"Nat.add({head}, {r_app})"
        lift = f"Equal.cong(Nat, Nat, u => Nat.add({head}, u), Nat.add({r_tail}, {rb}), {r_app}, {s2})"
        return f"Equal.trans(Nat, Nat.add(Nat.add({head}, {r_tail}), {rb}), {mid}, {end}, {s1}, {lift})"

    p_app = assoc_append(sa_list)
    final_s = _right_str(sa_list + sb_list)
    p = _nat_trans(start, cur, final_s, p, p_app)
    return la + lb, p


def _nat_swap_adj(strs: list[str], idx: int) -> str:
    """Proof of `{_right_str(strs) == _right_str(swapped_at_idx) : Nat}`."""
    if idx == 0:
        x, y = strs[0], strs[1]
        if len(strs) == 2:
            return f"Lem.add_comm({x}, {y})"
        rest = _right_str(strs[2:])
        t0 = f"Nat.add({x}, Nat.add({y}, {rest}))"
        t1 = f"Nat.add(Nat.add({x}, {y}), {rest})"
        t2 = f"Nat.add(Nat.add({y}, {x}), {rest})"
        t3 = f"Nat.add({y}, Nat.add({x}, {rest}))"
        s1 = f"Equal.sym(Nat, {t1}, {t0}, Lem.add_assoc_nat({x}, {y}, {rest}))"
        s2 = f"Equal.cong(Nat, Nat, u => Nat.add(u, {rest}), Nat.add({x}, {y}), Nat.add({y}, {x}), Lem.add_comm({x}, {y}))"
        s3 = f"Lem.add_assoc_nat({y}, {x}, {rest})"
        return f"Equal.trans(Nat, {t0}, {t1}, {t3}, {s1}, Equal.trans(Nat, {t1}, {t2}, {t3}, {s2}, {s3}))"
    sub = _nat_swap_adj(strs[1:], idx - 1)
    swapped_tail = list(strs[1:])
    swapped_tail[idx - 1], swapped_tail[idx] = swapped_tail[idx], swapped_tail[idx - 1]
    return f"Equal.cong(Nat, Nat, u => Nat.add({strs[0]}, u), {_right_str(strs[1:])}, {_right_str(swapped_tail)}, {sub})"


def _nat_add_eq(em, lhs, rhs) -> str | None:
    """Prove `{em.i(lhs) == em.i(rhs) : Nat}` by `Nat.add` associativity and commutativity."""
    if lhs == rhs:
        return "{==}"
    la, pa = _nat_to_right(em, lhs)
    lb, pb = _nat_to_right(em, rhs)
    if Counter(la) != Counter(lb):
        return None
    cur = list(la)
    cur_strs = [em.i(x) for x in cur]
    start_r = _right_str(cur_strs)
    cur_r, p_mid = start_r, None
    for target_pos, want in enumerate(lb):
        j = cur.index(want, target_pos)
        while j > target_pos:
            step = _nat_swap_adj(cur_strs, j - 1)
            cur[j - 1], cur[j] = cur[j], cur[j - 1]
            cur_strs[j - 1], cur_strs[j] = cur_strs[j], cur_strs[j - 1]
            nxt_r = _right_str(cur_strs)
            p_mid = _nat_trans(start_r, cur_r, nxt_r, p_mid, step)
            cur_r = nxt_r
            j -= 1
    end_r = _right_str([em.i(x) for x in lb])
    p_back = None if pb is None else f"Equal.sym(Nat, {em.i(rhs)}, {end_r}, {pb})"
    out = _nat_trans(em.i(lhs), start_r, end_r, pa, p_mid)
    out = _nat_trans(em.i(lhs), end_r, em.i(rhs), out, p_back)
    return out or "{==}"


def _nat_eq(em, lhs, rhs, known: set[str], depth: int = 0) -> str | None:
    """Prove `{em.i(lhs) == em.i(rhs) : Nat}` using `Nat.add` AC, `mul_comm_nat`,
    `mul_assoc_nat`, `mul_distrib_r`, and `sz_*` size-factor hypotheses."""
    if depth > 6:
        return None
    if lhs == rhs:
        return "{==}"
    if depth == 0:
        # the digits of both sides in one spelling first: (y % 8) // 4 is (y // 4) % 2
        new_l, p_l = normal.digit_form(lhs, em, known)
        new_r, p_r = normal.digit_form(rhs, em, known)
        if p_l is not None or p_r is not None:
            middle = _nat_eq(em, new_l, new_r, known, 1)
            if middle is None:
                return None
            back = None if p_r is None else f"Equal.sym(Nat, {em.i(rhs)}, {em.i(new_r)}, {p_r})"
            first = _nat_trans(em.i(lhs), em.i(new_l), em.i(new_r), p_l, None if middle == "{==}" else middle)
            return _nat_trans(em.i(lhs), em.i(new_r), em.i(rhs), first, back) or "{==}"
    p_ac = _nat_add_eq(em, lhs, rhs)
    if p_ac is not None:
        return p_ac
    # Size factor axiom: c == x * y or x * y == c
    if isinstance(lhs, IConst) and isinstance(rhs, IBin) and rhs.op == "*" and isinstance(rhs.a, IConst) and isinstance(rhs.b, IConst):
        key = f"sz_{lhs.value}_{rhs.a.value}_{rhs.b.value}"
        if key in known:
            return key
    if isinstance(rhs, IConst) and isinstance(lhs, IBin) and lhs.op == "*" and isinstance(lhs.a, IConst) and isinstance(lhs.b, IConst):
        key = f"sz_{rhs.value}_{lhs.a.value}_{lhs.b.value}"
        if key in known:
            return f"Equal.sym(Nat, {em.i(rhs)}, {em.i(lhs)}, {key})"
    # Right-distributivity: (p + q) * b == p * b + q * b (either direction)
    if isinstance(lhs, IBin) and lhs.op == "*" and isinstance(lhs.a, IBin) and lhs.a.op == "+":
        expanded = IBin("+", IBin("*", lhs.a.a, lhs.b), IBin("*", lhs.a.b, lhs.b))
        p_rest = _nat_eq(em, expanded, rhs, known, depth + 1)
        if p_rest is not None:
            p_dist = f"Lem.mul_distrib_r({em.i(lhs.a.a)}, {em.i(lhs.a.b)}, {em.i(lhs.b)})"
            return p_dist if p_rest == "{==}" else (
                f"Equal.trans(Nat, {em.i(lhs)}, {em.i(expanded)}, {em.i(rhs)}, {p_dist}, {p_rest})"
            )
    if isinstance(rhs, IBin) and rhs.op == "*" and isinstance(rhs.a, IBin) and rhs.a.op == "+":
        rev = _nat_eq(em, rhs, lhs, known, depth + 1)
        if rev is not None:
            return f"Equal.sym(Nat, {em.i(rhs)}, {em.i(lhs)}, {rev})"
    # Associativity on product: (p * q) * r == p * (q * r) (either direction)
    if isinstance(lhs, IBin) and lhs.op == "*" and isinstance(lhs.a, IBin) and lhs.a.op == "*":
        reassoc = IBin("*", lhs.a.a, IBin("*", lhs.a.b, lhs.b))
        p_rest = _nat_eq(em, reassoc, rhs, known, depth + 1)
        if p_rest is not None:
            p_asc = f"Lem.mul_assoc_nat({em.i(lhs.a.a)}, {em.i(lhs.a.b)}, {em.i(lhs.b)})"
            return p_asc if p_rest == "{==}" else (
                f"Equal.trans(Nat, {em.i(lhs)}, {em.i(reassoc)}, {em.i(rhs)}, {p_asc}, {p_rest})"
            )
    if isinstance(rhs, IBin) and rhs.op == "*" and isinstance(rhs.a, IBin) and rhs.a.op == "*":
        rev = _nat_eq(em, rhs, lhs, known, depth + 1)
        if rev is not None:
            return f"Equal.sym(Nat, {em.i(rhs)}, {em.i(lhs)}, {rev})"
    # Structural congruence + commutativity for `+` and `*`
    if isinstance(lhs, IBin) and isinstance(rhs, IBin) and lhs.op == rhs.op and lhs.op in ("+", "*"):
        fn = "Nat.add" if lhs.op == "+" else "Nat.mul"
        comm = "Lem.add_comm" if lhs.op == "+" else "Lem.mul_comm_nat"
        # Direct order
        pa = _nat_eq(em, lhs.a, rhs.a, known, depth + 1)
        pb = _nat_eq(em, lhs.b, rhs.b, known, depth + 1)
        if pa is not None and pb is not None:
            sa, sb, ra, rb = em.i(lhs.a), em.i(lhs.b), em.i(rhs.a), em.i(rhs.b)
            s1 = None if pa == "{==}" else f"Equal.cong(Nat, Nat, u => {fn}(u, {sb}), {sa}, {ra}, {pa})"
            s2 = None if pb == "{==}" else f"Equal.cong(Nat, Nat, u => {fn}({ra}, u), {sb}, {rb}, {pb})"
            return _nat_trans(em.i(lhs), f"{fn}({ra}, {sb})", em.i(rhs), s1, s2) or "{==}"
        # Swapped order
        pa = _nat_eq(em, lhs.a, rhs.b, known, depth + 1)
        pb = _nat_eq(em, lhs.b, rhs.a, known, depth + 1)
        if pa is not None and pb is not None:
            sa, sb, ra, rb = em.i(lhs.a), em.i(lhs.b), em.i(rhs.a), em.i(rhs.b)
            sw = f"{comm}({sa}, {sb})"
            mid0 = f"{fn}({sb}, {sa})"
            mid1 = f"{fn}({ra}, {sa})"
            s1 = None if pb == "{==}" else f"Equal.cong(Nat, Nat, u => {fn}(u, {sa}), {sb}, {ra}, {pb})"
            s2 = None if pa == "{==}" else f"Equal.cong(Nat, Nat, u => {fn}({ra}, u), {sa}, {rb}, {pa})"
            tail = _nat_trans(mid0, mid1, em.i(rhs), s1, s2)
            return _nat_trans(em.i(lhs), mid0, em.i(rhs), sw, tail)
    return None


def _offsets(x, var) -> list:
    """Every index expression m that `x` reads at `m + var` (up to `+` AC), m not mentioning var."""
    found: list = []

    def mentions(i):
        if isinstance(i, IVar):
            return i.name == var
        if isinstance(i, IBin):
            return mentions(i.a) or mentions(i.b)
        if isinstance(i, core.IRead):
            return any(mentions(k) for k in i.idx)
        return False

    def walk(i):
        if isinstance(i, IBin):
            if i.op == "+":
                leaves = _nat_add_leaves(i)
                if IVar(var) in leaves:
                    idx = leaves.index(IVar(var))
                    others = [t for k, t in enumerate(leaves) if k != idx]
                    if others and not any(mentions(t) for t in others):
                        other = _build_add(others)
                        if other not in found:
                            found.append(other)
                for mine, other in ((i.a, i.b), (i.b, i.a)):
                    if mine == IVar(var) and not mentions(other) and other not in found:
                        found.append(other)
            walk(i.a), walk(i.b)
        elif isinstance(i, core.IRead):
            for k in i.idx:
                walk(k)
        return i

    core.map_index(x, walk)
    return found
