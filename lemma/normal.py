"""Prove an equation by bringing both sides to one normal form.

`autoprove` first tries to line the two sides up as they are written. That
fails when the same value is spelled with a different shape on each side: an
accumulator that starts at the bias instead of at zero, or terms regrouped
somewhere below the top of the expression. Here each side is rewritten
bottom-up on its own, and every rewrite carries its Bend proof:

  * a sum that starts at `z` becomes the sum from zero plus `z` (`sum_init`);
  * a sum taken in blocks, sum over c < a of sum over r < b of f(c * b + r),
    becomes the one sum of f over a * b terms (`sum_split`): this is how a
    kernel that spreads a long sum over several threads is recognized;
  * the same terms taken the other way, sum over r < b of sum over c < a of
    f(r + c * b), are first exchanged (`sum_swap`): that is a kernel whose
    b threads each take every b-th term, so that they read side by side;
  * a read at (y / b) * b + y % b is a read at y (`qr_b`): what unfolding a
    tensor laid out in the digits of an index leaves behind;
  * a read at (y / a) / b is a read at y / (a * b) (`qq_a_b`);
  * 1 / c is the program's constant k where c * k = 1 (`cm_`), and relu(0) is 0
    (`relu_step`): max(x, x) written out is x + relu(x - x);
  * every sum, product and negation is flattened and sorted, treating whatever
    is not ring arithmetic (reads, sums, functions) as an atom (`algebra`).

Where that does not close the equation, a second pass also uses that a sum is
linear: it is split over an addition of its terms (`sum_add`), and a factor that
does not depend on its index is moved out of it (`sum_scale`). That is how a
kernel which divides by the total once, after the loop, is recognized against a
spec that divides every term. The pass holds for a sum of any length, also one
that depends on an index.

Nothing here is trusted. The result is a proof term that Bend checks against
the laws like any other certificate.
"""
from __future__ import annotations

from . import algebra, core, prove
from .core import IBin, IConst, IVar


class _Normalizer:
    def __init__(self, prover, expand: bool, linear: bool = False, unshifted: bool = False):
        self.prover, self.em, self.expand, self.linear = prover, prover.emitter, expand, linear
        self.unshifted = unshifted          # the last pass: softmax denominators without their shift
        self.cache: dict = {}
        self.unchanged_leaves = prover.unchanged_normalization_leaves.setdefault(prover.normalization_scope(), set())

    def render(self, x) -> str:
        return self.prover.render(x)

    # proof terms: None stands for "the two sides are the same text"
    def trans(self, a, b, c, p, q):
        if p is None:
            return q
        if q is None:
            return p
        return f"Equal.trans(R, {self.render(a)}, {self.render(b)}, {self.render(c)}, {p}, {q})"

    def cong(self, context, a, b, p):
        if p is None:
            return None
        return f"Equal.cong(R, R, u => {context('u')}, {self.render(a)}, {self.render(b)}, {p})"

    def norm(self, x, axes):
        """Return the normal form of `x` and a proof that `x` equals it."""
        key = (x, tuple(axes))
        if key not in self.cache:
            # Reads and constants are visited the same way in every mode.
            leaf = isinstance(x, (core.Read, core.Const))
            if leaf and key in self.unchanged_leaves:
                return x, None
            self.prover.spend()
            y, p = self._norm(x, axes)
            if leaf and p is None and y == x:
                self.unchanged_leaves.add(key)
            if p is not None and (len(p) > 512 or "\n" in p):
                p = self.prover.named(x, y, axes, p)
            self.cache[key] = y, p
        return self.cache[key]

    def _norm(self, x, axes):
        em = self.em
        if isinstance(x, core.Const):
            return x, None
        if isinstance(x, core.Read):
            return self.rejoin(x)
        if isinstance(x, core.Fn):
            a, p = self.norm(x.a, axes)
            code = em.operation(x, "{}")
            y, p = core.Fn(x.name, a), self.cong(lambda u: code.format(u), x.a, a, p)
            if x.name == "relu" and a == core.ZERO:
                # relu(0) = 0 * step(0) = 0 (`relu_step`): max(x, x) written out is x + relu(x - x)
                ring = "~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib"
                zero, step = self.render(core.ZERO), f"fn(5n, {self.render(core.ZERO)})"
                pz = (f"Equal.trans(R, {self.render(y)}, mul({zero}, {step}), {zero}, relu_step({zero}), "
                      f"Lem.zero_mul({ring}, ~mul_comm, {step}))")
                return core.ZERO, self.trans(x, y, core.ZERO, p, pz)
            if x.name == "recip" and isinstance(a, core.Const):
                z, pz = self.reciprocal(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
            if x.name == "recip" and self.unshifted:
                z, pz = self.unshift(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
            return y, p
        if isinstance(x, core.Neg):
            a, p = self.norm(x.a, axes)
            y = core.Neg(a)
            return self.ring(x, y, self.cong(lambda u: f"neg({u})", x.a, a, p), axes)
        if isinstance(x, (core.Add, core.Mul, core.Select)):
            a, pa = self.norm(x.a, axes)
            b, pb = self.norm(x.b, axes)
            mid, y = type(x)(*self._rest(x), a, x.b), type(x)(*self._rest(x), a, b)
            first = self.cong(lambda u: em.operation(x, u, self.render(x.b)), x.a, a, pa)
            second = self.cong(lambda u: em.operation(x, self.render(a), u), x.b, b, pb)
            p = self.trans(x, mid, y, first, second)
            if isinstance(x, core.Select):
                z, pz = self.decided(y)
                return (y, p) if pz is None else (z, self.trans(x, y, z, p, pz))
            y, p = self.ring(x, y, p, axes)
            if isinstance(y, core.Add):
                z, pz = self.collect(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
            if isinstance(y, core.Add) and self.unshifted:
                z, pz = self.rotations(y, axes)
                if pz is None:
                    z, pz = self.blocks(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
            if isinstance(y, core.Mul):
                z, pz = self.exps(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
                z, pz = self.consts(y, axes)
                if pz is not None:
                    return z, self.trans(x, y, z, p, pz)
            return y, p
        if isinstance(x, core.Reduction):
            return self._reduction(x, axes)
        raise TypeError(x)

    def decided(self, y):
        """select(i == c, a, b) where i is below the size c in scope (`_below`): i is not c
        (`Lem.lt_ne`), and the select is b, by computation. Either side may be the bound.
        Return (b, the proof), or (y, None)."""
        em = self.em
        for v, c, lemma in ((y.i, y.j, "Lem.lt_ne"), (y.j, y.i, "Lem.lt_ne_r")):
            if not (isinstance(c, IConst) and c.value in em.sid):
                continue
            below = self.prover._below(v, c.value)
            if below is None:
                continue
            flag = f"{lemma}({em.i(v)}, {em.i(c)}, {below})"
            ra, rb = self.render(y.a), self.render(y.b)
            return y.b, (f"Equal.cong(Bool, R, u => P.sel(~R, u, {ra}, {rb}), "
                         f"Nat.is_eq({em.i(y.i)}, {em.i(y.j)}), False{{}}, {flag})")
        return y, None

    @staticmethod
    def _rest(x):
        return (x.i, x.j) if isinstance(x, core.Select) else ()

    def _reduction(self, x, axes):
        em = self.em
        if isinstance(x, core.Sum) and core.size_expr(x.size) == IConst(0):
            # a sum of no terms is its start, by computation (P.sum at 0n). A loop's entry
            # claim reads so: the running sum before its first iteration. Not a maximum:
            # an empty maximum has no agreed value.
            y, p = self.norm(x.init, axes)
            return y, self.trans(x, x.init, y, "{==}", p)
        if isinstance(x, core.Sum):
            plain, pp = self.below(x, axes)
            if pp is not None:
                y, py = self.norm(plain, axes)
                return y, self.trans(x, plain, y, pp, py)
        body, pb = self.norm(x.body, axes + [x.var])
        gathered, pg = self.gather(body, axes + [x.var])
        if pg is not None:
            # terms written out one by one at consecutive positions are a sum: normalize it too
            again, pa = self.norm(gathered, axes + [x.var])
            pb = self.trans(x.body, body, gathered, pb, pg)
            pb = self.trans(x.body, gathered, again, pb, pa)
            body = again
        init, pi = self.norm(x.init, axes)
        size, combine = em.i(core.size_expr(x.size)), em.combine(x)

        def f(e):
            return f"~(+{x.var} => {self.render(e)})"

        if isinstance(x, core.Max) or x.init == core.ZERO:
            # same fold, with its start value and its terms normalized
            y = type(x)(x.var, x.size, body, init)
            if pb is None and pi is None:
                return self.finish(y, axes) if isinstance(x, core.Sum) else (y, None)
            start = pi or "{==}"
            terms = pb or "{==}"
            p = (f"Lem.sum_ext(~R, ~{combine}, ~({self.render(x.init)}), ~({self.render(init)}), {f(x.body)}, {f(body)}, "
                 f"~({start}), ~(+{x.var} => {terms}), {size})")
            if isinstance(x, core.Sum):
                whole, pw = self.finish(y, axes)
                return whole, self.trans(x, y, whole, p, pw)
            return y, p
        # a sum from z is the sum from zero, plus z
        terms = type(x)(x.var, x.size, body, x.init)
        p = None
        if pb is not None:
            p = (f"Lem.sum_cong(~R, ~add, ~({self.render(x.init)}), {f(x.body)}, {f(body)}, "
                 f"~(+{x.var} => {pb}), {size})")
        zero = core.Sum(x.var, x.size, body)
        hoisted = core.Add(zero, x.init)
        move = (f"Lem.sum_init(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, {f(body)}, {size}, "
                f"{self.render(x.init)})")
        p = self.trans(x, terms, hoisted, p, move)
        whole, pw = self.finish(zero, axes)
        if pw is not None:
            # a sum taken in blocks is one sum
            joined = core.Add(whole, x.init)
            p = self.trans(x, hoisted, joined, p, self.cong(lambda u: f"add({u}, {self.render(x.init)})", zero, whole, pw))
            zero, hoisted = whole, joined
        y = core.Add(zero, init)
        p = self.trans(x, hoisted, y, p, self.cong(lambda u: f"add({self.render(zero)}, {u})", x.init, init, pi))
        return self.ring(x, y, p, axes)

    def gather(self, y, axes):
        """Terms of `y` that are one term read at b consecutive positions e, e + 1, ...,
        e + b - 1 of an index are the sum over r < b of that term at e + r. A kernel that
        reads four floats at once (`float4`) writes such terms out by hand. Needs the values
        of the literals 1 to b (`lit_`): a sum of b terms unfolds by computation only at the
        number b itself. Return `y` with those terms replaced by the sum and the proof, or
        (y, None)."""
        terms = _summands(y)
        if len(terms) < 2:
            return y, None
        known = {n for n, _ in self.prover.laws.declarations}
        for base, template, members in _runs(terms):
            b = len(members)
            # `lit_` reaches past SMALL for `sumproof.unrolled` only: this proof grows with b squared
            if b > prove.SMALL or any(f"lit_{j}" not in known for j in range(1, b + 1)):
                continue
            new, p = self._gathered(y, terms, base, template, members, axes)
            if p is not None:
                return new, p
        return y, None

    def _gathered(self, y, terms, base, template, members, axes):
        em, render, b = self.em, self.render, len(members)
        var = f"j{self.depth(axes)}"

        def filled(index):
            return core.map_reads(template, lambda r: core.Read(r.tensor, tuple(
                index if i == _HOLE else i for i in r.idx)), lambda r: r)

        body = filled(IBin("+", base, IVar(var)))
        whole = core.Sum(var, b, body)

        def at(index: str) -> str:
            """The term with its consecutive index spelled as Bend text."""
            return render(filled(IVar("GATHERED"))).replace("GATHERED", index)

        e = em.i(base)
        fun = f"~(+{var} => {render(body)})"
        unfolded = f"P.sum(~R, ~add, ~(c(0n)), {fun}, {b}n)"
        # the sum of b terms, at the number b itself: z + f(0) + ... + f(b - 1), by computation
        slots = [at(f"Nat.add({e}, {j}n)") for j in range(b)]
        mine = [render(m) for m in members]

        def chain(parts):
            out = "c(0n)"
            for part in parts:
                out = f"add({out}, {part})"
            return out

        # each term of the unfolded sum is the term as the program reads it
        proof = None
        for j in range(b):
            if j == 0:
                step = f"Equal.cong(Nat, R, gat => {at('gat')}, Nat.add({e}, 0n), {e}, Lem.add_zero_r({e}))"
            else:
                nj = em.i(IConst(j))
                step = (f"Equal.cong(Nat, R, gat => {at('gat')}, Nat.add({e}, {j}n), Nat.add({e}, {nj}), "
                        f"Equal.cong(Nat, Nat, v => Nat.add({e}, v), {j}n, {nj}, Equal.sym(Nat, {nj}, {j}n, lit_{j})))")
            before, after = chain(mine[:j] + slots[j:]), chain(mine[:j + 1] + slots[j + 1:])
            context = chain(mine[:j] + ["u"] + slots[j + 1:])
            step = f"Equal.cong(R, R, u => {context}, {slots[j]}, {mine[j]}, {step})"
            proof = step if proof is None else f"Equal.trans(R, {unfolded}, {before}, {after}, {proof}, {step})"
        # then without the zero
        zeroed = core.ZERO
        for m in members:
            zeroed = core.Add(zeroed, m)
        plain = members[0]
        for m in members[1:]:
            plain = core.Add(plain, m)
        drop = algebra.proof(zeroed, plain, render)
        if drop is None:
            return y, None
        drop = self.prover.named(zeroed, plain, axes, drop)
        size = em.i(IConst(b))
        resize = f"Equal.cong(Nat, R, m => P.sum(~R, ~add, ~(c(0n)), {fun}, m), {size}, {b}n, lit_{b})"
        p = f"Equal.trans(R, {render(whole)}, {unfolded}, {render(zeroed)}, {resize}, {proof})"
        p = f"Equal.trans(R, {render(whole)}, {render(zeroed)}, {render(plain)}, {p}, {drop})"
        p = self.prover.named(whole, plain, axes, p)
        p = f"Equal.sym(R, {render(whole)}, {render(plain)}, {p})"
        # and in the order the terms stand in `y`
        others = [t for t in terms if not any(t is m for m in members)]
        if not others:
            regrouped, new = plain, whole
        else:
            rest = others[0]
            for t in others[1:]:
                rest = core.Add(rest, t)
            regrouped, new = core.Add(rest, plain), core.Add(rest, whole)
            p = f"Equal.cong(R, R, u => add({render(rest)}, u), {render(plain)}, {render(whole)}, {p})"
        if regrouped != y:
            order = algebra.proof(y, regrouped, render)
            if order is None:
                return y, None
            p = self.trans(y, regrouped, new, self.prover.named(y, regrouped, axes, order), p)
        return new, self.prover.named(y, new, axes, p)

    # -- exponentials, as an online softmax rescales them ----------------------------------

    def exps(self, x, axes):
        """`x` is a product in normal form. Its exponentials are one exponential of the sum
        of their arguments (`exp_add`, read backwards), and an exponential that multiplies
        a sum whose terms hold one moves into it (`Lem.sum_scale`, backwards), where it
        joins theirs: exp(E_j - m) * exp(m - X) is exp(E_j - X). That is how a sum kept
        relative to a running maximum is the same sum relative to the next one. Return the
        new form and its proof, or (x, None)."""
        if not self.linear and not self.expand:
            return x, None
        factors = _factors(x)
        exps = [f for f in factors if _is_exp(f)]
        sums = [f for f in factors if isinstance(f, core.Sum) and f.init == core.ZERO and _holds_exp(f.body)]
        if exps and sums:
            return self.absorb(x, factors, exps, sums[0], axes)
        if len(exps) < 2:
            return x, None
        a, b = exps[0], exps[1]
        rest = [f for f in factors if f is not a and f is not b]
        grouped = core.Mul(core.Mul(a, b), _product(rest)) if rest else core.Mul(a, b)
        p = None
        if grouped != x:
            steps = algebra.proof(x, grouped, self.render)
            if steps is None:
                return x, None
            p = self.prover.named(x, grouped, axes, steps)
        joined = core.Fn("exp", core.Add(a.a, b.a))
        ra, rb = self.render(a.a), self.render(b.a)
        add = f"Equal.sym(R, fn(0n, add({ra}, {rb})), mul({self.render(a)}, {self.render(b)}), exp_add({ra}, {rb}))"
        after = core.Mul(joined, _product(rest)) if rest else joined
        if rest:
            add = f"Equal.cong(R, R, u => mul(u, {self.render(_product(rest))}), {self.render(core.Mul(a, b))}, {self.render(joined)}, {add})"
        p = self.trans(x, grouped, after, p, add)
        y, py = self.norm(after, axes)
        return y, self.trans(x, after, y, p, py)

    def consts(self, x, axes):
        """`x` is a product in normal form. Two of its factors that are constants (or
        reciprocals of constants) whose product is a third constant of the programs are
        that constant (`cm_`, stated by `prove` in exact arithmetic): a mean of means,
        0.5 * 0.5, is the mean, 0.25. Return the new form and its proof, or (x, None)."""
        if not hasattr(self, "products"):
            self.products = {name: c for name, _, _, c in prove.constant_products(self.em)}
        known = {n for n, _ in self.prover.laws.declarations}
        factors = _factors(x)
        atoms = [k for k, f in enumerate(factors) if prove.constant_value(f) is not None]
        for i, ka in enumerate(atoms):
            for kb in atoms[i + 1:]:
                for a, b in ((factors[ka], factors[kb]), (factors[kb], factors[ka])):
                    name = prove.constant_name(self.em, a, b)
                    if name in known and name in self.products:
                        rest = [f for k, f in enumerate(factors) if k not in (ka, kb)]
                        return self._fold(x, a, b, rest, name, self.products[name], axes)
        return x, None

    def collect(self, y, axes):
        """`y` is a sum in normal form. Two of its terms that are one term u scaled by the
        constants a and b (a term with no constant factor is u * 1) whose sum is a constant c
        of the programs (`ca_`, stated by `prove` in exact arithmetic) are the one term u * c:
        x + x, which nvcc writes for x * 2.0f, is x * 2. Only ever collects, so each step
        leaves one term fewer. Return the new form and its proof, or (y, None)."""
        if not hasattr(self, "sums"):
            known = {n for n, _ in self.prover.laws.declarations}
            self.sums = {(a, b): (name, c) for name, a, b, c in prove.constant_sums(self.em) if name in known}
        if not self.sums:
            return y, None
        terms = _summands(y)
        split = [_scaled(t) for t in terms]
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                (ka, u), (kb, v) = split[i], split[j]
                if u != v:
                    continue
                for a, b in ((ka, kb), (kb, ka)):
                    if (a, b) in self.sums:
                        name, c = self.sums[a, b]
                        rest = [t for k, t in enumerate(terms) if k not in (i, j)]
                        return self._collected(y, u, a, b, c, name, rest, axes)
        return y, None

    def _collected(self, y, u, a, b, c, name, rest, axes):
        rd = self.render
        pair = core.Add(core.Mul(u, a), core.Mul(u, b))
        grouped = core.Add(pair, _chain(rest)) if rest else pair
        p = None
        if grouped != y:
            steps = algebra.proof(y, grouped, rd)
            if steps is None:
                return y, None
            p = self.prover.named(y, grouped, axes, steps)
        joined, scaled = core.Mul(u, core.Add(a, b)), core.Mul(u, c)
        # u a + u b = u (a + b) (`distrib`) = u c (`ca_`)
        undo = f"Equal.sym(R, {rd(joined)}, {rd(pair)}, distrib({rd(u)}, {rd(a)}, {rd(b)}))"
        fold = f"Equal.cong(R, R, w => mul({rd(u)}, w), {rd(core.Add(a, b))}, {rd(c)}, {name})"
        step = f"Equal.trans(R, {rd(pair)}, {rd(joined)}, {rd(scaled)}, {undo}, {fold})"
        after = scaled
        if rest:
            after = core.Add(scaled, _chain(rest))
            step = f"Equal.cong(R, R, w => add(w, {rd(_chain(rest))}), {rd(pair)}, {rd(scaled)}, {step})"
        p = self.trans(y, grouped, after, p, step)
        z, pz = self.norm(after, axes)
        return z, self.trans(y, after, z, p, pz)

    def reciprocal(self, r, axes):
        """`r` is 1 / c for a constant c. Where the programs also hold the constant k = 1 / c
        (x / 2 against x * 0.5), it is k: from c * (1 / c) = 1 and c * k = 1 (both `cm_`),
        1 / c = (c * k) * (1 / c) = k * (c * (1 / c)) = k. Return (k, proof) or (r, None)."""
        if not hasattr(self, "products"):
            self.products = {name: c for name, _, _, c in prove.constant_products(self.em)}
        known = {n for n, _ in self.prover.laws.declarations}
        c, one = r.a, core.ONE
        value = prove.constant_value(r)

        def law(a, b):
            """A `cm_` hypothesis {a * b == 1} or {b * a == 1}, as (left factor, right factor, name)."""
            for u, v in ((a, b), (b, a)):
                name = prove.constant_name(self.em, u, v)
                if name in known and self.products.get(name) == one:
                    return u, v, name
            return None

        first = law(c, r)
        if first is None:
            return r, None
        for k in sorted(self.em.cid, key=repr):
            if k in (0.0, 1.0) or prove.constant_value(core.Const(k)) != value:
                continue
            k = core.Const(k)
            second = law(c, k)
            if second is None:
                continue
            (a1, b1, h1), (a2, b2, h2) = first, second
            p1, p2 = core.Mul(a1, b1), core.Mul(a2, b2)
            e1, e2 = core.Mul(p2, r), core.Mul(k, p1)
            ring_a = algebra.proof(r, core.Mul(one, r), self.render)
            ring_b = algebra.proof(e1, e2, self.render)
            if ring_a is None or ring_b is None:
                continue
            rd = self.render
            steps = [
                (core.Mul(one, r), self.prover.named(r, core.Mul(one, r), axes, ring_a)),
                (e1, f"Equal.cong(R, R, u => mul(u, {rd(r)}), {rd(one)}, {rd(p2)}, "
                     f"Equal.sym(R, {rd(p2)}, {rd(one)}, {h2}))"),
                (e2, self.prover.named(e1, e2, axes, ring_b)),
                (core.Mul(k, one), f"Equal.cong(R, R, u => mul({rd(k)}, u), {rd(p1)}, {rd(one)}, {h1})"),
                (k, f"mul_one({rd(k)})"),
            ]
            proof, here = None, r
            for after, step in steps:
                proof = self.trans(r, here, after, proof, step)
                here = after
            return k, proof
        return r, None

    def _fold(self, x, a, b, rest, name, c, axes):
        pair = core.Mul(a, b)
        grouped = core.Mul(pair, _product(rest)) if rest else pair
        p = None
        if grouped != x:
            steps = algebra.proof(x, grouped, self.render)
            if steps is None:
                return x, None
            p = self.prover.named(x, grouped, axes, steps)
        step = name
        after = core.Mul(c, _product(rest)) if rest else c
        if rest:
            step = (f"Equal.cong(R, R, u => mul(u, {self.render(_product(rest))}), {self.render(pair)}, "
                    f"{self.render(c)}, {name})")
        p = self.trans(x, grouped, after, p, step)
        y, py = self.norm(after, axes)
        return y, self.trans(x, after, y, p, py)

    def rotations(self, y, axes):
        """`y` is a sum of n terms that are one term read at a device's neighbours along a ring
        of n devices: at (v + s) % n for every s below n, v a variable below n, as a ring
        all-reduce built from ppermute adds them on device v. That is the sum of the term over
        all n devices (`Lem.sum_rot`, a sum rotated by v is the sum). Return it and the
        proof, or (y, None)."""
        em, known, render = self.em, self.prover.known, self.render
        terms = _summands(y)
        n = len(terms)
        if (n < 2 or n > prove.SMALL or f"lit_{n}" not in known or n not in em.sid
                or not {f"lo_{n}", f"mm_{n}", f"mp_{n}"} <= known):
            return y, None
        for v, (bound, below) in list(self.prover.facts.items()):
            if bound != IConst(n):
                continue
            found = _ring(terms, v, n)
            if found is None:
                continue
            template, holes = found
            chain = _chain(terms)
            regroup = None
            if chain != y:
                regroup = algebra.proof(y, chain, render)
                if regroup is None:
                    return y, None
                regroup = self.prover.named(y, chain, axes, regroup)
            out = self._rotated(chain, terms, template, holes, v, n, below, axes)
            if out is not None:
                z, pz = out
                return z, self.trans(y, chain, z, regroup, pz)
        return y, None

    def _rotated(self, y, terms, template, holes, v, n, below, axes):
        em, known, render = self.em, self.prover.known, self.render
        N = em.i(IConst(n))
        md = lambda x: f"io(1n, {x}, {N})"                  # noqa: E731
        # each term is the template at its own hole; the hole is md(v + s) for a literal s
        shifts, steps = [], []
        for term, hole in zip(terms, holes):
            found = _shift_of(hole, v, n)
            if found is None:
                return None
            s, nat = self._shift_proof(hole, v, n, found)
            if nat is None:
                return None
            shifts.append(s)
            steps.append(nat)
        if sorted(shifts) != list(range(n)):
            return None
        mark = "%ring"

        def at(text):
            """The template with its hole spelled as Bend text."""
            return render(core.map_index(template, lambda i: _replace(i, IVar(mark), IVar("RINGHOLE")))).replace(
                "RINGHOLE", text)

        # the terms as the template at md(v + s): an atom each, spelled through a variable
        atoms = [core.map_index(template, lambda i, s=s: _replace(i, IVar(mark), IVar(md(f"Nat.add({v}, {s}n)"))))
                 for s in shifts]
        proof, current = None, y
        for k, (term, hole, nat) in enumerate(zip(terms, holes, steps)):
            if nat == "{==}":
                continue
            before = list(atoms[:k]) + list(terms[k:])
            after = list(atoms[:k + 1]) + list(terms[k + 1:])
            context = [render(t) for t in before]
            context[k] = "u"
            step = f"Equal.cong(R, R, u => {_chain_text(context)}, {render(term)}, {at(md(f'Nat.add({v}, {shifts[k]}n)'))}, " \
                   f"Equal.cong(Nat, R, h => {at('h')}, {em.i(hole)}, {md(f'Nat.add({v}, {shifts[k]}n)')}, {nat}))"
            new = _chain(after)
            proof = self.trans(y, _chain(before), new, proof, step)
        replaced = _chain(atoms)
        # the n terms in the order of the sum over t, by computation at n (`lit_n`)
        fun = f"~(+ring => {at(md(f'Nat.add({v}, ring)'))})"
        unrolled = f"P.sum(~R, ~add, ~(c(0n)), {fun}, {n}n)"
        ordered = [atoms[shifts.index(t)] for t in range(n)]
        zeroed = core.ZERO
        for a in ordered:
            zeroed = core.Add(zeroed, a)
        order = algebra.proof(replaced, zeroed, render)
        if order is None:
            return None
        size = f"Equal.cong(Nat, R, m => P.sum(~R, ~add, ~(c(0n)), {fun}, m), {N}, {n}n, lit_{n})"
        whole = f"P.sum(~R, ~add, ~(c(0n)), {fun}, {N})"
        to_sum = f"Equal.trans(R, {render(replaced)}, {render(zeroed)}, {whole}, {order}, " \
                 f"Equal.sym(R, {whole}, {render(zeroed)}, Equal.trans(R, {whole}, {unrolled}, {render(zeroed)}, {size}, {{==}})))"
        proof = f"Equal.trans(R, {render(y)}, {render(replaced)}, {whole}, {proof or '{==}'}, {to_sum})"
        # rotated by v, it is the sum over the devices
        sid = prove._nat(em.sid[n])
        zero_below = self.prover._below(IConst(0), n)
        if zero_below is None:
            return None
        wrap = (f"Equal.trans(Nat, {md(N)}, {md('0n')}, 0n, mp_{n}(0n), lo_{n}(0n, {zero_below}))")
        total = core.Sum("ring", n, core.map_index(template, lambda i: _replace(i, IVar(mark), IVar("ring"))))
        total = _rename(total, self.depth(axes))
        rot = (f"Lem.sum_rot(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, ~(x => {md('x')}), ~({N}), "
               f"~(np({sid})), ~(n_succ({sid})), ~(+r => b => lo_{n}(r, b)), ~({wrap}), ~(+a => +b => mm_{n}(a, b)), "
               f"~(+ring => {at('ring')}), {v}, {below})")
        proof = f"Equal.trans(R, {render(y)}, {whole}, {render(total)}, {proof}, {rot})"
        proof = self.prover.named(y, total, axes, proof)
        z, pz = self.norm(total, axes)
        return z, self.trans(y, total, z, proof, pz)

    def blocks(self, y, axes):
        """`y` is a sum of m sums of literal sizes, one term read at positions c + r, r below the
        block's size, each block starting where the one before it ends: the sum of that term over
        all their positions (`Lem.sum_append`, by the literals' values `lit_`). A sum over devices
        of each one's block, read on one device, is written so, and so is attention over tiles of
        keys once the first tiles have been joined. Return it and the proof, or (y, None)."""
        em, known, render = self.em, self.prover.known, self.render
        terms = _summands(y)
        m = len(terms)
        if m < 2:
            return y, None
        # a block of one term is no longer a sum (core.normalize): it is that term, read at a literal
        sums = [t for t in terms if isinstance(t, core.Sum)]
        if not sums or not all(t.init == core.ZERO and isinstance(t.size, int) for t in sums):
            return y, None
        ref, var = sums[0], sums[0].var
        if any(t.var != var or f"lit_{t.size}" not in known for t in sums):
            return y, None
        terms = [ref] + [t for t in terms if t is not ref]
        inner = int(var[1:]) + 1 if var[:1] == "j" and var[1:].isdigit() else 0

        def summed(t):
            # a bare term names its binders from the top; under the sum they start one deeper
            return t.body if isinstance(t, core.Sum) else _rename(t, inner)

        def length(t):
            return t.size if isinstance(t, core.Sum) else 1

        mark = IVar("%block")
        template, offsets = None, []
        # Every other term against the first, by position: two equal terms (s + s, which nvcc
        # writes for s * 2) read no different block, so they are not a partition into blocks.
        for t in terms[1:]:
            pairs = []
            tpl = _block_template(ref.body, summed(t), mark, pairs, var)
            if tpl is None or not pairs or len({a for a, _ in pairs}) > 1 or len({c for _, c in pairs}) > 1:
                return y, None
            if template is None:
                template = tpl
            elif tpl != template:
                return y, None
            offsets.append(pairs[0][1])
        if template is None:
            return y, None
        first = []
        _block_template(ref.body, summed(terms[1]), mark, first, var)
        if not first or None in offsets:
            return y, None
        holes = [first[0][0]] + offsets
        found = [_block_offset(h, var) if isinstance(t, core.Sum) else _literal(h) for t, h in zip(terms, holes)]
        if None in found:
            return y, None
        # each block starts where the one before it ends
        starts = sorted(zip(found, (length(t) for t in terms)))
        if [c for c, _ in starts] != [sum(n for _, n in starts[:k]) for k in range(m)]:
            return y, None
        total = sum(length(t) for t in terms)
        if total not in em.sid or f"lit_{total}" not in known:
            return y, None
        blk = "blk"

        def f(text):
            return render(core.map_index(template, lambda i: _replace(i, mark, IVar("BLOCKHOLE")))).replace(
                "BLOCKHOLE", text)

        fun = f"~(+{blk} => {f(blk)})"
        # each block as P.sum over its literal number of terms at a literal offset
        literal = {}
        for t, hole, c in zip(terms, holes, found):
            b = length(t)
            lit_sum = (f"P.sum(~R, ~add, ~(c(0n)), ~(+{var} => {f(f'Nat.add({c}n, {var})' if c else var)}), {b}n)")
            if not isinstance(t, core.Sum):
                # the term is f at its literal, and a sum of one term computes to 0 + f(c)
                lit = _literal_proof(hole, em, known)
                if lit is None:
                    return y, None
                at_c = f(f"{c}n")
                read = f"Equal.cong(Nat, R, h => {f('h')}, {em.i(hole)}, {c}n, {lit})"
                unit = f"Equal.sym(R, add({at_c}, c(0n)), {at_c}, add_zero({at_c}))"
                swap = f"add_comm({at_c}, c(0n))"
                one = (f"Equal.trans(R, {at_c}, add({at_c}, c(0n)), {lit_sum}, {unit}, {swap})")
                literal[c] = (t, lit_sum, f"Equal.trans(R, {render(t)}, {at_c}, {lit_sum}, {read}, {one})")
                continue
            nb = em.i(IConst(b))
            size = (f"Equal.cong(Nat, R, n_ => P.sum(~R, ~add, ~(c(0n)), ~(+{var} => {f(em.i(hole))}), n_), "
                    f"{nb}, {b}n, lit_{b})")
            proof = size
            if hole != IVar(var):
                k = hole.a if hole.b == IVar(var) else hole.b
                lit = _literal_proof(k, em, known)
                if lit is None:
                    return y, None
                # k + var = c + var, by the literals' values
                nat = f"Equal.cong(Nat, Nat, u => Nat.add(u, {var}), {em.i(k)}, {c}n, {lit})"
                if hole.a == IVar(var):
                    nat = (f"Equal.trans(Nat, Nat.add({var}, {em.i(k)}), Nat.add({em.i(k)}, {var}), Nat.add({c}n, {var}), "
                           f"Lem.add_comm({var}, {em.i(k)}), {nat})")
                point = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{var} => {f(em.i(hole))}), "
                         f"~(+{var} => {f(f'Nat.add({c}n, {var})')}), ~(+{var} => Equal.cong(Nat, R, h => {f('h')}, "
                         f"{em.i(hole)}, Nat.add({c}n, {var}), {nat})), {b}n)")
                mid = f"P.sum(~R, ~add, ~(c(0n)), ~(+{var} => {f(em.i(hole))}), {b}n)"
                proof = f"Equal.trans(R, {render(t)}, {mid}, {lit_sum}, {size}, {point})"
            literal[c] = (t, lit_sum, proof)
        # in the order of the offsets, appended: the sum so far, then the next block
        ordered = [literal[c][0] for c, _ in starts]
        left = ordered[0]
        for t in ordered[1:]:
            left = core.Add(left, t)
        order = algebra.proof(y, left, render)
        if order is None:
            return y, None
        proof = self.prover.named(y, left, axes, order) if order != "{==}" and order else None
        acc_text, acc_proof = literal[0][1], literal[0][2]
        current = render(ordered[0])
        for c, b in starts[1:]:
            t, lit_sum, p_k = literal[c]
            # (acc + term) with both literal: Lem.sum_append backwards
            joined = f"P.sum(~R, ~add, ~(c(0n)), {fun}, {c + b}n)"
            app = (f"Equal.sym(R, {joined}, add({acc_text}, {lit_sum}), Lem.sum_append(~R, ~add, ~(c(0n)), "
                   f"~add_assoc, ~add_zero, {fun}, {c}n, {b}n))")
            before = f"add({current}, {render(t)})"
            both = (f"Equal.trans(R, {before}, add({acc_text}, {render(t)}), add({acc_text}, {lit_sum}), "
                    f"Equal.cong(R, R, u => add(u, {render(t)}), {current}, {acc_text}, {acc_proof}), "
                    f"Equal.cong(R, R, u => add({acc_text}, u), {render(t)}, {lit_sum}, {p_k}))")
            acc_proof = f"Equal.trans(R, {before}, add({acc_text}, {lit_sum}), {joined}, {both}, {app})"
            acc_text, current = joined, before
        result = core.Sum(var, total, core.map_index(template, lambda i: _replace(i, mark, IVar(var))))
        final = (f"Equal.cong(Nat, R, n_ => P.sum(~R, ~add, ~(c(0n)), {fun}, n_), {total}n, {em.i(IConst(total))}, "
                 f"Equal.sym(Nat, {em.i(IConst(total))}, {total}n, lit_{total}))")
        chain = f"Equal.trans(R, {current}, {acc_text}, {render(result)}, {acc_proof}, {final})"
        proof = self.trans(y, left, result, proof, self.prover.named(left, result, axes, chain))
        z, pz = self.norm(result, axes)
        return z, self.trans(y, result, z, proof, pz)

    def _shift_proof(self, hole, v, n, s):
        """{hole == io(1n, Nat.add(v, sn), n(n)) : Nat}, hole being v, or (v + c1 + c2 ...) % n
        with the remainders inside taken away first, its constants summing to s modulo n."""
        em, known = self.em, self.prover.known
        N = em.i(IConst(n))
        target = f"io(1n, Nat.add({v}, {s}n), {N})"
        if hole == IVar(v):
            # v = v + 0 = (v + 0) % n, below n
            below = self.prover._below(IVar(v), n)
            if below is None or s != 0:
                return s, None
            plus = f"Equal.sym(Nat, Nat.add({v}, 0n), {v}, Lem.add_zero_r({v}))"
            lo = f"Equal.sym(Nat, {target}, Nat.add({v}, 0n), lo_{n}(Nat.add({v}, 0n), " \
                 f"Equal.trans(Bool, Nat.is_lt(Nat.add({v}, 0n), {N}), Nat.is_lt({v}, {N}), True{{}}, " \
                 f"Equal.cong(Nat, Bool, u => Nat.is_lt(u, {N}), Nat.add({v}, 0n), {v}, Lem.add_zero_r({v})), {below})))"
            return s, f"Equal.trans(Nat, {v}, Nat.add({v}, 0n), {target}, {plus}, {lo})"
        # take the remainders inside away (mm_n), then add the literals up
        flat, p = self._simplified(hole)
        if flat == IVar(v):
            # it simplified to v itself
            _, plain = self._shift_proof(flat, v, n, s)
            return s, None if plain is None else _nat_trans(em.i(hole), v, target, p, plain)
        consts = []
        x = flat.a if isinstance(flat, IBin) and flat.op == "%" else None
        while isinstance(x, IBin) and x.op == "+" and isinstance(x.b, IConst):
            consts.append(x.b.value)
            x = x.a
        if x != IVar(v) or not consts or any(c > prove.SMALL or f"lit_{c}" not in known for c in consts):
            return s, None
        consts.reverse()
        # rewrite each size to its literal, then reassociate: v + c1 + c2 = v + (c1 + c2)
        proof, acc, built, prev = None, 0, v, v
        for c in consts:
            nc = em.i(IConst(c))
            if acc == 0:
                # Nat.add(v, n(c)) = Nat.add(v, cn)
                new = f"Nat.add({v}, {c}n)"
                step = f"Equal.cong(Nat, Nat, u => Nat.add({v}, u), {nc}, {c}n, lit_{c})"
                prev = f"Nat.add({v}, {nc})"
                proof = step
                built, acc = new, c
            else:
                # Nat.add(Nat.add(v, accn), n(c)) = Nat.add(Nat.add(v, accn), cn) = Nat.add(v, (acc + c)n)
                old = f"Nat.add({built}, {nc})"
                lit_step = f"Equal.cong(Nat, Nat, u => Nat.add({built}, u), {nc}, {c}n, lit_{c})"
                assoc = f"Lem.add_assoc_nat({v}, {acc}n, {c}n)"
                new = f"Nat.add({v}, {acc + c}n)"
                both = f"Equal.trans(Nat, {old}, Nat.add({built}, {c}n), {new}, {lit_step}, {assoc})"
                # lift the proof so far into the outer addition
                lifted = f"Equal.cong(Nat, Nat, u => Nat.add(u, {nc}), {prev}, {built}, {proof})" if proof else None
                outer_old = f"Nat.add({prev}, {nc})"
                proof = (f"Equal.trans(Nat, {outer_old}, {old}, {new}, {lifted}, {both})" if lifted else both)
                prev, built, acc = outer_old, new, acc + c
        inner_text = prev                                  # the sum as the index spells it
        # Nat.add(v, total) % n: take n away while total >= n (mp_n)
        current = f"Nat.add({v}, {acc}n)"
        steps = f"Equal.cong(Nat, Nat, u => io(1n, u, {N}), {inner_text}, {current}, {proof})"
        left = f"io(1n, {inner_text}, {N})"
        while acc >= n:
            rest = acc - n
            # v + acc = (v + rest) + n
            split = (f"Equal.sym(Nat, Nat.add(Nat.add({v}, {rest}n), {n}n), {current}, "
                     f"Lem.add_assoc_nat({v}, {rest}n, {n}n))")
            back = f"Equal.cong(Nat, Nat, u => Nat.add(Nat.add({v}, {rest}n), u), {n}n, {N}, Equal.sym(Nat, {N}, {n}n, lit_{n}))"
            spelled = f"Nat.add(Nat.add({v}, {rest}n), {N})"
            to_n = f"Equal.trans(Nat, {current}, Nat.add(Nat.add({v}, {rest}n), {n}n), {spelled}, {split}, {back})"
            wrapped = f"Equal.trans(Nat, io(1n, {current}, {N}), io(1n, {spelled}, {N}), io(1n, Nat.add({v}, {rest}n), {N}), " \
                      f"Equal.cong(Nat, Nat, u => io(1n, u, {N}), {current}, {spelled}, {to_n}), mp_{n}(Nat.add({v}, {rest}n)))"
            steps = f"Equal.trans(Nat, {left}, io(1n, {current}, {N}), io(1n, Nat.add({v}, {rest}n), {N}), {steps}, {wrapped})"
            current, acc = f"Nat.add({v}, {rest}n)", rest
        if acc != s:
            return s, None
        return s, _nat_trans(em.i(hole), em.i(flat), target, p, steps)

    def unshift(self, x, axes):
        """`x` is 1 / y, y in normal form. 1 / exp(k) is exp(-k) (`Lem.recip_exp`). And where y
        is a sum of exponentials whose exponents share terms k that do not depend on the
        sum's index, as a softmax that subtracts the maximum writes them, exp(k) moves out of
        the sum (`exp_add`, `Lem.sum_scale`) and out of the reciprocal (`recip_mul`), where
        it becomes exp(-k) and meets the numerator's: exp(e - m) / sum exp(e_j - m) is
        exp(e) / sum exp(e_j). Return the new form and its proof, or (x, None)."""
        em, render, y = self.em, self.render, x.a
        if _is_exp(y):
            k = y.a
            if isinstance(k, core.Neg):
                # 1 / exp(-m) = exp(m): -m + m = m + -m = 0
                j = k.a
                inv = (f"Equal.trans(R, add({render(k)}, {render(j)}), add({render(j)}, {render(k)}), c(0n), "
                       f"add_comm({render(k)}, {render(j)}), add_neg({render(j)}))")
            else:
                j, inv = core.Neg(k), f"add_neg({render(k)})"
            out = core.Fn("exp", j)
            p = (f"Lem.recip_exp(~R, ~add, ~mul, ~(u => fn(0n, u)), ~(u => fn(2n, u)), ~(c(0n)), ~(c(1n)), "
                 f"~add_zero, ~mul_assoc, ~mul_comm, ~mul_one, ~exp_add, "
                 f"~(u => recip_cancel(fn(0n, u), pos_exp(u))), {render(k)}, {render(j)}, {inv})")
            z, pz = self.norm(out, axes)
            return z, self.trans(x, out, z, p, pz)
        if not (isinstance(y, core.Sum) and y.init == core.ZERO and _is_exp(y.body)):
            return x, None
        j, terms = y.var, _summands(y.body.a)
        moving = [t for t in terms if j not in _free(t)]
        staying = [t for t in terms if j in _free(t)]
        if not moving or not staying:
            return x, None
        b, k = _sum(staying), _sum(moving)
        e, inner = y.body.a, core.Add(b, k)
        p = None
        if inner != e:
            steps = algebra.proof(e, inner, render)
            if steps is None:
                return x, None
            p = self.prover.named(e, inner, axes + [j], steps)
        ek, eb = core.Fn("exp", k), core.Fn("exp", b)
        split = core.Mul(ek, eb)
        # exp(e) = exp(b + k) = exp(b) exp(k) = exp(k) exp(b), under the sum
        point = self.trans(y.body, core.Fn("exp", inner), core.Mul(eb, ek),
                           self.cong(lambda u: f"fn(0n, {u})", e, inner, p), f"exp_add({render(b)}, {render(k)})")
        point = self.trans(y.body, core.Mul(eb, ek), split, point, f"mul_comm({render(eb)}, {render(ek)})")
        size = em.i(core.size_expr(y.size))
        rows = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{j} => {render(y.body)}), ~(+{j} => {render(split)}), "
                f"~(+{j} => {self.prover.named(y.body, split, axes + [j], point)}), {size})")
        rest = core.Sum(j, y.size, eb)
        scale = (f"Lem.sum_scale(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, "
                 f"~(+{j} => {render(eb)}), {size}, {render(ek)})")
        out = core.Mul(ek, rest)
        q = self.trans(y, core.Sum(j, y.size, split), out, rows, scale)
        q = self.cong(lambda u: f"fn(2n, {u})", y, out, self.prover.named(y, out, axes, q))
        apart = core.Mul(core.Fn("recip", ek), core.Fn("recip", rest))
        q = self.trans(x, core.Fn("recip", out), apart, q, f"recip_mul({render(ek)}, {render(rest)})")
        # exp(k) stood under the sum's binder and now stands beside it: name its own binders
        # after the depth they have there, as the numerator's are
        apart = _rename(apart, self.depth(axes))
        z, pz = self.norm(apart, axes)
        return z, self.prover.named(x, z, axes, self.trans(x, apart, z, q, pz))

    def absorb(self, x, factors, exps, s, axes):
        """`exps` times the sum `s`, among `factors`: the exponentials that do not read the
        sum's variable move inside it."""
        outside = [f for f in exps if s.var not in _free(f)]
        if not outside:
            return x, None
        k = _product(outside)
        rest = [f for f in factors if f is not s and not any(f is o for o in outside)]
        grouped = core.Mul(core.Mul(k, s), _product(rest)) if rest else core.Mul(k, s)
        p = None
        if grouped != x:
            steps = algebra.proof(x, grouped, self.render)
            if steps is None:
                return x, None
            p = self.prover.named(x, grouped, axes, steps)
        inner = _rename(k, self.depth(axes + [s.var]))
        moved = core.Sum(s.var, s.size, core.Mul(inner, s.body))
        size = self.em.i(core.size_expr(s.size))
        scale = (f"Lem.sum_scale(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, "
                 f"~(+{s.var} => {self.render(s.body)}), {size}, {self.render(k)})")
        into = f"Equal.sym(R, {self.render(moved)}, {self.render(core.Mul(k, s))}, {scale})"
        after = core.Mul(moved, _product(rest)) if rest else moved
        if rest:
            into = (f"Equal.cong(R, R, u => mul(u, {self.render(_product(rest))}), {self.render(core.Mul(k, s))}, "
                    f"{self.render(moved)}, {into})")
        p = self.trans(x, grouped, after, p, into)
        y, py = self.norm(after, axes)
        return y, self.trans(x, after, y, p, py)

    def finish(self, outer, axes):
        """A sum from zero whose terms are in normal form: taken in blocks it is one sum
        (`merge`), and in the linear pass it is spread out (`spread`)."""
        whole, p = self.merge(outer, axes)
        if not self.linear or not (isinstance(whole, core.Sum) and whole.init == core.ZERO):
            return whole, p
        out, q = self.spread(whole, axes)
        if q is None:
            return whole, p
        # the sums the spreading leaves may be sums in blocks that did not merge as a whole:
        # a sum over devices of terms that are negated, or scaled, one by one
        merged, r = self.remerge(out, axes)
        out, q = merged, self.trans(whole, out, merged, q, r)
        out, q = self.ring(whole, out, q, axes)
        return out, self.trans(outer, whole, out, p, q)

    def remerge(self, x, axes):
        """`merge` each sum from zero in the ring arithmetic at the top of x."""
        if isinstance(x, core.Sum) and x.init == core.ZERO:
            return self.merge(x, axes)
        if isinstance(x, core.Neg):
            a, p = self.remerge(x.a, axes)
            return core.Neg(a), self.cong(lambda u: f"neg({u})", x.a, a, p)
        if isinstance(x, (core.Add, core.Mul)):
            op = "add" if isinstance(x, core.Add) else "mul"
            a, pa = self.remerge(x.a, axes)
            b, pb = self.remerge(x.b, axes)
            mid, y = type(x)(a, x.b), type(x)(a, b)
            first = self.cong(lambda u: f"{op}({u}, {self.render(x.b)})", x.a, a, pa)
            second = self.cong(lambda u: f"{op}({self.render(a)}, {u})", x.b, b, pb)
            return y, self.trans(x, mid, y, first, second)
        return x, None

    def spread(self, s, axes):
        """`s` is a sum from zero. A sum is linear: it splits over an addition of its
        terms, and a factor that does not depend on its index stands outside it. Return
        `s` with both done, all the way down, and the proof; (s, None) where neither
        applies."""
        var, body = s.var, s.body
        size = self.em.i(core.size_expr(s.size))

        def f(e):
            return f"~(+{var} => {self.render(e)})"

        if isinstance(body, core.Add):
            left, right = core.Sum(var, s.size, body.a), core.Sum(var, s.size, body.b)
            split = core.Add(left, right)
            p = (f"Lem.sum_add(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
                 f"{f(body.a)}, {f(body.b)}, {size})")
            a, pa = self.spread(left, axes)
            b, pb = self.spread(right, axes)
            mid, out = core.Add(a, right), core.Add(a, b)
            p = self.trans(s, split, mid, p, self.cong(lambda u: f"add({u}, {self.render(right)})", left, a, pa))
            p = self.trans(s, mid, out, p, self.cong(lambda u: f"add({self.render(a)}, {u})", right, b, pb))
            return out, self.prover.named(s, out, axes, p)
        if isinstance(body, core.Neg) and var in _free(body.a):
            # a negated term is -1 times it: the sum of the negated terms is minus the sum
            k, g = core.Neg(core.ONE), body.a
        else:
            factors = _factors(body)
            outside = [x for x in factors if var not in _free(x)]
            inside = [x for x in factors if var in _free(x)]
            if not outside or not inside:
                return s, None
            k, g = _product(outside), _product(inside)
        regrouped = core.Mul(k, g)
        p = None
        if regrouped != body:
            steps = algebra.proof(body, regrouped, self.render)
            if steps is None:
                return s, None
            pointwise = self.prover.named(body, regrouped, axes + [var], steps)
            p = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), {f(body)}, {f(regrouped)}, "
                 f"~(+{var} => {pointwise}), {size})")
        inner = core.Sum(var, s.size, g)
        out = core.Mul(k, inner)
        scale = (f"Lem.sum_scale(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, "
                 f"{f(g)}, {size}, {self.render(k)})")
        p = self.trans(s, core.Sum(var, s.size, regrouped), out, p, scale)
        rest, pr = self.spread(inner, axes)         # k * (a + b) leaves an addition inside
        if pr is not None:
            final = core.Mul(k, rest)
            p = self.trans(s, out, final, p, self.cong(lambda u: f"mul({self.render(k)}, {u})", inner, rest, pr))
            out = final
        # A factor that stood under the sum's binder now stands beside it: name its own
        # binders after the depth they have there, as the other side's are.
        return _rename(out, self.depth(axes)), self.prover.named(s, out, axes, p)

    @staticmethod
    def depth(axes) -> int:
        """How many binders `autoprove` has named around a term with these axes."""
        return max((int(v[1:]) + 1 for v in axes if v[0] == "j" and v[1:].isdigit()), default=0)

    def below(self, x, axes):
        """Under a sum of b terms the sum's own variable r is below b, so a read at r % b
        is a read at r: `dm_b` for block 0, where the position 0 * b + r is r itself.
        That is what unfolding a tile whose rows carry a repeated term leaves behind."""
        em, b, r = self.em, x.size, x.var
        if f"dm_{b}" not in {n for n, _ in self.prover.laws.declarations}:
            return x, None
        remainder, u = IBin("%", IVar(r), IConst(b)), "small"
        named = core.map_index(x.body, lambda i: _replace(i, remainder, IVar(u)))
        if u not in _free(named):
            return x, None
        body = core.subst(named, {u: IVar(r)})
        size, sid = em.i(IConst(b)), prove._nat(em.sid[b])
        pair = f"{{io(0n, {r}, {size}) == 0n : Nat}} & {{{em.i(remainder)} == {r} : Nat}}"
        step = (f"Equal.cong(Nat, R, u => {self.render(core.subst(named, {u: IVar('u')}))}, "
                f"{em.i(remainder)}, {r}, lane)")
        lemma = self.prover.named(x.body, body, axes + [r], f"(block, lane) = both\n  {step}",
                                  ("both", pair, f"dm_{b}(0n, {r}, below)"))
        p = (f"Lem.sum_cong_bounded(~R, ~add, ~({self.render(x.init)}), ~(+{r} => {self.render(x.body)}), "
             f"~(+{r} => {self.render(body)}), ~({size}), ~(np({sid})), ~(n_succ({sid})), "
             f"~(+{r} => below => {lemma}))")
        return core.Sum(r, b, body, x.init), p

    def merge(self, outer, axes):
        """`merge2`, and where it finds nothing in three sums nested, `deeper`."""
        whole, p = self.merge2(outer, axes)
        if p is None:
            found = self.deeper(outer, axes)
            if found is not None:
                return found
        return whole, p

    def deeper(self, outer, axes):
        """`outer` is sum over d < n of (sum over c < a of (sum over r < b of e)), from zero,
        that does not merge as it stands: the digit d sits on r, as for a warp whose lanes
        each read b consecutive floats of every chunk c. The outer two sums are exchanged
        (`Lem.sum_swap`), the sums over d and r merged, and then the rest. Return the one
        sum and the proof, or None."""
        inner = outer.body
        if not (isinstance(inner, core.Sum) and isinstance(inner.body, core.Sum)):
            return None
        if outer.init != core.ZERO or inner.init != core.ZERO or inner.body.init != core.ZERO:
            return None
        if not all(isinstance(x, int) for x in (outer.size, inner.size, inner.body.size)):
            return None
        d, n, c, a = outer.var, outer.size, inner.var, inner.size
        em = self.em
        checkpoint = len(self.prover.helpers)
        middle = core.Sum(d, n, inner.body)
        merged, pm = self.merge2(middle, axes + [c])
        if pm is None:
            del self.prover.helpers[checkpoint:]
            return None
        swapped, turned = core.Sum(c, a, middle), core.Sum(c, a, merged)
        whole, pw = self.merge2(turned, axes)
        if pw is None:
            # The sum over c and the merged one do not merge. Go on with what is left (each
            # merge leaves one sum fewer, so this ends): a sum split over a mesh of devices,
            # (d, c, r, s) read at (d * b + r, c * e + s), takes two exchanges. Where nothing
            # more merges, `turned`, one sum fewer than `outer`, is the result.
            whole, pw = self.merge(turned, axes)
            whole = _rename(whole, self.depth(axes))    # the exchanged sums, named for their depth
        na, nn = em.i(IConst(a)), em.i(IConst(n))
        swap = (f"Lem.sum_swap(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
                f"~(+{d} => +{c} => {self.render(inner.body)}), {nn}, {na})")
        rows = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{c} => {self.render(middle)}), "
                f"~(+{c} => {self.render(merged)}), ~(+{c} => {pm}), {na})")
        p = self.trans(outer, swapped, turned, swap, rows)
        p = self.trans(outer, turned, whole, p, pw)
        return whole, self.prover.named(outer, whole, axes, p)

    def merge2(self, outer, axes):
        """`outer` is sum over c < a of (sum over r < b of e), from zero. Its terms are the
        terms of one sum over k < a * b, with k = c * b + r, c = k / b and r = k % b.
        Return that sum, normalized, and the proof that `outer` equals it."""
        inner = outer.body
        if not (isinstance(inner, core.Sum) and inner.init == core.ZERO and outer.init == core.ZERO):
            return outer, None
        if not (isinstance(outer.size, int) and isinstance(inner.size, int)):
            return outer, None           # a varying number of terms is not a sum taken in blocks
        turned = self.exchange(outer, axes)
        if turned is not None:
            return turned
        a, b, c, r = outer.size, inner.size, outer.var, inner.var
        em = self.em
        known = {n for n, _ in self.prover.laws.declarations}
        name = f"sz_{a * b}_{a}_{b}"
        if a * b not in em.sid or name not in known:
            return outer, None
        position = IBin("+", IBin("*", IVar(c), IConst(b)), IVar(r))
        k = "merged"
        # e with the position named: T(c, r, k), read at k = position
        named = core.map_index(inner.body, lambda i: _replace(i, position, IVar(k)))
        if k not in _free(named):
            # No term is read at the block position as it stands. After an offset it is
            # spelled (x + c * b) + r: grouped as x + (c * b + r) it stands on its own.
            checkpoint = len(self.prover.helpers)
            grouped = self.regroup(outer, axes)
            if grouped is not None:
                whole, pw = self.merge(grouped[0], axes)
                if pw is not None:
                    return whole, self.trans(outer, grouped[0], whole, grouped[1], pw)
            del self.prover.helpers[checkpoint:]
            return outer, None
        digits = {c, r} & _free(named)
        if digits and f"dm_{b}" not in known:
            return outer, None
        quotient, remainder = IBin("//", IVar(k), IConst(b)), IBin("%", IVar(k), IConst(b))
        # `autoprove` names a binder j<depth>; the merged sum takes the outer one's place
        depth = self.depth(axes)
        whole = _rename(core.Sum(k, a * b, core.subst(named, {c: quotient, r: remainder})), depth)
        fun = f"~(+{whole.var} => {self.render(whole.body)})"
        na, nb, nab = (em.i(IConst(v)) for v in (a, b, a * b))
        product = f"Nat.mul({na}, {nb})"

        def at(cu, rw):
            """T(cu, rw, position): the term with c and r, where they stand alone, replaced."""
            return core.subst(named, {c: cu, r: rw, k: position})

        # what `sum_split` states: the merged term read at the position
        io0, io1 = IBin("//", position, IConst(b)), IBin("%", position, IConst(b))
        blocks = core.Sum(c, a, core.Sum(r, b, at(io0, io1)))
        resize = (f"Equal.cong(Nat, R, m => P.sum(~R, ~add, ~(c(0n)), {fun}, m), {nab}, {product}, {name})")
        split = f"Lem.sum_split(~R, ~add, ~(c(0n)), ~add_assoc, ~add_zero, {fun}, {na}, {nb})"
        mid = f"P.sum(~R, ~add, ~(c(0n)), {fun}, {product})"
        forward = f"Equal.trans(R, {self.render(whole)}, {mid}, {self.render(blocks)}, {resize}, {split})"
        if digits:
            # below b, the position's quotient is c and its remainder is r (`dm_b`)
            half = at(IVar(c), io1)
            step = (f"Equal.trans(R, {self.render(at(io0, io1))}, {self.render(half)}, {self.render(inner.body)}, "
                    f"Equal.cong(Nat, R, u => {self.render(at(IVar('u'), io1))}, {em.i(io0)}, {c}, block), "
                    f"Equal.cong(Nat, R, u => {self.render(at(IVar(c), IVar('u')))}, {em.i(io1)}, {r}, lane))")
            pair = f"{{{em.i(io0)} == {c} : Nat}} & {{{em.i(io1)} == {r} : Nat}}"
            lemma = self.prover.named(at(io0, io1), inner.body, axes + [c, r], f"(block, lane) = both\n  {step}",
                                      ("both", pair, f"dm_{b}({c}, {r}, below)"))
            sid = prove._nat(em.sid[b])
            row = (f"Lem.sum_cong_bounded(~R, ~add, ~(c(0n)), ~(+{r} => {self.render(at(io0, io1))}), "
                   f"~(+{r} => {self.render(inner.body)}), ~({nb}), ~(np({sid})), ~(n_succ({sid})), "
                   f"~(+{r} => below => {lemma}))")
            rows = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{c} => {self.render(blocks.body)}), "
                    f"~(+{c} => {self.render(inner)}), ~(+{c} => {row}), {na})")
            forward = f"Equal.trans(R, {self.render(whole)}, {self.render(blocks)}, {self.render(outer)}, {forward}, {rows})"
        p = f"Equal.sym(R, {self.render(whole)}, {self.render(outer)}, {forward})"
        # the merged terms may sort differently than the two-level ones did
        body, pb = self.norm(whole.body, axes + [whole.var])
        final = core.Sum(whole.var, whole.size, body)
        if pb is not None:
            size = em.i(IConst(whole.size))
            again = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), {fun}, ~(+{whole.var} => {self.render(body)}), "
                     f"~(+{whole.var} => {pb}), {size})")
            p = self.trans(outer, whole, final, p, again)
        return final, self.prover.named(outer, final, axes, p)

    def regroup(self, outer, axes):
        """`outer` is sum over c < a of (sum over r < b of e), with e read at (x + c * b) + r:
        the block position after an offset x, as a sum split in three levels spells it.
        Addition is associative, so that is x + (c * b + r). Return the sum with every
        such index grouped that way and the proof, or None when there is none."""
        inner = outer.body
        a, b, c, r = outer.size, inner.size, outer.var, inner.var
        if not (isinstance(a, int) and isinstance(b, int)):
            return None
        em = self.em
        stride = IBin("*", IVar(c), IConst(b))
        u = "grouped"
        body, p = inner.body, None
        while True:
            old = _after_offset(body, stride, IVar(r))
            if old is None:
                break
            first = old.a.a == stride           # spelled (c * b + x) + r: x moves in front first
            offset = old.a.b if first else old.a.a
            new = IBin("+", offset, IBin("+", stride, IVar(r)))
            named = core.map_index(body, lambda i, old=old: _replace(i, old, IVar(u)))
            assoc = f"Lem.add_assoc_nat({em.i(offset)}, {em.i(stride)}, {r})"
            if first:
                turned = IBin("+", IBin("+", offset, stride), IVar(r))
                assoc = (f"Equal.trans(Nat, {em.i(old)}, {em.i(turned)}, {em.i(new)}, "
                         f"Equal.cong(Nat, Nat, v => Nat.add(v, {r}), {em.i(old.a)}, {em.i(turned.a)}, "
                         f"Lem.add_comm({em.i(stride)}, {em.i(offset)})), {assoc})")
            step = f"Equal.cong(Nat, R, {u} => {self.render(named)}, {em.i(old)}, {em.i(new)}, {assoc})"
            after = core.subst(named, {u: new})
            p = self.trans(inner.body, body, after, p, step)
            body = after
        if p is None:
            return None
        mid = core.Sum(c, a, core.Sum(r, b, body))
        na, nb = em.i(IConst(a)), em.i(IConst(b))
        row = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{r} => {self.render(inner.body)}), "
               f"~(+{r} => {self.render(body)}), ~(+{r} => {p}), {nb})")
        rows = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{c} => {self.render(inner)}), "
                f"~(+{c} => {self.render(mid.body)}), ~(+{c} => {row}), {na})")
        return mid, self.prover.named(outer, mid, axes, rows)

    def rejoin(self, x):
        """A read at (y / b) * b + y % b is a read at y, by division with remainder (`qr_b`).
        Return the read with every such index joined, and the proof."""
        em = self.em
        if em.concrete:
            return x, None      # the hypotheses below name the sizes as n(id), not as numerals (`unroll`)
        proof, current, u = None, x, "joined"
        while True:
            hit = None
            for axis, i in enumerate(current.idx):
                found = (join_digits(i, em, self.prover.known) or join_three(i, em, self.prover.known)
                         or self.simplify_index(i))
                if found is not None:
                    hit = axis, found
                    break
            if hit is None:
                return current, proof
            axis, (old, y, equal) = hit

            def at(new, current=current, axis=axis, old=old):
                return core.Read(current.tensor, current.idx[:axis] + (_replace(current.idx[axis], old, new),)
                                 + current.idx[axis + 1:])

            step = (f"Equal.cong(Nat, R, {u} => {self.render(at(IVar(u)))}, {em.i(old)}, {em.i(y)}, {equal})")
            after = at(y)
            proof = self.trans(x, current, after, proof, step)
            current = after

    def simplify_index(self, i):
        """An index with remainders of remainders, as shifts of a device's coordinate along a
        mesh axis leave it ((u + 1) % n + (n - 1)) % n), brought to fewer: (x % n + y) % n
        is (x + y) % n (`mm_n`), constants added one after the other are their sum (`lit_`),
        (x + n) % n is x % n (`mp_n`), and x % n is x where x is below n (`lo_n`, the bound
        from the facts in scope, `ml_`, `dl_`). Return (i, the new index, the proof of
        their equality), or None when nothing changes."""
        new, proof = self._simplified(i)
        return None if proof is None else (i, new, proof)

    def _simplified(self, i):
        em, known = self.em, self.prover.known
        if not isinstance(i, IBin):
            return i, None
        a, pa = self._simplified(i.a)
        b, pb = self._simplified(i.b)
        op = {"+": "Nat.add", "*": "Nat.mul"}.get(i.op)
        code = None if op else ("0n" if i.op == "//" else "1n")

        def at(x, y):
            return f"{op}({x}, {y})" if op else f"io({code}, {x}, {y})"

        current, proof = IBin(i.op, a, b), None
        if pa is not None:
            proof = f"Equal.cong(Nat, Nat, u => {at('u', em.i(i.b))}, {em.i(i.a)}, {em.i(a)}, {pa})"
        if pb is not None:
            step = f"Equal.cong(Nat, Nat, u => {at(em.i(a), 'u')}, {em.i(i.b)}, {em.i(b)}, {pb})"
            proof = _nat_trans(em.i(i), em.i(IBin(i.op, a, i.b)), em.i(current), proof, step)
        while True:
            found = self._index_rule(current, em, known)
            if found is None:
                return current, proof
            after, step = found
            proof = _nat_trans(em.i(i), em.i(current), em.i(after), proof, step)
            current = after

    def _digit_args(self, inner, b):
        """`inner` is y % (a b), a, b > 1 sizes of the programs: the arguments of
        `Lem.mod_quot_digit` and `Lem.mod_rem_digit` at y, from the facts the claim states
        about a, b and a b (`qr_`, `ml_`, `sz_`). None when one is not stated."""
        em, known = self.em, self.prover.known
        if not (isinstance(inner, IBin) and inner.op == "%" and isinstance(inner.b, IConst)):
            return None
        ab = inner.b.value
        if b <= 1 or ab % b or ab // b <= 1:
            return None
        a = ab // b
        names = [f"sz_{ab}_{a}_{b}"] + [f"{law}_{v}" for law in ("qr", "ml") for v in (a, b, ab)]
        if any(name not in known for name in names) or any(v not in em.sid for v in (a, b, ab)):
            return None
        sz, qra, qrb, qrab, mla, mlb, mlab = names
        na, nb, nab = (em.i(IConst(v)) for v in (a, b, ab))
        return (f"~io, ~{na}, ~{nb}, ~{nab}, ~{sz}, ~{qra}, ~{qrb}, ~{qrab}, ~{mla}, ~{mlb}, ~{mlab}, "
                f"{em.i(inner.a)}")

    def _index_rule(self, x, em, known):
        """One rewrite at the top of the index x: (the new index, its proof), or None."""
        if not isinstance(x, IBin):
            return None
        if x.op == "%" and isinstance(x.b, IConst):
            n, sx = x.b.value, em.i(x.b)
            inner = x.a
            # (y % n + z) % n = (y + z) % n
            if (isinstance(inner, IBin) and inner.op == "+" and isinstance(inner.a, IBin) and inner.a.op == "%"
                    and inner.a.b == x.b and f"mm_{n}" in known):
                y, z = inner.a.a, inner.b
                return IBin("%", IBin("+", y, z), x.b), f"mm_{n}({em.i(y)}, {em.i(z)})"
            # (y + n) % n = y % n
            if isinstance(inner, IBin) and inner.op == "+" and inner.b == x.b and f"mp_{n}" in known:
                return IBin("%", inner.a, x.b), f"mp_{n}({em.i(inner.a)})"
            # y % n = y, below n
            if f"lo_{n}" in known:
                below = self.prover._below(inner, n)
                if below is not None:
                    return inner, f"lo_{n}({em.i(inner)}, {below})"
            # (y % (a n)) % n = y % n
            digit = self._digit_args(inner, n)
            if digit is not None:
                return IBin("%", inner.a, x.b), f"Lem.mod_rem_digit({digit})"
            return None
        # (y % (a b)) // b = (y // b) % a
        if x.op == "//" and isinstance(x.b, IConst):
            digit = self._digit_args(x.a, x.b.value)
            if digit is not None:
                a = x.a.b.value // x.b.value
                return IBin("%", IBin("//", x.a.a, x.b), IConst(a)), f"Lem.mod_quot_digit({digit})"
        # (y // a) // b = y // (a * b) (`qq_a_b`)
        if (x.op == "//" and isinstance(x.b, IConst) and isinstance(x.a, IBin) and x.a.op == "//"
                and isinstance(x.a.b, IConst)):
            a, b = x.a.b.value, x.b.value
            if f"qq_{a}_{b}" in known and a * b in em.sid:
                return IBin("//", x.a.a, IConst(a * b)), f"qq_{a}_{b}({em.i(x.a.a)})"
        # y // k = 0, below k
        if x.op == "//" and isinstance(x.b, IConst) and f"dz_{x.b.value}" in known:
            below = self.prover._below(x.a, x.b.value)
            if below is not None:
                return IConst(0), f"dz_{x.b.value}({em.i(x.a)}, {below})"
        # y + 0 = y, 0 + y = y
        if x.op == "+" and x.b == IConst(0):
            return x.a, f"Lem.add_zero_r({em.i(x.a)})"
        if x.op == "+" and x.a == IConst(0):
            return x.b, "{==}"
        # (y + c) + d = y + (c + d), c and d literals whose sum is a size
        if (x.op == "+" and isinstance(x.b, IConst) and isinstance(x.a, IBin) and x.a.op == "+"
                and isinstance(x.a.b, IConst)):
            c, d = x.a.b.value, x.b.value
            if c + d in em.sid and all(f"lit_{v}" in known for v in (c, d, c + d)) and c > 0 and d > 0:
                y, sc, sd, se = x.a.a, em.i(x.a.b), em.i(x.b), em.i(IConst(c + d))
                total = (f"Equal.trans(Nat, Nat.add({sc}, {sd}), {c + d}n, {se}, "
                         f"Equal.trans(Nat, Nat.add({sc}, {sd}), Nat.add({c}n, {sd}), {c + d}n, "
                         f"Equal.cong(Nat, Nat, u => Nat.add(u, {sd}), {sc}, {c}n, lit_{c}), "
                         f"Equal.cong(Nat, Nat, u => Nat.add({c}n, u), {sd}, {d}n, lit_{d})), "
                         f"Equal.sym(Nat, {se}, {c + d}n, lit_{c + d}))")
                after = IBin("+", y, IConst(c + d))
                step = (f"Equal.trans(Nat, {em.i(x)}, Nat.add({em.i(y)}, Nat.add({sc}, {sd})), {em.i(after)}, "
                        f"Lem.add_assoc_nat({em.i(y)}, {sc}, {sd}), "
                        f"Equal.cong(Nat, Nat, u => Nat.add({em.i(y)}, u), Nat.add({sc}, {sd}), {se}, {total}))")
                return after, step
        return None

    def exchange(self, outer, axes):
        """`outer` is sum over r < b of (sum over c < a of e), with e read at r + c * b: each
        of b threads takes every b-th term. Exchanged, it is a sum taken in blocks, which
        `merge` brings to one sum. Return that sum and the proof, or None when `outer` is
        not of this form."""
        inner = outer.body
        r, b, c, a = outer.var, outer.size, inner.var, inner.size
        if not (isinstance(a, int) and isinstance(b, int)):
            return None
        em = self.em
        stride = IBin("*", IVar(c), IConst(b))
        lanes, blocks = IBin("+", IVar(r), stride), IBin("+", stride, IVar(r))
        u = "turned"
        named = core.map_index(inner.body, lambda i: _replace(i, lanes, IVar(u)))
        if u not in _free(named):
            return None
        # the same term with its position spelled c * b + r, under the two sums exchanged
        respelled = core.subst(named, {u: blocks})
        swapped = core.Sum(c, a, core.Sum(r, b, inner.body))
        mid = core.Sum(c, a, core.Sum(r, b, respelled))
        checkpoint = len(self.prover.helpers)
        whole, pw = self.merge(mid, axes)
        if pw is None:
            del self.prover.helpers[checkpoint:]
            return None
        na, nb = em.i(IConst(a)), em.i(IConst(b))
        swap = (f"Lem.sum_swap(~R, ~add, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, "
                f"~(+{r} => +{c} => {self.render(inner.body)}), {nb}, {na})")
        point = (f"Equal.cong(Nat, R, {u} => {self.render(named)}, {em.i(lanes)}, {em.i(blocks)}, "
                 f"Lem.add_comm({r}, {em.i(stride)}))")
        row = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{r} => {self.render(inner.body)}), "
               f"~(+{r} => {self.render(respelled)}), ~(+{r} => {point}), {nb})")
        rows = (f"Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+{c} => {self.render(swapped.body)}), "
                f"~(+{c} => {self.render(mid.body)}), ~(+{c} => {row}), {na})")
        p = self.trans(outer, swapped, mid, swap, rows)
        p = self.trans(outer, mid, whole, p, pw)
        return whole, self.prover.named(outer, whole, axes, p)

    def ring(self, x, y, p, axes):
        """Flatten and sort the ring arithmetic at the top of `y`."""
        z = algebra.normal(y, self.render, self.expand)
        if z == y:
            return y, p
        steps = algebra.proof(y, z, self.render)
        if steps is None:
            return y, p
        return z, self.trans(x, y, z, p, self.prover.named(y, z, axes, steps))


_HOLE = IVar("%gather")      # where a term reads its consecutive position (`gather`)


def _chain(xs: list):
    """Their sum, associated to the right, as `algebra` leaves a sorted one."""
    out = xs[-1]
    for x in reversed(xs[:-1]):
        out = core.Add(x, out)
    return out


def _chain_text(xs: list) -> str:
    out = xs[-1]
    for x in reversed(xs[:-1]):
        out = f"add({x}, {out})"
    return out


def _ring(terms, v, n):
    """(the template, each term's hole) where every term is one template read at an index
    that depends on v alone and differs between them; or None."""
    mark = IVar("%ring")
    template, holes = None, []
    ref = terms[0]
    for t in terms[1:]:
        pairs = []
        tpl = _ring_template(ref, t, mark, pairs, v, n)
        if tpl is None or not pairs or len({a for a, _ in pairs}) != 1 or len({b for _, b in pairs}) != 1:
            return None
        if template is None:
            template = tpl
            holes = [pairs[0][0]]
        elif tpl != template or pairs[0][0] != holes[0]:
            return None
        holes.append(pairs[0][1])
    if any(_shift_of(h, v, n) is None for h in holes):
        return None
    return template, holes


def _ring_template(a, b, mark, pairs, v, n):
    """a with the index expressions where it differs from b replaced by `mark`, recording the
    two expressions; None where they differ otherwise."""
    if type(a) is not type(b):
        return None
    if isinstance(a, core.Const):
        return a if a == b else None
    if isinstance(a, core.Read):
        if a.tensor != b.tensor or len(a.idx) != len(b.idx):
            return None
        return core.Read(a.tensor, tuple(_ring_index(x, y, mark, pairs, v, n) for x, y in zip(a.idx, b.idx)))
    if isinstance(a, (core.Add, core.Mul)):
        l, r = _ring_template(a.a, b.a, mark, pairs, v, n), _ring_template(a.b, b.b, mark, pairs, v, n)
        return None if l is None or r is None else type(a)(l, r)
    if isinstance(a, core.Neg):
        l = _ring_template(a.a, b.a, mark, pairs, v, n)
        return None if l is None else core.Neg(l)
    if isinstance(a, core.Fn):
        l = _ring_template(a.a, b.a, mark, pairs, v, n)
        return None if l is None or a.name != b.name else core.Fn(a.name, l)
    if isinstance(a, core.Reduction):
        if a.var != b.var or a.size != b.size:
            return None
        i, body = _ring_template(a.init, b.init, mark, pairs, v, n), _ring_template(a.body, b.body, mark, pairs, v, n)
        return None if i is None or body is None else type(a)(a.var, a.size, body, i)
    return None


def _ring_index(x, y, mark, pairs, v, n=None):
    """The largest parts where x and y differ that are each a device's index along the ring:
    (v + s) % n, as functions of v alone."""
    if x == y:
        return x
    if _ivars(x) <= {v} and _ivars(y) <= {v} and n is not None and _shift_of(x, v, n) is not None \
            and _shift_of(y, v, n) is not None:
        pairs.append((x, y))
        return mark
    if isinstance(x, IBin) and isinstance(y, IBin) and x.op == y.op:
        return IBin(x.op, _ring_index(x.a, y.a, mark, pairs, v, n), _ring_index(x.b, y.b, mark, pairs, v, n))
    pairs.append((x, y))
    return mark


def _ivars(i) -> set:
    if isinstance(i, IVar):
        return {i.name}
    if isinstance(i, IBin):
        return _ivars(i.a) | _ivars(i.b)
    if isinstance(i, core.IRead):
        return set().union(*(_ivars(x) for x in i.idx)) if i.idx else set()
    return set()


def _block_template(a, b, mark, pairs, var):
    """a with the index parts where it differs from b, each var or var plus a literal,
    replaced by `mark`, recording the two; None where they differ otherwise."""
    if type(a) is not type(b):
        return None
    if isinstance(a, core.Const):
        return a if a == b else None
    if isinstance(a, core.Read):
        if a.tensor != b.tensor or len(a.idx) != len(b.idx):
            return None
        return core.Read(a.tensor, tuple(_block_index(x, y, mark, pairs, var) for x, y in zip(a.idx, b.idx)))
    if isinstance(a, (core.Add, core.Mul)):
        l, r = _block_template(a.a, b.a, mark, pairs, var), _block_template(a.b, b.b, mark, pairs, var)
        return None if l is None or r is None else type(a)(l, r)
    if isinstance(a, core.Neg):
        l = _block_template(a.a, b.a, mark, pairs, var)
        return None if l is None else core.Neg(l)
    if isinstance(a, core.Fn):
        l = _block_template(a.a, b.a, mark, pairs, var)
        return None if l is None or a.name != b.name else core.Fn(a.name, l)
    if isinstance(a, core.Reduction):
        if a.var != b.var or a.size != b.size:
            return None
        i, body = _block_template(a.init, b.init, mark, pairs, var), _block_template(a.body, b.body, mark, pairs, var)
        return None if i is None or body is None else type(a)(a.var, a.size, body, i)
    return None


def _block_index(x, y, mark, pairs, var):
    if x == y:
        return x
    if _block_offset(x, var) is not None and _block_offset(y, var) is not None:
        pairs.append((x, y))
        return mark
    if isinstance(x, IBin) and isinstance(y, IBin) and x.op == y.op:
        return IBin(x.op, _block_index(x.a, y.a, mark, pairs, var), _block_index(x.b, y.b, mark, pairs, var))
    pairs.append((x, y))
    return mark


def _block_offset(e, var):
    """c where e is var + k (or k + var, or var: 0), k an expression of literals of value c;
    else None."""
    if e == IVar(var):
        return 0
    if isinstance(e, IBin) and e.op == "+":
        if e.a == IVar(var):
            return _literal(e.b)
        if e.b == IVar(var):
            return _literal(e.a)
    return None


def _literal(k):
    """The value of an index expression of literals, or None."""
    if isinstance(k, IConst):
        return k.value
    if isinstance(k, IBin) and k.op in ("+", "*", "%"):
        a, b = _literal(k.a), _literal(k.b)
        if a is None or b is None or (k.op == "%" and b == 0):
            return None
        return a + b if k.op == "+" else a * b if k.op == "*" else a % b
    return None


def _remainder_proof(k, em, known):
    """{a % n == vn : Nat} for a literal a and a size n: a below n is its own remainder
    (`lo_n`), and a = (a - n) + n has the remainder of a - n (`mp_n`)."""
    if not isinstance(k.b, IConst):
        return None
    n = k.b.value
    a = _literal(k.a)
    inner = _literal_proof(k.a, em, known)
    if a is None or inner is None or not {f"lo_{n}", f"mp_{n}", f"lit_{n}"} <= known or n not in em.sid:
        return None
    N = em.i(IConst(n))
    # io(1n, a_text, N) = io(1n, an, N)
    proof = f"Equal.cong(Nat, Nat, u => io(1n, u, {N}), {em.i(k.a)}, {a}n, {inner})"
    left, current = f"io(1n, {em.i(k.a)}, {N})", a
    while current >= n:
        rest = current - n
        # an = Nat.add(restn, nn) by computation, = Nat.add(restn, N) by lit_n
        spelled = f"Nat.add({rest}n, {N})"
        to_n = (f"Equal.cong(Nat, Nat, u => Nat.add({rest}n, u), {n}n, {N}, Equal.sym(Nat, {N}, {n}n, lit_{n}))")
        step = (f"Equal.trans(Nat, io(1n, {current}n, {N}), io(1n, {spelled}, {N}), io(1n, {rest}n, {N}), "
                f"Equal.cong(Nat, Nat, u => io(1n, u, {N}), Nat.add({rest}n, {n}n), {spelled}, {to_n}), mp_{n}({rest}n))")
        proof = f"Equal.trans(Nat, {left}, io(1n, {current}n, {N}), io(1n, {rest}n, {N}), {proof}, {step})"
        current = rest
    below = (f"Equal.trans(Bool, Nat.is_lt({current}n, {N}), Nat.is_lt({current}n, {n}n), True{{}}, "
             f"Equal.cong(Nat, Bool, u => Nat.is_lt({current}n, u), {N}, {n}n, lit_{n}), {{==}})")
    return f"Equal.trans(Nat, {left}, io(1n, {current}n, {N}), {current}n, {proof}, lo_{n}({current}n, {below}))"


def _literal_proof(k, em, known):
    """{k == vn : Nat}, v its value, by the literals' values (`lit_`) and computation; None
    where a literal's value is not stated."""
    if isinstance(k, IConst):
        if k.value == 0:
            return "{==}"
        return f"lit_{k.value}" if f"lit_{k.value}" in known else None
    if k.op == "%":
        return _remainder_proof(k, em, known)
    a, b = _literal_proof(k.a, em, known), _literal_proof(k.b, em, known)
    if a is None or b is None:
        return None
    op = "Nat.add" if k.op == "+" else "Nat.mul"
    va, vb = _literal(k.a), _literal(k.b)
    sa, sb = em.i(k.a), em.i(k.b)
    first = f"Equal.cong(Nat, Nat, u => {op}(u, {sb}), {sa}, {va}n, {a})"
    second = f"Equal.cong(Nat, Nat, u => {op}({va}n, u), {sb}, {vb}n, {b})"
    return f"Equal.trans(Nat, {op}({sa}, {sb}), {op}({va}n, {sb}), {op}({va}n, {vb}n), {first}, {second})"


def _shift_of(hole, v, n):
    """s where hole is (v + s) % n for every v below n (hole depending on v alone), or None."""
    def ev(e, val):
        if isinstance(e, IVar):
            if e.name != v:
                raise KeyError(e.name)
            return val
        if isinstance(e, IConst):
            return e.value
        if isinstance(e, IBin):
            a, b = ev(e.a, val), ev(e.b, val)
            return {"+": a + b, "*": a * b, "//": a // b if b else 0, "%": a % b if b else 0}[e.op]
        raise KeyError(e)
    try:
        values = [ev(hole, val) for val in range(n)]
    except KeyError:
        return None
    s = values[0] % n
    return s if all(values[val] == (val + s) % n for val in range(n)) else None


def _summands(x) -> list:
    return _summands(x.a) + _summands(x.b) if isinstance(x, core.Add) else [x]


def _sum(xs: list):
    """Their sum, associated to the left."""
    out = xs[0]
    for x in xs[1:]:
        out = core.Add(out, x)
    return out


def _offset(i, base):
    """j where the index `i` is base + j (base itself is j = 0), or None."""
    if i == base:
        return 0
    if isinstance(i, IBin) and i.op == "+" and i.a == base and isinstance(i.b, IConst) and i.b.value > 0:
        return i.b.value
    return None


def _template(term, base):
    """(j, the term with each index base + j replaced by the hole), where the term's indices
    are at base + j for one j only, or None."""
    found = set()

    def look(r):
        for i in r.idx:
            j = _offset(i, base)
            if j is not None:
                found.add(j)
        return r

    core.map_reads(term, look, lambda r: r)
    if len(found) != 1:
        return None
    (j,) = found
    template = core.map_reads(term, lambda r: core.Read(r.tensor, tuple(
        _HOLE if _offset(i, base) == j else i for i in r.idx)), lambda r: r)
    return j, template


def _runs(terms):
    """(base, template, the terms at base + 0, 1, ..., b - 1) for runs of at least two
    terms, longest first. Terms with a reduction in them are left alone."""
    plain = [t for t in terms if not _reduces(t)]
    bases = []

    def look(r):
        for i in r.idx:
            if isinstance(i, IBin) and i.op == "+" and isinstance(i.b, IConst) and i.b.value > 0 and i.a not in bases:
                bases.append(i.a)
        return r

    for t in plain:
        core.map_reads(t, look, lambda r: r)
    found = []
    for base in bases:
        groups: dict = {}
        for t in plain:
            hit = _template(t, base)
            if hit is not None:
                groups.setdefault(hit[1], {}).setdefault(hit[0], t)
        for template, at in groups.items():
            run = []
            while len(run) in at:
                run.append(at[len(run)])
            if len(run) >= 2:
                found.append((base, template, run))
    found.sort(key=lambda f: -len(f[2]))
    return found


def _reduces(x) -> bool:
    if isinstance(x, core.Reduction):
        return True
    if isinstance(x, (core.Add, core.Mul, core.Select)):
        return _reduces(x.a) or _reduces(x.b)
    if isinstance(x, (core.Neg, core.Fn)):
        return _reduces(x.a)
    return False


def join_digits(i, em, known):
    """Find a quotient and remainder that reconstruct an index, and return their equality proof."""
    after = _joined_after(i)
    if after is not None:
        # (a + (y / b) * b) + y % b, as a block position after an offset spells it: a + y
        old, a, y, b = after
        if f"qr_{b}" not in known:
            return None
        times, rest = old.a.b, old.b
        inner = IBin("+", times, rest)
        equal = (f"Equal.trans(Nat, {em.i(old)}, Nat.add({em.i(a)}, {em.i(inner)}), Nat.add({em.i(a)}, {em.i(y)}), "
                 f"Lem.add_assoc_nat({em.i(a)}, {em.i(times)}, {em.i(rest)}), "
                 f"Equal.cong(Nat, Nat, v => Nat.add({em.i(a)}, v), {em.i(inner)}, {em.i(y)}, qr_{b}({em.i(y)})))")
        return old, IBin("+", a, y), equal
    found = _joined(i)
    if found is None:
        return None
    old, y, b, quotient_first = found
    if f"qr_{b}" not in known:
        return None
    equal = f"qr_{b}({em.i(y)})"
    rest, times = (old.b, old.a) if quotient_first else (old.a, old.b)
    standard = IBin("+", IBin("*", IBin("//", y, IConst(b)), IConst(b)), rest)
    if old != standard:
        # b (y / b) or a remainder first: the same sum, by the commutativity of + and *
        from .autoprove import _nat_eq          # autoprove imports this module
        order = _nat_eq(em, old, standard, known)
        if order is None:
            return None
        equal = f"Equal.trans(Nat, {em.i(old)}, {em.i(standard)}, {em.i(y)}, {order}, {equal})"
    return old, y, equal


def _nat_trans(a: str, b: str, c: str, p, q):
    """{a == c : Nat} from {a == b} and {b == c}, either of them None for "the same"."""
    if p is None:
        return q
    if q is None:
        return p
    return f"Equal.trans(Nat, {a}, {b}, {c}, {p}, {q})"


def join_three(i, em, known):
    """An index in three digits of a number y, by a and by b: (y / (a * b)) * (a * b) +
    ((y / a) % b) * a + y % a, among the terms of a sum, as a dimension split over two mesh
    axes is read back. Those terms are y (`qr_a`, `qr_b`, and `qq_a_b`: (y / a) / b is
    y / (a * b)). Return (the index, the index with them replaced by y, the proof), or None."""
    from .autoprove import _nat_eq          # autoprove imports this module
    terms = _nat_terms(i)
    for t0 in terms:
        if not (isinstance(t0, IBin) and t0.op == "%" and isinstance(t0.b, IConst)):
            continue
        y, a = t0.a, t0.b.value
        for b in sorted({_digit_of(t).b.value for t in _nat_terms(i) if _is_digit(t, y, a)}):
            t1 = next(t for t in terms if _is_digit(t, y, a) and _digit_of(t).b.value == b)
            ab = a * b
            yq = IBin("//", y, IConst(ab))
            t2 = next((t for t in terms if t in (IBin("*", yq, IConst(ab)), IBin("*", IConst(ab), yq))), None)
            if t2 is None or not {f"qr_{a}", f"qr_{b}", f"qq_{a}_{b}"} <= known:
                continue
            rest = [t for t in terms if t is not t0 and t is not t1 and t is not t2]
            f = IBin("+", IBin("+", t2, t1), t0)
            q = IBin("//", y, IConst(a))
            ya, qm, yab = IBin("%", y, IConst(a)), IBin("%", q, IConst(b)), IBin("//", y, IConst(ab))
            na, nb, sya, sqm = em.i(IConst(a)), em.i(IConst(b)), em.i(ya), em.i(qm)
            g0 = IBin("+", IBin("*", q, IConst(a)), ya)                                    # qr_a(y): g0 = y
            g = IBin("+", IBin("*", IBin("+", IBin("*", IBin("//", q, IConst(b)), IConst(b)), qm), IConst(a)), ya)
            g1 = IBin("+", IBin("*", IBin("+", IBin("*", yab, IConst(b)), qm), IConst(a)), ya)
            to_g1 = _nat_eq(em, f, g1, known)
            if to_g1 is None:
                continue
            g1_g = (f"Equal.cong(Nat, Nat, u => Nat.add(Nat.mul(Nat.add(Nat.mul(u, {nb}), {sqm}), {na}), {sya}), "
                    f"{em.i(yab)}, {em.i(IBin('//', q, IConst(b)))}, "
                    f"Equal.sym(Nat, {em.i(IBin('//', q, IConst(b)))}, {em.i(yab)}, qq_{a}_{b}({em.i(y)})))")
            g_g0 = (f"Equal.cong(Nat, Nat, u => Nat.add(Nat.mul(u, {na}), {sya}), "
                    f"{em.i(g.a.a)}, {em.i(q)}, qr_{b}({em.i(q)}))")
            proof = f"qr_{a}({em.i(y)})"
            proof = f"Equal.trans(Nat, {em.i(g)}, {em.i(g0)}, {em.i(y)}, {g_g0}, {proof})"
            proof = f"Equal.trans(Nat, {em.i(g1)}, {em.i(g)}, {em.i(y)}, {g1_g}, {proof})"
            proof = f"Equal.trans(Nat, {em.i(f)}, {em.i(g1)}, {em.i(y)}, {to_g1}, {proof})"
            if not rest:
                order = _nat_eq(em, i, f, known)
                if order is None:
                    continue
                return i, y, f"Equal.trans(Nat, {em.i(i)}, {em.i(f)}, {em.i(y)}, {order}, {proof})"
            others = rest[0]
            for t in rest[1:]:
                others = IBin("+", others, t)
            grouped, joined = IBin("+", others, f), IBin("+", others, y)
            order = _nat_eq(em, i, grouped, known)
            if order is None:
                continue
            inner = f"Equal.cong(Nat, Nat, u => Nat.add({em.i(others)}, u), {em.i(f)}, {em.i(y)}, {proof})"
            out = f"Equal.trans(Nat, {em.i(i)}, {em.i(grouped)}, {em.i(joined)}, {order}, {inner})"
            # y where its first digit stood, the other terms in their order: `y + 512`, as the
            # other side spells an offset after the number it is added to
            first = min(terms.index(t0), terms.index(t1), terms.index(t2))
            kept = [y if k == first else t for k, t in enumerate(terms) if k == first or t in rest]
            new = kept[0]
            for t in kept[1:]:
                new = IBin("+", new, t)
            if new != joined:
                back = _nat_eq(em, joined, new, known)
                if back is None:
                    continue
                out = f"Equal.trans(Nat, {em.i(i)}, {em.i(joined)}, {em.i(new)}, {out}, {back})"
            return i, new, out
    return None


def _nat_terms(i) -> list:
    return _nat_terms(i.a) + _nat_terms(i.b) if isinstance(i, IBin) and i.op == "+" else [i]


def _digit_of(t):
    """(y / a) % b of a term ((y / a) % b) * a or a * ((y / a) % b): the factor that is not a."""
    return t.a if isinstance(t.a, IBin) and t.a.op == "%" else t.b


def _is_digit(t, y, a) -> bool:
    """t is ((y / a) % b) * a, or a * ((y / a) % b), for some constant b."""
    if not (isinstance(t, IBin) and t.op == "*"):
        return False
    for digit, coef in ((t.a, t.b), (t.b, t.a)):
        if (coef == IConst(a) and isinstance(digit, IBin) and digit.op == "%" and isinstance(digit.b, IConst)
                and digit.a == IBin("//", y, IConst(a))):
            return True
    return False


def _joined_after(i):
    """The first place in the index `i` of the form (a + (y / b) * b) + y % b: (that
    expression, a, y, b)."""
    if isinstance(i, IBin):
        if i.op == "+" and isinstance(i.a, IBin) and i.a.op == "+":
            rest = i.b
            if (isinstance(rest, IBin) and rest.op == "%" and isinstance(rest.b, IConst)
                    and i.a.b == IBin("*", IBin("//", rest.a, rest.b), rest.b)):
                return i, i.a.a, rest.a, rest.b.value
        return _joined_after(i.a) or _joined_after(i.b)
    if isinstance(i, core.IRead):
        for x in i.idx:
            found = _joined_after(x)
            if found is not None:
                return found
    return None


def _joined(i):
    """The first place in the index `i` where a number is written as its quotient by b
    times b plus its remainder: (that expression, the number, b, whether the quotient
    comes first)."""
    if isinstance(i, IBin):
        if i.op == "+":
            for times, rest, first in ((i.a, i.b, True), (i.b, i.a, False)):
                if (isinstance(rest, IBin) and rest.op == "%" and isinstance(rest.b, IConst)
                        and times in (IBin("*", IBin("//", rest.a, rest.b), rest.b),
                                      IBin("*", rest.b, IBin("//", rest.a, rest.b)))):
                    return i, rest.a, rest.b.value, first
        return _joined(i.a) or _joined(i.b)
    if isinstance(i, core.IRead):
        for x in i.idx:
            found = _joined(x)
            if found is not None:
                return found
    return None


def _after_offset(x, stride, r):
    """The first index in the expression `x` of the form (offset + stride) + r or
    (stride + offset) + r."""
    found = []

    def gi(i):
        if found:
            return
        if isinstance(i, IBin):
            if i.op == "+" and i.b == r and isinstance(i.a, IBin) and i.a.op == "+" and stride in (i.a.a, i.a.b):
                found.append(i)
                return
            gi(i.a), gi(i.b)
        elif isinstance(i, core.IRead):
            for y in i.idx:
                gi(y)

    core.map_index(x, lambda i: (gi(i), i)[1])
    return found[0] if found else None


def _replace(i, old, new):
    """`i` with every occurrence of the index expression `old` replaced."""
    if i == old:
        return new
    if isinstance(i, IBin):
        return IBin(i.op, _replace(i.a, old, new), _replace(i.b, old, new))
    if isinstance(i, core.IRead):
        return core.IRead(i.tensor, tuple(_replace(x, old, new) for x in i.idx))
    return i


def _free(x) -> set:
    """The index variables `x` mentions outside its own binders."""
    out: set = set()

    def gi(i):
        if isinstance(i, IVar):
            out.add(i.name)
        elif isinstance(i, IBin):
            gi(i.a), gi(i.b)
        elif isinstance(i, core.IRead):
            for y in i.idx:
                gi(y)

    def g(x, bound):
        if isinstance(x, core.Read):
            before = set(out)
            for i in x.idx:
                gi(i)
            out.difference_update((out - before) & bound)
        elif isinstance(x, (core.Add, core.Mul)):
            g(x.a, bound), g(x.b, bound)
        elif isinstance(x, (core.Neg, core.Fn)):
            g(x.a, bound)
        elif isinstance(x, core.Reduction):
            if not isinstance(x.size, int):         # how many terms it has may depend on an index
                before = set(out)
                gi(x.size)
                out.difference_update((out - before) & bound)
            g(x.init, bound)
            g(x.body, bound | {x.var})
        elif isinstance(x, core.Select):
            before = set(out)
            gi(x.i), gi(x.j)
            out.difference_update((out - before) & bound)
            g(x.a, bound), g(x.b, bound)

    g(x, set())
    return out


def _is_exp(x) -> bool:
    return isinstance(x, core.Fn) and x.name == "exp"


def _has_exp(x) -> bool:
    return any(_is_exp(f) for f in _factors(x))


def _scaled(t):
    """(k, u) where the term `t` is u * k, k a constant atom (`prove.constant_value`): its
    first constant factor, or 1 where it has none."""
    factors = _factors(t)
    for k, f in enumerate(factors):
        if prove.constant_value(f) is not None:
            rest = factors[:k] + factors[k + 1:]
            return f, (_product(rest) if rest else core.ONE)
    return core.ONE, t


def _holds_exp(x) -> bool:
    """Its terms hold an exponential, or it is a sum from zero, as of tiles, whose terms do."""
    return _has_exp(x) or (isinstance(x, core.Sum) and x.init == core.ZERO and _holds_exp(x.body))


def _factors(x) -> list:
    """The factors of a product, left to right."""
    return _factors(x.a) + _factors(x.b) if isinstance(x, core.Mul) else [x]


def _product(xs: list):
    """Their product, associated to the right, as `algebra` leaves a sorted one."""
    out = xs[-1]
    for x in reversed(xs[:-1]):
        out = core.Mul(x, out)
    return out


def _rename(x, depth: int):
    """Name every binder after its depth, as `autoprove` does when it unfolds a
    definition. Bend reads the result as the same term."""
    def g(x, m, depth):
        if isinstance(x, core.Reduction):
            var = f"j{depth}"
            size = core.map_size(x.size, lambda n: core.subst_i(n, m))
            return type(x)(var, size, g(x.body, {**m, x.var: IVar(var)}, depth + 1), g(x.init, m, depth))
        if isinstance(x, core.Const):
            return x
        if isinstance(x, core.Read):
            return core.Read(x.tensor, tuple(core.subst_i(i, m) for i in x.idx))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(g(x.a, m, depth), g(x.b, m, depth))
        if isinstance(x, core.Neg):
            return core.Neg(g(x.a, m, depth))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, g(x.a, m, depth))
        if isinstance(x, core.Select):
            return core.Select(core.subst_i(x.i, m), core.subst_i(x.j, m), g(x.a, m, depth), g(x.b, m, depth))
        raise TypeError(x)

    return g(x, {}, depth)


def proof(left, right, axes, prover) -> str | None:
    """A Bend proof that `left == right`, or None when their normal forms differ."""
    # The last pass takes the maximum out of softmax denominators (`unshift`); tried only where
    # the others fail, as it makes every other proof longer.
    for linear, expand, unshifted in ((False, False, False), (False, True, False), (True, False, False),
                                      (True, True, False), (True, True, True)):
        normalizer = _Normalizer(prover, expand, linear, unshifted)
        checkpoint = len(prover.helpers)
        a, pa = normalizer.norm(left, list(axes))
        b, pb = normalizer.norm(right, list(axes))
        # the same up to the names of the variables they bind: Bend reads them as one term
        if a == b or _alpha(a, b):
            if pb is not None:
                pb = f"Equal.sym(R, {prover.render(right)}, {prover.render(b)}, {pb})"
            return normalizer.trans(left, a, right, pa, pb) or "{==}"
        del prover.helpers[checkpoint:]
    return None


def _alpha(a, b) -> bool:
    """`a` and `b` differ at most in the names of the variables they bind."""
    from . import recur
    return recur._same(a, b)
