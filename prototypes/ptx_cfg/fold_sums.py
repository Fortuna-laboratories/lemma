"""Fold an unrolled sum back into Lemma's `Sum`.

nvcc -O3 unrolls a reduction of 896 or 1,024 squares completely, so the value a kernel
stores is one flat tree of `Add` nodes: 32 lanes of 32 terms each, every partial sum
started at 0.0. Lemma's flat gate normalizes a claim as a tree, and past a few thousand
terms it runs out of time (vc.MAX_CLAIM_TERMS). This module gives the gate the same real
number in the form the spec writes it: `sum[k:n](body)`.

What a fold claims, and why it is exact over the reals:

  * A maximal tree of `Add` nodes is the sum of its leaves (`leaves`), in any order and
    grouping: addition of reals is associative and commutative.
  * A leaf `Const(0.0)` adds nothing and is dropped. No other leaf is dropped.
  * A closed index expression, such as `20639 // 896`, is replaced by its value (`close`),
    computed over the naturals exactly as Lemma's index arithmetic defines it.
  * The other leaves are grouped by their shape with index constants blanked out. A group of
    at least MIN_TERMS leaves becomes `Sum(k, n, body)`, which is body[k := 0] + ... +
    body[k := n - 1], only if `check` finds that these n instances, closed, are exactly the
    group's leaves, closed, as multisets: each leaf once, none missing, none extra, none
    repeated, compared as syntax trees with `==` (float constants included, bit for bit).
  * Each leaf of a shorter group (a bias, a constant such as 1e-6) stays as it is, added
    to the sums. Every leaf other than 0.0 is in the result exactly once.

If a long group is not one sum (a term missing, repeated, at a wrong index, or with a
changed coefficient), the tree is left as it is, so the claim stays over the budget and
is refused there.

Only `leaves`, `close`, `check` and the grouping in `_Folder.tree` are trusted. `fit`,
which guesses `body` from a group (index constants that are affine in a term's rank), is
not: whatever it guesses is admitted only if `check` holds.
"""
from __future__ import annotations

from collections import Counter

from lemma import core
from lemma.core import Add, Const, Expr, IBin, IConst, IExpr, IRead, IVar, Reduction, Sum

# Only trees at least this long are folded: shorter ones are not unrolled reductions.
MIN_TERMS = 16

_HOLE = IVar("\0hole")          # a placeholder for an index constant in a term's skeleton


# --- trusted --------------------------------------------------------------------------

def leaves(e: Expr) -> list[Expr]:
    """The leaves of the maximal `Add` tree at `e`: the terms whose sum it is."""
    out, stack = [], [e]
    while stack:
        x = stack.pop()
        if isinstance(x, Add):
            stack += (x.b, x.a)
        else:
            out.append(x)
    return out


def close_i(x: IExpr) -> IExpr:
    """`x` with every closed subexpression over naturals replaced by its value. A negative
    constant or a division by zero is left as it is (Lemma's index values are naturals)."""
    if isinstance(x, IBin):
        a, b = close_i(x.a), close_i(x.b)
        if isinstance(a, IConst) and isinstance(b, IConst) and a.value >= 0 and b.value >= 0:
            if x.op == "+":
                return IConst(a.value + b.value)
            if x.op == "*":
                return IConst(a.value * b.value)
            if x.op == "//" and b.value > 0:
                return IConst(a.value // b.value)
            if x.op == "%" and b.value > 0:
                return IConst(a.value % b.value)
        return IBin(x.op, a, b)
    if isinstance(x, IRead):
        return IRead(x.tensor, tuple(close_i(y) for y in x.idx))
    return x


def close(e: Expr) -> Expr:
    return core.map_index(e, close_i)


def check(terms: list[Expr], var: str, n: int, body: Expr) -> bool:
    """Sum(var, n, body) is the sum of `terms`, each already closed: its n instances, closed,
    are the terms, as multisets. `var` must not occur in `body` other than as the sum's own
    variable bound nowhere inside it (the caller picks it fresh)."""
    if n != len(terms) or n <= 0 or var in _names(body, inner_only=True):
        return False
    instances = Counter(close(core.subst(body, {var: IConst(i)})) for i in range(n))
    return instances == Counter(terms)


MAX_NEST = 4096            # instances `fold_as` compares at most


def fold_as(got: Expr, want: Expr, canon) -> Expr | None:
    """`want` when it is a nest of sums sum[v1:n1](... sum[vk:nk](body)) (body with no
    reduction in it) and `got` is that same sum written out: the leaves of got's Add tree,
    0.0 dropped, are the n1 ... nk instances of body, as multisets, each side closed
    (`close`) and put in index normal form by `canon` (an exact rewrite of each index
    expression over the claim's variables, `ints.canonical`). Otherwise None.

    This is `check` for a nest of sums of any length: an unrolled convolution's taps
    w[1, 2] * x[v + 1, u + 2], which Lemma's normalizer does not gather back into a
    two-level sum, are given to the gate as the spec writes them."""
    if not isinstance(got, Add):
        return None
    nest, body = [], want
    while isinstance(body, Sum) and isinstance(body.init, Const) and body.init.value == 0.0:
        if not isinstance(body.size, int):
            return None
        nest.append((body.var, body.size))
        body = body.body
    count = 1
    for _, n in nest:
        count *= n
    if not nest or count > MAX_NEST or _names(body, inner_only=True):
        return None
    terms = [x for x in leaves(got) if x != Const(0.0)]
    if len(terms) != count:
        return None
    instances = Counter()
    point = [0] * len(nest)
    for _ in range(count):
        instances[canon(close(core.subst(body, {v: IConst(i) for (v, _), i in zip(nest, point)})))] += 1
        for k in reversed(range(len(nest))):
            point[k] += 1
            if point[k] < nest[k][1]:
                break
            point[k] = 0
    return want if instances == Counter(canon(close(x)) for x in terms) else None


def _names(e: Expr, inner_only=False) -> set[str]:
    """The index variables bound inside `e` (inner_only) or also those free in it."""
    found = set()

    def iexpr(x):
        if isinstance(x, IVar):
            if not inner_only:
                found.add(x.name)
        elif isinstance(x, IBin):
            iexpr(x.a), iexpr(x.b)
        elif isinstance(x, IRead):
            for y in x.idx:
                iexpr(y)
        return x

    def expr(x):
        if isinstance(x, Reduction):
            found.add(x.var)
        for f in x.__dataclass_fields__:
            y = getattr(x, f)
            for z in (y if isinstance(y, tuple) else (y,)):
                if isinstance(z, Expr):
                    expr(z)
                elif isinstance(z, IExpr):
                    iexpr(z)
    expr(e)
    return found


# --- untrusted: guess the body --------------------------------------------------------

def _skeleton(e: Expr):
    """`e` with each index constant replaced by a hole, and the constants in hole order."""
    consts = []

    def hole(x):
        if isinstance(x, IConst):
            consts.append(x.value)
            return _HOLE
        if isinstance(x, IBin):
            a = hole(x.a)
            return IBin(x.op, a, hole(x.b))
        if isinstance(x, IRead):
            return IRead(x.tensor, tuple(hole(y) for y in x.idx))
        return x
    return core.map_index(e, hole), tuple(consts)


def _fill(skeleton: Expr, exprs: list[IExpr]) -> Expr:
    """The skeleton with its holes filled, in the order `_skeleton` made them."""
    it = iter(exprs)

    def fill(x):
        if x == _HOLE:
            return next(it)
        if isinstance(x, IBin):
            a = fill(x.a)
            return IBin(x.op, a, fill(x.b))
        if isinstance(x, IRead):
            return IRead(x.tensor, tuple(fill(y) for y in x.idx))
        return x
    out = core.map_index(skeleton, fill)
    if next(it, None) is not None:
        raise ValueError("more hole values than holes")
    return out


def fit(terms: list[Expr], var: str) -> Expr | None:
    """A body over `var` whose instances 0 .. n - 1 may be `terms`: one skeleton, and each
    index constant that varies is b + a*k in the rank k of the term by the first one that
    varies. None if the terms do not look like that. Unchecked: see `check`."""
    shapes = [_skeleton(t) for t in terms]
    skel = shapes[0][0]
    if any(s != skel for s, _ in shapes):
        return None
    rows = [c for _, c in shapes]
    varying = [p for p in range(len(rows[0])) if len({r[p] for r in rows}) > 1]
    if not varying:
        return None
    rows.sort(key=lambda r: r[varying[0]])
    fills = []
    for p in range(len(rows[0])):
        if p not in varying:
            fills.append(IConst(rows[0][p]))
            continue
        b, a = rows[0][p], rows[1][p] - rows[0][p]
        if a <= 0 or b < 0 or any(r[p] != b + a * k for k, r in enumerate(rows)):
            return None
        fills.append(core.iadd(core.imul(IVar(var), IConst(a)), IConst(b)))
    return _fill(skel, fills)


# --- the fold -------------------------------------------------------------------------

class _Folder:
    def __init__(self, taken: set[str]):
        self.taken = set(taken)
        self.memo: dict[int, Expr] = {}
        self.folds: list[int] = []            # the length of each sum folded

    def fresh(self) -> str:
        i = 0
        while f"_u{i}" in self.taken:
            i += 1
        self.taken.add(f"_u{i}")
        return f"_u{i}"

    def __call__(self, e: Expr) -> Expr:
        key = id(e)
        if key not in self.memo:
            self.memo[key] = (e, self.tree(e) if isinstance(e, Add) else self.inside(e))
        return self.memo[key][1]

    def inside(self, e: Expr) -> Expr:
        """`e` with the trees below it folded."""
        if not isinstance(e, Expr) or isinstance(e, Const):
            return e
        changed, args = False, []
        for f in e.__dataclass_fields__:
            y = getattr(e, f)
            z = self(y) if isinstance(y, Expr) else y
            changed |= z is not y
            args.append(z)
        return type(e)(*args) if changed else e

    def tree(self, e: Add) -> Expr:
        ls = leaves(e)
        folded = [self(x) for x in ls]
        groups: dict = {}                     # leaves by skeleton, in order; 0.0 dropped
        for x in folded:
            if x != Const(0.0):
                groups.setdefault(_skeleton(close(x))[0], []).append(x)
        sums, rest = [], []
        for group in groups.values():
            terms = [close(x) for x in group]
            if len(terms) >= MIN_TERMS:
                var = self.fresh()
                body = fit(terms, var)
                if body is None or not check(terms, var, len(terms), body):
                    break                     # a long group that is not one sum: no fold here
                sums.append(Sum(var, len(terms), body))
            else:
                rest += group                 # kept as it is, an added term
        else:
            if sums:
                self.folds += [s.size for s in sums]
                out = sums[0]
                for x in sums[1:] + rest:
                    out = Add(out, x)
                return out
        if all(x is y for x, y in zip(folded, ls)):
            return e
        # not a sum of one body: the same tree, its leaves folded inside
        swap = {id(x): y for x, y in zip(ls, folded)}
        return _rebuild(e, swap)


def _rebuild(e: Add, swap: dict) -> Expr:
    """The Add tree `e` with each leaf x replaced by swap[id(x)], without recursion."""
    done: dict[int, Expr] = {}
    stack = [(e, False)]
    while stack:
        x, ready = stack.pop()
        if not isinstance(x, Add):
            done[id(x)] = swap.get(id(x), x)
        elif ready:
            done[id(x)] = Add(done[id(x.a)], done[id(x.b)])
        else:
            stack += [(x, True), (x.b, False), (x.a, False)]
    return done[id(e)]


def fold(e: Expr, taken=()) -> tuple[Expr, list[int]]:
    """`e` with each unrolled sum in it folded, and the length of each sum folded. Equal to
    `e` over the reals. The new variables avoid `taken` and every name in `e`."""
    folder = _Folder(set(taken) | _names(e))
    return folder(e), folder.folds
