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
which guesses `body` from a group (index constants that are affine in a term's rank, or
digits of it such as k // 28 and k % 28), is not: whatever it guesses is admitted only if
`check` holds. `norm_index` is not trusted either: an exact rewrite for callers that check
their own fits against normalized terms (`infer_loops`), never used by the fold here.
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
    index constant that varies is a function of the rank k of the term, either affine,
    b + a*k, or a digit of a mixed-radix numbering, b + a*(((k + o) // d) % e) (the `% e`
    or the `// d` may be absent: x[k // 28, k % 28], w[c, k // 5 % 5, k % 5]), or two
    digits of it, b + s1*((k + o) // d) + s2*((k + o) % d) (x[128 * (k // 4) + k % 4]).
    The rank is the order of the first index constant that differs between every two
    terms, else the order of all the varying constants, compared left to right. None if
    the terms do not look like that. Unchecked: see `check`. The first of `fits`."""
    return next(fits(terms, var), None)


def fits(terms: list[Expr], var: str, unit: int | None = None):
    """The bodies `fit` may guess, best first (each unchecked: see `check`). With `unit`, the
    terms come in groups of `unit` (the trips of a loop: group g is to be the instances
    unit g .. unit g + unit - 1), and a rank the groups reveal is tried as well: when the
    first group's values of the distinguishing constant form a grid b + s_a x + s_b y
    (x < X, y < Y, X Y = unit), the order of (x, y), with x the digit that runs on across
    groups (pq[r * 128 + p] summed over c in 8 rows of 128: p = k // 8, c = k % 8)."""
    shapes = [_skeleton(t) for t in terms]
    skel = shapes[0][0]
    if any(s != skel for s, _ in shapes):
        return
    rows = [c for _, c in shapes]
    varying = [p for p in range(len(rows[0])) if len({r[p] for r in rows}) > 1]
    if not varying:
        return
    distinct = [p for p in varying if len({r[p] for r in rows}) == len(rows)]
    orders = []
    if distinct:
        orders.append(sorted(rows, key=lambda r: r[distinct[0]]))
        if unit and 1 < unit < len(rows) and len(rows) % unit == 0:
            key = _grid_rank([r[distinct[0]] for r in rows[:unit]])
            if key is not None:
                try:
                    orders.append(sorted(rows, key=lambda r: key(r[distinct[0]])))
                except ValueError:
                    pass
    else:
        orders.append(sorted(rows, key=lambda r: tuple(r[p] for p in varying)))
    k = IVar(var)
    seen = []
    for order in orders:
        fills = []
        for p in range(len(order[0])):
            if p not in varying:
                fills.append(IConst(order[0][p]))
                continue
            f = _fit_digit([r[p] for r in order], k)
            if f is None:
                break
            fills.append(f)
        else:
            body = _fill(skel, fills)
            if body not in seen:
                seen.append(body)
                yield body


def _grid_rank(vals: list[int]):
    """When `vals` (one group's values) are a grid b + s_a x + s_b y, x < X, y < Y, s_b >= s_a X
    (no two points alike): a key giving any value v >= b of that lattice its rank (x, y),
    x unbounded (the digit that runs on across groups). Raises ValueError, from the key,
    for a value off the lattice. None if `vals` is not such a grid with X, Y > 1."""
    S = sorted(vals)
    if len(set(S)) != len(S) or len(S) < 4:
        return None
    b, s_a = S[0], S[1] - S[0]
    X = 1
    while X < len(S) and S[X] == b + s_a * X:
        X += 1
    if X == len(S) or len(S) % X:
        return None
    s_b, Y = S[X] - b, len(S) // X
    if s_a <= 0 or s_b < s_a * X or Y < 2:
        return None
    if set(S) != {b + s_a * x + s_b * y for x in range(X) for y in range(Y)}:
        return None

    def key(v):
        if v < b or (v - b) % s_b % s_a:
            raise ValueError("off the lattice")
        y, x = divmod(v - b, s_b)
        # a value past the group's rows (y >= Y) is a later x: the x digit runs on
        x, y = x // s_a + X * (y // Y), y % Y
        return (x, y)
    return key


def _fit_digit(vals: list[int], k: IExpr) -> IExpr | None:
    """An index expression in `k` whose value at k = 0 .. n - 1 is `vals`: b + a*k, or
    b + a*(((k + o) // d) % e), each part present only when needed, or two digits
    (`_fit_two_digits`); None if none of these."""
    return _fit_one_digit(vals, k) or _fit_two_digits(vals, k)


def _fit_one_digit(vals: list[int], k: IExpr) -> IExpr | None:
    b, a = vals[0], vals[1] - vals[0]
    if a > 0 and b >= 0 and all(v == b + a * i for i, v in enumerate(vals)):
        return core.iadd(core.imul(k, IConst(a)), IConst(b))
    runs = []                                  # [value, length] of each run of equal values
    for v in vals:
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    if len(runs) < 2:
        return None
    inner = {n for _, n in runs[1:-1]}
    if len(inner) > 1:
        return None
    if inner:
        d = inner.pop()
    else:                                      # two runs: the longer is a whole one
        d = max(runs[0][1], runs[1][1])
    if runs[0][1] > d or runs[-1][1] > d:
        return None
    off = (d - runs[0][1]) % d
    w = [v for v, _ in runs]
    steps = [y - x for x, y in zip(w, w[1:])]
    up = [s for s in steps if s > 0]
    if not up:
        return None
    a = up[0]
    if all(s == a for s in steps):             # no wrap: b + a*((k + o) // d)
        base, e = w[0], None
    else:                                      # wraps at a drop: base is the value after it
        i = next(i for i, s in enumerate(steps) if s != a)
        base, top = w[i + 1], w[i]
        if top <= base or (top - base) % a or (w[0] - base) % a or w[0] < base:
            return None
        e = (top - base) // a + 1
        q0 = (w[0] - base) // a
        if q0 >= e:
            return None
        off += q0 * d
    if base < 0:
        return None

    def value(i):
        q = (i + off) // d
        return base + a * (q % e if e else q)
    if any(value(i) != v for i, v in enumerate(vals)):
        return None
    x = core.iadd(k, IConst(off))
    if d > 1:
        x = IBin("//", x, IConst(d))
    if e:
        x = IBin("%", x, IConst(e))
    return core.iadd(core.imul(x, IConst(a)), IConst(base))


def _fit_two_digits(vals: list[int], k: IExpr) -> IExpr | None:
    """b + s1*((k + o) // d) + s2*((k + o) % d), whose value at k = 0 .. n - 1 is `vals`
    (128 * (k // 4) + k % 4: 0, 1, 2, 3, 128, 129, ...), every part a natural, d >= 2,
    s1, s2 > 0; or None. Within a run of d ranks the values step by s2; between runs by s1
    (s1 - (d - 1) s2 at the seam)."""
    n = len(vals)
    if n < 3:
        return None
    steps = [y - x for x, y in zip(vals, vals[1:])]
    s2 = Counter(steps).most_common(1)[0][0]
    seams = [i + 1 for i, s in enumerate(steps) if s != s2]
    if s2 <= 0 or not seams:
        return None
    if len(seams) > 1:
        d = seams[1] - seams[0]
        if any(y - x != d for x, y in zip(seams, seams[1:])):
            return None
    else:
        d = max(seams[0], n - seams[0])
    if d < 2 or seams[0] > d:
        return None
    o = (d - seams[0]) % d
    base = vals[0] - s2 * o
    s1 = vals[seams[0]] - base if seams[0] < n else None
    if base < 0 or not s1 or s1 <= 0:
        return None
    if any(base + s1 * ((i + o) // d) + s2 * ((i + o) % d) != v for i, v in enumerate(vals)):
        return None
    x = core.iadd(k, IConst(o))
    hi = core.imul(IBin("//", x, IConst(d)), IConst(s1))
    lo = core.imul(IBin("%", x, IConst(d)), IConst(s2))
    return core.iadd(core.iadd(hi, lo), IConst(base))


def norm_index(e: Expr) -> Expr:
    """`e` with each index expression's chain of additions in one normal form: the
    constants summed into one last addend, which is written even when it is 0 at the top
    of an index (`tx` is `tx + 0`, `tx + 1 + 1` is `tx + 2`), so terms whose constant is 0
    share the skeleton of the others. An exact rewrite over the naturals. Untrusted: a
    caller that fits normalized terms checks normalized instances against them."""
    def chain(x, out):
        if isinstance(x, IBin) and x.op == "+":
            chain(x.a, out), chain(x.b, out)
        else:
            out.append(inner(x))

    def split(x):
        parts = []
        chain(x, parts)
        c = sum(y.value for y in parts if isinstance(y, IConst))
        rest = [y for y in parts if not isinstance(y, IConst)]
        core_ = None
        for y in rest:
            core_ = y if core_ is None else IBin("+", core_, y)
        return core_, c

    def inner(x):
        if isinstance(x, IBin) and x.op == "+":
            r, c = split(x)
            return IConst(c) if r is None else (IBin("+", r, IConst(c)) if c else r)
        if isinstance(x, IBin):
            return IBin(x.op, inner(x.a), inner(x.b))
        if isinstance(x, IRead):
            return IRead(x.tensor, tuple(top(y) for y in x.idx))
        return x

    def top(x):
        r, c = split(x)
        return IConst(c) if r is None else IBin("+", r, IConst(c))
    return core.map_index(e, top)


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
