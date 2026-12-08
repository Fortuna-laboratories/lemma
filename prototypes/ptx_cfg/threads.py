"""Sets of threads as boxes, decided symbolically: no work proportional to the launch.

A launch's threads are the points of a box, one axis per thread variable (`bx`, `tx`,
...). The checks the verifier makes over them are of three kinds, all decided from the
intervals `ints.Ranges` derives over a box (sound over-approximations, and exact at a
single point):

  decompose   the threads that take a path: the conditions of the path, each a
              comparison of exact integers or an and/or of such, split the launch into
              the canonical disjoint boxes `vc._boxes` would cut an enumerated mask into
              (maximal runs along the first axis of equal sub-boxes, recursively)
  forall      a property of every thread of a box: decided on the whole box, or on its
              halves, down to single threads, within a budget
  injective   every (store site, thread) pair stores a different element: the element is
              a sum c_1 d_1 + ... + c_n d_n + offset of digits (a thread variable, or v // c
              and v % c of one), and each c_j exceeds the spread of the digits below it over
              every box (a superincreasing positional numbering, so equal elements have
              equal digits); then exactly once is injective plus a count of the boxes

Bisection reaches single threads only within a budget, so the cost is bounded by the size
of the PTX and the number of boxes, not by the number of threads. What the budget does
not decide is refused (`Unknown`), never accepted.
"""
from __future__ import annotations

from math import gcd

import ints
from ints import Poly, Unknown, const
from symbolic import I, P, PB

BUDGET = 1 << 14           # boxes examined by one decomposition or one forall


def poly_vars(p: Poly) -> set:
    out = set()
    for mono, _ in p.terms:
        for a in mono:
            if a.kind == "var":
                out.add(a.name)
            else:
                out |= poly_vars(a.arg)
    return out


def leaves(p):
    """The comparisons of a predicate."""
    if isinstance(p, P):
        if not all(isinstance(x, I) for x in (p.a, p.b)):
            raise Unknown(f"condition {p} is not a comparison of exact integers")
        yield p
    elif isinstance(p, PB):
        for q in p.args:
            yield from leaves(q)
    else:
        raise Unknown(f"condition {p} is not a comparison of exact integers")


def pred_vars(p) -> set:
    out = set()
    for q in leaves(p):
        out |= poly_vars(q.a.p) | poly_vars(q.b.p)
    return out


def check_vars(conds, allowed, what="a thread or loop variable"):
    """Every variable of the conditions is one of `allowed` (the axes decided over)."""
    for p, _ in conds:
        for q in leaves(p):
            for side in (q.a.p, q.b.p):
                for v in sorted(poly_vars(side)):
                    if v in allowed:
                        continue
                    if v.startswith("$"):
                        raise Unknown(f"{side} depends on loaded index data ({v}): a data-dependent condition")
                    raise Unknown(f"{side} depends on {v}, which is not {what} here")


_CMP = {"eq": lambda lo, hi: (True if lo == hi == 0 else False if lo > 0 or hi < 0 else None),
        "ne": lambda lo, hi: (False if lo == hi == 0 else True if lo > 0 or hi < 0 else None),
        "lt": lambda lo, hi: (True if hi < 0 else False if lo >= 0 else None),
        "le": lambda lo, hi: (True if hi <= 0 else False if lo > 0 else None),
        "gt": lambda lo, hi: (True if lo > 0 else False if hi <= 0 else None),
        "ge": lambda lo, hi: (True if lo >= 0 else False if hi < 0 else None)}


def tri(p, R):
    """True or False when the predicate holds or fails at every point of R's box, else
    None. A comparison is decided by the interval of a - b."""
    return tri_open(p, R)[0]


def tri_open(p, R):
    """`tri`, and the variables of the comparisons that leave it undecided (empty when
    decided): only those can change its value inside the box."""
    if isinstance(p, P):
        lo, hi = R.of(p.a.p - p.b.p)
        r = _CMP[p.cmp](lo, hi)
        vs = set() if r is not None else poly_vars(p.a.p) | poly_vars(p.b.p)
    else:
        kids = [tri_open(q, R) for q in p.args]
        rs = [r for r, _ in kids]
        stop = p.op == "or"                    # or: one True decides; and: one False decides
        r = stop if stop in rs else (None if None in rs else not stop)
        vs = set() if r is not None else set().union(*(v for r_, v in kids if r_ is None))
    return (r if r is None else r != p.neg), vs


class Budget:
    def __init__(self, n=BUDGET, what="the threads that take a path"):
        self.n, self.what = n, what

    def tick(self):
        self.n -= 1
        if self.n < 0:
            raise Unknown(f"{self.what}: undecided within the budget of {BUDGET} boxes")


def decompose(conds, axes, R, max_boxes=None):
    """The canonical disjoint boxes of the points of `axes` ([(var, extent)], every
    variable from 0) at which every (predicate, taken) of `conds` comes out as taken.
    Each box is a tuple of (lo, hi) per axis, in the order `vc._boxes` gives for the
    enumerated mask. Raises Unknown past `max_boxes` boxes or the budget."""
    names = [v for v, _ in axes]
    check_vars(conds, set(names))
    budget = Budget(what="the threads that take a path form more boxes than the budget allows "
                         f"(boxes (more than {max_boxes}))" if max_boxes else "a path's threads")
    def status(ranges):
        """True or False when decided over the box, else None; and the variables of the
        conditions still undecided there."""
        Rb = R.narrowed(dict(zip(names, ranges)))
        open_vars, decided = set(), True
        for p, taken in conds:
            t, vs = tri_open(p, Rb)
            if t is None:
                open_vars |= vs
                decided = False
            elif t != taken:
                return False, set()
        return (True if decided else None), open_vars

    def cut(ranges, k):
        s, _ = status(ranges)
        if s is not None:
            return [tuple(ranges[k:])] if s else []
        if k == len(ranges):
            raise Unknown("a condition undecided at a single thread")
        runs = []

        def split(lo, hi):
            budget.tick()
            r = ranges[:k] + [(lo, hi)] + ranges[k + 1:]
            s, open_vars = status(r)
            if s is not None:
                sub = [tuple(r[k + 1:])] if s else []
            elif lo == hi or names[k] not in open_vars:
                # no undecided condition reads this variable: every row has the same sub-boxes
                sub = cut(r, k + 1)
            else:
                mid = (lo + hi) // 2
                split(lo, mid)
                split(mid + 1, hi)
                return
            if runs and runs[-1][1] == lo - 1 and runs[-1][2] == sub:
                runs[-1] = (runs[-1][0], hi, sub)
            else:
                runs.append((lo, hi, sub))
            if max_boxes is not None and sum(len(x[2]) for x in runs) > 4 * max_boxes + 64:
                raise Unknown(f"the threads that take a path form more than {max_boxes} boxes "
                              f"(boxes (more than {max_boxes}))")

        split(*ranges[k])
        return [((a, b),) + s for a, b, sub in runs for s in sub]

    boxes = cut([(0, n - 1) for _, n in axes], 0)
    if max_boxes is not None and len(boxes) > max_boxes:
        raise Unknown(f"the threads that take a path form {len(boxes)} boxes (more than {max_boxes})")
    return boxes


def as_ranges(box, names):
    return dict(zip(names, box))


def forall(box: dict, check, budget=None):
    """Whether `check` holds at every point of `box` (var -> (lo, hi)). `check(box)` says
    True (holds at every point of the box), False (fails at some point of it) or None
    (undecided); an undecided box is halved along its widest axis, down to single points,
    where `check` must decide. Returns (ok, the box where it failed or stayed undecided)."""
    budget = budget or Budget(what="a check over a box of threads")
    todo = [dict(box)]
    while todo:
        b = todo.pop()
        budget.tick()
        r = check(b)
        if r is True:
            continue
        if r is False:
            return False, b
        wide = [(hi - lo, v) for v, (lo, hi) in b.items() if hi > lo]
        if not wide:
            return False, b                    # undecided at a single point: refuse
        _, v = max(wide)
        lo, hi = b[v]
        mid = (lo + hi) // 2
        todo.append({**b, v: (mid + 1, hi)})
        todo.append({**b, v: (lo, mid)})
    return True, None


def forall_safe(box, check):
    """`forall`, with a budget overrun as a failure (fail closed)."""
    try:
        return forall(box, check)
    except Unknown:
        return False, box


def volume(box: dict) -> int:
    n = 1
    for lo, hi in box.values():
        n *= hi - lo + 1
    return n


def overlap(a: dict, b: dict) -> bool:
    return all(not (a[v][1] < b[v][0] or b[v][1] < a[v][0]) for v in a if v in b)


def contains(outer: dict, inner: dict) -> bool:
    return all(outer[v][0] <= lo and hi <= outer[v][1] for v, (lo, hi) in inner.items() if v in outer)


# Injectivity ----------------------------------------------------------------------------

def _digit(a, digit_vars):
    """(variable, kind, c) for an atom that is a digit of one thread variable: v itself, or
    v // c or v % c; None otherwise."""
    if a.kind == "var":
        return (a.name, "all", None) if a.name in digit_vars else None
    arg = a.arg
    if (len(arg.terms) == 1 and arg.terms[0][1] == 1 and len(arg.terms[0][0]) == 1
            and arg.terms[0][0][0].kind == "var" and arg.terms[0][0][0].name in digit_vars):
        return (arg.terms[0][0][0].name, a.kind, a.c)
    return None


def _split(e: Poly, digit_vars, param_vars):
    """e = digits + params + constant: digits as [(c, atom, (v, kind, c'))], params the
    terms in the parameter variables only (equal for two threads of one block)."""
    digits, params, c0 = [], const(0), 0
    for mono, c in e.terms:
        if mono == ():
            c0 = c
            continue
        vs = set()
        for a in mono:
            vs |= poly_vars(Poly.of({(a,): 1}))
        if vs and vs <= set(param_vars):
            params = params + Poly.of({mono: c})
            continue
        if len(mono) != 1 or c <= 0:
            return None
        d = _digit(mono[0], digit_vars)
        if d is None:
            return None
        digits.append((c, mono[0], d))
    return digits, params, c0


def injective(records, digit_vars, param_vars, R):
    """Whether every (record, point) stores a different element, two points compared only
    when their parameter variables agree (one block, for shared memory; no parameters for
    global memory). `records` is a list of (element Poly, [box dict over digit_vars and
    param_vars]). Returns (ok, why)."""
    if not records:
        return True, "no store"
    parts = []
    for e, boxes in records:
        s = _split(e, digit_vars, param_vars)
        if s is None:
            return False, f"element {e} is not a sum of digits of thread variables"
        parts.append(s)
    base = sorted(((c, a) for c, a, _ in parts[0][0]), key=lambda t: (t[0], repr(t[1])))
    for digits, params, _ in parts:
        if sorted(((c, a) for c, a, _ in digits), key=lambda t: (t[0], repr(t[1]))) != base:
            return False, "store sites number their elements by different digits"
        if params != parts[0][1]:
            return False, "store sites differ in a block-dependent offset"
    # every digit variable is determined by its digits, or is one value everywhere
    kinds = {}
    for _, _, (v, kind, c) in parts[0][0]:
        kinds.setdefault(v, []).append((kind, c))
    for v in digit_vars:
        ks = sorted(kinds.get(v, []), key=repr)
        if ks == [("all", None)]:
            continue
        if len(ks) == 2 and {k for k, _ in ks} == {"div", "mod"} and ks[0][1] == ks[1][1]:
            continue
        if not ks:
            values = {b[v] for _, boxes in records for b in boxes if v in b}
            if len(values) <= 1 and all(lo == hi for lo, hi in values):
                continue
            return False, f"the element does not depend on {v}: several threads store one element"
        return False, f"the element does not number {v} one to one"
    # records with one element polynomial: disjoint boxes (different paths of one store)
    groups = {}
    for (e, boxes), (_, _, c0) in zip(records, parts):
        groups.setdefault(c0, []).append(boxes)
    for c0, bs in groups.items():
        flat = [b for boxes in bs for b in boxes]
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                if overlap(flat[i], flat[j]):
                    return False, "one store site's threads overlap: an element is stored twice"
    # positional digits, the offsets of the sites a digit of their own
    offs = sorted(groups)
    columns = [(c, Poly.of({(a,): 1})) for c, a in base]
    if len(offs) > 1:
        g = 0
        for o in offs:
            g = gcd(g, o - offs[0])
        columns.append((g, None))
    columns.sort(key=lambda t: (t[0], t[1] is not None))
    for j in range(1, len(columns)):
        below = columns[:j]
        lo_all = hi_all = None
        for (e, boxes), (_, _, c0) in zip(records, parts):
            for b in boxes:
                Rb = R.narrowed(b)
                lo = hi = 0
                for c, d in below:
                    if d is None:
                        lo += c0 - offs[0]
                        hi += c0 - offs[0]
                    else:
                        dl, dh = Rb.of(d)
                        lo, hi = lo + c * dl, hi + c * dh
                lo_all = lo if lo_all is None else min(lo_all, lo)
                hi_all = hi if hi_all is None else max(hi_all, hi)
        if columns[j][0] <= hi_all - lo_all:
            return False, (f"digit {columns[j][1] if columns[j][1] is not None else 'site offset'} of weight "
                           f"{columns[j][0]} does not exceed the spread {hi_all - lo_all} of the digits below it")
    return True, "positional digits " + ", ".join(f"{c}*{d if d is not None else 'site'}" for c, d in columns)


def exactly_once(records, size, digit_vars, R):
    """Every element of [0, size) stored exactly once: injective, every element in range,
    and as many (record, point) pairs as elements."""
    ok, why = injective(records, digit_vars, (), R)
    if not ok:
        return False, why
    total = 0
    for e, boxes in records:
        for b in boxes:
            total += volume(b)
            lo, hi = R.narrowed(b).of(e)
            if lo < 0 or hi >= size:
                good, _ = forall_safe(b, lambda bb: (lambda lh: True if 0 <= lh[0] and lh[1] < size else
                                                     False if lh[1] < 0 or lh[0] >= size else None)(R.narrowed(bb).of(e)))
                if not good:
                    return False, f"element {e} may leave [0, {size})"
    if total != size:
        return False, f"{total} stores for {size} elements"
    return True, f"{why}; {total} stores, each element once"
