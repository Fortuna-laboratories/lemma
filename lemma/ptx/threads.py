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

from . import ints
from .ints import Poly, Unknown, const
from .symbolic import I, P, PB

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


def _injective_digits(records, digit_vars, param_vars, R):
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


def xor_shaped(p: Poly) -> bool:
    """Whether p has a bit of an xor (ints.xor): a remainder by 2 of a sum of terms."""
    for mono, _ in p.terms:
        for a in mono:
            if a.kind == "var":
                continue
            if a.kind == "mod" and a.c == 2 and sum(1 for m, _ in a.arg.terms if m) >= 2:
                return True
            if xor_shaped(a.arg):
                return True
    return False


def injective(records, digit_vars, param_vars, R):
    """Whether every (record, point) stores a different element, two points compared only
    when their parameter variables agree (one block, for shared memory; no parameters for
    global memory). `records` is a list of (element Poly, [box dict over digit_vars and
    param_vars]). Returns (ok, why).

    A positional numbering by digits (`_injective_digits`); else, for an element with the
    bits of an xor (a swizzle), a GF(2) bit layout of full rank (`bit_layout_injective`),
    with each store site's threads disjoint."""
    ok, why = _injective_digits(records, digit_vars, param_vars, R)
    if ok or not records or not any(xor_shaped(e) for e, _ in records):
        return ok, why
    got, why2 = bit_layout_injective(records, digit_vars, param_vars, R)
    if got is None:
        return ok, why
    if not got:
        return False, why2
    flat = [b for _, boxes in records for b in boxes]
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            if overlap(flat[i], flat[j]):
                return False, "one store site's threads overlap: an element is stored twice"
    return True, why2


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


# Bit layouts: injectivity and inversion over GF(2) (xor swizzles) ------------------------
#
# A swizzled element `row * 2^k + (col ^ key(row))` is no positional sum of digits, but it
# is linear over GF(2) in the bits of the thread variables: ints.xor writes it bit by bit,
# (a // 2^i + b // 2^i) % 2, and every other term is a field of whole bits. The element is
# read as such a layout where it is one exactly:
#
#   * its thread part (the element less its constant and its terms in the parameters
#     alone, equal for two threads compared) is a sum of fields 2^p * atom whose bit ranges
#     do not overlap, so it has no carries: each bit of the element is one bit of a field;
#   * each field's bits are affine over GF(2) in the input bits (each thread variable v in
#     [0, 2^n) as its n bits): v, (v // 2^a) % 2^b and the like are slices of v's bits,
#     a field of disjoint fields is their concatenation, and (sum k_i x_i) % 2 is the xor
#     of the low bits of the x_i of odd k_i (parameter bits and constants: an offset);
#   * the matrix from input bits to element bits has full column rank.
#
# Then two threads of one block storing one element have equal element bits, so equal
# input bits (rank), so equal variables: injective. A key reaching past the k bits of its
# digit lands on the bits of the digit above (overlapping fields: refused); a key that reads
# the digit it swizzles (col ^ col) cancels its bits (rank: refused).

def _zero_bit(b):
    return b[0] == 0 and b[1] == const(0)


class _Layout:
    """The bit decomposition of polynomials over input variables (each `(lo, hi)` with
    lo >= 0, `n` = hi's bit length bits from `base`), parameters (an offset) and pinned
    variables (constants). Every method returns None where the form is not exact."""

    def __init__(self, inputs: dict, params: dict, pinned: dict, R):
        self.R, self.params, self.pinned = R, params, pinned
        self.base, self.width, n = {}, {}, 0
        for v in sorted(inputs):
            self.base[v], self.width[v] = n, inputs[v][1].bit_length()
            n += self.width[v]
        self.n = n

    def var_bits(self, v):
        if v in self.base:
            return [(1 << (self.base[v] + j), const(0)) for j in range(self.width[v])]
        if v in self.pinned:
            c = self.pinned[v]
            return [(0, const((c >> j) & 1)) for j in range(c.bit_length())]
        if v in self.params:
            lo, hi = self.params[v]
            if lo < 0:
                return None
            x = ints.var(v)
            return [(0, ints.mod(ints.div(x, 1 << j, self.R), 2, self.R)) for j in range(hi.bit_length())]
        return None

    def atom_bits(self, a):
        if a.kind == "var":
            return self.var_bits(a.name)
        c = a.c
        if c <= 0 or c & (c - 1):
            return None
        e = c.bit_length() - 1
        inner = self.poly_bits(a.arg)
        if inner is not None:
            return inner[e:] if a.kind == "div" else inner[:e]
        if a.kind == "mod" and c == 2:
            b = self.parity_bit(a.arg)
            return None if b is None else [b]
        return None

    def poly_bits(self, p: Poly):
        """Bits of a natural p whose terms are fields 2^s * atom of disjoint bit ranges
        (and a constant on bits of its own), least significant first; else None."""
        out = {}
        for mono, k in p.terms:
            if mono == ():
                if k < 0:
                    return None
                fields = [(j, (0, const(1))) for j in range(k.bit_length()) if (k >> j) & 1]
            else:
                if len(mono) != 1 or k <= 0 or k & (k - 1):
                    return None
                bits = self.atom_bits(mono[0])
                if bits is None:
                    return None
                s = k.bit_length() - 1
                fields = [(s + j, b) for j, b in enumerate(bits) if not _zero_bit(b)]
            for j, b in fields:
                if j in out:
                    return None              # overlapping fields: a carry may cross them
                out[j] = b
        top = max(out, default=-1) + 1
        return [out.get(j, (0, const(0))) for j in range(top)]

    def parity_bit(self, p: Poly):
        """p % 2 as one affine bit: the xor of the low bits of its odd terms."""
        mask, off = 0, const(0)
        for mono, k in p.terms:
            if k % 2 == 0:
                continue
            if mono == ():
                off = off + const(1)
                continue
            if len(mono) != 1:
                return None
            bits = self.atom_bits(mono[0])
            if bits is None:
                return None
            if bits:
                mask ^= bits[0][0]
                off = off + bits[0][1]
        return mask, off


def _rank_rows(rows, n):
    """GF(2) Gauss-Jordan elimination of the masks `rows` over n input bits: for each input
    bit j, the set of rows (a bitset of their indices) whose xor is the unit vector of j;
    None when the rows do not have full column rank n."""
    piv = {}                                 # pivot bit -> (mask, combination); reduced
    for i, m in enumerate(rows):
        c = 1 << i
        for p, (pm, pc) in piv.items():
            if m >> p & 1:
                m, c = m ^ pm, c ^ pc
        if not m:
            continue
        p = (m & -m).bit_length() - 1
        for q, (qm, qc) in list(piv.items()):
            if qm >> p & 1:
                piv[q] = (qm ^ m, qc ^ c)
        piv[p] = (m, c)
    if len(piv) != n or any(m != 1 << p for p, (m, _) in piv.items()):
        return None
    return {p: c for p, (_, c) in piv.items()}


def _thread_part(e: Poly, params):
    """e less its constant and its terms in the parameter variables alone."""
    keep, drop = {}, {}
    for mono, k in e.terms:
        vs = set()
        for a in mono:
            vs |= poly_vars(Poly.of({(a,): 1}))
        (drop if not vs or vs <= set(params) else keep)[mono] = k
    return Poly.of(keep), Poly.of(drop)


def _hull(records, v):
    los, his = [], []
    for _, boxes in records:
        for b in boxes:
            if v in b:
                los.append(b[v][0]); his.append(b[v][1])
    return (min(los), max(his)) if los else None


def bit_layout_injective(records, digit_vars, param_vars, R):
    """`injective` for an element that is a GF(2)-linear bit layout of the thread
    variables (an xor swizzle): (ok, why), ok None where the element is not one."""
    es = {e for e, _ in records}
    if len(es) != 1:
        return None, "store sites with different elements"
    e, = es
    T, _ = _thread_part(e, param_vars)
    used = poly_vars(T)
    inputs, pinned, params = {}, {}, {}
    for v in used:
        if v in digit_vars:
            h = _hull(records, v)
            if h is None:
                h = R.r.get(v)
            if h is None or h[0] < 0:
                return None, f"{v} has no natural range"
            if h[0] == h[1]:
                pinned[v] = h[0]
            else:
                inputs[v] = h
        elif v in param_vars:
            params[v] = R.r[v]
        else:
            return None, f"element {e} depends on {v}"
    for v in digit_vars:                     # a variable the element ignores: one value, or refused
        if v not in used:
            h = _hull(records, v)
            if h is not None and h[0] != h[1]:
                return False, f"the element does not depend on {v}: several threads store one element"
    L = _Layout(inputs, params, pinned, R)
    bits = L.poly_bits(T)
    if bits is None:
        return None, f"element {e} is not a layout of whole bits"
    rows = [m for m, _ in bits if m]
    if _rank_rows(rows, L.n) is None:
        return False, (f"element {e}: its {len(rows)} bits do not determine the {L.n} bits of "
                       f"{', '.join(sorted(inputs))} (two threads store one element)")
    return True, f"a GF(2) bit layout of rank {L.n} ({len(bits)} element bits)"


def invert(e: Poly, f: Poly, block_vars, R):
    """The writer's block variables sigma with e(sigma) = f, for an element e that is a bit
    layout of them (an xor swizzle): each writer bit the xor of the element bits of f that
    the layout's left inverse names. A proposal only, as vc._invert's: vc checks the writer
    at every reader (`_reads_from`). Raises Unknown where e is not such a layout."""
    inputs, params = {}, {}
    for v in poly_vars(e):
        lo, hi = R.of(ints.var(v))
        if v in block_vars:
            if lo < 0:
                raise Unknown(f"{v} may be negative")
            inputs[v] = (lo, hi)
        else:
            params[v] = (lo, hi)
    # the block's own index and loop trips are the reader's own: kept, as an offset
    T, P = _thread_part(e, tuple(params))      # parameter bits inside T: offsets (_Layout)
    L = _Layout(inputs, params, {}, R)
    bits = L.poly_bits(T)
    if bits is None:
        raise Unknown(f"shared element {e} is not a bit layout of the block's threads")
    idx = [i for i, (m, _) in enumerate(bits) if m]
    solve = _rank_rows([bits[i][0] for i in idx], L.n)
    if solve is None:
        raise Unknown(f"shared element {e} does not number the block's threads one to one")
    F = f - P
    if R.of(F)[0] < 0:
        raise Unknown(f"a load of {f} below the stores' offset {P}")
    # the bits of what the reader loads: as a layout of the reader's own variables where it
    # is one (then a writer bit is the xor of reader bits, read plainly), else each bit
    # (F // 2^i) % 2 of the number
    reader = {v: R.of(ints.var(v)) for v in poly_vars(F) if v in block_vars}
    Lf = _Layout({v: h for v, h in reader.items() if h[0] >= 0 and h[0] != h[1]},
                 {v: R.of(ints.var(v)) for v in poly_vars(F) if v not in block_vars},
                 {v: h[0] for v, h in reader.items() if h[0] == h[1] and h[0] >= 0}, R)
    fbits = Lf.poly_bits(F) if all(h[0] >= 0 for h in reader.values()) else None

    def reader_bit(i):
        if fbits is not None:
            if i >= len(fbits):
                return 0, const(0)
            return fbits[i]
        return 0, ints.mod(ints.div(F, 1 << i, R), 2, R)

    names = {Lf.base[v] + j: (v, j) for v in Lf.base for j in range(Lf.width[v])}
    got = {}
    for v in inputs:
        wbits = []                       # each writer bit: (mask of reader bits, offset)
        for j in range(L.width[v]):
            comb, mask, off = solve[L.base[v] + j], 0, const(0)
            for r, i in enumerate(idx):
                if comb >> r & 1:
                    m, o = reader_bit(i)
                    mask ^= m
                    off = off + o + bits[i][1]
            wbits.append((mask, off))
        if all(m and not m & (m - 1) and ints.parity(o, R) == const(0) for m, o in wbits):
            # each writer bit is one reader bit: runs of consecutive bits of one variable,
            # 2^p ((u // 2^a) % 2^n) (a transpose is (tx // 8) + 8 (tx % 8))
            x, j = const(0), 0
            while j < len(wbits):
                u, a = names[wbits[j][0].bit_length() - 1]
                n = 1
                while j + n < len(wbits) and names[wbits[j + n][0].bit_length() - 1] == (u, a + n):
                    n += 1
                field = ints.mod(ints.div(ints.var(u), 1 << a, R), 1 << n, R)
                x, j = x + field * const(1 << j), j + n
            got[v] = x
            continue
        x = const(0)
        for j, (mask, off) in enumerate(wbits):
            acc = off
            for b in range(mask.bit_length()):
                if mask >> b & 1:
                    u, jj = names[b]
                    acc = acc + ints.mod(ints.div(ints.var(u), 1 << jj, R), 2, R)
            x = x + ints.parity(acc, R) * const(1 << j)
        got[v] = ints.bits_join(x, L.width[v], R)
    return got
