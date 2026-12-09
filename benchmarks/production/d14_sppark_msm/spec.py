"""sppark Pippenger MSM, bucket accumulation (msm/pippenger.cuh `accumulate`), BLS12-381 G1.

Written from the operation's definition, not from the kernel.

Pippenger's method splits every scalar into nwins signed windows. After the digits are sorted
(msm/sort.cuh), window y lists, bucket after bucket, the points whose digit in window y has
magnitude x + 1: `digits[y][j]` is a point index with the digit's sign in bit 31, and
`histogram[y][x]` is where the list of bucket x ends (bucket x is the entries
histogram[y][x-1] .. histogram[y][x] - 1, bucket 0 starts at 0). Bucket accumulation computes,
for every window y and bucket x,

    bucket[y][x] = sum over the entries j of bucket x of  (-1)^sign(j) * P[index(j)]

in the elliptic-curve group, the entries added in list order. Bucket (0, 0) is left to the
batch_addition kernel: here it is the point at infinity.

The group sum is stated in sppark's xyzz representation (X, Y, ZZZ, ZZ with x = X/ZZ,
y = Y/ZZZ), built by the mixed addition the library defines for it: the EFD formulas
madd-2008-s (addition) and mdbl-2008-s-1 (doubling, a = 0 since a4 = nullptr), with the
library's twists for subtraction and for either operand at infinity (ec/xyzz_t.hpp,
xyzz_t::add(affine, subtract)); an affine point is at infinity when X = Y = 0, an xyzz point
when ZZZ = ZZ = 0. The representation is fixed by these formulas because projective
coordinates are not unique: two correct implementations that add in another order or with
another formula give different (X, Y, ZZZ, ZZ) for the same group element.

Spec gaps (see NOTES.md):
  * a field element of F_p (p the 381-bit BLS12-381 prime, 12 x 32-bit limbs in Montgomery
    form in the kernel) is modelled as ONE real, and field arithmetic as real arithmetic:
    Lemma has no modular / big-integer arithmetic. `is_zero` is the real test x == 0, written
    1 - step(x) - step(-x).
  * the point index and the sign are bit fields of one uint32 (`d & 0x7fffffff`, `d >> 31`);
    the spec reads them as d % 2^31 and d // 2^31 of an index input.

Buckets the kernel only sets to infinity (bucket (0, 0), and every empty bucket) have only ZZZ and
ZZ written (`mem_t::inf()` zeroes them); X and Y keep what the bucket memory already held.
msm_t reuses d_buckets across calls, so that is the previous MSM's bucket, not zero. The spec
therefore takes the old bucket contents as an input, `buckets_in`, and the output `ret` is that
memory after the launch (`// lemma: update ret buckets_in`): X and Y passed through, ZZZ = ZZ = 0
for those buckets, the accumulated bucket everywhere else.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

NPOINTS = 32          # points; also the digits row stride (msm_t::invoke: stride = 32)
NWINS = 26            # (255 - 1) / wbits + 1 for wbits = 10 (npoints <= 192)
ROW = 512             # 1 << (wbits - 1) buckets per window
SIGN = 1 << 31

I = core.IVar
C = core.IConst


def _c(v):
    return core.Const(float(v))


def _sub(a, b):
    return core.add(a, core.neg(b))


def _mul(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = core.mul(out, x)
    return out


def _add(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = core.add(out, x)
    return out


def _step(x):
    return core.Fn("step", x)


def _eq0(x):
    """1 where the real x is 0, else 0."""
    return _sub(_sub(_c(1), _step(x)), _step(core.neg(x)))


def _choose(cond, a, b):
    """a where cond = 1, b where cond = 0 (cond is 0 or 1)."""
    return core.add(core.mul(cond, a), core.mul(_sub(_c(1), cond), b))


def _pick(c, values):
    """values[c] for the index c (one Select per component)."""
    out = values[-1]
    for k in range(len(values) - 2, -1, -1):
        out = core.Select(c, C(k), values[k], out)
    return out


@lm.compile
def accumulate(points_, digits, histogram, buckets_in):
    pts, dig, hist, old = points_._v, digits._v, histogram._v, buckets_in._v

    # open[j, y, x] = 1 when the list of bucket x of window y has not ended before entry j,
    # i.e. histogram[y][x] > j  (1 - #{i <= j : histogram[y][x] == i})
    def open_el(j, y, x):
        i = fresh("i")
        h = core.IRead(hist.name, (y, x))
        return _sub(_c(1), core.Sum(i, core.iadd(j, C(1)), core.Select(h, I(i), _c(1), _c(0))))
    opened = build((NPOINTS, NWINS, ROW), open_el, [hist])

    # member[j, y, x] = 1 when entry j of window y belongs to bucket x:
    # j < histogram[y][x] and every bucket before x has ended by j.
    def member_el(j, y, x):
        xp = fresh("xp")
        before = core.Sum(xp, x, core.Read(opened.name, (j, y, I(xp))))
        return core.mul(core.Read(opened.name, (j, y, x)), _sub(_c(1), _step(before)))
    member = build((NPOINTS, NWINS, ROW), member_el, [opened])

    # The bucket after the first j entries of its window: (X, Y, ZZZ, ZZ), infinity at first.
    state = build((NWINS, ROW, 4), lambda y, x, c: _c(0), [])

    for j in range(NPOINTS):
        prev = state

        def next_el(y, x, c, prev=prev, j=j):
            d = core.IRead(dig.name, (y, C(j)))
            k = core.IBin("%", d, C(SIGN))                       # point index
            s = core.Select(core.IBin("//", d, C(SIGN)), C(1), _c(1), _c(0))   # sign bit
            neg = _sub(_c(1), _mul(_c(2), s))                   # -1 when subtracting
            px, py = core.Read(pts.name, (k, C(0))), core.Read(pts.name, (k, C(1)))
            X1, Y1, Z3, Z2 = (core.Read(prev.name, (y, x, C(m))) for m in range(4))

            inf2 = _mul(_eq0(px), _eq0(py))                     # the affine point is infinity
            inf1 = _mul(_eq0(Z3), _eq0(Z2))                     # the bucket so far is infinity

            # madd-2008-s with the subtraction folded into S2
            R = _sub(_mul(py, Z3, neg), Y1)                     # R = +-Y2*ZZZ1 - Y1
            P = _sub(_mul(px, Z2), X1)                          # P = X2*ZZ1 - X1
            PP = _mul(P, P)
            PPP = _mul(P, PP)
            Q = _mul(PP, X1)
            Xa = _sub(_sub(_mul(R, R), PPP), _mul(_c(2), Q))
            add = [Xa, _sub(_mul(R, _sub(Q, Xa)), _mul(Y1, PPP)), _mul(Z3, PPP), _mul(Z2, PP)]

            # mdbl-2008-s-1 of (X2, Y2), a = 0, then negated (ZZZ) when subtracting
            U = _mul(_c(2), py)
            V = _mul(U, U)
            Wd = _mul(V, U)
            S = _mul(px, V)
            M = _mul(_c(3), px, px)
            Xd = _sub(_mul(M, M), _mul(_c(2), S))
            dbl = [Xd, _sub(_mul(M, _sub(S, Xd)), _mul(Wd, py)), _mul(Wd, neg), V]

            # X1 == X2 and Y1 == -Y2: infinity (ZZZ = ZZ = 0, X and Y kept)
            cancel = [X1, Y1, _c(0), _c(0)]
            # onto infinity: the point itself, ZZZ negated when subtracting
            first = [px, py, neg, _c(1)]
            same = [X1, Y1, Z3, Z2]

            nzP = _sub(_c(1), _eq0(P))
            zR = _eq0(R)
            general = [_choose(nzP, a, _choose(zR, b, e)) for a, b, e in zip(add, dbl, cancel)]
            step_ = [_choose(inf2, o, _choose(inf1, f, g)) for o, f, g in zip(same, first, general)]
            inb = core.Read(member.name, (C(j), y, x))
            new = [_choose(inb, a, o) for a, o in zip(step_, same)]
            return _pick(c, new)

        state = build((NWINS, ROW, 4), next_el, [prev, pts, dig, member])

    final = state

    # count[y, x] = number of entries of bucket x of window y
    def count_el(y, x):
        j = fresh("j")
        return core.Sum(j, C(NPOINTS), core.Read(member.name, (I(j), y, x)))
    count = build((NWINS, ROW), count_el, [member])

    # Bucket (0, 0) (left to batch_addition) and empty buckets are only set to infinity:
    # ZZZ = ZZ = 0, X and Y keep the old memory contents (buckets_in).
    def ret_el(y, x, c):
        v = core.Read(final.name, (y, x, c))
        o = core.Read(old.name, (y, x, c))
        inf_only = core.Select(c, C(0), o, core.Select(c, C(1), o, _c(0)))
        empty = _sub(_c(1), _step(core.Read(count.name, (y, x))))
        e = _choose(empty, inf_only, v)
        return core.Select(y, C(0), core.Select(x, C(0), inf_only, e), e)
    return Tensor(build((NWINS, ROW, 4), ret_el, [final, count, old]))


# Inputs as msm_t::digits() (breakdown + sort) leaves them for 32 points: every window has its
# nonzero digits listed bucket by bucket; positions past a window's count keep other entries.
rng = np.random.default_rng(0)
_px = rng.uniform(0.0, 2.0, NPOINTS)               # points of y^2 = x^3 + 4 over the reals
_points = np.stack([_px, np.sqrt(_px ** 3 + 4.0) * rng.choice([-1.0, 1.0], NPOINTS)], axis=1)
_points[5] = 0.0                                   # one point at infinity
_digits = np.zeros((NWINS, NPOINTS), dtype=np.int64)
_hist = np.zeros((NWINS, ROW), dtype=np.int64)
for _y in range(NWINS):
    _b = rng.integers(-1, 96, NPOINTS)             # bucket per point, -1 = zero digit
    _s = rng.integers(0, 2, NPOINTS)
    _order = [i for b in range(ROW) for i in range(NPOINTS) if _b[i] == b]
    _counts = np.bincount(_b[_b >= 0], minlength=ROW)
    _hist[_y] = np.cumsum(_counts)
    _row = list(rng.integers(0, NPOINTS, NPOINTS))
    for _k, _i in enumerate(_order):
        _row[_k] = _i | (int(_s[_i]) << 31)
    _digits[_y] = _row

# what the bucket memory held before the launch (the previous MSM's buckets)
_old = rng.uniform(-1.0, 1.0, (NWINS, ROW, 4))

_out = accumulate(lm.tensor(_points), lm.tensor(_digits), lm.tensor(_hist), lm.tensor(_old))
