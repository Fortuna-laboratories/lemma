"""tiny-cuda-nn multiresolution hash-grid encoding, forward (Instant-NGP), N-linear interpolation.

Written from the operation's definition (Mueller et al., "Instant Neural Graphics Primitives with a
Multiresolution Hash Encoding", 2022, Sec. 3, and tiny-cuda-nn's GridEncoding documentation), not
from the kernel. Configuration (see NOTES.md): 3-D input, L = 2 levels, F = 2 features per level,
base_resolution = 2, per_level_scale = 2, log2_hashmap_size = 4, "Linear" interpolation, "Hash" grid
type, CoherentPrime hash. For level l:

    scale_l      = 2^l * base_resolution - 1                  (1 and 3)
    resolution_l = ceil(scale_l) + 1                          (2 and 4)
    T_l          = min(next_multiple(resolution_l^3, 8), 2^log2_hashmap_size)   (8 and 16 entries)
    offset_l     = T_0 + ... + T_{l-1}                        (0 and 8)

For an input point x (one row of `positions`, coordinates in [0, 1]) and each axis d:

    p_d = scale_l * x_d + 0.5,   b_d = floor(p_d),   w_d = p_d - b_d

and for each of the 8 corners c in {0, 1}^3 of the cell b, with v = b + c:

    weight_c = prod_d (w_d if c_d else 1 - w_d)
    index(v) = (v_0 + v_1 * res + v_2 * res^2) mod T_l                   if res^3 <= T_l (dense)
               (v_0 * 1 xor v_1 * 2654435761 xor v_2 * 805459861) mod T_l  otherwise (hash, uint32)
    ret[l * F + f, n] = sum_c weight_c * grid[offset_l + index(v), f]

The output is feature-major (SoA, [L * F, N]), the layout GridEncoding prefers.

Spec gaps (see NOTES.md):
- floor of a real and a real used as an index: Lemma has neither. The cell b is enumerated: for
  every integer cell b the input can fall in (b_d in 0 .. floor(scale_l + 0.5) for x in [0, 1]), the
  indicator [floor(p_d) == b_d] is written [p_d >= b_d] * (1 - [p_d >= b_d + 1]), with
  [p >= k] = 1 - step(k - p).
- The hash (uint32 multiply with wrap-around, xor, mod): Lemma has no bitwise or modular integer
  arithmetic on data. index(b + c) is evaluated here in Python for every enumerated cell and corner,
  and the grid is read at that constant row.
- Hence the spec equals the kernel only for coordinates in [0, 1] (tcnn's documented input domain);
  Lemma has no way to state that precondition. Outside it the kernel hashes the cell it computes
  (negative floors wrap through (uint32_t)(int)) and this spec gives 0.
- The max_level masking (level >= max_level + 1e-3 -> 0) is not modelled: with the default
  max_level = 1000 it never fires.
"""
import math

import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

N = 4                       # num_elements (points)
D = 3                       # N_POS_DIMS
L, F = 2, 2                 # levels, N_FEATURES_PER_LEVEL
BASE_RES = 2
PER_LEVEL_SCALE = 2.0
LOG2_T = 4
PRIMES = (1, 2654435761, 805459861)    # CoherentPrime


def level_config(l):
    scale = 2.0 ** (l * math.log2(PER_LEVEL_SCALE)) * BASE_RES - 1.0
    res = math.ceil(scale) + 1
    t = min(-(-res ** D // 8) * 8, 1 << LOG2_T)
    return scale, res, t


_levels = []
_off = 0
for _l in range(L):
    _scale, _res, _t = level_config(_l)
    # the largest floor(p_d) for x_d in [0, 1]: the cells b_d run over 0 .. top
    _levels.append((_scale, _res, _t, _off, math.floor(_scale + 0.5)))
    _off += _t
LEVELS = tuple(_levels)     # (scale, resolution, T, offset, top): (1, 2, 8, 0, 1), (3, 4, 16, 8, 3)
N_ENTRIES = _off            # 24 grid entries of F features


def index(v, res, t):
    if res ** D <= t:
        return (v[0] + v[1] * res + v[2] * res * res) % t
    h = 0
    for d in range(D):
        h ^= (v[d] * PRIMES[d]) & 0xFFFFFFFF
    return h % t


def cube(k):
    """Every integer point of {0 .. k - 1}^3, axis 0 slowest."""
    return tuple((a, b, c) for a in range(k) for b in range(k) for c in range(k))


def ge(p, k):
    """1 where p >= k, else 0."""
    return core.Add(core.Const(1.0), core.Neg(core.Fn("step", core.Add(core.Const(float(k)), core.Neg(p)))))


def level_value(pos, grid, n, f, l):
    scale, res, t, off, top = LEVELS[l]
    p = [core.Add(core.Mul(core.Const(scale), core.Read(pos, (n, core.IConst(d)))), core.Const(0.5))
         for d in range(D)]
    total = None
    for b in cube(top + 1):
        ind = None
        for d in range(D):
            i_d = core.Mul(ge(p[d], b[d]), core.Add(core.Const(1.0), core.Neg(ge(p[d], b[d] + 1))))
            ind = i_d if ind is None else core.Mul(ind, i_d)
        w = [core.Add(p[d], core.Const(-float(b[d]))) for d in range(D)]
        acc = None
        for c in cube(2):
            weight = None
            for d in range(D):
                w_d = w[d] if c[d] else core.Add(core.Const(1.0), core.Neg(w[d]))
                weight = w_d if weight is None else core.Mul(weight, w_d)
            v = tuple(int(b[d] + c[d]) for d in range(D))
            term = core.Mul(weight, core.Read(grid, (core.IConst(off + index(v, res, t)), f)))
            acc = term if acc is None else core.Add(acc, term)
        term = core.Mul(ind, acc)
        total = term if total is None else core.Add(total, term)
    return total


@lm.compile(loops=False)
def hashgrid_encode(positions, grid):
    pv, gv = positions._v, grid._v

    def element(r, n):
        f = core.IBin("%", r, core.IConst(F))
        return core.Select(core.IBin("//", r, core.IConst(F)), core.IConst(0),
                           level_value(pv.name, gv.name, n, f, 0), level_value(pv.name, gv.name, n, f, 1))

    return Tensor(build((L * F, N), element, [pv, gv]))


rng = np.random.default_rng(0)
x = rng.random((N, D)).astype(np.float32)          # points in [0, 1)^3, one per row (tcnn's CM input)
g = (rng.random((N_ENTRIES, F)) * 2 - 1).astype(np.float32)
hashgrid_encode(lm.tensor(x), lm.tensor(g))
