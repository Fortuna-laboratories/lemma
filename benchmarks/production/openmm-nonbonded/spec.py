"""OpenMM NonbondedForce, direct-space Coulomb + Lennard-Jones, NoCutoff (non-periodic), with
exclusions: forces and potential energy, single precision.

Written from the force's definition (OpenMM user guide, "NonbondedForce": Coulomb
E = ONE_4PI_EPS0 * q_i q_j / r and Lennard-Jones E = 4 eps_ij ((sigma_ij/r)^12 - (sigma_ij/r)^6)
with Lorentz-Berthelot combining sigma_ij = (sigma_i + sigma_j)/2, eps_ij = sqrt(eps_i eps_j),
summed over every pair i < j that is not an exclusion; F_i = -dE/dr_i), not from the kernel.

Inputs, named after the kernel's buffers:
- posq [N, 4]: x, y, z and the charge q (OpenMM keeps charges in posq.w when it can,
  CommonCalcNonbondedForce `usePosqCharges`).
- sigmaEpsilon [N, 2]: the per-atom parameters OpenMM's computeParameters kernel
  (common/src/kernels/nonbondedParameters.cc line 35) stores: (sigma_i / 2, 2 sqrt(eps_i)).
  So sigma_ij = se[i,0] + se[j,0] and 4 eps_ij = se[i,1] * se[j,1]; the spec is written in
  these terms (the input is what the kernel is given).
- exclusions [5 * 32] and exclusionTiles [5, 2]: OpenMM's tile-packed exclusion bit flags
  and the list of tiles that contain exclusions (integer data). Lemma has no bit operations,
  so the spec does not read them: it states the exclusion set they encode for this system
  directly (see below). They are taken as inputs only so that every kernel buffer has a name.

PRECONDITION ON INPUT CONTENTS: kernel == spec holds only when exclusions / exclusionTiles hold
exactly the values built at the bottom of this file (the chain exclusion set, tile list
(0,0) (1,0) (1,1) (2,1) (2,2)). The kernel reads both as data, and its compile-time defines
NUM_TILES_WITH_EXCLUSIONS = LAST_EXCLUSION_TILE = 5 are derived by the host from the same data
(CudaNonbondedUtilities.cpp lines 709-715, exclusionTiles.getSize()). For any other contents the
kernel computes a different function, so equality for ALL inputs is false. Proving this port
needs Lemma to state or assume concrete input values (a data precondition), which it cannot
today; this is separate from the lack of bit operations.

The system (fixed here, as the data in exclusions / exclusionTiles encodes): N = 96 atoms in a
chain, each atom excluded from itself (OpenMM always does that) and from its two chain
neighbours (a NonbondedForce exception with chargeProd = 0, epsilon = 0 for every bond i, i+1).
So the pairs interacting are i != j with |i - j| != 1.

Outputs:
- ret0 [3, N]: the kernel's forceBuffers (long long fixed point, layout [xyz][PADDED_NUM_ATOMS]):
  2^32 * F[c, i] (realToFixedPoint scales by 0x100000000 and truncates; the truncation and the
  64-bit wrap-around are not expressible: spec gap). The buffer is taken as zero before the
  kernel (OpenMM clears it at the start of each force evaluation; other forces' kernels add
  into it as well, in no fixed order).
- ret1 [1]: the total nonbonded energy. The kernel stores per-thread partial energies in
  energyBuffer[blockIdx.x*blockDim.x+threadIdx.x] (+=), which OpenMM sums later; Lemma cannot
  state "the sum of this buffer is E" for an output, so this is a spec gap (the kernel's
  energyBuffer [1024] has no counterpart of the same shape).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

N = 96                       # atoms: 3 atom blocks of TILE_SIZE = 32
ONE_4PI_EPS0 = 1.3893546e+02  # cc.doubleToString(ONE_4PI_EPS0) in single precision: "1.3893546e+02f"
FIXED = 4294967296.0         # 0x100000000, realToFixedPoint's scale


def _pair(p, s, i, j):
    """For atoms i, j (index expressions): (energy, f) with energy = Coulomb + LJ of the
    pair and f = -(dE/dr)/r, so that the force on i is f * (r_i - r_j)."""
    def x(a, c):
        return core.Read(p.name, (a, core.IConst(c)))

    def d(c):
        return core.Add(x(j, c), core.Neg(x(i, c)))

    r2 = core.Add(core.Add(core.Mul(d(0), d(0)), core.Mul(d(1), d(1))), core.Mul(d(2), d(2)))
    inv_r2 = core.Fn("recip", r2)
    inv_r = core.Fn("recip", core.Fn("sqrt", r2))
    sig = core.Add(core.Read(s.name, (i, core.IConst(0))), core.Read(s.name, (j, core.IConst(0))))
    eps4 = core.Mul(core.Read(s.name, (i, core.IConst(1))), core.Read(s.name, (j, core.IConst(1))))
    sr2 = core.Mul(core.Mul(sig, sig), inv_r2)                 # (sigma_ij / r)^2
    sr6 = core.Mul(core.Mul(sr2, sr2), sr2)                    # (sigma_ij / r)^6
    sr12 = core.Mul(sr6, sr6)
    qq = core.Mul(core.Const(ONE_4PI_EPS0), core.Mul(x(i, 3), x(j, 3)))
    coul = core.Mul(qq, inv_r)                                 # k q_i q_j / r
    e_lj = core.Mul(eps4, core.Add(sr12, core.Neg(sr6)))      # 4 eps ((s/r)^12 - (s/r)^6)
    # -dE/dr * r = 4 eps (12 (s/r)^12 - 6 (s/r)^6) + k q q / r
    f_r = core.Add(core.Mul(eps4, core.Add(core.Mul(core.Const(12.0), sr12), core.Neg(core.Mul(core.Const(6.0), sr6)))),
                   coul)
    return core.Add(coul, e_lj), core.Mul(f_r, inv_r2)


def _one(a):
    return core.IBin("+", a, core.IConst(1))


@lm.compile
def nonbonded(posq, sigmaEpsilon, exclusions, exclusionTiles):
    p, s = posq._v, sigmaEpsilon._v

    def force(c, i):
        j = fresh("j")
        J = core.IVar(j)
        _, f = _pair(p, s, i, J)
        dx = core.Add(core.Read(p.name, (i, c)), core.Neg(core.Read(p.name, (J, c))))   # r_i - r_j
        term = core.Mul(f, dx)
        # excluded: j == i, j == i + 1, j + 1 == i
        term = core.Select(i, J, core.Const(0.0),
                           core.Select(_one(i), J, core.Const(0.0),
                                       core.Select(_one(J), i, core.Const(0.0), term)))
        return core.Mul(core.Const(FIXED), core.Sum(j, N, term))

    def energy(_):
        i, j = fresh("i"), fresh("j")
        I, J = core.IVar(i), core.IVar(j)
        e, _f = _pair(p, s, I, J)
        # pairs j < i, excluding j + 1 == i
        e = core.Select(_one(J), I, core.Const(0.0), e)
        return core.Sum(i, N, core.Sum(j, I, e))

    return (Tensor(build((3, N), force, [p, s])), Tensor(build((1,), energy, [p, s])))


# The system: a chain of 96 atoms, positions on a jittered line (so no two atoms coincide),
# charges in [-0.5, 0.5], sigma in [0.2, 0.4] nm, epsilon in [0.1, 1] kJ/mol.
rng = np.random.default_rng(0)
_pos = np.zeros((N, 4), np.float32)
_pos[:, 0] = 0.15 * np.arange(N) + 0.02 * rng.random(N)
_pos[:, 1] = 0.3 * rng.random(N)
_pos[:, 2] = 0.3 * rng.random(N)
_pos[:, 3] = rng.random(N) - 0.5
_se = np.stack([0.5 * (0.2 + 0.2 * rng.random(N)), 2 * np.sqrt(0.1 + 0.9 * rng.random(N))], 1).astype(np.float32)

# Exclusion data as CudaNonbondedUtilities::initialize builds it for this system (bit flags;
# unsigned int upstream, passed as the same natural numbers).
TILE = 32
_tiles = sorted({(max(a // TILE, b // TILE), min(a // TILE, b // TILE))
                 for a in range(N) for b in (a - 1, a, a + 1) if 0 <= b < N})
_tiles.sort(key=lambda t: (t[1], t[0]))            # compareInt2: by y, then x
_flags = np.full(len(_tiles) * TILE, 0xFFFFFFFF, np.int64)
for a in range(N):
    for b in (a - 1, a, a + 1):
        if 0 <= b < N:
            x, y = a // TILE, b // TILE
            if x > y:
                _flags[_tiles.index((x, y)) * TILE + a % TILE] &= ~(1 << (b % TILE)) & 0xFFFFFFFF
            else:
                _flags[_tiles.index((y, x)) * TILE + b % TILE] &= ~(1 << (a % TILE)) & 0xFFFFFFFF

nonbonded(lm.tensor(_pos), lm.tensor(_se),
          lm.tensor(_flags.astype(np.uint32)),
          lm.tensor(np.array(_tiles, np.int32)))
