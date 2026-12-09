"""Marlin FP16 x INT4 GEMM (IST-DASLab/marlin: marlin.mul(A, B, C, s, workspace)), grouped (groupsize 128)
symmetric 4-bit weights.

Written from the operation's definition, i.e. from the reference packing `marlin.Layer.pack` (marlin/
__init__.py) and the test's reference `C_ref = A @ B_ref`, not from the kernel:

    W[k, n] = (q[k, n] - 8) * scale[k // 128, n]         (symmetric int4, zero point 8)
    ret     = A @ W                                     ([M, K] @ [K, N] -> [M, N])

Layer.pack stores q (K x N, values 0..15) as follows: tile it into 16 x 16 tiles laid out row after row of
tiles, res[k // 16, (n // 16) * 256 + (k % 16) * 16 + n % 16] = q[k, n]; permute each 1024-chunk of a
row by `_perm` (res2[.., 1024 b + j] = res[.., 1024 b + perm[j]]); pack 8 consecutive entries per int32,
entry e at bits 4e .. 4e + 3. Inverting `_perm` (its construction in _get_perms, including the final
interleave [0, 2, 4, 6, 1, 3, 5, 7]) gives, for q[k, n]:
    word   B[k // 16, (n // 64) * 128 + ((n % 8) * 4 + (k % 8) // 2) * 4 + (n // 16) % 4]
    nibble (k % 2) * 4 + ((n % 16) // 8) * 2 + (k % 16) // 8
and the scales (permuted in chunks of 64 by `_scale_perm`, scale_perm[8 i + j] = i + 8 j):
    scale[g, n] = s[g, (n // 64) * 64 + (n % 8) * 8 + (n % 64) // 8].
(This inverse was checked against a NumPy transcription of Layer.pack on random weights; see NOTES.md.)

B is an index input (natural numbers below 2**32: the int32 bit patterns). A nibble is (w // 16**e) % 16
on indices, made a real as sum_{v=1..15} v * [nibble == v] (core Select): the calculus has no
index -> real conversion. fp16 rounding is outside Lemma's real model (spec gap, see NOTES.md).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

M, K, N, GROUPSIZE = 16, 256, 256, 128
GROUPS = K // GROUPSIZE


def _i(v):
    return core.IConst(v)


def _nibble_value(word: core.IExpr, e: int) -> core.Expr:
    """The real value of nibble e (bits 4e .. 4e + 3) of the natural number `word`."""
    nib = core.IBin("%", core.IBin("//", word, _i(16 ** e)), _i(16))
    out = core.Const(0.0)
    for v in range(1, 16):
        out = core.Add(out, core.Select(nib, _i(v), core.Const(float(v)), core.Const(0.0)))
    return out


def _dequant(B, s):
    vb, vs = B._v, s._v

    def w(k, n):
        D = lambda a, b: core.IBin("//", a, _i(b))
        R = lambda a, b: core.IBin("%", a, _i(b))
        P = lambda a, b: core.IBin("+", a, b)
        T = lambda a, b: core.IBin("*", a, _i(b))
        col = P(P(T(D(n, 64), 128), T(P(T(R(n, 8), 4), D(R(k, 8), 2)), 4)), R(D(n, 16), 4))
        word = core.IRead(vb.name, (D(k, 16), col))
        nib = P(P(T(R(k, 2), 4), T(D(R(n, 16), 8), 2)), D(R(k, 16), 8))
        q = core.Const(0.0)
        for e in range(8):
            q = core.Add(q, core.Select(nib, _i(e), _nibble_value(word, e), core.Const(0.0)))
        scol = P(P(T(D(n, 64), 64), T(R(n, 8), 8)), D(R(n, 64), 8))
        scale = core.Read(vs.name, (D(k, GROUPSIZE), scol))
        return core.Mul(core.Add(q, core.Const(-8.0)), scale)

    return Tensor(build((K, N), w, [vb, vs]))


@lm.compile
def marlin_gemm(A, B, s):
    return A @ _dequant(B, s)


rng = np.random.default_rng(0)
marlin_gemm(
    lm.rand(M, K) * 2 - 1,
    lm.tensor(rng.integers(0, 2**32, size=(K // 16, N * 16 // 8), dtype=np.uint64)),
    lm.rand(GROUPS, N) * 0.02,
)
