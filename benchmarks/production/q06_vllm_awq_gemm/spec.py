"""vLLM AWQ 4-bit GEMM, the CUDA kernel behind torch.ops._C.awq_gemm(in_feats, qweight, scales,
qzeros, split_k_iters) (csrc/quantization/awq/gemm_kernels.cu), as vLLM calls it:
split_k_iters = pack_factor = 8 (auto_awq.py, apply, for inputs of fewer than 256 rows).

Written from the operation's definition (AWQ checkpoint format; vLLM's reference unpacking is
awq_triton.py / auto_awq.py: `(w >> shifts) & 0xF` with shifts = 4 * [0, 4, 1, 5, 2, 6, 3, 7]),
not from the kernel:

    q[k, n]  = nibble AWQ_REVERSE_ORDER[n % 8] of B[k, n // 8]      (nibble p = bits 4p .. 4p + 3)
    z[g, n]  = nibble AWQ_REVERSE_ORDER[n % 8] of zeros[g, n // 8]
    W[k, n]  = (q[k, n] - z[g, n]) * scaling_factors[g, n],           g = k // G
    out      = A @ W                                                 ([M, IC] @ [IC, OC])

The CUDA kernel does not produce `out` itself: it writes split_k_iters partial products
ret[s] (out_feats of shape [split_k_iters, M, OC]) and the host then sums axis 0 with
torch::stable::sum. Split s takes the 32-wide K tiles t with t % split_k_iters == s, so

    ret[s, m, n] = sum over k with (k // 32) % 8 == s of A[m, k] * W[k, n],

which is what this spec returns (sum_s ret[s] == A @ W).

The packed int32 buffers are index inputs (natural numbers below 2**32: the kernel reads them
as uint32_t). A nibble is (w // 16**p) % 16 on indices; it is made a real as
sum_{v=1..15} v * [nibble == v] (core Select), since the calculus has no index -> real
conversion. fp16 rounding (dequantization in f16x2, the f32 mma accumulator, the final
__float2half) is outside Lemma's real model (spec gap, see NOTES.md).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, contract

M, IC, OC, G, SPLIT = 16, 512, 128, 128, 8
GROUPS = IC // G
KT = 32                                   # K tile of the kernel's loop (m16nXk32)
KB = IC // (KT * SPLIT)                   # K tiles per split
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _nibble_value(word: core.IExpr, p: int) -> core.Expr:
    """The real value of nibble p of the natural number `word`."""
    nib = core.IBin("%", core.IBin("//", word, core.IConst(16 ** p)), core.IConst(16))
    e = core.Const(0.0)
    for v in range(1, 16):
        e = core.Add(e, core.Select(nib, core.IConst(v), core.Const(float(v)), core.Const(0.0)))
    return e


def _unpack(word: core.IExpr, n: core.IExpr) -> core.Expr:
    """The 4-bit value of column n out of the word that packs columns 8 * (n // 8) .. + 7."""
    j = core.IBin("%", n, core.IConst(8))
    e = core.Const(0.0)
    for jj in range(8):
        e = core.Add(e, core.Select(j, core.IConst(jj), _nibble_value(word, AWQ_REVERSE_ORDER[jj]),
                                    core.Const(0.0)))
    return e


def _dequant(qw, qz, sc):
    """W[k, n] = (q[k, n] - z[k // G, n]) * scale[k // G, n]."""
    vq, vz, vs = qw._v, qz._v, sc._v

    def g(k, n):
        n8 = core.IBin("//", n, core.IConst(8))
        grp = core.IBin("//", k, core.IConst(G))
        q = _unpack(core.IRead(vq.name, (k, n8)), n)
        z = _unpack(core.IRead(vz.name, (grp, n8)), n)
        return core.Mul(core.Add(q, core.Neg(z)), core.Read(vs.name, (grp, n)))

    return Tensor(build((IC, OC), g, [vq, vz, vs]))


def _k(s, kb, kk):
    """K position of element kk of the kb-th tile that split s takes: tile kb * SPLIT + s."""
    return core.IBin("+", core.IBin("*", core.IBin("+", core.IBin("*", kb, core.IConst(SPLIT)), s),
                                    core.IConst(KT)), kk)


@lm.compile
def awq_gemm(A, B, scaling_factors, zeros):
    w = _dequant(B, zeros, scaling_factors)
    va, vw = A._v, w._v
    a4 = Tensor(build((SPLIT, M, KB, KT), lambda s, m, kb, kk: core.Read(va.name, (m, _k(s, kb, kk))), [va]))
    w4 = Tensor(build((SPLIT, KB, KT, OC), lambda s, kb, kk, n: core.Read(vw.name, (_k(s, kb, kk), n)), [vw]))
    return contract([a4, w4], [["s", "m", "kb", "kk"], ["s", "kb", "kk", "n"]], ["s", "m", "n"])


rng = np.random.default_rng(0)
awq_gemm(
    lm.rand(M, IC) * 2 - 1,
    lm.tensor(rng.integers(0, 2**32, size=(IC, OC // 8), dtype=np.uint64)),
    lm.rand(GROUPS, OC) * 0.02,
    lm.tensor(rng.integers(0, 2**32, size=(GROUPS, OC // 8), dtype=np.uint64)),
)
