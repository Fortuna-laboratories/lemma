"""bitsandbytes 4-bit GEMV (bitsandbytes::gemv_4bit, the inference path of
bitsandbytes.functional.gemv_4bit / matmul_4bit for a single activation row), fp32 activations.

Written from the operation's definition (bitsandbytes/functional.py dequantize_4bit and the
default backend's gemv_4bit reference, bitsandbytes/backends/default/ops.py), not from the kernel:

    W = dequantize_4bit(B, absmax, code, blocksize, shape=(M, K))       # [M, K]
        the packed bytes hold W row-major, two 4-bit codes per byte, the even element in the
        high nibble: element e = r * K + c sits in byte e // 2, nibble (e even: byte >> 4,
        e odd: byte & 15), and
        W[r, c] = code[nibble(e)] * absmax[e // blocksize]
    out = A @ W.T                                                       # [1, M]

Spec gaps (see NOTES.md): Lemma has no integer bit operations, so the nibble is taken apart
with index arithmetic: byte // 16 and byte % 16 (equal to >> 4 and & 15 for 0 <= byte < 256).
The packed B is an index tensor (values in [0, 256)); the two code lookups go through two
256-entry tables built from `code` (hi[b] = code[b // 16], lo[b] = code[b % 16]), so that every
data-dependent read is a plain lookup of an index tensor's value. Rounding of the dequantized
weight to T (here float, so none) and of the fp32 accumulation is not modelled (reals).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

M = 8            # out features (shapeB[0]): two CUDA blocks of 4 warps, one row per warp
K = 64           # in features (shapeB[1])
BLOCKSIZE = 64   # quantization block size (bitsandbytes' default for 4-bit)

# get_4bit_type("nf4") in bitsandbytes/functional.py at the pinned commit (the `code` buffer).
NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]


def _tables(code):
    """hi[b] = code[b // 16], lo[b] = code[b % 16] for every byte value b < 256."""
    v = code._v
    hi = Tensor(build((256,), lambda b: core.Read(v.name, (core.IBin("//", b, core.IConst(16)),)), [v]))
    lo = Tensor(build((256,), lambda b: core.Read(v.name, (core.IBin("%", b, core.IConst(16)),)), [v]))
    return hi, lo


def _dequantize(B, absmax, hi, lo):
    """W[r, c] = code[nibble(r * K + c)] * absmax[(r * K + c) // BLOCKSIZE]."""
    vb, vm, vh, vl = B._v, absmax._v, hi._v, lo._v

    def g(r, c):
        e = core.IBin("+", core.IBin("*", r, core.IConst(K)), c)
        byte = core.IRead(vb.name, (core.IBin("//", e, core.IConst(2)), core.IConst(0)))
        scale = core.Read(vm.name, (core.IBin("//", e, core.IConst(BLOCKSIZE)),))
        # e even (c even, K even): high nibble; e odd: low nibble
        nib = core.Select(core.IBin("%", c, core.IConst(2)), core.IConst(0),
                          core.Read(vh.name, (byte,)), core.Read(vl.name, (byte,)))
        return core.Mul(nib, scale)

    return Tensor(build((M, K), g, [vb, vm, vh, vl]))


def _gemv(A, W):
    """out[0, r] = sum_c A[0, c] * W[r, c]."""
    va, vw = A._v, W._v

    def g(z, r):
        c = fresh("c")
        return core.Sum(c, K, core.Mul(core.Read(va.name, (z, core.IVar(c))),
                                       core.Read(vw.name, (r, core.IVar(c)))))

    return Tensor(build((1, M), g, [va, vw]))


@lm.compile
def gemv_4bit_fp32(A, B, absmax, datatype):
    hi, lo = _tables(datatype)
    W = _dequantize(B, absmax, hi, lo)
    return _gemv(A, W)


rng = np.random.default_rng(0)
gemv_4bit_fp32(lm.rand(1, K) * 2 - 1,
               lm.tensor(rng.integers(0, 256, size=(M * K // 2, 1)).astype(np.int32)),
               lm.rand(M * K // BLOCKSIZE),
               lm.tensor(np.array(NF4, dtype=np.float32)))
