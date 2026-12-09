"""llama.cpp quantized matrix-vector product, Q4_K weights times a q8_1-quantized activation
column (GGML_OP_MUL_MAT with src0 Q4_K, ne11 = 1, on the CUDA MMVQ path, the kernel
mul_mat_vec_q<GGML_TYPE_Q4_K, 1, false>).

Written from the formats' definitions (ggml/src/ggml-common.h block_q4_K / block_q8_1 and the
reference dequantizers in ggml/src/ggml-quants.c: dequantize_row_q4_K with get_scale_min_k4,
and q8_1's y = d * qs), not from the kernel:

    for weight row r, column k (super-block b = r * (K/256) + k // 256, kk = k % 256):
        j  = kk // 32                (sub-block, 0..7),  l = kk % 32,  p = kk // 64
        q  = qs[b, 32 p + l] & 0xF   if j is even  else  qs[b, 32 p + l] >> 4
        sc, m = get_scale_min_k4(j, scales[b]):
            j < 4:  sc = scales[j] & 63,  m = scales[j + 4] & 63
            j >= 4: sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
                    m  = (scales[j + 4] >> 4)  | ((scales[j]     >> 6) << 4)
        W[r, k] = d[b] * sc * q - dmin[b] * m
    y[k]   = y_d[k // 32] * int8(y_qs[k // 32, k % 32])
    ret[r] = sum_k W[r, k] * y[k]

The q8_1 quantization of the fp32 activation (quantize_q8_1, a separate launch with roundf and
an amax reduction) happens before this kernel and is not part of this benchmark entry: its
output (the q8_1 blocks) is this function's input.

Spec gaps (see NOTES.md):
- Lemma has no integer bit operations, no integer-to-real conversion, no structs / mixed-type
  buffers and no fp16 bit decoding. The packed bytes are index tensors (values in [0, 256)),
  `& 63`, `& 0xF`, `>> 4`, `>> 6` and `|` of disjoint bit fields are written with // and % and +
  (equal for bytes), the integer-valued quants / scales become reals through a 256-entry table
  iota[t] = t (built as sum[s:t] 1), and int8 is `b - 256 * (b // 128)`. The fp16 fields
  (d, dmin of each Q4_K block; d of each q8_1 block) are separate real inputs; the kernel reads
  all of these from two byte blobs (vx, vy) of packed structs.
- No rounding: fp16 -> fp32 conversion is exact, the int32 dp4a sums are exact for these ranges,
  and the fp32 products / sums are taken as reals.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

M = 2               # weight rows (ne01): two CUDA blocks (rows_per_cuda_block = 1)
K = 2048            # columns (ne00 = ne10): 8 Q4_K super-blocks per row, the smallest K that
                    # takes the non-small_k path with every one of the 128 threads busy
QK_K = 256
QK8_1 = 32
NB = K // QK_K      # super-blocks per row (stride_row_x)


def _iota():
    """iota[t] = t as a real, for t < 256."""
    return Tensor(build((256,), lambda t: core.Sum(fresh("s"), t, core.Const(1.0)), []))


def _I(n):
    return core.IConst(n)


def _dequantize_q4_K(x_dm, x_scales, x_qs, iota):
    vd, vs, vq, vi = x_dm._v, x_scales._v, x_qs._v, iota._v

    def g(r, k):
        b = core.IBin("+", core.IBin("*", r, _I(NB)), core.IBin("//", k, _I(QK_K)))
        kk = core.IBin("%", k, _I(QK_K))
        j = core.IBin("//", kk, _I(32))
        l = core.IBin("%", kk, _I(32))
        p = core.IBin("//", kk, _I(64))
        byte = core.IRead(vq.name, (b, core.IBin("+", core.IBin("*", _I(32), p), l)))
        lo = core.Read(vi.name, (core.IBin("%", byte, _I(16)),))     # byte & 0xF
        hi = core.Read(vi.name, (core.IBin("//", byte, _I(16)),))    # byte >> 4
        q = core.Select(core.IBin("%", j, _I(2)), _I(0), lo, hi)

        def s(idx):
            return core.IRead(vs.name, (b, idx))
        j4 = core.IBin("%", j, _I(4))                                 # j for j < 4, j - 4 for j >= 4
        sj = s(j4)                                                    # scales[j] (j < 4) / scales[j - 4] (j >= 4)
        sj4 = s(core.IBin("+", j, _I(4)))                             # scales[j + 4]
        sj8 = s(core.IBin("+", j4, _I(4)))                            # scales[j] for j >= 4
        sc_lo = core.IBin("%", sj, _I(64))
        m_lo = core.IBin("%", sj4, _I(64))
        sc_hi = core.IBin("+", core.IBin("%", sj4, _I(16)), core.IBin("*", core.IBin("//", sj, _I(64)), _I(16)))
        m_hi = core.IBin("+", core.IBin("//", sj4, _I(16)), core.IBin("*", core.IBin("//", sj8, _I(64)), _I(16)))
        first = core.IBin("//", j, _I(4))                             # 0 for j < 4
        sc = core.Select(first, _I(0), core.Read(vi.name, (sc_lo,)), core.Read(vi.name, (sc_hi,)))
        m = core.Select(first, _I(0), core.Read(vi.name, (m_lo,)), core.Read(vi.name, (m_hi,)))
        d = core.Read(vd.name, (b, _I(0)))
        dmin = core.Read(vd.name, (b, _I(1)))
        return core.add(core.mul(core.mul(d, sc), q), core.neg(core.mul(dmin, m)))

    return Tensor(build((M, K), g, [vd, vs, vq, vi]))


def _dequantize_q8_1(y_d, y_qs, iota):
    vd, vq, vi = y_d._v, y_qs._v, iota._v

    def g(k):
        blk = core.IBin("//", k, _I(QK8_1))
        byte = core.IRead(vq.name, (blk, core.IBin("%", k, _I(QK8_1))))
        # int8 of the byte: b - 256 * (b >= 128)
        val = core.add(core.Read(vi.name, (byte,)),
                       core.mul(core.Const(-256.0), core.Read(vi.name, (core.IBin("//", byte, _I(128)),))))
        return core.mul(core.Read(vd.name, (blk,)), val)

    return Tensor(build((K,), g, [vd, vq, vi]))


def _matvec(W, y):
    vw, vy = W._v, y._v

    def g(r):
        k = fresh("k")
        return core.Sum(k, K, core.mul(core.Read(vw.name, (r, core.IVar(k))), core.Read(vy.name, (core.IVar(k),))))

    return Tensor(build((M,), g, [vw, vy]))


@lm.compile
def mmvq_q4_K(x_dm, x_scales, x_qs, y_d, y_qs):
    iota = _iota()
    W = _dequantize_q4_K(x_dm, x_scales, x_qs, iota)
    y = _dequantize_q8_1(y_d, y_qs, iota)
    return _matvec(W, y)


def _bytes(rng, shape):
    a = rng.integers(0, 256, size=shape).astype(np.int32)
    a.flat[0] = 255          # the index bound is taken from the data: make it 256
    return a


rng = np.random.default_rng(0)
mmvq_q4_K(lm.rand(M * NB, 2) * 0.01,              # x_dm: (d, dmin) of each Q4_K block (fp16 in the blob)
          lm.tensor(_bytes(rng, (M * NB, 12))),   # x_scales: 12 bytes of 6-bit scales and mins
          lm.tensor(_bytes(rng, (M * NB, 128))),  # x_qs: 128 bytes of 4-bit quants
          lm.rand(K // QK8_1) * 0.01,             # y_d: d of each q8_1 block (fp16 in the blob)
          lm.tensor(_bytes(rng, (K // QK8_1, QK8_1))))  # y_qs: 32 int8 quants per q8_1 block (as bytes)
