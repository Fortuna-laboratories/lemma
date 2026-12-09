"""llama.cpp q8_1 quantization of an fp32 activation row (the src1 side of the quantized mat-vec).

Written from the op's definition, ggml's reference quantize_row_q8_1_ref (ggml/src/ggml-quants.c),
not from the kernel. Per block of QK8_1 = 32 consecutive values:
    amax  = max_j |x[j]|
    d     = amax / ((1 << 7) - 1)
    id    = d ? 1/d : 0
    qs[j] = roundf(x[j] * id)                 # int8
    s     = d * sum_j qs[j]
    y.ds  = (d, s)                            # stored as half2

Spec gaps (see NOTES.md): Lemma has no round-to-nearest (roundf), no int8 output type and no
fp16 output rounding, so qs is specified as the real x / d (the value before roundf) and s as
d * sum_j (x[j] / d); no `d ? 1/d : 0` select on a real condition, so an all-zero block
(d = 0) divides by zero here where the kernel gives qs = 0, ds = (0, 0); no struct output, so
the block_q8_1 blob (half2 ds, int8 qs[32]) is given as three tensors y_d, y_s, y_qs. No abs
and no max reduction on the surface: |x| = relu(x) + relu(-x), and the block max is a core Max
reduction (initial value |x[b, 0]|).
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh


def _row_max(p):
    """[N]: max over the last axis of a [N, K] tensor."""
    v = p._v
    n = v.shape[-1]

    def g(b):
        k = fresh("k")
        return core.Max(k, n, core.Read(v.name, (b, core.IVar(k))), core.Read(v.name, (b, core.IConst(0))))

    return Tensor(build((v.shape[0],), g, [v]))


QK8_1 = 32


@lm.compile
def quantize_q8_1(x_ptr):
    x = x_ptr.flatten().unflatten(0, (x_ptr.shape[0] * x_ptr.shape[1] // QK8_1, QK8_1))  # [blocks, 32]
    absx = x.relu() + (-x).relu()
    amax = _row_max(absx)                     # [blocks]
    d = amax / 127                            # (1 << 7) - 1
    q = x / d.unflatten(0, (d.shape[0], 1))   # roundf(x * id), before rounding
    s = d * q.sum(-1)
    return d, s, q


# src1 of one token (ne11 = 1) with ne10 = 512 columns: ne10 is a multiple of MATRIX_ROW_PADDING (512),
# so ne0 = ne10_padded = ne00 = 512, two CUDA blocks of 256 threads, 16 q8_1 blocks.
quantize_q8_1(lm.rand(1, 512))
