"""bitsandbytes blockwise 4-bit NF4 quantization (bitsandbytes.functional.quantize_4bit,
quant_type="nf4", blocksize=128, fp32 input).

Written from the operation's definition (QLoRA NF4, bitsandbytes/functional.py quantize_4bit and
get_4bit_type("nf4")), not from the kernel:
    A is flattened and cut into blocks of `blocksize` values.
    absmax[b] = max_k |A[b * blocksize + k]|                         (float32 [blocks])
    each value is normalised, x = A[i] / absmax[i // blocksize], and mapped to the index of the
    nearest NF4 level (the 16 sorted levels of get_4bit_type("nf4")); with the levels sorted, the
    nearest-level index is the number of midpoints between consecutive levels that x exceeds.
    Two 4-bit indices are packed per byte, the even element in the high nibble:
    out[j] = 16 * code(x[2j]) + code(x[2j + 1])                      (uint8 [(n + 1) // 2, 1])
    return out, absmax

Spec gaps (see NOTES.md): Lemma has no integer / uint8 output type and no bit operations, so
the packed byte is specified as the real 16 * hi + lo (the value the uint8 holds); the 4-bit
index is a sum of step functions (step(x - m) = 1 iff x > m) over the 15 midpoints, which is
the nearest-level rule with ties sent to the lower level; there is no abs and no max-reduction
on the surface, so |x| = relu(x) + relu(-x) and the block maximum is a core Max reduction.
A block of zeros (absmax 0) divides by zero here; upstream gives 1/0 = inf there too.
"""
import struct

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

BLOCKSIZE = 128

# get_4bit_type("nf4") in bitsandbytes/functional.py at the pinned commit.
NF4 = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def _fp32(v):
    """v rounded to float32: get_4bit_type("nf4") is a float32 tensor and the thresholds are fp32."""
    return struct.unpack("f", struct.pack("f", v))[0]


# The 15 decision thresholds: the midpoints of consecutive levels, as float32 constants.
MIDPOINTS = [_fp32((NF4[k] + NF4[k + 1]) / 2) for k in range(15)]


def _I(x):
    return core.IConst(x) if isinstance(x, int) else x


def _block_absmax(absx):
    """[blocks]: max of |A| over each block of BLOCKSIZE values."""
    v = absx._v
    blocks = v.shape[0] // BLOCKSIZE

    def g(b):
        k = fresh("k")
        base = core.IBin("*", b, core.IConst(BLOCKSIZE))
        return core.Max(k, BLOCKSIZE,
                        core.Read(v.name, (core.IBin("+", base, core.IVar(k)),)),
                        core.Read(v.name, (base,)))

    return Tensor(build((blocks,), g, [v]))


def _normalise(a, absmax):
    """[n]: A[i] / absmax[i // BLOCKSIZE]."""
    va, vm = a._v, absmax._v

    def g(i):
        return core.Mul(core.Read(va.name, (i,)),
                        core.Fn("recip", core.Read(vm.name, (core.IBin("//", i, core.IConst(BLOCKSIZE)),))))

    return Tensor(build(va.shape, g, [va, vm]))


def _nf4_index(x):
    """[n]: index of the nearest NF4 level = number of midpoints x exceeds."""
    v = x._v

    def g(i):
        e = None
        for m in MIDPOINTS:
            t = core.Fn("step", core.Add(core.Read(v.name, (i,)), core.Const(-m)))
            e = t if e is None else core.Add(e, t)
        return e

    return Tensor(build(v.shape, g, [v]))


def _pack(code):
    """[n // 2, 1]: 16 * code[2j] + code[2j + 1]."""
    v = code._v
    n = v.shape[0]

    def g(j, _):
        hi = core.Read(v.name, (core.IBin("*", j, core.IConst(2)),))
        lo = core.Read(v.name, (core.IBin("+", core.IBin("*", j, core.IConst(2)), core.IConst(1)),))
        return core.Add(core.Mul(core.Const(16.0), hi), lo)

    return Tensor(build(((n + 1) // 2, 1), g, [v]))


@lm.compile
def quantize_4bit_nf4(A):
    absA = A.relu() + (-A).relu()
    absmax = _block_absmax(absA)
    x = _normalise(A, absmax)
    code = _nf4_index(x)
    out = _pack(code)
    return out, absmax


# n = 256 fp32 values: blocksize 128 -> two quantization blocks, two CUDA blocks of 64 threads.
quantize_4bit_nf4(lm.rand(256) * 2 - 1)
