"""TensorRT-LLM weight-only batched GEMV (weight_only::kernel), FP16 activations, INT8 weights,
per-channel scales (KernelType::FP16Int8PerChannel, groupsize 0, no act_scale / zeros / bias).

Written from the operation's definition (the weight-only quantized matmul that the CUTLASS
fpA_intB GEMM computes and that cpp/tests/unit_tests/kernels/weightOnly/weightOnlyKernelTest.cpp
checks this kernel against), not from the kernel:

    W[n, k]  = int8(weight[n, k]) * scales[n]          dequantize: per output channel scale
    out      = alpha * (act @ W.T)                       [m, n]

The weight is the [k, n] int8 matrix in column-major memory, i.e. memory holds weight[n, k]
row-major (n rows of k bytes), the layout the SM100 dispatch (ColumnMajor) reads. `scales` is the
[1, n] fp16 row of per-channel scales. alpha = 1 (the value the plugin / unit test pass; the
kernel's `alpha * val` with alpha = 1 is kept in the spec).

Spec gaps (see NOTES.md): Lemma has no int8 tensors and no integer-to-real conversion, so the int8
weights are given as a real tensor holding the integers -128..127 (the kernel's buffer is uint8_t
bytes reinterpreted as signed int8 by CUTLASS's NumericArrayConverter). The fp16 rounding of the
dequantized weight, of every __hfma2 and of the stored output is outside Lemma's real model.
"""
import numpy as np

import lemma as lm

M, N, K = 2, 16, 2048
ALPHA = 1.0


@lm.compile
def weight_only_gemv(act, weight, scales):
    w = lm.einsum("n k, n -> n k", weight, scales)          # dequantized weight, per-channel scale
    return ALPHA * lm.einsum("m k, n k -> m n", act, w)     # [m, n]


rng = np.random.default_rng(0)
weight_only_gemv(
    lm.rand(M, K) * 2 - 1,
    lm.tensor(rng.integers(-128, 128, size=(N, K)).astype(np.float32)),
    lm.rand(N) * 2 - 1,
)
