"""vLLM cutlass_scaled_mm (w8a8, CUTLASS 2.x path for sm80), ScaledEpilogue (no bias):

    out = (a_scales * A) @ (b_scales * B)          then cast to fp16

Written from the operation's definition: vLLM's reference `baseline_scaled_mm` (tests/kernels/utils.py,
`torch.mm(scale_a * a.float(), scale_b * b.float()).to(out_dtype)`) and the ScaledEpilogue comment
("D = (a_scales * A) (b_scales * B), where the scales are applied elementwise with numpy-style
broadcasting"), not from the kernel.

Instantiation: A int8 [M, K] row-major, B int8 [K, N] column-major, a_scales fp32 per token [M, 1],
b_scales fp32 per channel [1, N], out fp16 [M, N]. M = 16, N = 128, K = 256.

Buffers:
- `a` [16, 256]: the int8 activations (integer values in [-128, 127], read as reals).
- `b` [128, 256]: the int8 weights. B is [K, N] column-major, so memory holds B^T: b[n, k] = B[k, n].
- `a_scales` [16, 1], `b_scales` [1, 128].
- return value `out` [16, 128].

Spec gaps (see NOTES.md): int8 operands and the int32 accumulator are read as reals (exact here: |acc| <=
256 * 128 * 128 < 2^31, so no int32 wrap), and the fp16 rounding of the output (round_to_nearest) is outside
Lemma's real model.
"""
import numpy as np

import lemma as lm

M, N, K = 16, 128, 256


@lm.compile
def scaled_mm(a, b, a_scales, b_scales):
    # (a_scales * A) @ (b_scales * B): b_scales scales column n of B, i.e. output column n.
    return lm.einsum("m k, n k -> m n", a_scales * a, b) * b_scales


rng = np.random.default_rng(0)
scaled_mm(
    lm.tensor(rng.integers(-128, 128, size=(M, K)).astype(np.float32)),
    lm.tensor(rng.integers(-128, 128, size=(N, K)).astype(np.float32)),
    lm.rand(M, 1) * 0.01,
    lm.rand(1, N) * 0.01,
)
