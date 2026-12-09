"""CUTLASS GemmUniversal (kGemm mode, LinearCombination epilogue): D = alpha * (A @ B) + beta * C.

Written from the operation's definition (CUTLASS's host reference, tools/util/include/cutlass/util/
reference/host/gemm.h: `D[i, j] = alpha * sum_k A[i, k] * B[k, j] + beta * C[i, j]`; the epilogue
LinearCombination computes `alpha * accumulator + beta * source`), not from the kernel.
Instantiation: fp32 everywhere, all three matrices row-major, alpha = 1, beta = 1.
"""
import lemma as lm


@lm.compile
def gemm(A, B, C):
    alpha = 1.0
    beta = 1.0
    return alpha * (A @ B) + beta * C


# M = 256 (two 128-row threadblock tiles: grid 2), N = 128 (one 128-column tile), K = 16
# (two 8-deep main-loop iterations of the 2-stage pipeline)
gemm(lm.rand(256, 16), lm.rand(16, 128), lm.rand(256, 128))
