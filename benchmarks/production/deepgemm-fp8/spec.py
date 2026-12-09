"""DeepGEMM SM90 FP8 GEMM, 1D2D scaling (fp8_gemm_nt with recipe (1, 128, 128)):

    d[m, n] = sum_k (a[m, k] * sfa[m, k // 128]) * (b[n, k] * sfb[n // 128, k // 128])

i.e. D = dequant(A) @ dequant(B)^T, with A (M x K, fp8 e4m3) scaled per token and per 128 channels
(1 x 128 blocks, fp32 scales) and B (N x K, fp8 e4m3) scaled per 128 x 128 block (fp32 scales),
D in bf16. Written from the operation's definition (DeepGEMM tests/generators.py: A and B come from
per_token_cast_to_fp8 / per_block_cast_to_fp8 of x and y, and the reference is x @ y.T), not from the
kernel. fp8 and bf16 values are read as reals; the rounding of the bf16 output store is not modelled.

Layouts are the ones the kernel receives after the host transform
(csrc/apis/layout.hpp transform_sf_into_required_layout on SM90):
  a   [M, K]           K-major fp8
  sfa [K / 128, M]     the (1, 128) fp32 scales made MN-major and TMA-aligned (M = 64 is already a
                       multiple of 4), so element (m, kb) lives at kb * M + m
  b   [N, K]           K-major fp8
  sfb [ceil(N / 128), K / 128]  the (128, 128) fp32 scales, untouched (K-major)
"""
import lemma as lm


@lm.compile
def fp8_gemm_nt(a, sfa, b, sfb):
    M, K = a.shape
    N = b.shape[0]
    KB = K // 128
    # a[m, kb * 128 + c] and b[n, kb * 128 + c]: the K axis taken apart into its 128-channel blocks
    a3 = a.unflatten(1, (KB, 128))
    b3 = b.unflatten(1, (KB, 128))
    # N = 32 < 128, so every row n is in the first 128-row block of B: n // 128 = 0, sfb[0, kb]
    sfb0 = sfb.select(0, 0)
    # d[m, n] = sum_kb sum_c (a[m, kb, c] * sfa[kb, m]) * (b[n, kb, c] * sfb[0, kb])
    return lm.einsum('m k c, k m, n k c, k -> m n', a3, sfa, b3, sfb0)


# M = 64 (one BLOCK_M = 64 tile, one math warp group, all four of its warps store),
# N = 32 (two BLOCK_N = 16 tiles: two of the 132 persistent CTAs get work),
# K = 256 (two BLOCK_K = 128 k-blocks: two pipeline stages, two scale columns)
fp8_gemm_nt(lm.rand(64, 256), lm.rand(2, 64), lm.rand(32, 256), lm.rand(1, 2))
