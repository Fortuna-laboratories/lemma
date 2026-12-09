"""SageAttention2 QK-int8 / PV-fp8 attention (sm89), the fused kernel with V-scale fusion.

Written from the operation's definition, not from the kernel. sageattn_qk_int8_pv_fp8_cuda(q, k, v,
tensor_layout="HND", is_causal=False, qk_quant_gran="per_warp", pv_accum_dtype="fp32", smooth_k=False,
smooth_v=False, return_lse=False) quantizes its fp16 inputs in separate kernels and then calls the fused
kernel this entry covers (qk_int8_sv_f8_accum_f32_fuse_v_scale_attn). The spec takes the fused kernel's
inputs, i.e. the quantized tensors and their scales, and is the attention of their dequantized values:

    Qd[b, h, i, c] = query[b, h, i, c] * query_scale[b, h, i // 32]      (per-warp: 32 rows of a 128-row block)
    Kd[b, h, j, c] = key[b, h, j, c]   * key_scale[b, h, j // 64]        (per-warp K = per 64-key block)
    S[b, h, i, j]  = sm_scale * sum_c Qd[b, h, i, c] * Kd[b, h, j, c]    (sm_scale = head_dim ** -0.5)
    Vd[b, h, j, c] = V[b, h, j, c]                                       (see below)
    out[b, h, i, c] = value_scale[b, h, c] * sum_j softmax_j(S[b, h, i, :])[j] * Vd[b, h, j, c]

`value` is the fp8 tensor per_channel_fp8 (sageattention/quant.py) produces: V transposed to
[b, h, head_dim, kv_len padded to 64] and, inside every group of 16 keys, permuted by
[0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15] (stored position p holds key perm[p]), and divided by
value_scale per channel. Writing p = 16 g + 4 a + 2 e + c, the key stored at p is 16 g + 8 e + 2 a + c,
so the spec undoes the permutation with unflatten / rearrange:
    Vd[b, h, c, 16 g + 8 e + 2 a + c'] = value[b, h, c, 16 g + 4 a + 2 e + c'].
int8 / fp8 inputs and the fp16 output are read as reals (Lemma has no narrow types). The kernel's
quantization of P to fp8 e4m3 (with the 2^8.807 = 448 offset that maps P into the fp8 range) is a
rounding step the spec does not model: over the reals the offset cancels in the normalization.

Shapes (HND layout): batch 1, 1 head (num_kv_groups 1), qo_len 256 (two 128-row CTAs), kv_len 192
(three 64-key iterations: the main loop runs once, then the second-last and last iterations),
head_dim 64 (the smallest DISPATCH_HEAD_DIM value).
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def sageattn_qk_int8_pv_fp8(query, key, value, query_scale, key_scale, value_scale):
    sm_scale = 0.125                                           # 64 ** -0.5, passed as fp32
    qw = query.unflatten(2, (8, 32))                           # [b, h, warp-block w, row r, c]
    kw = key.unflatten(2, (3, 64))                             # [b, h, key-block u, key s, c]
    s = lm.einsum('b h w r c, b h u s c, b h w, b h u -> b h w r u s', qw, kw, query_scale, key_scale)
    s = lm.rearrange(s, 'b h w r u s -> b h (w r) (u s)') * sm_scale
    p = F.softmax(s, -1)
    vp = value.unflatten(3, (12, 4, 2, 2))                     # [b, h, c, g, a, e, c']
    vd = lm.rearrange(vp, 'b h c g a e x -> b h c (g e a x)')  # key order: 16 g + 8 e + 2 a + c'
    out = lm.einsum('b h i j, b h c j, b h c -> b h i c', p, vd, value_scale)
    return out


sageattn_qk_int8_pv_fp8(lm.rand(1, 1, 256, 64), lm.rand(1, 1, 192, 64), lm.rand(1, 1, 64, 192),
                        lm.rand(1, 1, 8), lm.rand(1, 1, 3), lm.rand(1, 1, 64))
