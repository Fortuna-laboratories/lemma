"""FlashAttention-2 backward (flash_attn_func's backward: no dropout, not causal): dq, dk, dv, softmax_d.

Written from the operation's definition, not from the kernel. The forward is

    S[b, h, i, j]   = softmax_scale * sum_d q[b, i, h, d] * k[b, j, h, d]
    P[b, h, i, j]   = exp(S[b, h, i, j] - lse[b, h, i])          (lse = log sum_j exp S, saved by the forward)
    out[b, i, h, d] = sum_j P[b, h, i, j] * v[b, j, h, d]

and its gradient given dout (the standard softmax-attention backward, as in the reference
`attention_ref` of tests/test_flash_attn.py differentiated by autograd, and the FlashAttention-2
paper, Algorithm 2):

    dv[b, j, h, d] = sum_i P[b, h, i, j] * dout[b, i, h, d]
    dP[b, h, i, j] = sum_d dout[b, i, h, d] * v[b, j, h, d]
    D[b, h, i]     = sum_d dout[b, i, h, d] * out[b, i, h, d]
    dS[b, h, i, j] = P[b, h, i, j] * (dP[b, h, i, j] - D[b, h, i])
    dq[b, i, h, d] = softmax_scale * sum_j dS[b, h, i, j] * k[b, j, h, d]
    dk[b, j, h, d] = softmax_scale * sum_i dS[b, h, i, j] * q[b, i, h, d]

The backward op (flash_attn_gpu.bwd / mha_bwd) takes dout, q, k, v, out, softmax_lse and the
forward's rng_state; P is recomputed from q, k and the saved lse, and D from the saved out, exactly
as written above. rng_state only seeds dropout, which is off (dropout_p = 0), so the spec ignores it.
softmax_scale defaults to head_dim ** -0.5 and reaches the kernel as an fp32
(Flash_bwd_params::scale_softmax), so the spec uses that fp32 number, 0.176776692.
Tensors are fp16 upstream (lse fp32); Lemma reads them as reals.

mha_bwd returns {dq, dk, dv, softmax_d}, where softmax_d [b, h, seqlen_q_rounded] fp32 is D above times
p_dropout = 1 - dropout_p = 1 (seqlen_q_rounded = 256 here, so no padding rows); flash_attn_interface's
_flash_attn_backward returns it too.

Returns (dq, dk, dv, softmax_d): ret0, ret1, ret2 [1, 256, 1, 32], ret3 [1, 1, 256].
"""
import lemma as lm


@lm.compile
def flash_attn_bwd(dout, q, k, v, out, softmax_lse, rng_state):
    softmax_scale = 0.176776692
    scores = lm.einsum('b i h d, b j h d -> b h i j', q, k) * softmax_scale
    p = (scores - softmax_lse.unflatten(-1, (256, 1))).exp()
    dv = lm.einsum('b h i j, b i h d -> b j h d', p, dout)
    dp = lm.einsum('b i h d, b j h d -> b h i j', dout, v)
    d = lm.einsum('b i h d, b i h d -> b h i', dout, out)
    ds = p * (dp - d.unflatten(-1, (256, 1)))
    dq = lm.einsum('b h i j, b j h d -> b i h d', ds, k) * softmax_scale
    dk = lm.einsum('b h i j, b i h d -> b j h d', ds, q) * softmax_scale
    # softmax_d: mha_bwd also returns D (times p_dropout = 1 - dropout_p = 1), laid out [b, h, seqlen_q_rounded].
    return dq, dk, dv, d


# batch 1, seqlen_q = seqlen_k = 256 (two 128-row m-blocks and two 128-key n-blocks: grid 2 for each
# of the three launches, and two iterations of the m-block loop), 1 head, head_dim 32 (the hdim32
# kernels); softmax_lse [b, h, seqlen_q] fp32; rng_state [2] (int64 upstream, unused without dropout).
flash_attn_bwd(lm.rand(1, 256, 1, 32), lm.rand(1, 256, 1, 32), lm.rand(1, 256, 1, 32),
               lm.rand(1, 256, 1, 32), lm.rand(1, 256, 1, 32), lm.rand(1, 1, 256), lm.rand(2))
