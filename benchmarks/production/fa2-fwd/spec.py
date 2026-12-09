"""FlashAttention-2 forward (flash_attn_func, no dropout, not causal): out and softmax_lse.

Written from the operation's definition, not from the kernel. flash_attn_func(q, k, v) with
dropout_p = 0, causal = False, window (-1, -1), no softcap, no ALiBi returns

    S[b, h, i, j]   = softmax_scale * sum_d q[b, i, h, d] * k[b, j, h, d]
    out[b, i, h, d] = sum_j softmax_j(S[b, h, i, :])[j] * v[b, j, h, d]
    lse[b, h, i]    = log sum_j exp(S[b, h, i, j])

(the reference `attention_ref` in tests/test_flash_attn.py: einsum("bthd,bshd->bhts") * scale,
softmax over s, einsum("bhts,bshd->bthd"); lse is the log-sum-exp of the same scores).
softmax_scale defaults to head_dim ** -0.5 in Python and reaches the kernel as an fp32
(Flash_fwd_params::scale_softmax), so the spec uses that fp32 number, 0.176776692.
Inputs are fp16 upstream; Lemma reads them as reals.

The function returns (out, softmax_lse): ret0 [1, 256, 1, 32] and ret1 [1, 1, 256].
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def flash_attn_fwd(q, k, v):
    softmax_scale = 0.176776692
    scores = lm.einsum('b i h d, b j h d -> b h i j', q, k) * softmax_scale
    out = lm.einsum('b h i j, b j h d -> b i h d', F.softmax(scores, -1), v)
    lse = scores.exp().sum(-1).log()
    return out, lse


# batch 1, seqlen_q 256 (two 128-row blocks: grid 2), seqlen_k 256 (two 128-key blocks: the
# masking iteration and one plain iteration), 1 head, head_dim 32 (the hdim32 kernel)
flash_attn_fwd(lm.rand(1, 256, 1, 32), lm.rand(1, 256, 1, 32), lm.rand(1, 256, 1, 32))
