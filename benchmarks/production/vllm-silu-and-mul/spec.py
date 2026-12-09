"""vLLM silu_and_mul: out[..., i] = silu(input[..., i]) * input[..., d + i], input [..., 2*d].

Written from the op's definition (vLLM's SiluAndMul.forward_native:
`d = x.shape[-1] // 2; return F.silu(x[..., :d]) * x[..., d:]`), not from the kernel.
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def silu_and_mul(input):
    d = input.shape[-1] // 2
    return F.silu(input[:, :d]) * input[:, d:]


# 2 tokens (two blocks), d = 8 (fp32 vec path: d % 4 == 0, block = d / 4 = 2 threads)
silu_and_mul(lm.rand(2, 16))
