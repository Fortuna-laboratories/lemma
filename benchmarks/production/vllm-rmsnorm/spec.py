"""vLLM rms_norm: out[t, :] = input[t, :] * rsqrt(mean(input[t, :]^2) + eps) * weight.

Written from the op's definition (vLLM's native reference, vllm/ir/ops/layernorm.py rms_norm:
`variance = x.pow(2).mean(dim=-1, keepdim=True); x = x * torch.rsqrt(variance + epsilon);
x = x.to(weight.dtype) * weight`), not from the kernel. Lemma has no rsqrt, so
rsqrt(v) is written 1 / sqrt(v).
"""
import lemma as lm


@lm.compile
def rms_norm(input, weight):
    variance = (input * input).mean(-1, keepdim=True)
    x = input * (1.0 / (variance + 1e-6).sqrt())
    return x * weight


# 2 tokens (two blocks), hidden_size = 8 (fp32: vec_size = gcd(16 / 4, 8) = 4, block = 8 / 4 = 2 threads)
rms_norm(lm.rand(2, 8), lm.rand(8))
