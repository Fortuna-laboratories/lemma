"""PyTorch softmax along the last dimension: ret[b, :] = exp(src[b, :] - max(src[b, :])) / sum(exp(src[b, :] - max(src[b, :]))).

Written from the op's definition (torch.softmax docs: exp(x_i) / sum_j exp(x_j); PyTorch's reference
decomposition torch/_refs/__init__.py `softmax`: `a_max = amax(a, dim, keepdim=True); a_exp = exp(a - a_max);
return a_exp / sum(a_exp, dim, keepdim=True)`), not from the kernel. lemma.nn.functional.softmax is that
max-shifted form.
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def softmax(src):
    return F.softmax(src, -1)


# 16 rows of 64 elements: log2_elements = 6, warp_size = 32, WARP_ITERATIONS = 2, WARP_BATCH = 2,
# 4 warps per 128-thread block -> 8 rows per block -> 2 blocks.
softmax(lm.rand(16, 64))
