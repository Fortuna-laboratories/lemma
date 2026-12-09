"""PyTorch layer norm, forward (aten::native_layer_norm over the last dimension, affine):

    mean[i] = mean(X[i, :])
    rstd[i] = 1 / sqrt(var(X[i, :]) + eps)                (biased variance, correction 0)
    Y[i, j] = (X[i, j] - mean[i]) * rstd[i] * gamma[j] + beta[j]

Written from the op's definition (torch.nn.functional.layer_norm docs: "The variance is
calculated via the biased estimator"; PyTorch's reference decomposition
torch/_decomp/decompositions.py `native_layer_norm` / `normalize`:
`biased_var, mean = torch.var_mean(input, dim=reduction_dims, unbiased=False, keepdim=True);
rstd = torch.rsqrt(biased_var + eps); out = (input - mean) * rstd; out = out * weight + bias`),
not from the kernel. Lemma has no rsqrt, so rsqrt(v) is written 1 / sqrt(v).

Returns (Y, mean, rstd) = ret0 [M, N], ret1 [M], ret2 [M], the three outputs of
aten::native_layer_norm (mean and rstd are [M, 1] upstream; the same M floats in memory).
"""
import lemma as lm

EPS = 1e-5


@lm.compile
def layer_norm(X, gamma, beta):
    mean = X.mean(-1, keepdim=True)                     # [M, 1]
    d = X - mean
    var = (d * d).mean(-1, keepdim=True)                # biased (correction = 0)
    rstd = 1.0 / (var + EPS).sqrt()                     # [M, 1]
    Y = d * rstd * gamma + beta
    return Y, mean.flatten(), rstd.flatten()


# M = 2 rows (two blocks), N = 260: N % vec_size(4) == 0 (vectorized path), N / 4 = 65 vectors >
# 2 * 32, so launch_vectorized_layer_norm_kernel keeps threads_y = num_threads() / 32 = 4 warps
# (the blockDim.y > 1 cross-warp tree with two levels, dynamic shared memory 4 * 3 / 2 * 4 = 24 B).
layer_norm(lm.rand(2, 260), lm.rand(260), lm.rand(260))
