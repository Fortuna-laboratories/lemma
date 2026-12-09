"""PyTorch group norm, forward statistics: for every sample n and group g,

    mean[n, g] = mean(X[n, g*D:(g+1)*D, :, :])
    rstd[n, g] = 1 / sqrt(var(X[n, g*D:(g+1)*D, :, :]) + eps)     (biased variance, correction 0)

Written from the op's definition (torch.nn.functional.group_norm docs: "The mean and
standard-deviation are calculated separately over each group ... using the biased estimator";
PyTorch's reference decomposition torch/_decomp/decompositions.py `native_group_norm`:
`input_reshaped = input.view(N, group, -1); var, mean = torch.var_mean(input_reshaped, dim=2,
correction=0); rstd = torch.rsqrt(var + eps)`), not from the kernel. These are the second and
third outputs of aten::native_group_norm, which the ported kernel (RowwiseMomentsContiguousCUDAKernel)
writes. Lemma has no rsqrt, so rsqrt(v) is written 1 / sqrt(v).

The function returns (mean, rstd): ret0 and ret1, each [N, G].
"""
import lemma as lm

GROUPS = 2
EPS = 1e-5


@lm.compile
def group_norm_moments(X):
    n, c = X.shape[0], X.shape[1]
    x = X.unflatten(1, (GROUPS, c // GROUPS)).flatten(2)        # [N, G, D * H * W]
    mean = x.mean(-1)                                            # [N, G]
    d = x - mean.unflatten(1, (GROUPS, 1))
    var = (d * d).mean(-1)                                       # biased (correction = 0)
    rstd = 1.0 / (var + EPS).sqrt()
    return mean, rstd


# N = 2, C = 4, H = W = 4, group = 2: D = 2, D * HxW = 32 (a multiple of kVecSize = 4, so the
# vectorized instantiation), num_threads = 32 (D * HxW < 512), grid N * G = 4 blocks.
group_norm_moments(lm.rand(2, 4, 4, 4))
