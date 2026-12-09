"""PyTorch layer norm, backward (aten::native_layer_norm_backward over the last dimension,
affine, all three gradients requested: output_mask = [True, True, True]).

Inputs are those of native_layer_norm_backward: the upstream gradient dY [M, N], the forward
input X [M, N], the saved statistics mean [M] and rstd [M] (as saved by the forward; [M, 1]
upstream, the same M floats), and the weight gamma [N]. With

    x_hat[i, j] = (X[i, j] - mean[i]) * rstd[i]
    g[i, j]     = dY[i, j] * gamma[j]

the gradients are

    dX[i, j]  = rstd[i] / N * (N * g[i, j] - sum_k g[i, k] - x_hat[i, j] * sum_k g[i, k] * x_hat[i, k])
    dgamma[j] = sum_i dY[i, j] * x_hat[i, j]
    dbeta[j]  = sum_i dY[i, j]

Written from PyTorch's reference decomposition torch/_decomp/decompositions.py
`native_layer_norm_backward` (x_hat = (input - mean) * rstd; grad_x_hat = grad_out * weight;
a = grad_x_hat * N; b = sum(grad_x_hat, inner_dims, True); c1 = x_hat * grad_x_hat;
c2 = sum(c1, inner_dims, True); c3 = x_hat * c2; inner = a - b - c3;
d_input = (rstd / N) * inner; d_weight = sum(grad_out * x_hat, outer_dims);
d_bias = sum(grad_out, outer_dims)), not from the kernel. mean and rstd are free inputs here, as
they are to the backward op.

Returns (dX, dgamma, dbeta) = ret0 [M, N], ret1 [N], ret2 [N].
"""
import lemma as lm

M, N = 9, 132


@lm.compile
def layer_norm_backward(dY, X, mean, rstd, gamma):
    mean2 = mean.unflatten(0, (M, 1))                    # [M, 1]
    rstd2 = rstd.unflatten(0, (M, 1))                    # [M, 1]
    x_hat = (X - mean2) * rstd2                          # [M, N]
    grad_x_hat = dY * gamma                              # [M, N]
    a = grad_x_hat * N
    b = grad_x_hat.sum(-1, keepdim=True)                 # [M, 1]
    c1 = x_hat * grad_x_hat
    c2 = c1.sum(-1, keepdim=True)                        # [M, 1]
    c3 = x_hat * c2
    inner = a - b - c3
    d_input = (rstd2 / N) * inner                        # [M, N]
    d_weight = (dY * x_hat).sum(0)                       # [N]
    d_bias = dY.sum(0)                                   # [N]
    return d_input, d_weight, d_bias


# M = 9 rows, N = 132 (see NOTES.md): N % vec_size(4) == 0 selects layer_norm_grad_input_kernel_vectorized
# with threads_per_row = min(round_up(ceil(132 / 4), 32), 128) = 64 (two warps, so BlockReduceSum's
# cross-warp step runs; lanes 33..63 add zeros); M < 64 selects GammaBetaBackwardCUDAKernelTemplate
# <block_dim_x 32, block_dim_y 1, rows_per_block_y 8, skip_block_reduction>, and 132 % 32 != 0 and
# 9 % 8 != 0 make aligned_grid false, so both N-checked and unchecked column blocks and both
# M-checked and unchecked row tiles run.
layer_norm_backward(lm.rand(M, N), lm.rand(M, N), lm.rand(M), lm.rand(M), lm.rand(N))
