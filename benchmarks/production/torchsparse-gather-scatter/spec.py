"""torchsparse gather / scatter (conv_mode 0 fallback), for one kernel offset.

Written from torchsparse's own reference for the sparse convolution, the non-CUDA branch of
torchsparse/nn/functional/conv/func/gather_scatter.py (same commit), not from the kernel:

    in_map  = nbmaps[cur_st:cur_ed, 0]; out_map = nbmaps[cur_st:cur_ed, 1]   (transposed = False)
    cur_feat = input[in_map]                      # gather_kernel
    cur_feat = torch.mm(cur_feat, weight[k])      # torch::mm_out (cuBLAS), not in this benchmark
    output[out_map] += cur_feat                   # scatter_kernel

The CUDA path launches gather_kernel, then torch::mm_out, then scatter_kernel. The two pinned
kernels are the gather and the scatter; the matrix product between them is a cuBLAS call. So the
function takes the product's result (out_buffer) as an input and returns both halves:

    ret0[r, j] = in_feat[kmap[r, 0], j]                                   (in_buffer)
    ret1[o, j] = out_feat[o, j] + sum_r [kmap[r, 1] == o] * out_buffer[r, j]   (out_feat += ...)

ret1 is index_add / `output[out_map] += x`. Within one kernel offset torchsparse's neighbour map
names each output point at most once, so the sum has at most one term per o and equals the
kernel's non-atomic `+=`; with repeated output positions the kernel would race.

Spec gaps: kmap entries < 0 (skipped by both kernels) cannot be traced, Lemma's index tensors
hold natural numbers; the distinct-out_map precondition cannot be stated.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

N_IN = 34      # input points
N_OUT = 34     # output points (submanifold conv: same as input)
N_K = 33       # neighbour pairs of this kernel offset (n_active_feats)
C_IN = 8
C_OUT = 16


@lm.compile
def gather_scatter(in_feat, kmap, out_buffer, out_feat):
    f, m, b, o = in_feat._v, kmap._v, out_buffer._v, out_feat._v
    # in_buffer[r, j] = in_feat[in_map[r], j]
    gathered = build((N_K, C_IN),
                     lambda r, j: core.Read(f.name, (core.IRead(m.name, (r, core.IConst(0))), j)), [f, m])
    # out_feat[out_map[r], j] += out_buffer[r, j]
    k = fresh("r")

    def element(p, j):
        hit = core.Select(core.IRead(m.name, (core.IVar(k), core.IConst(1))), p,
                          core.Read(b.name, (core.IVar(k), j)), core.Const(0.0))
        return core.Add(core.Read(o.name, (p, j)), core.Sum(k, N_K, hit))

    scattered = build((N_OUT, C_OUT), element, [o, m, b])
    return Tensor(gathered), Tensor(scattered)


rng = np.random.default_rng(0)
in_map = rng.integers(0, N_IN, N_K)                 # an input point may serve several pairs
out_map = rng.permutation(N_OUT)[:N_K]              # distinct output points within one offset
gather_scatter(lm.rand(N_IN, C_IN), lm.tensor(np.stack([in_map, out_map], 1).astype(np.int32)),
               lm.rand(N_K, C_OUT), lm.rand(N_OUT, C_OUT))
