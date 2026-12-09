"""torch_scatter scatter_sum (reduce = "sum"), dim = 0, with an `out` tensor given.

Written from the operation's definition (torch_scatter docs / its CPU reference, and
torch.Tensor.scatter_add_), not from the kernel. With index broadcast along the feature axis
(torch_scatter's broadcast(): a 1-D index of length E is expanded to src's shape [E, K]):

    out[index[e], k] += src[e, k]            for every e < E, k < K

so the returned tensor is

    ret[n, k] = out[n, k] + sum_e [index[e] == n] * src[e, k]

The inputs are named after the kernel's buffers (src_data, out_data); index is the index tensor
the kernel reads through its TensorInfo index_info.

Spec gaps: Lemma has no scatter / index_add primitive, so the sum is built from core nodes
(core.Sum over a core.Select on an index read). The index tensor is int64 upstream; Lemma's
index tensors are int32 naturals, every entry below N assumed (upstream does not check it).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

E = 40   # number of source rows (edges); E * K = 320 > 256: two blocks
K = 8    # features
N = 12   # out rows (nodes), dim_size


@lm.compile
def scatter_sum(src_data, index, out_data):
    s, i, o = src_data._v, index._v, out_data._v
    e = fresh("e")

    def element(n, k):
        hit = core.Select(core.IRead(i.name, (core.IVar(e),)), n,
                          core.Read(s.name, (core.IVar(e), k)), core.Const(0.0))
        return core.Add(core.Read(o.name, (n, k)), core.Sum(e, E, hit))

    return Tensor(build((N, K), element, [o, i, s]))


rng = np.random.default_rng(0)
scatter_sum(lm.rand(E, K), lm.tensor(rng.integers(0, N, E).astype(np.int32)), lm.rand(N, K))
