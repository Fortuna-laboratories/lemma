"""torch.Tensor.index_add(dim=1, index, source, alpha) on CUDA, fp32, int32 index.

Written from the PyTorch documentation of index_add_ (not from the kernel):

    self[:, index[i]] += alpha * source[:, i]          (dim == 1)

so, for every element of the result,

    ret[r, c] = self[r, c] + sum_i [index[i] == c] * (alpha * source[r, i])

Repeated entries of `index` accumulate (the CUDA kernel uses atomicAdd for that).
PyTorch's functional `torch.index_add(self, 1, index, source, alpha=alpha)` returns this
tensor; `index_add_` writes it into self's own storage.

Lemma has no index_add / scatter_add op on its PyTorch-style surface, so the function builds
the tensor from core nodes: an index tensor read (`IRead`) compared with the output column
(`Select`), under a sum over the index positions.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

M = 129     # rows of self / source (the slice size: every element outside dim 1)
N = 4       # self.size(1), the indexed dimension
K = 5       # index.numel() == source.size(1)
ALPHA = 0.5


@lm.compile
def index_add(self, index, source):
    s, ix, src = self._v, index._v, source._v
    k = fresh("i")

    def element(r, c):
        term = core.Select(core.IRead(ix.name, (core.IVar(k),)), c,
                           core.Mul(core.Const(ALPHA), core.Read(src.name, (r, core.IVar(k)))),
                           core.Const(0.0))
        return core.Add(core.Read(s.name, (r, c)), core.Sum(k, K, term))

    return Tensor(build((M, N), element, [s, ix, src]))


idx = np.array([2, 0, 2, 3, 0], dtype=np.int32)    # repeated entries; column 1 never indexed
index_add(lm.rand(M, N), lm.tensor(idx), lm.rand(M, K))
