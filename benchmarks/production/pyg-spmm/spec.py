"""torch_sparse spmm (SparseTensor @ dense), reduce = "sum", with edge values.

Written from the operation's definition (torch_sparse.matmul / spmm docs and its reference
`torch.sparse.mm` / CPU kernel spmm_cpu.cpp), not from the kernel. A CSR matrix of M rows
(rowptr [M + 1], col [nnz], value [nnz]) times a dense mat [N, K]:

    out[m, k] = sum_{e in [rowptr[m], rowptr[m + 1])} value[e] * mat[col[e], k]

Inputs are named after the kernel's buffers (rowptr_data, col_data, value_data, mat_data).

Spec gaps (see NOTES.md):
- Lemma's index expressions have no subtraction and no comparison, so the sum over the
  data-dependent range [rowptr[m], rowptr[m + 1]) is written as a prefix sum up to rowptr[m + 1]
  whose terms are weighted by the indicator rowptr[m] <= e, itself written as
  sum_{t < e + 1} delta(t, rowptr[m]). This is exactly the segment sum for every rowptr: when
  rowptr[m] > rowptr[m + 1] it is 0, which is what the kernel writes for that row (its c loop
  runs zero times). No CSR monotonicity precondition is needed.
- rowptr / col are int64 upstream; Lemma's index tensors are int32 naturals, every col entry
  below N and every rowptr entry at most nnz assumed (upstream does not check them either).
- Only reduce = "sum" is specified. "mean" needs an index count turned into a real; "min"/"max"
  need arg_out (an integer output) and a data-dependent range maximum with an empty-row case.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

M = 9       # sparse rows: 32 * M = 288 threads > 256, two blocks along x
N = 8       # rows of mat (sparse columns)
K = 24      # features: one 32-column block along y (grid.y = 1), lanes 24..31 masked by leftover
NNZ = 40    # nonzeros; row 0 holds 34 of them, so its warp runs the c loop twice


@lm.compile
def spmm_sum(rowptr_data, col_data, value_data, mat_data):
    rp, c, v, x = rowptr_data._v, col_data._v, value_data._v, mat_data._v

    def element(m, k):
        e, t = fresh("e"), fresh("t")
        begin = core.IRead(rp.name, (m,))
        end = core.IRead(rp.name, (core.IBin("+", m, core.IConst(1)),))
        # indicator begin <= e, as sum_{t < e + 1} delta(t, begin)
        ind = core.Sum(t, core.IBin("+", core.IVar(e), core.IConst(1)),
                       core.delta(core.IVar(t), begin))
        term = core.Mul(core.Read(v.name, (core.IVar(e),)),
                        core.Read(x.name, (core.IRead(c.name, (core.IVar(e),)), k)))
        return core.Sum(e, end, core.Mul(ind, term))

    return Tensor(build((M, K), element, [rp, c, v, x]))


rng = np.random.default_rng(0)
# row 0: 34 nonzeros, row 3 empty, the rest 0..2 each; rowptr[-1] = NNZ.
counts = np.array([34, 1, 2, 0, 1, 0, 1, 0, 1])
rowptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
assert rowptr[-1] == NNZ
spmm_sum(lm.tensor(rowptr),
         lm.tensor(rng.integers(0, N, NNZ).astype(np.int32)),
         lm.rand(NNZ),
         lm.rand(N, K))
