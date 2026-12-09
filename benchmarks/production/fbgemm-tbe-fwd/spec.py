"""FBGEMM table-batched embedding bags (TBE) forward, pooling_mode = SUM, unweighted, no cache.

Written from the operation's definition (FBGEMM's SplitTableBatchedEmbeddingBagsCodegen forward;
its reference is one torch.nn.EmbeddingBag(mode='sum') per table, outputs concatenated along
the feature axis), not from the kernel:

    T tables; table t has E_t rows of D_t features, stored row-major in one flat buffer
    `dev_weights` starting at weights_offsets[t]. `offsets` has T * B + 1 entries; bag (t, b)
    holds indices[offsets[t * B + b] : offsets[t * B + b + 1]], row numbers into table t.

    ret[b, D_offsets[t] + d] = sum_{k in bag (t, b)} dev_weights[weights_offsets[t] + indices[k] * D_t + d]

The table layout (E_t, D_t, hence weights_offsets and D_offsets) is the module's static
configuration (embedding_specs); it is written into the spec as constants. Bags are runtime
data (indices, offsets), as in torch-embeddingbag.

Spec gaps (see NOTES.md):
- Lemma's index expressions have no subtraction or comparison, so the data-dependent range
  [offsets[bt], offsets[bt + 1]) is a difference of two prefix sums with data-dependent lengths:
  sum_{k < offsets[bt + 1]} - sum_{k < offsets[bt]}, equal over the reals.
- The kernel takes the layout metadata as int tensors (weights_offsets, D_offsets,
  weights_placements) and the unused cache/UVM buffers (uvm_weights, lxu_cache_weights,
  lxu_cache_locations, lxu_cache_conflict_misses) and the FixedDivisor(B) struct; the spec
  cannot bind constant-valued int buffers, so these are not spec inputs.
- MEAN pooling would need 1 / L with L a data-dependent count turned into a real; fp16/fp8 rows
  would need rounding. Neither is expressible.
"""
import numpy as np

import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build, fresh

T = 2                      # tables
B = 2                      # batch size
E = [4, 4]                 # rows per table
DS = [8, 4]                # embedding dim per table (multiples of 4, max_D = 8 <= 32)
W_OFF = [0, 32]            # weights_offsets: sum of E_t * D_t before t
D_OFF = [0, 8, 12]         # D_offsets: column of table t in the output
TOTAL_D = D_OFF[-1]
NUM_INDICES = 14


@lm.compile
def tbe_forward(dev_weights, indices, offsets):
    w, ind, o = dev_weights._v, indices._v, offsets._v

    # table t is dev_weights[W_OFF[t] : W_OFF[t] + E_t * D_t] viewed as [E_t, D_t];
    # rows[t][k, d] = table t's row indices[k], feature d: every index looked up in table t
    def table(t):
        return Tensor(build((E[t], DS[t]),
                            lambda r, d: core.Read(w.name, (core.iadd(core.IConst(W_OFF[t]),
                                                                      core.iadd(core.imul(r, core.IConst(DS[t])), d)),)),
                            [w]))

    def lookup(t):
        return F.embedding(table(t), indices)._v

    rows = [lookup(t) for t in range(T)]

    def prefix(length, t, d):
        """sum_{k < length} rows[t][k, d]"""
        k = fresh("k")
        return core.Sum(k, length, core.Read(rows[t].name, (core.IVar(k), core.IConst(d))))

    def bag(t, b, d):
        bt = t * B + b
        end = prefix(core.IRead(o.name, (core.IConst(bt + 1),)), t, d)
        start = prefix(core.IRead(o.name, (core.IConst(bt),)), t, d)
        return core.Add(end, core.Neg(start))

    def column(b, c):
        """Output column c of row b (b a constant): the table and feature c falls in."""
        t = max(i for i in range(T) if D_OFF[i] <= c)
        return bag(t, b, c - D_OFF[t])

    def element(bv, cv):
        def over_c(b):
            e = column(b, TOTAL_D - 1)
            for c in reversed(range(TOTAL_D - 1)):
                e = core.Select(cv, core.IConst(c), column(b, c), e)
            return e
        e = over_c(B - 1)
        for b in reversed(range(B - 1)):
            e = core.Select(bv, core.IConst(b), over_c(b), e)
        return e

    return Tensor(build((B, TOTAL_D), element, [*rows, o]))


# bags, table-major (b_t = t * B + b):
#   (t0, b0): rows {1, 3}                       L = 2
#   (t0, b1): rows {0, 2, 3, 1, 0, 2, 2, 3, 1}  L = 9 > kThreadGroupSize = 8: two l_start chunks
#   (t1, b0): {}                                L = 0, an empty bag
#   (t1, b1): rows {3, 0, 3}                    L = 3
tbe_forward(lm.rand(W_OFF[-1] + E[-1] * DS[-1]),
            lm.tensor(np.array([1, 3, 0, 2, 3, 1, 0, 2, 2, 3, 1, 3, 0, 3], dtype=np.int32)),
            lm.tensor(np.array([0, 2, 11, 11, 14], dtype=np.int32)))
