"""PyTorch cumsum along the last dimension: ret[r, j] = x[r, 0] + x[r, 1] + ... + x[r, j].

Written from the op's definition (torch.cumsum docs: "y_i = x_1 + x_2 + x_3 + ... + x_i", the
cumulative sum of the elements of input in the dimension dim), not from the kernel's Sklansky scan.

Lemma's PyTorch-style surface has no cumsum (nor any prefix/scan op that returns one tensor), so
the spec builds the tensor from Lemma's own core calculus: element [r, j] is a sum whose length
j + 1 is set by the output index, the same `sum[k:j + 1]` form `lemma.nn.functional.sum_upto` and
the loop reader produce. See NOTES.md (spec gaps).
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh


def _cumsum_last(x: Tensor) -> Tensor:
    """out[..., j] = sum over k < j + 1 of x[..., k]."""
    x._real("cumsum")
    v = x._v

    def element(*i):
        k = fresh("k")
        count = core.IBin("+", i[-1], core.IConst(1))
        return core.Sum(k, count, core.Read(v.name, (*i[:-1], core.IVar(k))))

    return Tensor(build(x.shape, element, [v]))


@lm.compile
def cumsum(x):
    return _cumsum_last(x)


# x [33, 33], dim = -1 (the innermost-dim kernel): num_rows = 33, row_size = 33 gives
# log_num_threads_x = 4, block dim3(16, 32), so 2 blocks (the second with one live row) and
# 2 column tiles of 32 per row (the second with one live column), carrying block_total.
cumsum(lm.rand(33, 33))
