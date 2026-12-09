"""PyTorch embedding_bag forward, mode='sum', 1-D input with offsets, no per_sample_weights,
padding_idx=None, include_last_offset=False.

Written from the op's definition (torch.nn.functional.embedding_bag docs and the CPU reference
in aten/src/ATen/native/EmbeddingBag.cpp), not from the kernel. With 1-D `input` and `offsets`
of B bags, bag b holds the indices input[offsets[b] : offsets[b + 1]] (the last bag runs to the
end of input), and

    output[b, f] = sum_{k in bag b} weight[input[k], f]

The first offset is taken as 0, as the CUDA kernel forces it (offsets[0] must be 0 anyway).

Spec gaps (see NOTES.md):
- Lemma's index expressions have no subtraction and no comparison, so a sum over the
  data-dependent range [offsets[b], offsets[b + 1]) is written as the difference of two prefix
  sums with data-dependent lengths, sum_{k < end} - sum_{k < begin}: equal over the reals.
- The op's other results, offset2bag and bag_size (index tensors the CUDA kernel also writes),
  are integer outputs, which Lemma cannot specify; only `output` is specified.
- mode='mean' would need an index count turned into a real (division by the bag size, guarded
  by bag_size != 0); padding_idx >= 0 would need an index comparison. Neither is expressible.
"""
import numpy as np

import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build, fresh

NUM_ROWS = 10      # weight rows (num_embeddings)
FEATURES = 40      # embedding_dim: two chunks of blockDim.x = 32, the second one partial
NUM_INDICES = 10
NUM_BAGS = 5      # 5 bags x 2 chunks = 10 chunks > blockDim.y = 8: blocks 0 and 1 both work


@lm.compile
def embedding_bag(input, offsets, weight):
    # rows[k, f] = weight[input[k], f]: every index's embedding, then each bag's rows are summed
    rows = F.embedding(weight, input)
    o, e = offsets._v, rows._v

    def prefix(length, f):
        """sum_{k < length} rows[k, f]"""
        k = fresh("k")
        return core.Sum(k, length, core.Read(e.name, (core.IVar(k), f)))

    def bag(r, f):
        end = core.IRead(o.name, (core.IConst(r + 1),)) if r < NUM_BAGS - 1 else core.IConst(NUM_INDICES)
        s = prefix(end, f)
        if r > 0:
            s = core.Add(s, core.Neg(prefix(core.IRead(o.name, (core.IConst(r),)), f)))
        return s

    def element(b, f):
        e = bag(NUM_BAGS - 1, f)
        for r in reversed(range(NUM_BAGS - 1)):
            e = core.Select(b, core.IConst(r), bag(r, f), e)
        return e

    return Tensor(build((NUM_BAGS, FEATURES), element, [o, e]))


# bags {3, 7}, {0, 3, 9}, {1, 5}, {2}, {8, 4}: offsets [0, 2, 5, 7, 8]; index 3 is in two bags.
embedding_bag(lm.tensor(np.array([3, 7, 0, 3, 9, 1, 5, 2, 8, 4], dtype=np.int32)),
              lm.tensor(np.array([0, 2, 5, 7, 8], dtype=np.int32)),
              lm.rand(NUM_ROWS, FEATURES))
