"""vLLM rotary_embedding (NeoX style), in place on query and key.

Written from the op's definition, vLLM's RotaryEmbedding.forward_static (the PyTorch-native
reference the kernel tests compare against), not from the kernel:

    cos_sin = cos_sin_cache.index_select(0, positions); cos, sin = cos_sin.chunk(2, -1)
    x = x.view(num_tokens, -1, head_size); x1, x2 = chunk(x[..., :rot_dim], 2, -1)
    o1 = x1 * cos - x2 * sin; o2 = x2 * cos + x1 * sin
    x = cat((o1, o2), -1)          (rot_dim == head_size here, so there is no pass-through tail)

The function returns (query, key) rotated: ret0 and ret1, which the kernel writes in place.
"""
import numpy as np

import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build

HEAD_SIZE = 8
ROT_DIM = 8


def cat_halves(a, b):
    """torch.cat((a, b), dim=-1) for two tensors of the same shape. Lemma has no cat, so the
    result is written by its element: a where the half index is 0, b where it is 1."""
    va, vb = a._v, b._v
    n = a.ndim

    def element(*i):
        rest = i[:n - 1] + (i[n],)
        return core.Select(i[n - 1], core.IConst(0), core.Read(va.name, rest), core.Read(vb.name, rest))

    return Tensor(build(a.shape[:-1] + (2, a.shape[-1]), element, [va, vb])).flatten(-2)


def rope(x, cos, sin):
    tokens = x.shape[0]
    x = x.unflatten(1, (x.shape[1] // HEAD_SIZE, HEAD_SIZE))       # [T, heads, head_size]
    half = ROT_DIM // 2
    x1 = x[:, :, :half]
    x2 = x[:, :, half:ROT_DIM]
    c = cos.unflatten(1, (1, half))                                 # [T, 1, rot_dim / 2]
    s = sin.unflatten(1, (1, half))
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return cat_halves(o1, o2).flatten(1)                            # [T, heads * head_size]


@lm.compile
def rotary_embedding(positions, query, key, cos_sin_cache):
    cos_sin = F.embedding(cos_sin_cache, positions)                 # [T, rot_dim]
    half = ROT_DIM // 2
    cos = cos_sin[:, :half]
    sin = cos_sin[:, half:]
    return rope(query, cos, sin), rope(key, cos, sin)


# 2 tokens (two blocks), 2 query heads and 1 kv head (GQA), head_size = rot_dim = 8,
# a cache of 4 positions.
rotary_embedding(lm.tensor(np.array([3, 1])), lm.rand(2, 16), lm.rand(2, 8), lm.rand(4, 8))
