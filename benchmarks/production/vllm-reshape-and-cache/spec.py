"""vLLM reshape_and_cache: write each token's key and value into the paged KV cache, in place.

Written from the op's definition, the reference loop of vLLM's tests/kernels/attention/test_cache.py
(test_reshape_and_cache), not from the kernel:

    reshaped_key = key.reshape(num_tokens, num_heads, head_size // x, x)
    block_idx = slot_mapping // block_size;  block_offset = slot_mapping % block_size
    for i in range(num_tokens):
        key_cache[block_idx[i], :, :, block_offset[i], :] = reshaped_key[i]
        value_cache[block_idx[i], :, :, block_offset[i]] = value[i]

key_cache is [num_blocks, num_heads, head_size // x, block_size, x] and value_cache
[num_blocks, num_heads, head_size, block_size]. A slot is block * block_size + offset, so the
element of the cache at (block, offset), slot s = block * block_size + offset, takes token i's value exactly where
block * block_size + offset == slot_mapping[i]; a later token wins, as in the reference loop
(slots are distinct in vLLM, so the order never matters). Elements no token's slot names keep
the cache's old value. The function returns (key_cache, value_cache) updated: ret0 and ret1,
which the kernel writes in place.

k_scale and v_scale are arguments of the op; with kv_cache_dtype "auto" (no fp8) they are not
used, and the spec does not read them.

Spec gaps: padded tokens (slot_mapping[i] == -1, which the kernel skips) cannot be traced,
since Lemma's index tensors hold natural numbers; there is no scatter / index_put, so the
writes are spelled with core.Select below.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

NUM_TOKENS = 2
NUM_HEADS = 2
HEAD_SIZE = 8
X = 4            # 16 bytes / sizeof(float): vLLM's key-cache packing for fp32
BLOCK_SIZE = 2
NUM_BLOCKS = 2


def scatter_tokens(cache, slot_mapping, rows, row_index):
    """cache with token i's row written at slot slot_mapping[i]. The cache is read as slots first:
    by_slot[s, ...] is the cache at block s // BLOCK_SIZE, offset s % BLOCK_SIZE (axes 0 and 3),
    or token i's row where s == slot_mapping[i]; row_index maps (token, (s, *rest)) to the index
    of the token's element in rows. The result is by_slot laid back out as the cache:
    out[b, h, j, o, ...] = by_slot[b * BLOCK_SIZE + o, h, j, ...]."""
    c, s, r = cache._v, slot_mapping._v, rows._v
    nb, bs = cache.shape[0], cache.shape[3]
    rest = cache.shape[1:3] + cache.shape[4:]

    def slot_element(*i):
        sl, (h, j), tail = i[0], i[1:3], i[3:]
        old = (core.IBin("//", sl, core.IConst(BLOCK_SIZE)), h, j,
               core.IBin("%", sl, core.IConst(BLOCK_SIZE)), *tail)
        e = core.Read(c.name, old)
        for t in range(NUM_TOKENS):          # later tokens outermost: the last write wins
            e = core.Select(sl, core.IRead(s.name, (core.IConst(t),)),
                            core.Read(r.name, row_index(core.IConst(t), i)), e)
        return e

    by_slot = build((nb * bs,) + rest, slot_element, [c, s, r])

    def element(*i):
        sl = core.IBin("+", core.IBin("*", i[0], core.IConst(BLOCK_SIZE)), i[3])
        return core.Read(by_slot.name, (sl, i[1], i[2], *i[4:]))

    return Tensor(build(cache.shape, element, [by_slot]))


@lm.compile
def reshape_and_cache(key, value, key_cache, value_cache, slot_mapping):
    # key_cache[b, h, hb, o, xx] = key[t, h, hb * X + xx]   (by slot: [s, h, hb, xx])
    k = scatter_tokens(key_cache, slot_mapping, key,
                       lambda t, i: (t, i[1], core.IBin("+", core.IBin("*", i[2], core.IConst(X)), i[3])))
    # value_cache[b, h, d, o] = value[t, h, d]              (by slot: [s, h, d])
    v = scatter_tokens(value_cache, slot_mapping, value, lambda t, i: (t, i[1], i[2]))
    return k, v


# 2 tokens (two blocks), 2 heads, head_size 8 = 2 chunks of x = 4, block_size 2, 2 cache blocks
# (4 slots); token 0 goes to slot 3 (block 1, offset 1), token 1 to slot 0 (block 0, offset 0).
reshape_and_cache(lm.rand(NUM_TOKENS, NUM_HEADS, HEAD_SIZE), lm.rand(NUM_TOKENS, NUM_HEADS, HEAD_SIZE),
                  lm.rand(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X),
                  lm.rand(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE),
                  lm.tensor(np.array([3, 0])))
