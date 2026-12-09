"""vLLM paged attention (decode: one query token per sequence against a paged KV cache), v1.

Written from the operation's definition, not from the kernel: vLLM's reference
`ref_single_query_cached_kv_attention` (tests/kernels/attention/test_attention.py) does, per
sequence s with seq_len = seq_lens[s], for every token t < seq_len,

    block = block_tables[s, t // block_size];  offset = t % block_size
    k[t, g, :] = key_cache[block, g, :, offset, :].reshape(head_size)       (x-packed key layout)
    v[t, g, :] = value_cache[block, g, :, offset]
    out[s, h, :] = softmax(scale * q[s, h, :] @ k[:, g, :].T) @ v[:, g, :],  g = h // (num_heads / num_kv_heads)

(no ALiBi: alibi_slopes is None). One deliberate departure from torch.softmax: vLLM's op
normalises by (sum of exps + 1e-6), not by the sum of exps (attention_kernels.cuh, `inv_sum =
__fdividef(1.f, exp_sum + 1e-6f)`); over the reals these differ, so the spec states the op as vLLM
defines it, with the 1e-6 in the denominator. See NOTES.md.

seq_lens is data: the softmax and the weighted sum run over the first seq_lens[s] tokens of each
sequence, written as reductions whose number of terms is read from the index tensor (core.Sum /
core.Max with an IRead size), as lemma.nn.functional.sum_upto does for one row.

Shapes (fp32, block_size 8, head_size 32, x = 16 / sizeof(float) = 4):
  q [2, 2, 32] (num_seqs 2, num_heads 2), num_kv_heads 1 (GQA group of 2),
  key_cache [7, 1, 8, 8, 4], value_cache [7, 1, 32, 8], block_tables [2, 5], seq_lens [2] = [37, 13].
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

NUM_SEQS = 2
NUM_HEADS = 2
NUM_KV_HEADS = 1
HEAD_SIZE = 32
BLOCK_SIZE = 8
X = 4                       # 16 bytes / sizeof(float): vLLM's key-cache packing for fp32
NUM_BLOCKS = 7
MAX_BLOCKS_PER_SEQ = 5
MAX_TOKENS = MAX_BLOCKS_PER_SEQ * BLOCK_SIZE
GROUP = NUM_HEADS // NUM_KV_HEADS
SCALE = HEAD_SIZE ** -0.5


def I(v):
    return core.IConst(v)


def div(a, b):
    return core.IBin("//", a, I(b))


def mod(a, b):
    return core.IBin("%", a, I(b))


@lm.compile
def paged_attention_v1(q, key_cache, value_cache, block_tables, seq_lens):
    kc, vc, bt, sl, qv = key_cache._v, value_cache._v, block_tables._v, seq_lens._v, q._v

    # The keys and values of sequence s at token position t (every t < MAX_TOKENS: positions past
    # seq_lens[s] are never summed below), gathered through the block table.
    def key(s, g, t, d):
        block = core.IRead(bt.name, (s, div(t, BLOCK_SIZE)))
        return core.Read(kc.name, (block, g, div(d, X), mod(t, BLOCK_SIZE), mod(d, X)))

    def value(s, g, t, d):
        block = core.IRead(bt.name, (s, div(t, BLOCK_SIZE)))
        return core.Read(vc.name, (block, g, d, mod(t, BLOCK_SIZE)))

    keys = build((NUM_SEQS, NUM_KV_HEADS, MAX_TOKENS, HEAD_SIZE), key, [kc, bt])
    vals = build((NUM_SEQS, NUM_KV_HEADS, MAX_TOKENS, HEAD_SIZE), value, [vc, bt])

    # scores[s, h, t] = scale * q[s, h, :] . k[s, h // GROUP, t, :]
    def score(s, h, t):
        d = "d_qk"
        return core.Mul(core.Const(SCALE),
                        core.Sum(d, HEAD_SIZE, core.Mul(core.Read(qv.name, (s, h, core.IVar(d))),
                                                        core.Read(keys.name, (s, div(h, GROUP), t, core.IVar(d))))))

    scores = build((NUM_SEQS, NUM_HEADS, MAX_TOKENS), score, [qv, keys])

    def n_tokens(s):
        return core.IRead(sl.name, (s,))

    # m[s, h] = max of scores[s, h, t] over t < seq_lens[s] (from token 0, which the max then
    # meets again: max is idempotent)
    m = build((NUM_SEQS, NUM_HEADS),
              lambda s, h: core.Max("t_max", n_tokens(s), core.Read(scores.name, (s, h, core.IVar("t_max"))),
                                    core.Read(scores.name, (s, h, I(0)))), [scores, sl], stop_gradient=True)

    e = build((NUM_SEQS, NUM_HEADS, MAX_TOKENS),
              lambda s, h, t: core.Fn("exp", core.Add(core.Read(scores.name, (s, h, t)),
                                                      core.Neg(core.Read(m.name, (s, h))))), [scores, m])

    # den[s, h] = sum of exps over t < seq_lens[s], plus vLLM's 1e-6
    den = build((NUM_SEQS, NUM_HEADS),
                lambda s, h: core.Add(core.Sum("t_sum", n_tokens(s), core.Read(e.name, (s, h, core.IVar("t_sum")))),
                                      core.Const(1e-6)), [e, sl])

    # ret[s, h, d] = sum over t < seq_lens[s] of (e / den) * v
    def out(s, h, d):
        t = core.IVar("t_out")
        p = core.Mul(core.Read(e.name, (s, h, t)), core.Fn("recip", core.Read(den.name, (s, h))))
        return core.Sum("t_out", n_tokens(s), core.Mul(p, core.Read(vals.name, (s, div(h, GROUP), t, d))))

    return Tensor(build((NUM_SEQS, NUM_HEADS, HEAD_SIZE), out, [e, den, vals, sl]))


# 2 sequences of 37 and 13 tokens (5 and 2 cache blocks of 8; both end in a partial block; with the
# kernel's 4 warps, warp 0 of sequence 0 takes two blocks), 7 physical cache blocks, scattered:
# sequence 0 uses blocks 3, 0, 6, 5, 1 and sequence 1 blocks 4, 2 (its three unused block-table
# entries are 0, never read for tokens: only blocks < ceil(13 / 8) are).
paged_attention_v1(lm.rand(NUM_SEQS, NUM_HEADS, HEAD_SIZE),
                   lm.rand(NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X),
                   lm.rand(NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
                   lm.tensor(np.array([[3, 0, 6, 5, 1], [4, 2, 0, 0, 0]])),
                   lm.tensor(np.array([37, 13])))
