"""vLLM moe_align_block_size (csrc/moe/moe_align_sum_kernels.cu, two-kernel path), int32 topk_ids,
no expert_map, no scatter_idx, pad_sorted_ids = False.

Written from the operation's definition: vLLM's golden reference torch_moe_align_block_size in
tests/kernels/moe/test_moe_align_block_size.py and the docstring of
vllm/model_executor/layers/fused_moe/moe_align_block_size.py, not from the kernel. With the
flattened routes i < N (N = topk_ids.numel()), expert e < E and block size BS:

    cnt[e]   = #{ i : topk_ids[i] == e }
    pad[e]   = ceil(cnt[e] / BS) * BS
    off[e]   = sum_{e' < e} pad[e']                          (exclusive prefix sum)
    num_tokens_post_pad[0] = sum_e pad[e]
    expert_ids[m]          = the e with off[e] <= m * BS < off[e] + pad[e], or -1 past the total
    sorted_token_ids[p]    = i     where p = off[topk_ids[i]] + rank(i), rank(i) = #{ j < i : same expert }
                           = N     for every padding slot

(the golden's `torch.sort(..., stable=True)` order within each expert).

Lemma's outputs are real tensors and the calculus has no integer division / floor / ceil and
no integer comparison except index equality (core.Select). Every quantity above is an integer
and bounded at these shapes, so the integer operations are written exactly with `step`
(1 where x > 0, else 0) on integer-valued reals:
    ceil(c / BS) * BS  = BS * sum_{k < ceil(N / BS)} step(c - k * BS)     (0 <= c <= N)
    [a <= b]           = step(b - a + 1),     [a < b] = step(b - a)
    [a == b]           = step(a - b + 1) * step(b - a + 1)
Spec gaps (see NOTES.md): the kernel orders the routes of one expert by atomicAdd arrival, so
sorted_token_ids is only determined up to a permutation inside each expert's segment (vLLM's
own test compares the sorted contents per expert). Lemma cannot state "equal up to a
permutation within segments"; this spec states the stable order of the golden reference, which
the kernel does not guarantee. Integer outputs are stated as reals.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

T, K = 4, 2          # tokens, top-k
E = 65               # num_experts > 64: the two-kernel (non small-batch) path
BS = 16              # block_size
N = T * K            # topk_ids.numel() = 8 < 1024
# max_num_tokens_padded as moe_align_block_size.py computes it (numel < num_experts branch)
P = min(N + E * (BS - 1), N * BS)          # 128
M = (P + BS - 1) // BS                     # max_num_m_blocks = 8
KC = (N + BS - 1) // BS                    # ceil(N / BS): terms of the ceil-to-block sum


def _c(v):
    return core.Const(float(v))


def _step(x):
    """1 where x > 0, else 0."""
    return core.Fn("step", x)


def _sub(a, b):
    return core.add(a, core.neg(b))


def _real(i):
    """The index expression i as a real number: i terms of 1."""
    return core.Sum(fresh("n"), i, _c(1))


def _le(a, b):      # [a <= b] for integer-valued a, b
    return _step(core.add(_sub(b, a), _c(1)))


def _lt(a, b):      # [a < b] for integer-valued a, b
    return _step(_sub(b, a))


def _eq(a, b):      # [a == b] for integer-valued a, b
    return core.mul(_le(a, b), _le(b, a))


@lm.compile
def moe_align_block_size(topk_ids):
    ids = topk_ids._v

    def route(i):
        # expert of flattened route i (topk_ids is [T, K], row-major, contiguous)
        return core.IRead(ids.name, (core.IBin("//", i, core.IConst(K)), core.IBin("%", i, core.IConst(K))))

    # cnt[e] = #{ i : topk_ids[i] == e }
    def cnt_el(e):
        i = fresh("i")
        return core.Sum(i, N, core.Select(route(core.IVar(i)), e, _c(1), _c(0)))
    cnt = build((E,), cnt_el, [ids])

    # pad[e] = ceil(cnt[e] / BS) * BS  =  BS * sum_{k < KC} [cnt[e] > k * BS]
    def pad_el(e):
        c = core.Read(cnt.name, (e,))
        terms = _step(c)
        for k in range(1, KC):
            terms = core.add(terms, _step(_sub(c, _c(k * BS))))
        return core.mul(_c(BS), terms)
    pad = build((E,), pad_el, [cnt])

    # off[e] = sum_{e' < e} pad[e']   (exclusive prefix sum)
    def off_el(e):
        j = fresh("j")
        return core.Sum(j, e, core.Read(pad.name, (core.IVar(j),)))
    off = build((E,), off_el, [pad])

    # num_tokens_post_pad[0] = sum_e pad[e]
    def total_el(_):
        j = fresh("j")
        return core.Sum(j, E, core.Read(pad.name, (core.IVar(j),)))
    total = build((1,), total_el, [pad])

    # expert_ids[m] = e where off[e] <= m * BS < off[e] + pad[e]; -1 where m * BS >= total
    def eid_el(m):
        e = fresh("e")
        mbs = core.mul(_c(BS), _real(m))
        o = core.Read(off.name, (core.IVar(e),))
        hit = core.mul(_le(o, mbs), _lt(mbs, core.add(o, core.Read(pad.name, (core.IVar(e),)))))
        owner = core.Sum(e, E, core.mul(_real(core.IVar(e)), hit))
        past = _le(core.Read(total.name, (core.IConst(0),)), mbs)
        return _sub(owner, past)
    expert_ids = build((M,), eid_el, [off, pad, total])

    # position of route i: off[expert] + rank among the earlier routes of the same expert (stable order)
    def pos_el(i):
        j = fresh("j")
        rank = core.Sum(j, i, core.Select(route(core.IVar(j)), route(i), _c(1), _c(0)))
        return core.add(core.Read(off.name, (route(i),)), rank)
    pos = build((N,), pos_el, [off, ids])

    # sorted_token_ids[p] = i where pos[i] == p, N for padding slots
    def sorted_el(p):
        i, i2 = fresh("i"), fresh("i")
        pr = _real(p)
        filled = core.Sum(i, N, core.mul(_real(core.IVar(i)), _eq(core.Read(pos.name, (core.IVar(i),)), pr)))
        used = core.Sum(i2, N, _eq(core.Read(pos.name, (core.IVar(i2),)), pr))
        return core.add(filled, core.mul(_c(N), _sub(_c(1), used)))
    sorted_token_ids = build((P,), sorted_el, [pos])

    return Tensor(sorted_token_ids), Tensor(expert_ids), Tensor(total)


# 4 tokens, top-2 routes over 65 experts (int32 topk_ids in [0, 65))
rng = np.random.default_rng(0)
_ids = rng.integers(0, E, (T, K)).astype(np.int32)
_ids[1, 0] = _ids[0, 1]          # two routes share an expert, so a segment holds more than one route
outs = moe_align_block_size(lm.tensor(_ids))
