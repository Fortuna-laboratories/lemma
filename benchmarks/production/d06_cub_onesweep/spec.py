"""cub::DeviceRadixSort::SortKeys on uint8 keys (ascending, keys only, all 8 bits), the onesweep path
(CCCL cub/agent/agent_radix_sort_onesweep.cuh and the histogram / exclusive-sum / init kernels it runs with).

Written from the operation's definition, not from the kernel: SortKeys writes to keys_out the keys of
keys_in in ascending order (a permutation of the input that is non-decreasing). For keys that are integers
in [0, 256) the sorted sequence is determined by the multiset of keys:

    hist[u]      = #{ i : keys_in[i] == u }                      u < 256
    below[v]     = #{ i : keys_in[i] <  v } = sum_{u < v} hist[u]
    keys_out[p]  = the number of thresholds v in 1 .. 255 with below[v] <= p
                 (the largest v with fewer than or exactly p keys below it), p < N

since the p-th smallest key (from 0) is >= v exactly when at most p keys are below v.

Integer comparison on integer-valued reals is written with step (1 where x > 0, else 0):
[a <= b] = step(b - a + 1). The key test keys_in[i] == u is an index comparison (core.Select).

Spec gaps (see NOTES.md): Lemma has no sort / comparison primitive, so the sorted sequence is stated
through counts; the uint8 keys are an index input bounded by 256 and the uint8 output is stated as a
real tensor (Lemma has no integer outputs and no 8-bit wrap-around).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

N = 10432          # num_items: two onesweep tiles of 512 * 19 = 9728 keys, the second partial (704 keys)
D = 256            # distinct uint8 key values


def _c(v):
    return core.Const(float(v))


def _step(x):
    return core.Fn("step", x)


def _sub(a, b):
    return core.add(a, core.neg(b))


def _real(i):
    """The index expression i as a real number: i terms of 1."""
    return core.Sum(fresh("n"), i, _c(1))


def _le(a, b):      # [a <= b] for integer-valued a, b
    return _step(core.add(_sub(b, a), _c(1)))


@lm.compile
def sort_keys(keys_in):
    k = keys_in._v

    # hist[u] = #{ i : keys_in[i] == u }
    def hist_el(u):
        i = fresh("i")
        return core.Sum(i, N, core.Select(core.IRead(k.name, (core.IVar(i),)), u, _c(1), _c(0)))
    hist = build((D,), hist_el, [k])

    # below[v] = sum_{u < v} hist[u]
    def below_el(v):
        u = fresh("u")
        return core.Sum(u, v, core.Read(hist.name, (core.IVar(u),)))
    below = build((D,), below_el, [hist])

    # keys_out[p] = #{ v in 1 .. 255 : below[v] <= p }
    def out_el(p):
        v = fresh("v")
        return core.Sum(v, D - 1, _le(core.Read(below.name, (core.IBin("+", core.IVar(v), core.IConst(1)),)), _real(p)))
    keys_out = build((N,), out_el, [below])

    return Tensor(keys_out)


rng = np.random.default_rng(0)
_keys = rng.integers(0, D, (N,)).astype(np.int32)
sort_keys(lm.tensor(_keys))
