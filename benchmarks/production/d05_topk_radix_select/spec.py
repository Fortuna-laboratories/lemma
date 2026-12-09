"""torch.topk(x, k, dim=-1, largest=True, sorted=False) on CUDA, fp32: the single-block
radix-select kernel sbtopk::gatherTopK (aten/src/ATen/native/cuda/TensorTopK.cu).

Written from the operation's definition, not from the kernel. torch.topk returns the k largest
elements of each row and their indices. With sorted=False PyTorch documents no order; the CUDA
path's order (stated in TensorTopK.cu's own comments: "Results therefore land in ascending
input-index order") is: first every element strictly greater than the k-th largest value, in
ascending index order, then as many elements equal to the k-th largest value as are needed, the
first ones in index order. Ties for the k-th value are therefore broken by index, as in the
stable descending order.

With step(x) = 1 if x > 0 else 0 and, per row r, n < N, p < K:

    eq(a, b)    = 1 - step(a - b) - step(b - a)                  (real equality)
    rank[i]     = #{ j : x[j] > x[i] } + #{ j < i : x[j] == x[i] }   (position in the stable
                                                                    descending order, 0 .. N-1)
    kth         = x[i*] with rank[i*] == K - 1                    (the k-th largest value)
    chosen[i]   = [rank[i] < K]                                   (the top-k set)
    above[i]    = [x[i] > kth]
    pos[i]      = above[i] * #{ j < i : above[j] }
                  + eq(x[i], kth) * (#{ j : above[j] } + #{ j < i : x[j] == kth })
    values[p]   = sum_i chosen[i] * [pos[i] == p] * x[i]
    indices[p]  = sum_i chosen[i] * [pos[i] == p] * i

Integer comparisons on integer-valued reals are written with step, as in other entries:
[a < b] = step(b - a), [a == b] = step(a - b + 1) * step(b - a + 1).

Spec gaps (see NOTES.md): Lemma has no topk / sort / comparison / argmax primitive, so the
selection is written as O(N^2) step-function counts; the int64 `indices` output is stated as
a real tensor; the kernel orders floats by their radix key (TopKTypeConfig<float>::convert),
which puts +0 above -0 and orders NaNs, while the reals have neither.
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

R = 2      # slices (rows): two blocks
N = 40     # slice size: block = round_up(40, 32) = 64 threads, two warps, the second partly in range
K = 4      # k


def _c(v):
    return core.Const(float(v))


def _sub(a, b):
    return core.add(a, core.neg(b))


def _step(e):
    return core.Fn("step", e)


def _eqf(a, b):           # [a == b] for reals
    return _sub(_sub(_c(1), _step(_sub(a, b))), _step(_sub(b, a)))


def _eqi(a, b):           # [a == b] for integer-valued reals
    return core.mul(_step(core.add(_sub(a, b), _c(1))), _step(core.add(_sub(b, a), _c(1))))


def _lti(a, b):           # [a < b] for integer-valued reals
    return _step(_sub(b, a))


def _real(i):             # the index i as a real: a sum of i ones
    return core.Sum(fresh("n"), i, _c(1))


@lm.compile
def topk(x):
    v = x._v

    def xr(r, i):
        return core.Read(v.name, (r, i))

    def rank_el(r, i):
        j, m = fresh("j"), fresh("m")
        greater = core.Sum(j, N, _step(_sub(xr(r, core.IVar(j)), xr(r, i))))
        equal_before = core.Sum(m, i, _eqf(xr(r, core.IVar(m)), xr(r, i)))
        return core.add(greater, equal_before)
    rank = build((R, N), rank_el, [v])

    def rk(r, i):
        return core.Read(rank.name, (r, i))

    def kth_el(r, _):
        i = fresh("i")
        return core.Sum(i, N, core.mul(_eqi(rk(r, core.IVar(i)), _c(K - 1)), xr(r, core.IVar(i))))
    kth = build((R, 1), kth_el, [v, rank])

    def kv(r):
        return core.Read(kth.name, (r, core.IConst(0)))

    def above_el(r, i):
        return _step(_sub(xr(r, i), kv(r)))
    above = build((R, N), above_el, [v, kth])

    def ab(r, i):
        return core.Read(above.name, (r, i))

    def pos_el(r, i):
        j, m, q = fresh("j"), fresh("m"), fresh("q")
        above_before = core.Sum(j, i, ab(r, core.IVar(j)))
        above_all = core.Sum(m, N, ab(r, core.IVar(m)))
        equal_before = core.Sum(q, i, _eqf(xr(r, core.IVar(q)), kv(r)))
        return core.add(core.mul(ab(r, i), above_before), core.mul(_eqf(xr(r, i), kv(r)), core.add(above_all, equal_before)))
    pos = build((R, N), pos_el, [v, kth, above])

    def picked(r, i, p):
        return core.mul(_lti(rk(r, i), _c(K)), _eqi(core.Read(pos.name, (r, i)), p))

    def values_el(r, p):
        i = fresh("i")
        return core.Sum(i, N, core.mul(picked(r, core.IVar(i), _real(p)), xr(r, core.IVar(i))))

    def indices_el(r, p):
        i = fresh("i")
        return core.Sum(i, N, core.mul(picked(r, core.IVar(i), _real(p)), _real(core.IVar(i))))

    values = build((R, K), values_el, [v, rank, pos])
    indices = build((R, K), indices_el, [v, rank, pos])
    return Tensor(values), Tensor(indices)


topk(lm.rand(R, N))
