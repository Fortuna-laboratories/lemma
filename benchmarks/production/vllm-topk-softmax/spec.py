"""vLLM topk_softmax (MoE router), softmax scoring, top-2 of 8 experts, renormalize=True, no bias.

Written from the op's definition, vLLM's reference in tests/kernels/moe/test_fused_topk.py
(torch_topk): `scores = torch.softmax(gating_output.float(), dim=-1)`,
`topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)`,
`topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)`; not from the kernel.

Outputs (the three buffers the op writes, in the order topk_softmax takes them):
- ret0 [N, 2] topk_weights: the two largest scores, renormalized by their sum.
- ret1 [N, 2] topk_ids: their expert positions, as reals (the buffer is int32).
- ret2 [N, 2] token_expert_indices: k_idx * N + row (data-independent), as reals (int32 buffer).

Lemma has no top-k / sort / argmax primitive and no max reduction on the surface, so these are
written from their definitions in the core calculus (`build`, `core.Max`, `core.Sum`, `step`):
    first value  = max_e p[e]
    second value = max over pairs e > f of min(p[e], p[f])   (min(a, b) = -max(-a, -b))
(the second largest element counted with multiplicity, ties included). Positions use the rank of
each expert under (value descending, index ascending), i.e. ties go to the lower expert index:
    rank[e] = sum_f step(p[f] - p[e]) + sum_{f < e} [p[f] == p[e]],
    [p[f] == p[e]] = 1 - step(p[f] - p[e]) - step(p[e] - p[f]),
    id_0 = sum_e e * [rank[e] == 0] = sum_e e * (1 - step(rank[e])),
    id_1 = sum_e e * [rank[e] == 1] = sum_e e * (step(rank[e]) - step(rank[e] - 1)).
rank is integer-valued over the reals (a sum of 0/1 steps), so these indicators are exact.
torch.topk does not fix an order among ties; the lower-index rule is the convention vLLM's kernel
uses (and the one a stable sort gives), so it is what is stated here.
An index value e or k * N + n is written as a real by `sum[j: e] 1`.
"""
import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build, fresh


def _top1(p):
    """[N, 1]: max over the last axis."""
    v = p._v
    e = v.shape[-1]

    def g(n, _):
        k = fresh("k")
        return core.Max(k, e, core.Read(v.name, (n, core.IVar(k))), core.Read(v.name, (n, core.IConst(0))))

    return Tensor(build((v.shape[0], 1), g, [v]))


def _min(a, b):
    # min(a, b) = -max(-a, -b): a one-term max reduction with -a as its initial value.
    return core.Neg(core.Max(fresh("k"), 1, core.Neg(b), core.Neg(a)))


def _top2(p):
    """[N, 1]: the second largest element of each row (with multiplicity):
    max over i in 1..E-1 and j in 0..i-1 of min(p[i], p[j])."""
    v = p._v
    e = v.shape[-1]

    def x(n, i):
        return core.Read(v.name, (n, i))

    def g(n, _):
        i, j = fresh("i"), fresh("j")
        row = core.IBin("+", core.IVar(i), core.IConst(1))          # the larger index, 1 .. E-1
        # max over j in 0 .. row-1 of min(p[row], p[j]): init j = 0, then j + 1 for j < row - 1 = i
        inner = core.Max(j, core.IVar(i),
                         _min(x(n, row), x(n, core.IBin("+", core.IVar(j), core.IConst(1)))),
                         _min(x(n, row), x(n, core.IConst(0))))
        # row 1 (i = 0) is min(p[1], p[0]); the reduction over i runs over every row
        first = _min(x(n, core.IConst(1)), x(n, core.IConst(0)))
        return core.Max(i, e - 1, inner, first)

    return Tensor(build((v.shape[0], 1), g, [v]))


def _stack2(a, b):
    """[N, 2] from two [N, 1] tensors: column 0 is a, column 1 is b."""
    va, vb = a._v, b._v
    return Tensor(build((va.shape[0], 2),
                        lambda n, c: core.Select(c, core.IConst(0), core.Read(va.name, (n, core.IConst(0))),
                                                 core.Read(vb.name, (n, core.IConst(0)))),
                        [va, vb]))


def _step(x):
    return core.Fn("step", x)


def _count(size):
    """The index expression `size` as a real: sum[j: size] 1."""
    return core.Sum(fresh("c"), size, core.Const(1.0))


def _rank(p):
    """[N, E]: how many experts come before e in (value descending, index ascending) order."""
    v = p._v
    e = v.shape[-1]

    def g(n, i):
        f, h = fresh("f"), fresh("h")
        pi = core.Read(v.name, (n, i))
        greater = core.Sum(f, e, _step(core.Add(core.Read(v.name, (n, core.IVar(f))), core.Neg(pi))))
        ph = core.Read(v.name, (n, core.IVar(h)))
        equal = core.Add(core.Const(1.0), core.Neg(core.Add(_step(core.Add(ph, core.Neg(pi))),
                                                             _step(core.Add(pi, core.Neg(ph))))))
        return core.Add(greater, core.Sum(h, i, equal))

    return Tensor(build(v.shape, g, [v]))


def _topk_ids(rank):
    """[N, 2]: column c is the expert whose rank is c (sum_e e * [rank[e] == c])."""
    r = rank._v
    e = r.shape[-1]

    def g(n, c):
        i = fresh("e")
        x = core.Read(r.name, (n, core.IVar(i)))
        is0 = core.Add(core.Const(1.0), core.Neg(_step(x)))
        is1 = core.Add(_step(x), core.Neg(_step(core.Add(x, core.Const(-1.0)))))
        return core.Sum(i, e, core.Mul(_count(core.IVar(i)), core.Select(c, core.IConst(0), is0, is1)))

    return Tensor(build((r.shape[0], 2), g, [r]))


def _token_expert_indices(n_rows):
    """[N, 2]: k * N + n."""
    return Tensor(build((n_rows, 2),
                        lambda n, c: _count(core.IBin("+", core.IBin("*", c, core.IConst(n_rows)), n)), []))


@lm.compile
def topk_softmax(input):
    scores = F.softmax(input, -1)
    topk_weights = _stack2(_top1(scores), _top2(scores))
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    topk_ids = _topk_ids(_rank(scores))
    return topk_weights, topk_ids, _token_expert_indices(input.shape[0])


# 65 tokens (two blocks of 4 warps x 16 rows), 8 experts (Mixtral), top-2
topk_softmax(lm.rand(65, 8))
