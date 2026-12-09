"""vLLM topk_softmax (MoE router), softmax scoring, top-2 of 8 experts, renormalize=True, no bias.

Written from the op's definition, vLLM's reference in tests/kernels/moe/test_fused_topk.py
(torch_topk): `scores = torch.softmax(gating_output.float(), dim=-1)`,
`topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)`,
`topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)`; not from the kernel.

Lemma has no topk / sort / argmax and no integer outputs, so (see NOTES.md, spec gaps):
- only topk_weights is specified; topk_ids and token_expert_indices (int32 outputs) are not;
- the two values torch.topk returns for k = 2 are written from their definitions:
    first  = max_e scores[e]
    second = max over pairs e > f of min(scores[e], scores[f])
  (the second largest element counted with multiplicity, which is what torch.topk returns
  as its second value, ties included), with min(a, b) = -max(-a, -b).
These are written with Lemma's core calculus (Max reductions with a bound that depends on
the outer index), since the surface has no max reduction.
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


@lm.compile
def topk_softmax(input):
    scores = F.softmax(input, -1)
    topk_weights = _stack2(_top1(scores), _top2(scores))
    return topk_weights / topk_weights.sum(-1, keepdim=True)


# 65 tokens (two blocks of 4 warps x 16 rows), 8 experts (Mixtral), top-2
topk_softmax(lm.rand(65, 8))
