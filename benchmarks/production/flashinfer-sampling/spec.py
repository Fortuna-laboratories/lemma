"""FlashInfer top_p_sampling_from_probs (nucleus sampling from probabilities), fp32, top_p = 0.9.

Written from the operation's definition, not from the kernel. FlashInfer's reference
(tests/utils/test_sampling.py::test_top_p_sampling, and top_p_renorm_probs) keeps token j of a
row when the mass of the tokens strictly more probable than j is below top_p:

    sorted_prob, indices = torch.sort(prob, descending=False)
    cdf  = torch.cumsum(sorted_prob, -1)
    mask = scatter(cdf > 1 - top_p)            # == (sum_{k: p_k > p_j} p_k < top_p)

and the sampled token is drawn from prob restricted to that set, renormalised.

Lemma has no random sampling with integer outputs (the op returns an int32 token id per row and a
bool `valid` flag, drawn with curand Philox), so (see NOTES.md, spec gaps) this spec states the
distribution the token is drawn from, as a real tensor [batch, vocab]:

    above[b, j] = sum_k probs[b, k] * step(probs[b, k] - probs[b, j])   # mass strictly above j
    kept[b, j]  = step(top_p - above[b, j])                              # above < top_p
    ret[b, j]   = probs[b, j] * kept[b, j] / sum_k probs[b, k] * kept[b, k]

with step(x) = 1 if x > 0 else 0. The comparison over all pairs (k, j) is the sort-free form of
the sort + cumsum reference (ties: equal probabilities are not "above" each other, as in the
kernel's strict `probs_vec[j] > pivot_0`).
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

TOP_P = 0.9


def _mass_above(p):
    """[B, D]: sum over k of p[b, k] where p[b, k] > p[b, j]."""
    v = p._v
    d = v.shape[-1]

    def g(b, j):
        k = fresh("k")
        pk = core.Read(v.name, (b, core.IVar(k)))
        pj = core.Read(v.name, (b, j))
        return core.Sum(k, d, core.Mul(pk, core.Fn("step", core.Add(pk, core.Neg(pj)))))

    return Tensor(build(v.shape, g, [v]))


@lm.compile
def top_p_sampling(probs):
    kept = (TOP_P - _mass_above(probs)).step()
    w = probs * kept
    return w / w.sum(-1, keepdim=True)


# batch 2 (two blocks), vocab 4100 = 1025 float4 vectors: two passes of the 1024-thread x 4-wide tile
# loop (the second with one live thread), gcd(16 / sizeof(float), 4100) = 4 so VEC_SIZE = 4.
_p = lm.rand(2, 4100)
top_p_sampling(_p / _p.sum(-1, keepdim=True))
