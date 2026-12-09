"""torchaudio RNN-T loss, forward variables: alphas, betas and costs from the log-probability pairs.

Written from the operation's definition (Graves 2012, "Sequence Transduction with Recurrent Neural
Networks", eqs. 16-18, as torchaudio's own CPU reference implements it in
src/libtorchaudio/rnnt/cpu/cpu_kernels.h ComputeAlphaOneSequence / ComputeBetaOneSequence), not
from the warp-scan kernel. With lp[b, t, u, 0] = log p(blank | t, u) ("skip") and
lp[b, t, u, 1] = log p(y_{u+1} | t, u) ("emit"), T = max_T and U = max_U (every sequence full length):

    alpha(0, 0) = 0
    alpha(t, 0) = alpha(t-1, 0) + lp(t-1, 0, skip)
    alpha(0, u) = alpha(0, u-1) + lp(0, u-1, emit)
    alpha(t, u) = logaddexp(alpha(t-1, u) + lp(t-1, u, skip), alpha(t, u-1) + lp(t, u-1, emit))

    beta(T-1, U-1) = lp(T-1, U-1, skip)
    beta(t, U-1)   = beta(t+1, U-1) + lp(t, U-1, skip)
    beta(T-1, u)   = beta(T-1, u+1) + lp(T-1, u, emit)
    beta(t, u)     = logaddexp(beta(t+1, u) + lp(t, u, skip), beta(t, u+1) + lp(t, u, emit))

    cost[b] = -beta(0, 0)

logaddexp(x, y) = log(exp(x) + exp(y)).

Lemma's PyTorch-style surface has no scan, no logaddexp-recurrence and no reversal, so the spec is
built from Lemma's core calculus: for each column u (U = 3, unrolled in Python) a recurrence over t
(core.Scan: row 0 the base, row t + 1 from row t), the column before (alpha) or after (beta) read as
an already-defined tensor. The index calculus has no subtraction, so beta runs over r = T-1-t and
the reversal t <-> T-1-r is written as an exact one-hot sum (sum_k [k + t == T-1] * x[k]).

Returns (alphas [B, T, U], betas [B, T, U], costs [B]) = (ret0, ret1, ret2). srcLengths and
tgtLengths are the per-sequence lengths the kernel reads; the spec covers only full-length
sequences (srcLengths[b] = T, tgtLengths[b] = U - 1), see NOTES.md (spec gaps).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

B, T, U = 2, 34, 3


def _lae(x, y):
    """log(exp(x) + exp(y))"""
    return core.Fn("log", core.Add(core.Fn("exp", x), core.Fn("exp", y)))


def _rd(name, *idx):
    return core.Read(name, tuple(core.IConst(i) if isinstance(i, int) else i for i in idx))


def _plus(i, c):
    return core.IBin("+", i, core.IConst(c))


def _alpha_column(lp, prev, u):
    """A_u[t, b] = alpha(t, u) of sequence b."""
    def element(t, b):
        if u == 0:
            base = core.Const(0.0)
            step = core.Add(core.Prev((b,)), _rd(lp.name, b, t, 0, 0))
        else:
            base = core.Add(_rd(prev.name, 0, b), _rd(lp.name, b, 0, u - 1, 1))
            step = _lae(core.Add(core.Prev((b,)), _rd(lp.name, b, t, u, 0)),
                        core.Add(_rd(prev.name, _plus(t, 1), b), _rd(lp.name, b, _plus(t, 1), u - 1, 1)))
        return core.Scan(base, step)

    return build((T, B), element, [lp] + ([prev] if prev is not None else []))


def _reverse_t(lp):
    """R[b, r, u, k] = lp[b, T-1-r, u, k], as sum_j [j + r == T-1] * lp[b, j, u, k]."""
    def element(b, r, u, k):
        j = fresh("j")
        jv = core.IVar(j)
        return core.Sum(j, T, core.Select(core.IBin("+", jv, r), core.IConst(T - 1),
                                          core.Read(lp.name, (b, jv, u, k)), core.Const(0.0)))

    return build((B, T, U, 2), element, [lp])


def _beta_column(rv, nxt, u):
    """Bu[r, b] = beta(T-1-r, u) of sequence b."""
    def element(r, b):
        if u == U - 1:
            base = _rd(rv.name, b, 0, U - 1, 0)
            step = core.Add(core.Prev((b,)), _rd(rv.name, b, _plus(r, 1), U - 1, 0))
        else:
            base = core.Add(_rd(nxt.name, 0, b), _rd(rv.name, b, 0, u, 1))
            step = _lae(core.Add(core.Prev((b,)), _rd(rv.name, b, _plus(r, 1), u, 0)),
                        core.Add(_rd(nxt.name, _plus(r, 1), b), _rd(rv.name, b, _plus(r, 1), u, 1)))
        return core.Scan(base, step)

    return build((T, B), element, [rv] + ([nxt] if nxt is not None else []))


@lm.compile
def rnnt_alphas_betas_costs(logProbs, srcLengths, tgtLengths):
    lp = logProbs._v
    cols = []
    prev = None
    for u in range(U):
        prev = _alpha_column(lp, prev, u)
        cols.append(prev)

    def alpha(b, t, u):
        e = _rd(cols[U - 1].name, t, b)
        for c in reversed(range(U - 1)):
            e = core.Select(u, core.IConst(c), _rd(cols[c].name, t, b), e)
        return e

    alphas = Tensor(build((B, T, U), alpha, cols))

    rv = _reverse_t(lp)
    bcols = [None] * U
    nxt = None
    for u in reversed(range(U)):
        nxt = _beta_column(rv, nxt, u)
        bcols[u] = nxt

    def beta(b, t, u):
        def at(c):
            r = fresh("r")
            rvar = core.IVar(r)
            return core.Sum(r, T, core.Select(core.IBin("+", rvar, t), core.IConst(T - 1),
                                              core.Read(bcols[c].name, (rvar, b)), core.Const(0.0)))
        e = at(U - 1)
        for c in reversed(range(U - 1)):
            e = core.Select(u, core.IConst(c), at(c), e)
        return e

    betas = Tensor(build((B, T, U), beta, bcols))

    def cost(b):
        return core.Neg(_rd(bcols[0].name, T - 1, b))

    costs = Tensor(build((B,), cost, [bcols[0]]))
    return alphas, betas, costs


# B = 2 sequences, max_T = 34 frames (two warps along t: num_warps = (34 + 31) / 32 = 2, and the second
# warp has a live thread in both the alpha and the beta pass), max_U = 3 (2 target labels + blank start:
# two live warps along u, so the u-axis wait is exercised). Every sequence is full length.
rnnt_alphas_betas_costs(lm.rand(B, T, U, 2) - 3.0,
                        lm.tensor(np.array([T, T], dtype=np.int32)),
                        lm.tensor(np.array([U - 1, U - 1], dtype=np.int32)))
