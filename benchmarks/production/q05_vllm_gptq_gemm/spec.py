"""vLLM GPTQ 4-bit GEMM (torch.ops._C.gptq_gemm(a, b_q_weight, b_gptq_qzeros, b_gptq_scales,
use_exllama=True, use_v2_format=False, bit=4)), the exllama path for size_m <= 50.

Written from the operation's definition (GPTQ v1 checkpoint format, after gptq_shuffle), not
from the kernel:
    W[k, n] = (q[k, n] - (z[g, n] + 1)) * scale[g, n],     g = k // (K / groups)
    out = a @ W                                            ([M, K] @ [K, N] -> [M, N])
where
    q[k, n]  is the 4-bit weight of row k: b_q_weight[k // 8, n] holds rows 8*(k//8) .. +7,
             in the exllama "shuffled" nibble order gptq_shuffle leaves (77775555 33331111
             66664444 22220000): row j = k % 8 sits at nibble j // 2 for even j and at nibble
             4 + j // 2 for odd j (nibble p = bits 4p .. 4p + 3);
    z[g, n]  is nibble n % 8 of b_gptq_qzeros[g, n // 8] (GPTQ packs zeros along N, low nibble
             first); GPTQ v1 stores zero - 1, so the zero point is z + 1;
    scale    is b_gptq_scales[g, n].

The packed uint32 buffers are index inputs (natural numbers below 2**32). A nibble is
(w // 16**p) % 16 on indices; it is made a real as sum_{v=1..15} v * [nibble == v]
(core Select), since the calculus has no index -> real conversion.
fp16 rounding is outside Lemma's real model (spec gap, see NOTES.md).
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

M, K, N, GROUPS = 2, 256, 512, 4
GROUPSIZE = K // GROUPS


def _nibble_value(word: core.IExpr, p) -> core.Expr:
    """The real value of nibble p (an index expression) of the natural number `word`."""
    shift = core.IBin("//", word, p)
    nib = core.IBin("%", shift, core.IConst(16))
    e = core.Const(0.0)
    for v in range(1, 16):
        e = core.Add(e, core.Select(nib, core.IConst(v), core.Const(float(v)), core.Const(0.0)))
    return e




def _dequant(qw, qz, sc):
    """W[k, n] = (q[k, n] - z[g, n] - 1) * scale[g, n], g = k // GROUPSIZE."""
    vq, vz, vs = qw._v, qz._v, sc._v

    def g(k, n):
        word = core.IRead(vq.name, (core.IBin("//", k, core.IConst(8)), n))
        j = core.IBin("%", k, core.IConst(8))
        # q[k, n]: row j = k % 8 of the word, at nibble j // 2 (j even) or 4 + j // 2 (j odd).
        q = core.Const(0.0)
        for jj in range(8):
            p = jj // 2 if jj % 2 == 0 else 4 + jj // 2
            q = core.Add(q, core.Select(j, core.IConst(jj), _nibble_value(word, core.IConst(16 ** p)),
                                        core.Const(0.0)))
        grp = core.IBin("//", k, core.IConst(GROUPSIZE))
        zword = core.IRead(vz.name, (grp, core.IBin("//", n, core.IConst(8))))
        zn = core.IBin("%", n, core.IConst(8))
        z = core.Const(0.0)
        for pp in range(8):
            z = core.Add(z, core.Select(zn, core.IConst(pp), _nibble_value(zword, core.IConst(16 ** pp)),
                                        core.Const(0.0)))
        scale = core.Read(vs.name, (grp, n))
        return core.Mul(core.Add(core.Add(q, core.Neg(z)), core.Const(-1.0)), scale)

    return Tensor(build((K, N), g, [vq, vz, vs]))


@lm.compile
def gptq_gemm(a, b_q_weight, b_gptq_qzeros, b_gptq_scales):
    w = _dequant(b_q_weight, b_gptq_qzeros, b_gptq_scales)
    return a @ w


rng = np.random.default_rng(0)
gptq_gemm(
    lm.rand(M, K) * 2 - 1,
    lm.tensor(rng.integers(0, 2**32, size=(K // 8, N), dtype=np.uint64)),
    lm.tensor(rng.integers(0, 2**32, size=(GROUPS, N // 8), dtype=np.uint64)),
    lm.rand(GROUPS, N) * 0.02,
)
