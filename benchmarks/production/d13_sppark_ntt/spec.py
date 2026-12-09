"""sppark NTT::Base(..., order = RN, direction = forward, type = standard) on Baby Bear at
lg_domain_size = 7: the forward number-theoretic transform of a 128-element vector whose
coefficients are given in bit-reversed order, result in natural order. One launch of
_CT_NTT<1> (sppark ntt/kernels/ct_mixed_radix_narrow.cu).

Written from the definition of the NTT, not from the kernel. Over the field F_p
(p = 15 * 2^27 + 1), with omega a primitive 128-th root of unity and a the coefficient vector,

    ret[k] = sum_j a[j] * omega^(j*k),        k, j < 128,
    x[i]   = a[bitrev7(i)]                    (input in bit-reversed order: a[j] = x[bitrev7(j)]).

sppark does not take omega itself: it precomputes NTTParameters::inner_twiddles, with
inner_twiddles[i] = root10^bitrev9(i) (generate_inner_twiddles, ntt/parameters.cuh), root10 =
forward_roots_of_unity[10] a primitive 1024-th root, and omega = root10^8 = inner_twiddles[32].
omega^m for m < 128 is therefore read from that table:

    omega^m = inner_twiddles[bitrev6(m % 64)]          for m < 64,
    omega^m = -inner_twiddles[bitrev6(m % 64)]         for 64 <= m < 128   (omega^64 = -1),

since root10^(8m) = inner_twiddles[bitrev9(8m)] and bitrev9(8m) = bitrev6(m) for m < 64.
(The exponent is m = (j*k) % 128 since omega^128 = 1.)

Spec gap (see NOTES.md): Lemma's tensors are reals. The kernel computes in F_p (modular addition,
subtraction and Montgomery multiplication on uint32 words), and the identities used above
(omega^128 = 1, omega^64 = -1, inner_twiddles[a] * inner_twiddles[b] = inner_twiddles[c] for the
corresponding exponents) hold in F_p only, given the table invariant. Over the reals this spec and
the kernel's butterfly network are different polynomials in x and inner_twiddles; they agree
only in F_p. The spec is checked against a modular simulation of the kernel in NOTES.md.
"""
import lemma as lm
from lemma import core
from lemma.core import IBin, IConst
from lemma.tensor import Tensor, build, fresh

LG = 7
N = 1 << LG        # domain size 128
H = N // 2         # 64: omega^H = -1


def _bitrev(i, nbits):
    """bitrev_nbits(i) for 0 <= i < 2^nbits, as an index expression."""
    out = IConst(0)
    for b in range(nbits):
        bit = IBin("%", IBin("//", i, IConst(1 << b)), IConst(2))
        out = core.iadd(out, core.imul(bit, IConst(1 << (nbits - 1 - b))))
    return out


@lm.compile
def ntt(x, inner_twiddles):
    xv, wv = x._v, inner_twiddles._v

    def el(k):
        j = fresh("j")
        jv = core.IVar(j)
        m = IBin("%", IBin("*", jv, k), IConst(N))                  # (j * k) mod 128
        w = core.Read(wv.name, (_bitrev(IBin("%", m, IConst(H)), LG - 1),))
        omega_m = core.Select(IBin("//", m, IConst(H)), IConst(0), w, core.neg(w))
        a_j = core.Read(xv.name, (_bitrev(jv, LG),))
        return core.Sum(j, N, core.mul(a_j, omega_m))

    return Tensor(build((N,), el, [xv, wv]))


ntt(lm.rand(N), lm.rand(512))
