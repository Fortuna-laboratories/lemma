"""Mamba selective scan forward (selective_scan_fn with D, z, delta_bias, delta_softplus=True,
real A, input-dependent B and C with one group): out and out_z.

Written from the operation's definition, the reference `selective_scan_ref` in
mamba_ssm/ops/selective_scan_interface.py (same commit), not from the kernel:

    delta'[b, d, l]  = softplus(delta[b, d, l] + delta_bias[d])      (torch softplus, threshold 20)
    h[0]             = 0
    h[l + 1][b,d,n]  = exp(delta'[b,d,l] * A[d,n]) * h[l][b,d,n] + delta'[b,d,l] * B[b,0,n,l] * u[b,d,l]
    y[b, d, l]       = sum_n h[l + 1][b, d, n] * C[b, 0, n, l]
    out[b, d, l]     = y[b, d, l] + u[b, d, l] * D[d]
    out_z[b, d, l]   = out[b, d, l] * silu(z[b, d, l])

softplus(x) is log(1 + exp(x)) for x <= 20 and x above (torch.nn.functional.softplus with
beta 1, threshold 20: "reverts to the linear function when input * beta > threshold"); it is
written with Lemma's step (1 where x - 20 > 0): s * x + (1 - s) * log(1 + exp(x)).

The recurrence h is the reference's Python loop `x = deltaA[:, :, i] * x + deltaB_u[:, :, i]`.
Lemma's loop reader would make the loop's rows the function's outputs ([L, B, D], the stacked
ys transposed), while the op returns [B, D, L]; so h is written directly as a recurrence of
Lemma's core calculus (core.Scan: row 0 the base, row t + 1 from row t), the tensor the loop
reader itself produces. y then reads its rows 1..L.

The function returns the op's results in upstream order (selective_scan.cpp: result = {out, x, out_z}):
ret0 = out [2, 2, 128], ret1 = x [2, 2, 1, 2, 2], ret2 = out_z [2, 2, 128].
x is the per-chunk running prefix, [B, D, n_chunks, 2 * dstate] floats holding float2 pairs; with
n_chunks = 1 it is, as [B, D, 1, dstate, 2] (the same memory layout):
    x[b, d, 0, n, 0] = prod_{l < L} exp(delta'[b, d, l] * A[d, n])     (the pair's .x)
    x[b, d, 0, n, 1] = h[L][b, d, n]                                    (the pair's .y, the last state
                                                                          selective_scan_fn reads as x[:, :, -1, 1::2])
The product is written as a recurrence p[0] = 1, p[t + 1] = exp(delta' A)[t] * p[t].
"""
import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build, fresh


def _softplus(x):
    s = (x - 20.0).step()
    return s * x + (1.0 - s) * (1.0 + x.exp()).log()


def _scan_states(dA, dBu):
    """h[t, b, d, n]: h[0] = 0, h[t + 1] = dA[b, d, t, n] * h[t] + dBu[b, d, t, n]."""
    Bt, Dm, L, N = dA.shape
    a, bu = dA._v, dBu._v

    def element(t, b, d, n):
        step = core.Add(core.Mul(core.Read(a.name, (b, d, t, n)), core.Prev((b, d, n))),
                        core.Read(bu.name, (b, d, t, n)))
        return core.Scan(core.Const(0.0), step)

    return Tensor(build((L + 1, Bt, Dm, N), element, [a, bu]))


def _products(dA):
    """p[t, b, d, n]: p[0] = 1, p[t + 1] = dA[b, d, t, n] * p[t] (the running product of exp(delta A))."""
    Bt, Dm, L, N = dA.shape
    a = dA._v

    def element(t, b, d, n):
        return core.Scan(core.Const(1.0), core.Mul(core.Read(a.name, (b, d, t, n)), core.Prev((b, d, n))))

    return Tensor(build((L + 1, Bt, Dm, N), element, [a]))


def _last_state(p, h):
    """x[b, d, 0, n, k]: the op's x result with n_chunks 1, stored as float2 pairs, (.x, .y) =
    (prod_l exp(delta'[b,d,l] A[d,n]), h[L][b,d,n]); k = 0 is .x, k = 1 is .y."""
    L1, Bt, Dm, N = h.shape
    pv, hv = p._v, h._v
    last = core.IConst(L1 - 1)

    def element(b, d, c, n, k):
        return core.Select(k, core.IConst(0), core.Read(pv.name, (last, b, d, n)),
                           core.Read(hv.name, (last, b, d, n)))

    return Tensor(build((Bt, Dm, 1, N, 2), element, [pv, hv]))


def _outputs_of_states(h, C):
    """y[b, d, l] = sum_n h[l + 1, b, d, n] * C[b, n, l]."""
    _, Bt, Dm, N = h.shape
    L = C.shape[-1]
    hv, cv = h._v, C._v

    def element(b, d, l):
        n = fresh("n")
        nv = core.IVar(n)
        return core.Sum(n, N, core.Mul(core.Read(hv.name, (core.IBin("+", l, core.IConst(1)), b, d, nv)),
                                       core.Read(cv.name, (b, nv, l))))

    return Tensor(build((Bt, Dm, L), element, [hv, cv]))


@lm.compile
def selective_scan_fwd(u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr):
    # Arguments are named after the kernel's SSMParamsBase fields (u_ptr, ...): the kernel body keeps
    # locals named u, delta, A, B, C, x, so its buffer parameters cannot take those names.
    u, delta, A, B, C, D, z, delta_bias = u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr
    Bt, Dm, L = u.shape
    dt = _softplus(delta + delta_bias.unflatten(0, (Dm, 1)))
    deltaA = lm.einsum('b d l, d n -> b d l n', dt, A).exp()
    deltaB_u = lm.einsum('b d l, b n l, b d l -> b d l n', dt, B.select(1, 0), u)
    h = _scan_states(deltaA, deltaB_u)
    y = _outputs_of_states(h, C.select(1, 0))
    out = y + u * D.unflatten(0, (Dm, 1))
    out_z = out * F.silu(z)
    x = _last_state(_products(deltaA), h)
    return out, x, out_z


# batch 2 (grid.x 2), dim 2 (grid.y 2), seqlen 128 (= kNThreads 32 * kNItems 4: kIsEvenLen, one
# chunk, every lane of the warp holds 4 positions), dstate 2 (two iterations of the state loop),
# n_groups 1 (Mamba-1: B, C of shape [b, 1, n, l]).
selective_scan_fwd(lm.rand(2, 2, 128), lm.rand(2, 2, 128), lm.rand(2, 2), lm.rand(2, 1, 2, 128),
                   lm.rand(2, 1, 2, 128), lm.rand(2), lm.rand(2, 2, 128), lm.rand(2))
