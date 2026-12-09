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

The function returns (out, out_z): ret0 [2, 2, 128] and ret1 [2, 2, 128]. The op's third
result, x (the per-chunk running prefix, [B, D, n_chunks, 2 * dstate] floats = float2 pairs
(prod exp(delta A), h[L])), is not a spec output: see NOTES.md (spec gaps).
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
    return out, out_z


# batch 2 (grid.x 2), dim 2 (grid.y 2), seqlen 128 (= kNThreads 32 * kNItems 4: kIsEvenLen, one
# chunk, every lane of the warp holds 4 positions), dstate 2 (two iterations of the state loop),
# n_groups 1 (Mamba-1: B, C of shape [b, 1, n, l]).
selective_scan_fwd(lm.rand(2, 2, 128), lm.rand(2, 2, 128), lm.rand(2, 2), lm.rand(2, 1, 2, 128),
                   lm.rand(2, 1, 2, 128), lm.rand(2), lm.rand(2, 2, 128), lm.rand(2))
