"""gsplat 3DGS rasterize_to_pixels backward (dense, non-packed), with backgrounds, no masks,
absgrad = False.

Written from the mathematics of the forward composite (gsplat/cuda/_torch_impl.py @ the pinned
commit: `_rasterize_to_pixels` + `accumulate`, nerfacc's `render_weight_from_alpha`) and the
chain rule, not from the kernel. The backward op receives the forward's saved outputs
`render_alphas` and `last_ids` and the incoming gradients `v_render_colors`, `v_render_alphas`,
and returns the gradients of means2d, conics, colors and opacities (v_backgrounds is computed by
the host, not by this kernel, and is not part of it).

For image i, pixel (y, x) (px, py = x + 0.5, y + 0.5), tile t = (i, y // 8, x // 8), every
intersection j of the flat intersection list with gaussian g = flatten_ids[j]:

    dx, dy  = means2d[g] - (px, py)
    sigma_j = 0.5 * (conic.x dx^2 + conic.z dy^2) + conic.y dx dy
    vis_j   = exp(-sigma_j)
    alpha_j = min(MAX_ALPHA = 0.99, opacity[g] * vis_j)
    S       = the gaussians the forward composited into the pixel: j in the tile's run
              (isect_offsets[t] <= j < end(t)), j - isect_offsets[t] <= last_ids[i, y, x]
              (the forward stopped after that one), sigma_j >= 0 and alpha_j >= 1/255
    a_j     = alpha_j for j in S, 0 elsewhere
    F_j     = prod_{k < j} (1 - a_k)                  (forward transmittance before j)
    T_fin   = 1 - render_alphas[i, y, x]              (saved transmittance after the last)
    T_j     = T_fin * F_j / F_M                       (transmittance before j, from the saved
                                                       T_fin: equal to F_j when render_alphas
                                                       is the forward's output)
    w_j     = a_j T_j                                 (blend weight of j)
    B_j[c]  = sum_{m > j} w_m colors[g_m, c]          (color blended behind j)

The forward is render_colors = sum_j w_j colors[g_j] + bg (1 - sum_j w_j),
render_alphas = sum_j w_j = 1 - T_fin, so for j in S (with dT_m/da_j = -T_m / (1 - a_j) for m > j,
dT_fin/da_j = -T_fin / (1 - a_j)):

    dL/dcolors[g_j, c] = w_j v_c[c]
    dL/da_j = sum_c v_c[c] (colors[g_j, c] T_j - B_j[c] / (1 - a_j))
              + T_fin / (1 - a_j) * (v_a - sum_c bg[c] v_c[c])

and through alpha = min(0.99, o vis) (derivative taken as 0 where o vis > 0.99, the min's
constant branch, as torch.clamp does) and sigma:

    v_sigma = -o vis dL/da         where o vis <= 0.99, else 0
    dL/dconic   = v_sigma (0.5 dx^2, dx dy, 0.5 dy^2)
    dL/dmean    = v_sigma (conic.x dx + conic.y dy, conic.y dx + conic.z dy)
    dL/dopacity = vis dL/da        where o vis <= 0.99, else 0

The validity tests and the stop (S) are piecewise constant and contribute no gradient. Each
gaussian's gradient is the sum of these over every pixel of every image and every intersection
j with flatten_ids[j] = g.

Domain (the precondition under which this spec equals the kernel): every index input is a
natural number below its bound, which Lemma infers from the spec and enforces on every call
(`lemma spec` prints `flatten_ids < 16`, `last_ids < 85`, `isect_offsets < 86`). So
0 <= last_ids < n_isects and 0 <= isect_offsets <= n_isects, which the forward kernel
(last_ids is the tile-local offset of the last composited intersection) and isect_offset_encode
guarantee. Outside it the two differ: `as_real` reads a last_ids >= 85 as 0 (only j = start),
while the kernel's `batch_end_offset - t > bin_final` test then admits the whole tile, and a
negative int32 last_ids (which the kernel reads as "none") cannot be stated at all. Within it,
non-monotone offsets agree: an empty or negative run gives zero batches in the kernel and an
empty start <= j < end in the spec.

Spec gaps (see NOTES.md): comparisons are written with step(); (float)x as sum[k: x] 1; the
range tests a <= j < b and j <= a + last as sums of index equalities (index expressions have
no subtraction or ordering); 1 / (1 - a) as recip.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

I, N, C = 2, 8, 3          # images, gaussians per image, channels (CDIM = 3)
H, W = 9, 12               # image_height, image_width (partial tiles on both axes)
TS = 8                     # tile_size 8: blocks of 8 x 8 = 64 threads, two full warps
TH, TW = 2, 2              # tile_height = ceil(9 / 8), tile_width = ceil(12 / 8)
LAST = I * TH * TW - 1

MAX_ALPHA = 0.99
ALPHA_THRESHOLD = 1.0 / 255.0
TRANSMITTANCE_THRESHOLD = 1e-4

# isect_offsets (start of each tile's run, flat order), n_isects = M. Tile (0, 0, 0) has 66
# intersections: two batches of 64 upstream; tile (0, 1, 0) is empty.
OFFSETS = np.array([[[0, 66], [70, 70]], [[73, 76], [80, 82]]], dtype=np.int32)
M = 85


def _i(v):
    return core.IConst(v)


def _b(op, a, b):
    return core.IBin(op, a, b)


def _c(v):
    return core.Const(v)


def _add(*xs):
    e = xs[0]
    for x in xs[1:]:
        e = core.Add(e, x)
    return e


def _mul(*xs):
    e = xs[0]
    for x in xs[1:]:
        e = core.Mul(e, x)
    return e


def _sub(a, b):
    return core.Add(a, core.Neg(b))


def _min(a, b):
    return core.Neg(core.Max(fresh("k"), 1, core.Neg(b), core.Neg(a)))


def _ge(x):
    """1 where x >= 0, 0 elsewhere."""
    return _sub(_c(1.0), core.Fn("step", core.Neg(x)))


def _real_of(ix):
    """The index ix as a real: sum[k: ix] 1."""
    return core.Sum(fresh("k"), ix, _c(1.0))


@lm.compile
def rasterize_to_pixels_bwd(means2d, conics, colors, opacities, backgrounds, isect_offsets, flatten_ids,
                            render_alphas, last_ids, v_render_colors, v_render_alphas):
    mu, co, cl, op, bg, off, ids, ra, li, vc, va = (
        t._v for t in (means2d, conics, colors, opacities, backgrounds, isect_offsets, flatten_ids,
                       render_alphas, last_ids, v_render_colors, v_render_alphas))

    def gauss(j):
        return core.IRead(ids.name, (j,))

    def delta(i, y, x, j):
        g = gauss(j)
        dx = _sub(core.Read(mu.name, (g, _i(0))), _add(_real_of(x), _c(0.5)))
        dy = _sub(core.Read(mu.name, (g, _i(1))), _add(_real_of(y), _c(0.5)))
        return g, dx, dy

    # sigma and vis = exp(-sigma) of intersection j at pixel (i, y, x)
    def sigma(i, y, x, j):
        g, dx, dy = delta(i, y, x, j)
        cx, cy, cz = (core.Read(co.name, (g, _i(k))) for k in range(3))
        return _add(_mul(_c(0.5), _add(_mul(cx, dx, dx), _mul(cz, dy, dy))), _mul(cy, dx, dy))

    sg = build((I, H, W, M), sigma, [mu, co, ids])

    def visib(i, y, x, j):
        return core.Fn("exp", core.Neg(core.Read(sg.name, (i, y, x, j))))

    vis = build((I, H, W, M), visib, [sg])

    def alpha(i, y, x, j):
        return _min(_c(MAX_ALPHA), _mul(core.Read(op.name, (gauss(j),)), core.Read(vis.name, (i, y, x, j))))

    al = build((I, H, W, M), alpha, [op, ids, vis])

    # The tile's run [start, end) of the intersection list and last_ids, as reals:
    # sum[m: n] (ix == m) * m is the index ix (below n) as a real.
    def as_real(ix, n):
        m = fresh("m")
        return core.Sum(m, n, core.Select(ix, core.IVar(m), _real_of(core.IVar(m)), _c(0.0)))

    def tile_start(i, ty, tx):
        return as_real(core.IRead(off.name, (i, ty, tx)), M + 1)

    st = build((I, TH, TW), tile_start, [off])

    def tile_end(i, ty, tx):
        t = _b("+", _b("*", i, _i(TH * TW)), _b("+", _b("*", ty, _i(TW)), tx))
        nt = _b("+", t, _i(1))      # the next tile in flat order (wrapped for the last, not used there)
        nxt = (_b("%", _b("//", nt, _i(TH * TW)), _i(I)), _b("//", _b("%", nt, _i(TH * TW)), _i(TW)),
               _b("%", nt, _i(TW)))
        return core.Select(t, _i(LAST), _c(float(M)), as_real(core.IRead(off.name, nxt), M + 1))

    en = build((I, TH, TW), tile_end, [off])

    def last_real(i, y, x):
        return as_real(core.IRead(li.name, (i, y, x)), M)

    lr = build((I, H, W), last_real, [li])

    # in_s[i, y, x, j]: 1 when j is in S for the pixel, 0 elsewhere
    def member(i, y, x, j):
        ty, tx = _b("//", y, _i(TS)), _b("//", x, _i(TS))
        s0 = core.Read(st.name, (i, ty, tx))
        jr = _real_of(j)
        after_start = _ge(_sub(jr, s0))                                         # start <= j
        before_end = core.Fn("step", _sub(core.Read(en.name, (i, ty, tx)), jr))  # j < end
        upto_last = _ge(_sub(_add(s0, core.Read(lr.name, (i, y, x))), jr))      # j - start <= last
        a = core.Read(al.name, (i, y, x, j))
        valid = _mul(_ge(core.Read(sg.name, (i, y, x, j))), _ge(_sub(a, _c(ALPHA_THRESHOLD))))
        return _mul(after_start, before_end, upto_last, valid)

    ins = build((I, H, W, M), member, [st, en, lr, al, sg])

    def a_in(i, y, x, j):
        return _mul(core.Read(al.name, (i, y, x, j)), core.Read(ins.name, (i, y, x, j)))

    av = build((I, H, W, M), a_in, [al, ins])

    # F[j, i, y, x] = prod_{k < j} (1 - a_k)
    def fwd_trans(j, i, y, x):
        return core.Scan(_c(1.0), _mul(core.Prev((i, y, x)), _sub(_c(1.0), core.Read(av.name, (i, y, x, j)))))

    fv = build((M + 1, I, H, W), fwd_trans, [av])

    def t_fin(i, y, x):
        return _sub(_c(1.0), core.Read(ra.name, (i, y, x, _i(0))))

    # T[i, y, x, j] = T_fin * F_j / F_M
    def trans(i, y, x, j):
        return _mul(t_fin(i, y, x), core.Read(fv.name, (j, i, y, x)),
                    core.Fn("recip", core.Read(fv.name, (_i(M), i, y, x))))

    tv = build((I, H, W, M), trans, [ra, fv])

    def weight(i, y, x, j):
        return _mul(core.Read(av.name, (i, y, x, j)), core.Read(tv.name, (i, y, x, j)))

    wv = build((I, H, W, M), weight, [av, tv])

    # B[i, y, x, j, c] = sum_{m > j} w_m colors[g_m, c] = sum_m (...) - sum_{m < j + 1} (...)
    def behind(i, y, x, j, c):
        def term(m):
            return _mul(core.Read(wv.name, (i, y, x, m)), core.Read(cl.name, (gauss(m), c)))
        m1, m2 = fresh("m"), fresh("m")
        return _sub(core.Sum(m1, M, term(core.IVar(m1))), core.Sum(m2, _b("+", j, _i(1)), term(core.IVar(m2))))

    bv = build((I, H, W, M, C), behind, [wv, cl, ids])

    # dL/da_j, for j in S
    def d_alpha(i, y, x, j):
        g = gauss(j)
        inv = core.Fn("recip", _sub(_c(1.0), core.Read(al.name, (i, y, x, j))))
        k = fresh("c")
        kc = core.IVar(k)
        own = core.Sum(k, C, _mul(core.Read(vc.name, (i, y, x, kc)),
                                  _sub(_mul(core.Read(cl.name, (g, kc)), core.Read(tv.name, (i, y, x, j))),
                                       _mul(core.Read(bv.name, (i, y, x, j, kc)), inv))))
        k2 = fresh("c")
        bgdot = core.Sum(k2, C, _mul(core.Read(bg.name, (i, core.IVar(k2))), core.Read(vc.name, (i, y, x, core.IVar(k2)))))
        rest = _mul(t_fin(i, y, x), inv, _sub(core.Read(va.name, (i, y, x, _i(0))), bgdot))
        return _add(own, rest)

    dav = build((I, H, W, M), d_alpha, [ids, al, vc, cl, tv, bv, bg, ra, va])

    # dL/dsigma for j in S (0 where opacity * vis > 0.99 and outside S)
    def d_sigma(i, y, x, j):
        ov = _mul(core.Read(op.name, (gauss(j),)), core.Read(vis.name, (i, y, x, j)))
        lin = _ge(_sub(_c(MAX_ALPHA), ov))
        return _mul(core.Neg(ov), core.Read(dav.name, (i, y, x, j)), lin, core.Read(ins.name, (i, y, x, j)))

    dsv = build((I, H, W, M), d_sigma, [op, ids, vis, dav, ins])

    def d_opac(i, y, x, j):
        ov = _mul(core.Read(op.name, (gauss(j),)), core.Read(vis.name, (i, y, x, j)))
        lin = _ge(_sub(_c(MAX_ALPHA), ov))
        return _mul(core.Read(vis.name, (i, y, x, j)), core.Read(dav.name, (i, y, x, j)), lin,
                    core.Read(ins.name, (i, y, x, j)))

    dov = build((I, H, W, M), d_opac, [op, ids, vis, dav, ins])

    # per-intersection gradients of conic and mean
    def d_conic(i, y, x, j, k):
        g, dx, dy = delta(i, y, x, j)
        vs = core.Read(dsv.name, (i, y, x, j))
        parts = (_mul(_c(0.5), vs, dx, dx), _mul(vs, dx, dy), _mul(_c(0.5), vs, dy, dy))
        return core.Select(k, _i(0), parts[0], core.Select(k, _i(1), parts[1], parts[2]))

    dcv = build((I, H, W, M, 3), d_conic, [mu, ids, dsv])

    def d_mean(i, y, x, j, k):
        g, dx, dy = delta(i, y, x, j)
        cx, cy, cz = (core.Read(co.name, (g, _i(n))) for n in range(3))
        vs = core.Read(dsv.name, (i, y, x, j))
        return core.Select(k, _i(0), _mul(vs, _add(_mul(cx, dx), _mul(cy, dy))),
                           _mul(vs, _add(_mul(cy, dx), _mul(cz, dy))))

    dmv = build((I, H, W, M, 2), d_mean, [mu, co, ids, dsv])

    def d_color(i, y, x, j, c):
        return _mul(core.Read(wv.name, (i, y, x, j)), core.Read(vc.name, (i, y, x, c)))

    dclv = build((I, H, W, M, C), d_color, [wv, vc])

    # each gaussian g: the sum over every pixel and every intersection j with flatten_ids[j] = g
    def scatter(src, has_axis):
        def fn(g, *k):
            vi, vy, vx, vj = fresh("i"), fresh("y"), fresh("x"), fresh("j")
            iv, yv, xv, jv = (core.IVar(v) for v in (vi, vy, vx, vj))
            term = core.Read(src.name, (iv, yv, xv, jv) + tuple(k))
            body = core.Select(gauss(jv), g, term, _c(0.0))
            return core.Sum(vi, I, core.Sum(vy, H, core.Sum(vx, W, core.Sum(vj, M, body))))
        return fn

    v_means2d = build((I * N, 2), scatter(dmv, True), [dmv, ids])
    v_conics = build((I * N, 3), scatter(dcv, True), [dcv, ids])
    v_colors = build((I * N, C), scatter(dclv, True), [dclv, ids])
    v_opacities = build((I * N,), scatter(dov, False), [dov, ids])
    return Tensor(v_means2d), Tensor(v_conics), Tensor(v_colors), Tensor(v_opacities)


def forward_saved(means, conic, opac, offsets, flat):
    """render_alphas and last_ids as the forward kernel leaves them (numpy, test data only)."""
    ra = np.zeros((I, H, W, 1), np.float32)
    last = np.zeros((I, H, W), np.int32)
    flat_off = offsets.reshape(-1)
    for i in range(I):
        for y in range(H):
            for x in range(W):
                t = i * TH * TW + (y // TS) * TW + x // TS
                s, e = flat_off[t], (M if t == LAST else flat_off[t + 1])
                T = 1.0
                for j in range(s, e):
                    g = flat[j]
                    dx, dy = means[g, 0] - (x + 0.5), means[g, 1] - (y + 0.5)
                    sg = 0.5 * (conic[g, 0] * dx * dx + conic[g, 2] * dy * dy) + conic[g, 1] * dx * dy
                    a = min(MAX_ALPHA, opac[g] * np.exp(-sg))
                    if sg < 0 or a < ALPHA_THRESHOLD:
                        continue
                    if T * (1 - a) <= TRANSMITTANCE_THRESHOLD:
                        break
                    T *= 1 - a
                    last[i, y, x] = j - s
                ra[i, y, x, 0] = 1 - T
    return ra, last


rng = np.random.default_rng(0)
counts = np.diff(np.append(OFFSETS.reshape(-1), M))
img_of = np.repeat(np.arange(I * TH * TW) // (TH * TW), counts)
flat = (rng.integers(0, N, M) + img_of * N).astype(np.int32)
means = (rng.random((I * N, 2)) * np.array([W, H])).astype(np.float32)
conic = np.stack([rng.random(I * N) * 0.3 + 0.05, rng.random(I * N) * 0.02, rng.random(I * N) * 0.3 + 0.05],
                 -1).astype(np.float32)
opac = rng.random(I * N).astype(np.float32)
ra, last = forward_saved(means, conic, opac, OFFSETS, flat)
rasterize_to_pixels_bwd(lm.tensor(means), lm.tensor(conic), lm.rand(I * N, C), lm.tensor(opac), lm.rand(I, C),
                        lm.tensor(OFFSETS), lm.tensor(flat), lm.tensor(ra), lm.tensor(last),
                        lm.rand(I, H, W, C), lm.rand(I, H, W, 1))
