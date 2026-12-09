"""gsplat 3DGS rasterize_to_pixels forward (dense, non-packed), with backgrounds, no masks.

Written from gsplat's own PyTorch reference (gsplat/cuda/_torch_impl.py @ the pinned commit:
`_rasterize_to_pixels` + `accumulate`, which uses nerfacc's `render_weight_from_alpha`),
not from the kernel. For every image i and pixel (y, x), with (px, py) = (x + 0.5, y + 0.5)
and the tile t = (i, y // 4, x // 4) of 4x4 pixels, the gaussians composited are the
intersections j of the tile, in order: isect_offsets[t] <= j < end(t), where end(t) is
isect_offsets[t + 1] in flat order (n_isects for the last tile of the last image), and
gaussian g = flatten_ids[j] (an index into the [I * N] flattened gaussians):

    sigma_j = 0.5 * (conic.x dx^2 + conic.z dy^2) + conic.y dx dy,   (dx, dy) = mean - pixel
    alpha_j = min(MAX_ALPHA = 0.99, opacity * exp(-sigma_j))
    a_j     = alpha_j if (sigma_j >= 0 and alpha_j >= 1/255 and j is in the tile) else 0
    T_j     = prod_{k < j} (1 - a_k)                       (transmittance before j)
    w_j     = a_j * T_j      for every j with T_{j+1} > TRANSMITTANCE_THRESHOLD = 1e-4,
              0 from the first j whose T_{j+1} falls to the threshold on (that gaussian
              is excluded and compositing stops; T is non-increasing, so "T_{j+1} > 1e-4"
              is exactly "no stop yet")
    render_alphas = sum_j w_j
    render_colors = sum_j w_j * colors[g_j] + backgrounds[i] * (1 - render_alphas)

which is the reference's `render_colors + backgrounds * (1 - render_alphas)`.

Spec gaps (see NOTES.md):
- last_ids (int32 output: tile-relative offset of the last contributing intersection) is
  not specified: Lemma has no integer outputs.
- (float)x for a pixel column x is written as sum[k: x] 1 (the calculus has no index-to-real
  conversion); comparisons (sigma >= 0, alpha >= 1/255, T > 1e-4) are written with step();
  the tile membership a <= j < b of a data-dependent range is written as
  [j < b] * (1 - [j < a]) with [j < b] = sum[m: b] (j == m), since index expressions have no
  subtraction or ordering.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

I, N, C = 2, 4, 3          # images, gaussians per image, channels (CDIM = 3)
H, W = 5, 6                # image_height, image_width (partial tiles on both axes)
TS = 4                     # tile_size 4 (-> TILE_SIZE = 4, CTA_SIZE = 16 upstream)
TH, TW = 2, 2              # tile_height = ceil(5/4), tile_width = ceil(6/4)
M = 20                     # n_isects
LAST = I * TH * TW - 1

MAX_ALPHA = 0.99
ALPHA_THRESHOLD = 1.0 / 255.0
TRANSMITTANCE_THRESHOLD = 1e-4


def _i(v):
    return core.IConst(v)


def _b(op, a, b):
    return core.IBin(op, a, b)


def _min(a, b):
    # min(a, b) = -max(-a, -b)
    return core.Neg(core.Max(fresh("k"), 1, core.Neg(b), core.Neg(a)))


def _ge(x):
    """1 where x >= 0, 0 elsewhere: 1 - step(-x)."""
    return core.Add(core.Const(1.0), core.Neg(core.Fn("step", core.Neg(x))))


def _real_of(ix):
    """The index ix as a real: sum[k: ix] 1."""
    return core.Sum(fresh("k"), ix, core.Const(1.0))


def _below(j, bound):
    """1 where j < bound (bound an index expression), 0 elsewhere."""
    m = fresh("m")
    return core.Sum(m, bound, core.Select(j, core.IVar(m), core.Const(1.0), core.Const(0.0)))


@lm.compile
def rasterize_to_pixels(means2d, conics, colors, opacities, backgrounds, isect_offsets, flatten_ids):
    mu, co, cl, op, bg, off, ids = (t._v for t in
                                    (means2d, conics, colors, opacities, backgrounds, isect_offsets, flatten_ids))

    def gauss(j):
        return (core.IRead(ids.name, (j,)),)

    # raw[i, y, x, j] = min(0.99, opacity * exp(-sigma)) of intersection j at pixel (y, x) of
    # image i, and valid[i, y, x, j] = [sigma >= 0] * [raw >= 1/255].
    def sigma_of(i, y, x, j):
        dx = core.Add(core.Read(mu.name, (*gauss(j), _i(0))), core.Neg(core.Add(_real_of(x), core.Const(0.5))))
        dy = core.Add(core.Read(mu.name, (*gauss(j), _i(1))), core.Neg(core.Add(_real_of(y), core.Const(0.5))))
        cx, cy, cz = (core.Read(co.name, (*gauss(j), _i(k))) for k in range(3))
        return core.Add(core.Mul(core.Const(0.5), core.Add(core.Mul(cx, core.Mul(dx, dx)),
                                                          core.Mul(cz, core.Mul(dy, dy)))),
                        core.Mul(cy, core.Mul(dx, dy)))

    def raw_alpha(i, y, x, j):
        return _min(core.Const(MAX_ALPHA),
                    core.Mul(core.Read(op.name, gauss(j)), core.Fn("exp", core.Neg(sigma_of(i, y, x, j)))))

    raw = build((I, H, W, M), raw_alpha, [mu, co, op, ids])

    # a[i, y, x, j]: raw where intersection j is in the pixel's tile and valid, 0 elsewhere.
    # In the tile: start <= j < end, written [j < end] * (1 - [j < start]); [j < end] * raw[j]
    # is sum[m: end] (m == j ? raw[m] : 0).
    def alpha(i, y, x, j):
        r = core.Read(raw.name, (i, y, x, j))
        valid = core.Mul(_ge(sigma_of(i, y, x, j)), _ge(core.Add(r, core.Const(-ALPHA_THRESHOLD))))
        ty, tx = _b("//", y, _i(TS)), _b("//", x, _i(TS))
        t = _b("+", _b("*", i, _i(TH * TW)), _b("+", _b("*", ty, _i(TW)), tx))
        nt = _b("+", t, _i(1))     # the next tile in flat order (wraps for the last, unused there)
        nxt = (_b("%", _b("//", nt, _i(TH * TW)), _i(I)), _b("//", _b("%", nt, _i(TH * TW)), _i(TW)),
               _b("%", nt, _i(TW)))
        after_start = core.Add(core.Const(1.0), core.Neg(_below(j, core.IRead(off.name, (i, ty, tx)))))
        m = fresh("m")
        upto_end = core.Sum(m, core.IRead(off.name, nxt),
                            core.Select(core.IVar(m), j, core.Read(raw.name, (i, y, x, core.IVar(m))),
                                        core.Const(0.0)))
        return core.Mul(valid, core.Mul(core.Select(t, _i(LAST), r, upto_end), after_start))

    av = build((I, H, W, M), alpha, [raw, mu, co, off, ids])

    # T[j, i, y, x] = prod_{k < j} (1 - a_k): the transmittance before intersection j.
    def trans(j, i, y, x):
        return core.Scan(core.Const(1.0),
                         core.Mul(core.Prev((i, y, x)),
                                  core.Add(core.Const(1.0), core.Neg(core.Read(av.name, (i, y, x, j))))))

    tv = build((M + 1, I, H, W), trans, [av])

    # w[i, y, x, j] = a_j * T_j while T_{j+1} > 1e-4.
    def weight(i, y, x, j):
        alive = core.Fn("step", core.Add(core.Read(tv.name, (_b("+", j, _i(1)), i, y, x)),
                                         core.Const(-TRANSMITTANCE_THRESHOLD)))
        return core.Mul(core.Mul(core.Read(av.name, (i, y, x, j)), core.Read(tv.name, (j, i, y, x))), alive)

    wv = build((I, H, W, M), weight, [av, tv])

    def acc_alpha(i, y, x, _):
        j = fresh("j")
        return core.Sum(j, M, core.Read(wv.name, (i, y, x, core.IVar(j))))

    alphas = build((I, H, W, 1), acc_alpha, [wv])

    def render(i, y, x, c):
        j = fresh("j")
        s = core.Sum(j, M, core.Mul(core.Read(wv.name, (i, y, x, core.IVar(j))), core.Read(cl.name, (*gauss(core.IVar(j)), c))))
        return core.Add(s, core.Mul(core.Read(bg.name, (i, c)),
                                    core.Add(core.Const(1.0), core.Neg(core.Read(alphas.name, (i, y, x, _i(0)))))))

    colors_out = build((I, H, W, C), render, [wv, cl, ids, bg, alphas])
    return Tensor(colors_out), Tensor(alphas)


# isect_offsets: start of each tile's run in flatten_ids, non-decreasing as isect_offset_encode
# makes them; the first tile of image 1 has 17 intersections (two batches of 16).
offsets = np.array([[[0, 1], [3, 3]], [[3, 20], [20, 20]]], dtype=np.int32)
rng = np.random.default_rng(0)
flat = (rng.integers(0, N, M) + np.repeat([0, 1], [3, 17]) * N).astype(np.int32)
means = lm.tensor((rng.random((I * N, 2)) * np.array([W, H])).astype(np.float32))
conic = lm.tensor(np.stack([rng.random(I * N) + 0.2, rng.random(I * N) * 0.1, rng.random(I * N) + 0.2],
                           -1).astype(np.float32))
rasterize_to_pixels(means, conic, lm.rand(I * N, C), lm.tensor(rng.random(I * N).astype(np.float32)),
                    lm.rand(I, C), lm.tensor(offsets), lm.tensor(flat))
