"""torchvision deform_conv2d forward, CUDA sampling step (deformable im2col), DCNv2 (with mask).

The pinned CUDA (deform_conv2d_kernel.cu L122-L234) is `deformable_im2col_kernel`: the only
CUDA kernel the forward op launches. The rest of the forward (per weight group matrix product of
the weight with this column buffer, transpose, bias) is done by torch library calls on the host
(mm_out, transpose, copy_, add), not by CUDA in this file, so the spec is the column buffer the
kernel produces.

Written from the operation's definition (torchvision.ops.deform_conv2d docs; Dai et al. 2017,
Zhu et al. 2018 "Deformable ConvNets v2"; torchvision test/test_ops.py reference
`expected_fn`), not from the kernel. For image b, input channel c (offset group
g = c // (C / G)), kernel tap (i, j) and output position (oy, ox):

    k   = i * KW + j
    y   = oy * SH - PH + i * DH + offset[b, g * 2 * KH * KW + 2 * k,     oy, ox]
    x   = ox * SW - PW + j * DW + offset[b, g * 2 * KH * KW + 2 * k + 1, oy, ox]
    columns[(c * KH + i) * KW + j, (b * OH + oy) * OW + ox]
        = mask[b, g * KH * KW + k, oy, ox] * bilinear(input[b, c], y, x)

bilinear(img, y, x) is bilinear interpolation of img with zero padding outside the image
(every one of the four corners outside [0, H-1] x [0, W-1] reads 0, and the whole sample is 0
when y <= -1, y >= H, x <= -1 or x >= W). Over the reals that is exactly
    bilinear(img, y, x) = sum_{h < H, w < W} img[h, w] * tent(y - h) * tent(x - w),
tent(d) = relu(1 - |d|): only rows floor(y) (weight 1 - frac) and floor(y) + 1 (weight frac)
have nonzero weight, rows outside the image are absent from the sum, and y <= -1 or y >= H
leaves every in-image row at distance >= 1 (weight 0), as the early return does.

Spec gaps (see NOTES.md): no real -> index conversion (the gather at floor(y), floor(x) is
written as the dense tent-weighted sum over all H x W pixels); index -> real conversion is
written `sum[k: i] 1`.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

B, C, H, W = 2, 2, 3, 3        # batch (= n_parallel_imgs), in channels, height, width
G = 2                          # offset groups (n_offset_grps)
KH, KW = 3, 3                  # kernel size
SH, SW = 1, 1                  # stride
PH, PW = 1, 1                  # padding
DH, DW = 1, 1                  # dilation
OH = (H + 2 * PH - (DH * (KH - 1) + 1)) // SH + 1
OW = (W + 2 * PW - (DW * (KW - 1) + 1)) // SW + 1
CPG = C // G


def _c(v):
    return core.Const(float(v))


def _i(v):
    return core.IConst(v)


def _sub(a, b):
    return core.Add(a, core.Neg(b))


def _real_of(ix):
    """The index ix as a real: sum[k: ix] 1."""
    return core.Sum(fresh("k"), ix, _c(1.0))


def _abs(d):
    return core.Max(fresh("k"), 1, core.Neg(d), d)


def _tent(d):
    return core.Fn("relu", _sub(_c(1.0), _abs(d)))


def _ib(op, a, b):
    return core.IBin(op, a, b)


@lm.compile
def deform_conv2d_columns(input, offset, mask):
    xin, off, msk = input._v, offset._v, mask._v

    def tap(i, j):                       # k = i * KW + j
        return _ib("+", _ib("*", i, _i(KW)), j)

    def group(c):
        return _ib("//", c, _i(CPG))

    # Sampling coordinate along one axis (0: y, 1: x) for (b, c, i, j, o_y, o_x).
    def coord(axis, b, c, i, j, oy, ox):
        o, t = (oy, i) if axis == 0 else (ox, j)
        s, p, d = (SH, PH, DH) if axis == 0 else (SW, PW, DW)
        ch = _ib("+", _ib("*", group(c), _i(2 * KH * KW)), _ib("+", _ib("*", tap(i, j), _i(2)), _i(axis)))
        base = _sub(core.Add(core.Mul(_real_of(o), _c(s)), core.Mul(_real_of(t), _c(d))), _c(p))
        return core.Add(base, core.Read(off.name, (b, ch, oy, ox)))

    # wy[b, c, i, j, oy, ox, h] = tent(y - h); wx likewise over w.
    def axis_weight(axis):
        def element(c, i, j, b, oy, ox, q):
            return _tent(_sub(coord(axis, b, c, i, j, oy, ox), _real_of(q)))
        return element

    wy = build((C, KH, KW, B, OH, OW, H), axis_weight(0), [off])
    wx = build((C, KH, KW, B, OH, OW, W), axis_weight(1), [off])

    def col(c, i, j, b, oy, ox):
        h, w = fresh("h"), fresh("w")
        Hv, Wv = core.IVar(h), core.IVar(w)
        pix = core.Mul(core.Mul(core.Read(xin.name, (b, c, Hv, Wv)),
                                core.Read(wy.name, (c, i, j, b, oy, ox, Hv))),
                       core.Read(wx.name, (c, i, j, b, oy, ox, Wv)))
        val = core.Sum(h, H, core.Sum(w, W, pix))
        mch = _ib("+", _ib("*", group(c), _i(KH * KW)), tap(i, j))
        return core.Mul(core.Read(msk.name, (b, mch, oy, ox)), val)

    cols = Tensor(build((C, KH, KW, B, OH, OW), col, [xin, msk, wy, wx]))
    # columns is [C * KH * KW, B * OH * OW], as upstream allocates it.
    return cols.flatten(0, 2).flatten(1, 3)


# Offsets in [-2.5, 2.5): samples land inside the image, on its border (corners partly outside)
# and fully outside it (the early-return case). The values matter only for the traced call.
OFFSET = (np.random.default_rng(0).random((B, G * 2 * KH * KW, OH, OW)) * 5.0 - 2.5).astype(np.float32)

deform_conv2d_columns(lm.rand(B, C, H, W), lm.tensor(OFFSET), lm.rand(B, G * KH * KW, OH, OW))
