"""torchvision roi_align forward, spatial_scale = 0.5, output_size (2, 2), sampling_ratio = 2,
aligned = False (the configuration Mask R-CNN's MultiScaleRoIAlign uses: sampling_ratio = 2).

Written from the operation's definition (torchvision.ops.roi_align docs and the pure-PyTorch
reference torchvision/ops/roi_align.py::_roi_align at the pinned commit), not from the kernel.
For roi n = (b, x1, y1, x2, y2) (batch index, box in input-image coordinates):

    start = (x1, y1) * scale, size = max((x2, y2) * scale - start, 1)      (aligned = False)
    bin   = size / (PW, PH)
    sample (iy, ix) of bin (ph, pw), iy, ix < SR:
        y = start_y + ph * bin_h + (iy + 0.5) * bin_h / SR
        x = start_x + pw * bin_w + (ix + 0.5) * bin_w / SR
    out[n, c, ph, pw] = (1 / (SR * SR)) * sum_{iy, ix} bilinear(input[b, c], y, x)

bilinear(img, y, x) is 0 when y < -1 or y > H or x < -1 or x > W; otherwise the coordinates are
clamped to [0, H - 1] x [0, W - 1] and the image is interpolated bilinearly. Over the reals that
is exactly
    bilinear(img, y, x) = sum_{h, w} img[h, w] * tent(clamp_y(y) - h) * tent(clamp_x(x) - w)
with tent(d) = relu(1 - |d|): for yc = clamp(y), the only rows with nonzero weight are
floor(yc) (weight 1 - frac) and floor(yc) + 1 (weight frac), and yc = H - 1 gives row H - 1
weight 1, as the reference's y_low = y_high = H - 1 case does.

Spec gaps (see NOTES.md):
- No real -> index conversion: the batch row b = int(rois[n, 0]) (truncation toward zero) is
  selected densely by the indicator [b <= v < b + 1] + [b == 0] * [-1 < v < 0], v = rois[n, 0]
  (row 0 covers (-1, 1), as truncation does). It matches the kernel for every v in (-1, B);
  v <= -1 or v >= B is an out-of-bounds read in the kernel, which no spec can match. The gather at floor(y), floor(x) is written as the dense tent-weighted sum
  over all H x W pixels above.
- No index -> real conversion: ph, pw, iy, ix, h, w as reals are sum[k: i] 1.
- Comparisons y < -1, y > H are written with step(); clamps and max(size, 1) with Max/relu.
- The adaptive sampling_ratio <= 0 case (roi_bin_grid = ceil(roi_size / pooled), a
  data-dependent loop bound and count) is not expressible: it needs ceil of a real as a sum
  length. This spec fixes sampling_ratio = 2.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

B, C, H, W = 2, 2, 5, 5      # batch, channels, feature map height, width
K = 3                        # rois
PH, PW = 2, 2                # output_size
SR = 2                       # sampling_ratio
SCALE = 0.5                  # spatial_scale


def _c(v):
    return core.Const(float(v))


def _i(v):
    return core.IConst(v)


def _sub(a, b):
    return core.Add(a, core.Neg(b))


def _max(a, b):
    return core.Max(fresh("k"), 1, b, a)


def _min(a, b):
    return core.Neg(_max(core.Neg(a), core.Neg(b)))


def _real_of(ix):
    """The index ix as a real: sum[k: ix] 1."""
    return core.Sum(fresh("k"), ix, _c(1.0))


def _not(cond):
    return _sub(_c(1.0), cond)


def _abs(d):
    return _max(d, core.Neg(d))


def _tent(d):
    return core.Fn("relu", _sub(_c(1.0), _abs(d)))


@lm.compile
def roi_align(input, rois):
    x_in, r = input._v, rois._v

    def roi(n, k):
        return core.Read(r.name, (n, _i(k)))

    # Sample coordinate along one axis: axis 0 is y (rois columns 2, 4; size H), 1 is x (1, 3; W).
    def coord(n, p, s, axis):
        lo, hi, pooled = (2, 4, PH) if axis == 0 else (1, 3, PW)
        start = core.Mul(roi(n, lo), _c(SCALE))
        size = _max(_sub(core.Mul(roi(n, hi), _c(SCALE)), start), _c(1.0))
        bin_ = core.Mul(size, _c(1.0 / pooled))
        sub = core.Mul(core.Add(_real_of(s), _c(0.5)), core.Mul(bin_, _c(1.0 / SR)))
        return core.Add(core.Add(start, core.Mul(_real_of(p), bin_)), sub)

    # weight[n, p, s, q]: the sample's in-range indicator on this axis times tent(clamp - q).
    def axis_weight(axis, extent):
        def element(n, p, s, q):
            v = coord(n, p, s, axis)
            inside = core.Mul(_not(core.Fn("step", _sub(_c(-1.0), v))),      # not (v < -1)
                              _not(core.Fn("step", _sub(v, _c(extent)))))    # not (v > extent)
            clamped = _min(_max(v, _c(0.0)), _c(extent - 1))
            return core.Mul(inside, _tent(_sub(clamped, _real_of(q))))
        return element

    wy = build((K, PH, SR, H), axis_weight(0, H), [r])
    wx = build((K, PW, SR, W), axis_weight(1, W), [r])

    # bsel[n, b] = [int(rois[n, 0]) == b], int() truncating toward zero (C float -> int):
    #   [b <= v < b + 1] + [b == 0] * [-1 < v < 0]
    # so row 0 covers the open interval (-1, 1) and rows b >= 1 cover [b, b + 1).
    # [b == 0] is relu(1 - b) for the integer b >= 0.
    def batch_sel(n, b):
        v = roi(n, 0)
        rb = _real_of(b)
        main = core.Mul(_not(core.Fn("step", _sub(rb, v))),                    # not (v < b)
                        core.Fn("step", _sub(core.Add(rb, _c(1.0)), v)))       # v < b + 1
        neg = core.Mul(core.Fn("step", core.Add(v, _c(1.0))),                   # v > -1
                       core.Fn("step", core.Neg(v)))                            # v < 0
        is_zero = core.Fn("relu", _sub(_c(1.0), rb))                            # [b == 0]
        return core.Add(main, core.Mul(is_zero, neg))

    bsel = build((K, B), batch_sel, [r])

    def out(n, c, ph, pw):
        iy, ix, b, h, w = (fresh(v) for v in ("iy", "ix", "b", "h", "w"))
        IY, IX, Bv, Hv, Wv = (core.IVar(v) for v in (iy, ix, b, h, w))
        pix = core.Mul(core.Mul(core.Read(x_in.name, (Bv, c, Hv, Wv)), core.Read(wy.name, (n, ph, IY, Hv))),
                       core.Read(wx.name, (n, pw, IX, Wv)))
        inner = core.Sum(h, H, core.Sum(w, W, pix))
        per_b = core.Sum(b, B, core.Mul(core.Read(bsel.name, (n, Bv)), inner))
        total = core.Sum(iy, SR, core.Sum(ix, SR, per_b))
        return core.Mul(total, _c(1.0 / (SR * SR)))

    return Tensor(build((K, C, PH, PW), out, [x_in, wy, wx, bsel]))


# rois (b, x1, y1, x2, y2) in input-image coordinates (feature map = image * 0.5):
#   roi 0: batch 0, inside the map;
#   roi 1: batch 1, sticks out on every side (samples with y, x < -1 or > 5 give 0; samples in
#          [-1, 0] and [4, 5] are clamped);
#   roi 2: batch 1, malformed (smaller than one feature pixel: forced to 1 x 1).
ROIS = np.array([[0.0, 1.0, 1.5, 7.0, 9.0],
                 [1.0, -5.0, -3.0, 13.0, 14.0],
                 [1.0, 4.0, 4.5, 4.5, 5.0]], dtype=np.float32)

roi_align(lm.rand(B, C, H, W), lm.tensor(ROIS))
