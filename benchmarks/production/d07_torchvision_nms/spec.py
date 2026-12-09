"""torchvision nms (CUDA path), the part the two kernels compute: greedy non-maximum suppression
over boxes already sorted by descending score, iou_threshold = 0.5.

Written from the operation's definition (torchvision.ops.nms docs: "iteratively removes
lower scoring boxes which have an IoU greater than iou_threshold with another (higher scoring)
box"; the CPU reference torchvision/csrc/ops/cpu/nms_kernel.cpp), not from the kernel.
For boxes b[0..N-1] in (x1, y1, x2, y2) form, sorted by score (the host does the sort):

    IoU(a, b) = inter / (area(a) + area(b) - inter),
    inter     = relu(min(a.x2, b.x2) - max(a.x1, b.x1)) * relu(min(a.y2, b.y2) - max(a.y1, b.y1))
    keep[i]   = 1 iff no j < i has keep[j] = 1 and IoU(b[j], b[i]) > iou_threshold

The sequential decision is written as a recurrence over the boxes (a core.Scan): row t of
`state` holds the keep flags of boxes 0..t-1 (0 for the boxes not yet decided); row t + 1
decides box t as 1 - max_j(state[t, j] * over[j, t]) (the undecided j >= t contribute 0).
The output is the keep mask over the sorted boxes as reals 0 / 1 (upstream: a bool tensor,
after which the host does masked_select(order, keep)).

Spec gaps (see NOTES.md):
- the score sort (host, stable_helpers::sort), index_select of the boxes, and the final
  masked_select (data-dependent output length) are not expressible: the spec starts from the
  sorted boxes and ends at the keep mask, which is exactly what the two kernels compute.
- the output is bool in upstream; here a real 0 / 1. The comparison `> threshold` is step().
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

N = 65                 # boxes: 65 = 64 + 1 gives two 64-box column blocks (threadsPerBlock = 64)
THR = 0.5              # iou_threshold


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


@lm.compile
def nms(boxes):
    bx = boxes._v

    def c(n, k):
        return core.Read(bx.name, (n, _i(k)))

    # over[j, i] = [IoU(box j, box i) > THR]
    def over_el(j, i):
        w = core.Fn("relu", _sub(_min(c(j, 2), c(i, 2)), _max(c(j, 0), c(i, 0))))
        h = core.Fn("relu", _sub(_min(c(j, 3), c(i, 3)), _max(c(j, 1), c(i, 1))))
        inter = core.Mul(w, h)
        sa = core.Mul(_sub(c(j, 2), c(j, 0)), _sub(c(j, 3), c(j, 1)))
        sb = core.Mul(_sub(c(i, 2), c(i, 0)), _sub(c(i, 3), c(i, 1)))
        iou = core.Mul(inter, core.Fn("recip", _sub(core.Add(sa, sb), inter)))
        return core.Fn("step", _sub(iou, _c(THR)))

    over = build((N, N), over_el, [bx])

    # state[t, k]: keep flag of box k once boxes 0 .. t-1 are decided (0 if k >= t).
    def state_el(t, k):
        j = fresh("j")
        suppressed = core.Max(j, N, core.Mul(core.Prev((core.IVar(j),)), core.Read(over.name, (core.IVar(j), t))),
                              _c(0.0))
        step = core.Add(core.Prev((k,)), core.Select(k, t, _sub(_c(1.0), suppressed), _c(0.0)))
        return core.Scan(_c(0.0), step)

    state = build((N + 1, N), state_el, [over])
    return Tensor(build((N,), lambda k: core.Read(state.name, (_i(N), k)), [state]))


# Valid boxes (x1 < x2, y1 < y2) in a 10 x 10 frame, sizes 1..4, so many pairs overlap.
_rng = np.random.default_rng(0)
_xy = _rng.uniform(0.0, 8.0, size=(N, 2))
_wh = _rng.uniform(1.0, 4.0, size=(N, 2))
BOXES = np.concatenate([_xy, _xy + _wh], axis=1).astype(np.float32)

nms(lm.tensor(BOXES))
