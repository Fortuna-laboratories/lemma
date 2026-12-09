"""torch.nn.functional.nll_loss backward on CUDA: input [N, C], class weights, reduction='mean'.

Written from the definition of nll_loss (PyTorch docs), not from the kernel:

    loss = sum_n w[y_n] * (-x[n, y_n]) / sum_n w[y_n]       (y_n != ignore_index terms only)

so with total_weight = sum_n w[y_n] (saved by the forward and passed to the backward as an input,
as aten::nll_loss_backward takes it) and the scalar incoming gradient g = grad_output,

    grad_input[n, c] = -w[c] * g / total_weight   if c == y_n
                       0                          otherwise

A row whose target is ignore_index (-100 by default) gets no nonzero entry: c == y_n never holds.

Lemma has no scatter / one_hot on its PyTorch-style surface, so the tensor is built from core
nodes: the index tensor `target` read at the row (`IRead`) compared with the column (`Select`).
grad_output and total_weight are 0-dim tensors in PyTorch; here they are [1] tensors.
"""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build

N = 33     # batch (nframe): > 32 so the 32-thread block strides over the rows twice
C = 5      # classes (ndim == n_classes)


@lm.compile
def nll_loss_backward(grad_output, target, weight, total_weight):
    go, y, w, tw = grad_output._v, target._v, weight._v, total_weight._v

    def element(n, c):
        g = core.Neg(core.Mul(core.Read(go.name, (core.IConst(0),)),
                              core.Fn("recip", core.Read(tw.name, (core.IConst(0),)))))
        val = core.Mul(core.Read(w.name, (c,)), g)
        return core.Select(core.IRead(y.name, (n,)), c, val, core.Const(0.0))

    return Tensor(build((N, C), element, [go, y, w, tw]))


rng = np.random.default_rng(0)
tgt = rng.integers(0, C, size=N)
wt = np.random.default_rng(1).random(C).astype(np.float32) + 0.5
nll_loss_backward(lm.rand(1), lm.tensor(tgt), lm.tensor(wt), lm.tensor(np.array([float(wt[tgt].sum())], dtype=np.float32)))
