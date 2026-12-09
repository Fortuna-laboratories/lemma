"""causal-conv1d forward (causal_conv1d_fn with bias, activation="silu", no seq_idx, no
initial_states), channel-first layout x [batch, dim, seqlen], weight [dim, width], bias [dim].

Written from the reference `causal_conv1d_ref` (causal_conv1d/causal_conv1d_interface.py at the
same commit), not from the kernel:

    out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)[..., :seqlen]
    out = F.silu(out)

i.e. a depthwise convolution over a sequence padded with width - 1 zeros on the left:

    xpad[b, c, p]  = 0 for p < width - 1, x[b, c, p - (width - 1)] otherwise
    out[b, c, l]   = bias[c] + sum_k weight[c, k] * xpad[b, c, l + k]       (k < width)
    ret[b, c, l]   = silu(out[b, c, l]) = out / (1 + exp(-out))

Lemma has no F.pad / torch.cat and its index arithmetic has no subtraction, so xpad is built
element by element with core: positions p < width - 1 are Selects to 0, and the read of x is at
(p + seqlen - (width - 1)) % seqlen, which is p - (width - 1) wherever it is used (p >= width - 1)
and a valid in-bounds position (masked out) elsewhere. The parameters are named x_ptr, weight_ptr,
bias_ptr after the fields of upstream's ConvParamsBase that the kernel reads them through.
"""
import lemma as lm
import lemma.nn.functional as F
from lemma import core
from lemma.tensor import Tensor, build

BATCH, DIM, SEQLEN, WIDTH = 2, 2, 516, 4


def _pad_left(x, n):
    """xpad[b, c, p] = 0 for p < n, x[b, c, p - n] for p >= n (p < seqlen + n)."""
    B, C, L = x.shape
    v = x._v

    def element(b, c, p):
        shifted = core.IBin("%", core.IBin("+", p, core.IConst(L - n)), core.IConst(L))
        e = core.Read(v.name, (b, c, shifted))
        for q in range(n):
            e = core.Select(p, core.IConst(q), core.Const(0.0), e)
        return e

    return Tensor(build((B, C, L + n), element, [v]))


@lm.compile
def causal_conv1d_fwd(x_ptr, weight_ptr, bias_ptr):
    B, C, L = x_ptr.shape
    W = weight_ptr.shape[1]
    xpad = _pad_left(x_ptr, W - 1)
    out = None
    for k in range(W):
        term = xpad.narrow(2, k, L) * weight_ptr[:, k].unflatten(0, (C, 1))
        out = term if out is None else out + term
    out = out + bias_ptr.unflatten(0, (C, 1))
    return F.silu(out)


# batch 2 (grid.x 2), dim 2 (grid.y 2), seqlen 516 (multiple of kNElts = 4 so the vector-load
# path runs; two chunks of kChunkSize = 128 * 4 = 512, the second partial: one vector), width 4.
causal_conv1d_fwd(lm.rand(BATCH, DIM, SEQLEN), lm.rand(DIM, WIDTH), lm.rand(DIM))
