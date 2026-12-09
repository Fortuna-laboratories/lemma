"""OpenFold attn_softmax_inplace_forward_: softmax along the last dimension, written in place.

Written from the op's definition, not from the kernel. OpenFold uses the kernel as a drop-in for
`torch.softmax(t, dim=-1)` (openfold/model/primitives.py `softmax_no_cast` / `_attention`; the
kernel's own test tests/test_kernels.py compares it against `torch.nn.functional.softmax(x, -1)`),
viewing the tensor as `rows = numel / cols` rows of `cols` elements. PyTorch's reference
decomposition (torch/_refs `softmax`) is the max-shifted form
`exp(a - amax(a, -1)) / sum(exp(a - amax(a, -1)), -1)`, which lemma.nn.functional.softmax is.

The kernel overwrites `input`; the spec returns the result as `ret` and the kernel declares
`// lemma: update ret input` (ret is input's own memory after the launch).
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def attn_softmax_inplace(input):
    return F.softmax(input, -1)


# rows = 6, cols = 33: grid (6 + 3) / 4 = 2 blocks of 128 threads (4 warps, one row each); the
# second block has 2 live rows and 2 warps past `rows`. cols_per_thread = (33 + 31) / 32 = 2,
# last_y = 33 / 2 = 16: lanes 0-15 take 2 columns, lane 16 takes 1, lanes 17-31 take none.
attn_softmax_inplace(lm.rand(6, 33))
