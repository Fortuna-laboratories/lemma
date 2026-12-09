"""PyTorch depthwise conv2d (F.conv2d with groups = in_channels), forward, with bias.

Written from the operation's definition (torch.nn.Conv2d docs: cross-correlation,
out[n, c, oh, ow] = bias[c] + sum_{kh, kw} weight[c, 0, kh, kw] *
input[n, c / m, oh * stride_h - pad_h + kh * dil_h, ow * stride_w - pad_w + kw * dil_w]),
not from the kernel. Configuration: depthwise multiplier m = 1 (out_channels = in_channels =
groups = 2), kernel 2 x 3 (non-square, so the CUDA path is the generic kernel), stride 1,
padding 0, dilation 1. Lemma has no zero padding / concatenation, so padding is 0 here (see
NOTES.md); the sum over the kernel window is written as a Python loop over (kh, kw) of
shifted windows of the input.
"""
import lemma as lm

N, C, H, W = 2, 2, 3, 4
KH, KW = 2, 3
OH, OW = H - KH + 1, W - KW + 1


@lm.compile
def conv_depthwise2d(input, weight, bias):
    out = None
    for kh in range(KH):
        for kw in range(KW):
            window = input[:, :, kh:kh + OH, kw:kw + OW]            # [N, C, OH, OW]
            w = weight[:, :, kh, kw].unflatten(1, (1, 1))          # [C, 1, 1]
            term = window * w
            out = term if out is None else out + term
    return out + bias.unflatten(0, (C, 1, 1))


conv_depthwise2d(lm.rand(N, C, H, W), lm.rand(C, 1, KH, KW), lm.rand(C))
