"""Small ResNet-style classifier with valid 3×3 convolutions and cropped identity shortcuts."""
import numpy as np

import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh
from examples.small_architectures import Case


def conv_valid(x, weight):
    """Dense valid cross-correlation: NCHW input, OIHW weights."""
    batch, channels, height, width = x.shape
    outputs, inputs, kh, kw = weight.shape
    if inputs != channels or kh > height or kw > width:
        raise ValueError("convolution filters must fit the input image and match its channels")

    def element(b, o, h, w):
        c, dy, dx = (fresh('k') for _ in range(3))
        channel, row, col = map(core.IVar, (c, dy, dx))
        pixel = core.Read(x._v.name, (b, channel, core.iadd(h, row), core.iadd(w, col)))
        coeff = core.Read(weight._v.name, (o, channel, row, col))
        return core.Sum(c, channels, core.Sum(dy, kh, core.Sum(dx, kw, core.mul(pixel, coeff))))

    return Tensor(build((batch, outputs, height - kh + 1, width - kw + 1), element, [x._v, weight._v]))


def residual_block(x, first, second):
    residual = conv_valid(conv_valid(x, first).relu(), second)
    return (residual + x[:, :, 2:-2, 2:-2]).relu()


def image_resnet(x, stem, a1, a2, b1, b2, head, bias):
    h = conv_valid(x, stem).relu()
    h = residual_block(h, a1, a2)
    h = residual_block(h, b1, b2)
    return h.mean(-1).mean(-1) @ head + bias


def _numpy_model(x, stem, a1, a2, b1, b2, head, bias):
    def conv(z, w):
        windows = np.lib.stride_tricks.sliding_window_view(z, (3, 3), axis=(-2, -1))
        return np.einsum("bchwij,ocij->bohw", windows, w)
    h = np.maximum(0, conv(x, stem))
    for first, second in ((a1, a2), (b1, b2)):
        residual = conv(np.maximum(0, conv(h, first)), second)
        h = np.maximum(0, h[:, :, 2:-2, 2:-2] + residual)
    return h.mean(axis=(-2, -1)) @ head + bias


class ImageClassifierCase(Case):
    """Sample images and biases at fixed scale and weights at their fan-in scale."""

    def inputs(self, seed):
        rng = np.random.default_rng(seed)
        args = []
        for i, shape in enumerate(self.shapes):
            if i == 0:
                scale = 1.0
            elif len(shape) == 4:
                scale = np.sqrt(2.0 / np.prod(shape[1:]))
            elif len(shape) == 2:
                scale = 1.0 / np.sqrt(shape[0])
            else:
                scale = 0.05
            args.append(lm.tensor(rng.normal(scale=scale, size=shape)))
        return tuple(args)


def case():
    block_weight = (8, 8, 3, 3)
    shapes = ((1, 3, 16, 16), (8, 3, 3, 3)) + (block_weight,) * 4 + ((8, 10), (10,))
    return ImageClassifierCase("image_resnet", image_resnet, shapes, _numpy_model)
