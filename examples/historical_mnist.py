"""Forward workloads for 28×28 grayscale images with ten digit logits.

The LeNet-style variant uses valid convolutions, ReLU and 2×2 average pooling.
"""
import numpy as np

from lemma import core
from lemma.tensor import Tensor, build

from examples.historical_resnet import ImageClassifierCase, conv_valid


def mnist_mlp(x, hidden, hidden_bias, readout, readout_bias):
    return (x.flatten(1) @ hidden + hidden_bias).relu() @ readout + readout_bias


def _mlp_reference(x, hidden, hidden_bias, readout, readout_bias):
    h = np.maximum(0, x.reshape(len(x), -1) @ hidden + hidden_bias)
    return h @ readout + readout_bias


def _channel_bias(x, bias):
    v, b = x._v, bias._v

    def element(n, c, h, w):
        return core.add(core.Read(v.name, (n, c, h, w)), core.Read(b.name, (c,)))

    return Tensor(build(x.shape, element, [v, b]))


def _average_pool(x):
    batch, channels, height, width = x.shape
    shape = batch, channels, height // 2, width // 2

    def element(n, c, h, w):
        row = core.iadd(core.imul(h, core.IConst(2)), core.IVar("dy"))
        col = core.iadd(core.imul(w, core.IConst(2)), core.IVar("dx"))
        pixel = core.Read(x._v.name, (n, c, row, col))
        return core.mul(core.Const(0.25), core.Sum("dy", 2, core.Sum("dx", 2, pixel)))

    return Tensor(build(shape, element, [x._v]))


def lenet(x, k1, b1, k2, b2, w3, b3, w4, b4, w5, b5):
    x = _average_pool(_channel_bias(conv_valid(x, k1), b1).relu())
    x = _average_pool(_channel_bias(conv_valid(x, k2), b2).relu())
    h = (x.flatten(1) @ w3 + b3).relu()
    return ((h @ w4 + b4).relu() @ w5) + b5


def _lenet_reference(x, k1, b1, k2, b2, w3, b3, w4, b4, w5, b5):
    for kernel, bias in ((k1, b1), (k2, b2)):
        patches = np.lib.stride_tricks.sliding_window_view(x, kernel.shape[-2:], axis=(2, 3))
        x = np.maximum(0, np.einsum("bchwij,ocij->bohw", patches, kernel) + bias[:, None, None])
        n, c, h, w = x.shape
        x = x.reshape(n, c, h // 2, 2, w // 2, 2).mean(axis=(3, 5))
    h = np.maximum(0, x.reshape(len(x), -1) @ w3 + b3)
    return np.maximum(0, h @ w4 + b4) @ w5 + b5


def cases():
    image = (1, 1, 28, 28)
    mlp_shapes = (image, (784, 128), (128,), (128, 10), (10,))
    lenet_shapes = (image, (6, 1, 5, 5), (6,), (16, 6, 5, 5), (16,),
                    (256, 120), (120,), (120, 84), (84,), (84, 10), (10,))
    return (
        ImageClassifierCase("mnist_mlp", mnist_mlp, mlp_shapes, _mlp_reference),
        ImageClassifierCase("lenet_mnist", lenet, lenet_shapes, _lenet_reference),
    )
