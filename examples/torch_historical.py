"""Equivalent PyTorch forward passes for the historical compiler benchmark."""
import torch.nn.functional as F


def mnist_mlp(x, hidden, hidden_bias, readout, readout_bias):
    return (x.flatten(1) @ hidden + hidden_bias).relu() @ readout + readout_bias


def lenet_mnist(x, k1, b1, k2, b2, w3, b3, w4, b4, w5, b5):
    x = F.avg_pool2d(F.conv2d(x, k1, b1).relu(), 2)
    x = F.avg_pool2d(F.conv2d(x, k2, b2).relu(), 2)
    x = (x.flatten(1) @ w3 + b3).relu()
    return (x @ w4 + b4).relu() @ w5 + b5


def image_resnet(x, stem, a1, a2, b1, b2, head, bias):
    h = F.conv2d(x, stem).relu()
    for first, second in ((a1, a2), (b1, b2)):
        residual = F.conv2d(F.conv2d(h, first).relu(), second)
        h = (h[:, :, 2:-2, 2:-2] + residual).relu()
    return h.mean(dim=(2, 3)) @ head + bias


def transformer_encoder(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                        down_bias, gain2, bias2, classifier, class_bias):
    x = x + positions
    tokens, width = x.shape
    _, heads, depth = wq.shape

    def project(weight):
        projected = x @ weight.reshape(width, heads * depth)
        return projected.reshape(tokens, heads, depth).transpose(0, 1).unsqueeze(0)

    attended = F.scaled_dot_product_attention(project(wq), project(wk), project(wv))
    merged = attended.squeeze(0).transpose(0, 1).reshape(tokens, heads * depth)
    x = F.layer_norm(x + merged @ wo.reshape(heads * depth, width), (width,), gain1, bias1)
    ff = (x @ up + up_bias).relu() @ down + down_bias
    return F.layer_norm(x + ff, (width,), gain2, bias2).mean(dim=0) @ classifier + class_bias


MODELS = {
    'mnist_mlp': mnist_mlp,
    'lenet_mnist': lenet_mnist,
    'image_resnet': image_resnet,
    'transformer_encoder': transformer_encoder,
}
