"""Equivalent PyTorch forward passes for the small-architecture suite."""
import torch.nn.functional as F


def linear_readout(x, weight):
    return (x * weight).sum(-1)


def residual_mlp(x, up, bias, down):
    return x + ((x @ up + bias).relu() @ down)


def attention_pool(x, query):
    scores = x @ query
    return (F.softmax(scores, dim=0) * x).sum(0)


def temporal_conv(x, taps):
    return x[:, :-2] * taps[0] + x[:, 1:-1] * taps[1] + x[:, 2:] * taps[2]


def streaming_sum_pool(x):
    return tuple(x[:, end - 3:end].sum(1) for end in range(3, x.shape[1]))


MODELS = {
    'linear_readout': linear_readout,
    'residual_mlp': residual_mlp,
    'attention_pool': attention_pool,
    'temporal_conv': temporal_conv,
    'streaming_sum_pool': streaming_sum_pool,
}
