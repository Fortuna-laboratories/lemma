"""Small forward-pass workloads with independent NumPy reference implementations."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import lemma as lm
from examples.rolling_sum import replay
from lemma.nn import functional as F


def linear_readout(x, weight):
    """One linear score per example, expressed as a fusible multiply and sum."""
    return (x * weight).sum(-1)


def residual_mlp(x, up, bias, down):
    return x + ((x @ up + bias).relu() @ down)


def attention_pool(x, query):
    """One learned query scores a sequence, then pools its features."""
    scores = x @ query
    return (F.softmax(scores, dim=0) * x).sum(0)


def temporal_conv(x, taps):
    """A three-tap depthwise causal filter on positions with a complete window."""
    return x[:, :-2] * taps[0] + x[:, 1:-1] * taps[1] + x[:, 2:] * taps[2]


def _readout_reference(x, weight):
    return x @ weight


def _mlp_reference(x, up, bias, down):
    hidden = np.maximum(0, x @ up + bias)
    return x + hidden @ down


def _attention_reference(x, query):
    scores = (x @ query).ravel()
    weights = np.exp(scores - scores.max())
    return weights @ x / weights.sum()


def _conv_reference(x, taps):
    windows = np.lib.stride_tricks.sliding_window_view(x, len(taps), axis=1)
    return np.einsum("btck,kc->btc", windows, taps)


def _rolling_sum_reference(x):
    # The output at position t consumes t-3, t-2 and t-1.
    return tuple(x[:, t - 3:t, :].sum(axis=1) for t in range(3, x.shape[1]))


@dataclass(frozen=True)
class Case:
    name: str
    model: Callable
    shapes: tuple[tuple[int, ...], ...]
    numpy_model: Callable
    keeps_loops: bool = False     # compiled with its loops kept: runs on the CPU interpreter

    def inputs(self, seed):
        rng = np.random.default_rng(seed)
        return tuple(lm.tensor(rng.normal(scale=0.5, size=shape)) for shape in self.shapes)

    def expected(self, *args):
        return self.numpy_model(*(arg.numpy() for arg in args))


def cases():
    return (
        Case("linear_readout", linear_readout, ((4, 8), (8,)), _readout_reference),
        Case("residual_mlp", residual_mlp, ((3, 4), (4, 7), (7,), (7, 4)), _mlp_reference),
        Case("attention_pool", attention_pool, ((6, 4), (4, 1)), _attention_reference),
        Case("temporal_conv", temporal_conv, ((2, 7, 4), (3, 4)), _conv_reference),
        Case("streaming_sum_pool", replay, ((2, 7, 4),), _rolling_sum_reference,
             keeps_loops=True),
    )
