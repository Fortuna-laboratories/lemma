"""One post-norm Transformer encoder block with a pooled classification head.

Input is one sequence of eight continuous token embeddings. Learned absolute
positions are added before three-head bidirectional self-attention. Both
residual branches have affine layer normalization. Inference uses no dropout.
"""
import numpy as np

import lemma as lm
from lemma.nn import functional as F
from lemma.types import einsum
from examples.small_architectures import Case


def _layer_norm(x, gain, bias):
    centered = x - x.mean(-1, keepdim=True)
    variance = (centered * centered).mean(-1, keepdim=True)
    return centered / (variance + 1e-5).sqrt() * gain + bias


def encoder(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
            down_bias, gain2, bias2, classifier, class_bias):
    x = x + positions
    q = einsum("t d, d h k -> h t k", x, wq)
    k = einsum("s d, d h k -> h s k", x, wk)
    v = einsum("s d, d h k -> h s k", x, wv)
    scores = einsum("h t k, h s k -> h t s", q, k) * (wq.shape[-1] ** -0.5)
    heads = einsum("h t s, h s k -> h t k", F.softmax(scores, -1), v)
    attention = einsum("h t k, h k d -> t d", heads, wo)
    x = _layer_norm(x + attention, gain1, bias1)
    ff = (x @ up + up_bias).relu() @ down + down_bias
    return _layer_norm(x + ff, gain2, bias2).mean(0) @ classifier + class_bias


def _numpy_encoder(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                   down_bias, gain2, bias2, classifier, class_bias):
    def norm(a, gain, bias):
        return (a - a.mean(axis=-1, keepdims=True)) / np.sqrt(a.var(axis=-1, keepdims=True) + 1e-5) * gain + bias

    x = x + positions
    parts = []
    for h in range(wq.shape[1]):
        q, k, v = (x @ w[:, h, :] for w in (wq, wk, wv))
        scores = q @ k.T / np.sqrt(q.shape[-1])
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        parts.append((exp / exp.sum(axis=-1, keepdims=True)) @ v)
    attention = np.concatenate(parts, axis=-1) @ wo.reshape(-1, x.shape[-1])
    hidden = norm(x + attention, gain1, bias1)
    ff = np.maximum(0, hidden @ up + up_bias) @ down + down_bias
    return norm(hidden + ff, gain2, bias2).mean(axis=0) @ classifier + class_bias


class _EncoderCase(Case):
    def inputs(self, seed):
        rng = np.random.default_rng(seed)
        width = self.shapes[0][-1]
        hidden = self.shapes[8][-1]
        # Fan-in scaling keeps attention and the feed-forward layer in a
        # numerically useful range across independently drawn weights.
        scales = (1, .1, width ** -.5, width ** -.5, width ** -.5, width ** -.5,
                  .1, .1, width ** -.5, .1, hidden ** -.5, .1, .1, .1, width ** -.5, .1)
        return tuple(lm.tensor(rng.normal(1 if i in (6, 12) else 0, scale, shape))
                     for i, (shape, scale) in enumerate(zip(self.shapes, scales, strict=True)))


def case():
    tokens, heads, depth, width, hidden, classes = 8, 3, 64, 192, 768, 10
    qkv = (width, heads, depth)
    shapes = ((tokens, width), (tokens, width), qkv, qkv, qkv, (heads, depth, width),
              (width,), (width,), (width, hidden), (hidden,), (hidden, width), (width,),
              (width,), (width,), (width, classes), (classes,))
    return _EncoderCase("transformer_encoder", encoder, shapes, _numpy_encoder)
