"""Prove reordered weighted sums without retrying failed normalizations."""

import pytest

import lemma as lm
from examples.historical_transformer import _layer_norm
from lemma import prove, recur


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")


def _two_way_softmax(scores):
    axes = (slice(None),) * (scores.ndim - 1)
    first, second = scores[(*axes, slice(1))], scores[(*axes, slice(1, None))]
    peak = first + (second - first).relu()
    weights = (scores - peak).exp()
    return weights / weights.sum(-1, keepdim=True)


def attention_norm(x, positions, wq, wk, wv, wo, gain, bias, *, reverse):
    x = x + positions
    q, k, v = (lm.einsum("t d, d h k -> h t k", x, w) for w in (wq, wk, wv))
    scores = lm.einsum("h t k, h s k -> h t s", q, k) * (q.shape[-1] ** -0.5)
    probs = _two_way_softmax(scores)
    if reverse:
        heads = lm.einsum("h s k, h t s -> h t k", v, probs)
    else:
        heads = lm.einsum("h t s, h s k -> h t k", probs, v)
    return _layer_norm(x + lm.einsum("h t k, h k d -> t d", heads, wo), gain, bias)


def expert_mix(x, skip, router, up, hidden_bias, down, output, gain, bias, *, reverse):
    x = _layer_norm(x + skip, gain, bias)
    probs = _two_way_softmax(x @ router)
    hidden = (lm.einsum("t d, e d k -> t e k", x, up) + hidden_bias).relu()
    values = lm.einsum("t e k, e k d -> t e d", hidden, down)
    if reverse:
        mixed = lm.einsum("t e d, t e -> t d", values, probs)
    else:
        mixed = lm.einsum("t e, t e d -> t d", probs, values)
    return _layer_norm(x + mixed @ output, gain, bias)


@pytest.mark.parametrize(("model", "shapes"), [
    pytest.param(attention_norm, ((2, 4), (2, 4), *((4, 1, 4),) * 3, (1, 4, 4), (4,), (4,)),
                 id="attention"),
    pytest.param(expert_mix, ((2, 4), (2, 4), (4, 2), (2, 4, 4), (2, 4), (2, 4, 4), (4, 4), (4,), (4,)),
                 id="expert-mix"),
])
def test_reordered_weighted_sum_with_layer_norm_is_proved(model, shapes, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    args = tuple(lm.rand(*shape) for shape in shapes)

    def trace(reverse):
        fn = lm.compile(model, loops=False)
        fn(*args, reverse=reverse)
        return fn.last.ir

    spec, candidate = trace(False), trace(True)
    # Keep the private names distinct, as they are when the candidate comes from JAX.
    private = {d.name: "c_" + d.name for d in candidate.defs if d.name not in candidate.outputs}
    result = prove.check(spec, recur.rename(candidate, private))
    assert result.ok and result.claim, result.reason
