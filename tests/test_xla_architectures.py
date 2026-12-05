"""The repository's Lemma models that have a JAX reference, proved against it.

`examples/jax_architectures.py` holds a JAX version of each small layer and historical
classifier (the jax.jit baselines of the benchmarks). Here `xla.compile` traces each Lemma
model, lowers its JAX version to StableHLO at the same shapes, reads it back, and Bend must
prove the two equal before XLA runs anything.

All nine are proved at the default search budget. The two programs lower independently and
name their intermediates differently; `recur.align` matches them by structure, and the
matched tensors become common cut points for the proof. (The ResNet, which averages its 6x6
map with one `jnp.mean` over both axes where the Lemma model averages one axis and then the
other, is proved too: 1/6 * 1/6 = 1/36 is a product of constants the prover states.)
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lemma import verify, xla  # noqa: E402
from examples import historical_architectures, small_architectures  # noqa: E402
from examples.jax_architectures import MODELS, conv  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")

CASES = {c.name: c for c in (*small_architectures.cases(), *historical_architectures.cases())}

# Proved as written. `streaming_sum_pool` is traced flat: Lemma does not read its Python loop as
# equations (it runs on the interpreter in the benchmarks), so its rows are compared one by one.
PROVED = ("linear_readout", "residual_mlp", "attention_pool", "temporal_conv", "streaming_sum_pool",
          "mnist_mlp", "lenet_mnist", "image_resnet", "transformer_encoder")
# Refused as written: false negatives of the proof search.
REFUSED = ()


def as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


def compiled(name, jax_fn):
    case = CASES[name]
    f = xla.compile(case.model, jax_fn, loops=False)
    args = case.inputs(0)
    f(*args)
    return f, args


def test_every_model_with_a_jax_reference_is_tried():
    assert set(MODELS) == set(PROVED) | set(REFUSED)


@pytest.mark.parametrize("name", PROVED)
def test_the_jax_reference_is_proved_and_xla_runs_it(name):
    f, args = compiled(name, MODELS[name])
    assert f.status == "verified", f.last.detail
    case = CASES[name]
    for got, want in zip(as_tuple(f(*args)), as_tuple(case.expected(*args)), strict=True):   # XLA's executable
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", REFUSED)
def test_the_others_are_refused_as_written(name):
    with pytest.raises(verify.Rejected, match="not proved equal"):
        compiled(name, MODELS[name])


def image_resnet_two_means(x, stem, a1, a2, b1, b2, head, bias):
    h = jax.nn.relu(conv(x, stem))
    for first, second in ((a1, a2), (b1, b2)):
        residual = conv(jax.nn.relu(conv(h, first)), second)
        h = jax.nn.relu(h[:, :, 2:-2, 2:-2] + residual)
    return h.mean(-1).mean(-1) @ head + bias                 # one axis, then the other, as the Lemma model


def transformer_encoder_einsum(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                                    down_bias, gain2, bias2, classifier, class_bias):
    def mean(a):
        return a.mean(axis=-1, keepdims=True)

    def norm(a, gain, bias):
        centered = a - mean(a)
        return centered * jax.lax.rsqrt(mean(centered * centered) + 1e-5) * gain + bias

    x = x + positions
    q, k, v = (jnp.einsum("td,dhk->thk", x, w) for w in (wq, wk, wv))
    scores = jnp.einsum("thk,shk->hts", q, k) * (q.shape[-1] ** -0.5)
    attention = jnp.einsum("hts,shk->thk", jax.nn.softmax(scores, axis=-1), v)
    x = norm(x + jnp.einsum("thk,hkd->td", attention, wo), gain1, bias1)
    ff = jax.nn.relu(x @ up + up_bias) @ down + down_bias
    return norm(x + ff, gain2, bias2).mean(0) @ classifier + class_bias


def transformer_encoder_unscaled(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias,
                                 down, down_bias, gain2, bias2, classifier, class_bias):
    """The encoder with the attention logits left unscaled: the same shape, other numbers."""
    def norm(a, gain, bias):
        centered = a - a.mean(axis=-1, keepdims=True)
        return centered * jax.lax.rsqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5) * gain + bias

    x = x + positions
    q, k, v = (jnp.einsum("td,dhk->thk", x, w) for w in (wq, wk, wv))
    scores = jnp.einsum("thk,shk->hts", q, k)                 # no 1 / sqrt(head width)
    attention = jnp.einsum("hts,shk->thk", jax.nn.softmax(scores, axis=-1), v)
    x = norm(x + jnp.einsum("thk,hkd->td", attention, wo), gain1, bias1)
    ff = jax.nn.relu(x @ up + up_bias) @ down + down_bias
    return norm(x + ff, gain2, bias2).mean(0) @ classifier + class_bias


def test_the_encoder_with_a_wrong_attention_is_refused():
    # The structural match proposes the attention output anyway; Bend rejects its equality.
    with pytest.raises(verify.Rejected, match="not proved equal"):
        compiled("transformer_encoder", transformer_encoder_unscaled)


def test_the_resnet_with_two_means_is_proved():
    f, args = compiled("image_resnet", image_resnet_two_means)
    assert f.status == "verified", f.last.detail
    np.testing.assert_allclose(f(*args).numpy(), CASES["image_resnet"].expected(*args), rtol=1e-4, atol=1e-5)


def test_the_encoder_with_einsum_attention_is_proved():
    # The same model with attention spelled out: the two programs still name no tensor
    # alike, and the structural alignment finds the cut points.
    f, args = compiled("transformer_encoder", transformer_encoder_einsum)
    assert f.status == "verified", f.last.detail
    np.testing.assert_allclose(f(*args).numpy(), CASES["transformer_encoder"].expected(*args), rtol=1e-4, atol=1e-5)
