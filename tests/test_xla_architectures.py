"""The repository's Lemma models that have a JAX reference, proved against it.

`examples/jax_architectures.py` holds a JAX version of each small layer and historical
classifier (the jax.jit baselines of the benchmarks). Here `xla.compile` traces each Lemma
model, lowers its JAX version to StableHLO at the same shapes, reads it back, and Bend must
prove the two equal before XLA runs anything.

As written, seven of the nine are proved. The ResNet and the transformer encoder are refused.
Both take means with `jnp.mean`, which divides by the number of elements (36 for the ResNet's
6x6 map, 192 for the encoder's width), while Lemma's `mean` multiplies by the FP32 number
nearest the reciprocal: a different real number, and the proof is over the reals.

For the ResNet that is the only obstacle: with its means written as Lemma writes them it is
proved. The encoder has two more, both of the proof search rather than of the reading: written
with `jax.nn.dot_product_attention` it was not proved even with 100 times the default search
(a false negative), and with the attention spelled with einsum, as the Lemma model spells it,
it is proved with 100 times the default search.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lemma import autoprove, verify, xla  # noqa: E402
from examples import historical_architectures, small_architectures  # noqa: E402
from examples.jax_architectures import MODELS, conv  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")

CASES = {c.name: c for c in (*small_architectures.cases(), *historical_architectures.cases())}

# Proved as written. `streaming_sum_pool` is traced flat: Lemma does not read its Python loop as
# equations (it runs on the interpreter in the benchmarks), so its rows are compared one by one.
PROVED = ("linear_readout", "residual_mlp", "attention_pool", "temporal_conv", "streaming_sum_pool",
          "mnist_mlp", "lenet_mnist")
# Refused as written: a jnp.mean over a count that is not a power of two.
MEANS = ("image_resnet", "transformer_encoder")


def as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


def compiled(name, jax_fn):
    case = CASES[name]
    f = xla.compile(case.model, jax_fn, loops=False)
    args = case.inputs(0)
    f(*args)
    return f, args


def test_every_model_with_a_jax_reference_is_tried():
    assert set(MODELS) == set(PROVED) | set(MEANS)


@pytest.mark.parametrize("name", PROVED)
def test_the_jax_reference_is_proved_and_xla_runs_it(name):
    f, args = compiled(name, MODELS[name])
    assert f.status == "verified", f.last.detail
    case = CASES[name]
    for got, want in zip(as_tuple(f(*args)), as_tuple(case.expected(*args)), strict=True):   # XLA's executable
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", MEANS)
def test_the_models_with_a_dividing_mean_are_refused(name):
    count, lemma_factors = {"image_resnet": (36, 2), "transformer_encoder": (192, 1)}[name]
    side = round(count ** (1 / lemma_factors))
    # Lemma's mean multiplies by float32(1/n) for each axis it averages; jnp.mean divides by n
    assert float(np.float32(1 / side)) ** lemma_factors != 1 / count
    with pytest.raises(verify.Rejected, match="not proved equal"):
        compiled(name, MODELS[name])


def image_resnet_lemma_means(x, stem, a1, a2, b1, b2, head, bias):
    h = jax.nn.relu(conv(x, stem))
    for first, second in ((a1, a2), (b1, b2)):
        residual = conv(jax.nn.relu(conv(h, first)), second)
        h = jax.nn.relu(h[:, :, 2:-2, 2:-2] + residual)
    # h.mean(-1).mean(-1), as the Lemma model takes it
    return ((h.sum(-1) * (1 / h.shape[-1])).sum(-1) * (1 / h.shape[-2])) @ head + bias


def transformer_encoder_lemma_means(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                                    down_bias, gain2, bias2, classifier, class_bias):
    def mean(a):
        return a.sum(axis=-1, keepdims=True) * (1 / a.shape[-1])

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


def test_the_resnet_with_its_means_written_as_lemma_writes_them_is_proved():
    f, args = compiled("image_resnet", image_resnet_lemma_means)
    assert f.status == "verified", f.last.detail
    np.testing.assert_allclose(f(*args).numpy(), CASES["image_resnet"].expected(*args), rtol=1e-4, atol=1e-5)


def test_the_encoder_with_its_means_written_as_lemma_writes_them_is_proved(monkeypatch):
    # The whole output is one equation (no tensor of the JAX program is named like one of the
    # Lemma model's), which takes more than the default 2,048 search steps.
    monkeypatch.setattr(autoprove, "SEARCH", 100 * autoprove.SEARCH)
    f, args = compiled("transformer_encoder", transformer_encoder_lemma_means)
    assert f.status == "verified", f.last.detail
    np.testing.assert_allclose(f(*args).numpy(), CASES["transformer_encoder"].expected(*args), rtol=1e-4, atol=1e-5)
