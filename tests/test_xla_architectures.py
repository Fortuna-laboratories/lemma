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
import inspect

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lemma import compiler, prove, prover_overlay, stablehlo, verify, xla  # noqa: E402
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


def _pair(candidate):
    """(the traced Lemma model, the candidate read against it), without running either."""
    case = CASES["transformer_encoder"]
    args = case.inputs(0)
    comp = compiler.Compiled(case.model, loops=False, options=None)
    bound = dict(zip(inspect.signature(case.model).parameters, args))
    cells, _, opaque = comp._discover(bound)
    assert opaque is None
    _, kernel = comp._trace(args, {}, bound, cells)
    spec = kernel.ir
    lowered, params = xla.lower(candidate, spec)
    return spec, stablehlo.lift(lowered.as_text(), spec, params)


def test_the_encoder_proof_replays_with_the_original_claim():
    spec, candidate = _pair(MODELS["transformer_encoder"])
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
    assert result.claim == prove.claim(spec, candidate).text
    replay = prove.check(spec, candidate, result.certificate)
    assert replay.ok and replay.claim == result.claim, replay.reason


def two_block_encoder(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                      down_bias, gain2, bias2, classifier, class_bias):
    """Two post-norm blocks with the same weights, then the pooled classifier."""
    from lemma.nn import functional as F
    from lemma.types import einsum

    def norm(a, gain, bias):
        centered = a - a.mean(-1, keepdim=True)
        variance = (centered * centered).mean(-1, keepdim=True)
        return centered / (variance + 1e-5).sqrt() * gain + bias

    x = x + positions
    for _ in range(2):
        q = einsum("t d, d h k -> h t k", x, wq)
        k = einsum("s d, d h k -> h s k", x, wk)
        v = einsum("s d, d h k -> h s k", x, wv)
        scores = einsum("h t k, h s k -> h t s", q, k) * (wq.shape[-1] ** -0.5)
        heads = einsum("h t s, h s k -> h t k", F.softmax(scores, -1), v)
        x = norm(x + einsum("h t k, h k d -> t d", heads, wo), gain1, bias1)
        ff = (x @ up + up_bias).relu() @ down + down_bias
        x = norm(x + ff, gain2, bias2)
    return x.mean(0) @ classifier + class_bias


def two_block_encoder_jax(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                          down_bias, gain2, bias2, classifier, class_bias):
    def norm(a, gain, bias):
        centered = a - a.mean(axis=-1, keepdims=True)
        return centered * jax.lax.rsqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5) * gain + bias

    x = x + positions
    for _ in range(2):
        q, k, v = (jnp.einsum("td,dhk->thk", x, w) for w in (wq, wk, wv))
        attention = jax.nn.dot_product_attention(q, k, v)
        x = norm(x + jnp.einsum("thk,hkd->td", attention, wo), gain1, bias1)
        ff = jax.nn.relu(x @ up + up_bias) @ down + down_bias
        x = norm(x + ff, gain2, bias2)
    return x.mean(0) @ classifier + class_bias


def test_the_encoder_is_proved_through_a_prover_overlay(tmp_path):
    overlay = prover_overlay.propose_proof(tmp_path / "prover", _quiet=True)
    try:
        f, args = compiled("transformer_encoder", MODELS["transformer_encoder"])
        assert f.status == "verified", f.last.detail
    finally:
        prover_overlay.reset_prover()


def test_two_blocks_are_proved():
    args = CASES["transformer_encoder"].inputs(0)
    f = xla.compile(two_block_encoder, two_block_encoder_jax, loops=False)
    out = f(*args)
    want = two_block_encoder_jax(*(a.numpy() for a in args))
    np.testing.assert_allclose(out.numpy(), want, rtol=1e-4, atol=1e-5)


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
