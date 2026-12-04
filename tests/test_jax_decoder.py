"""Check the benchmark's fixed-cache decode against independent full-prefix NumPy models."""
from dataclasses import replace

import numpy as np
import pytest

import test_granite as granite
import test_qwen as qwen


@pytest.mark.parametrize(("reference", "mixture"), [(qwen, "gather"), (granite, "gather"), (granite, "every")],
                         ids=("qwen", "granite-gather", "granite-every"))
def test_jit_prompt_and_cached_decode(reference, mixture):
    jax = pytest.importorskip("jax")
    from examples import jax_decoder

    config = reference.CONFIG
    if reference is granite:
        # Give the toy experts enough weight for earlier tokens to change the greedy choice.
        config = replace(config, embedding_multiplier=1., residual_multiplier=1.)
    weights = reference.random_weights(config, seed=5)
    tokens = reference.TOKENS
    expected = [reference.numpy_logits(config, weights, tokens[:i + 1]).argmax() for i in range(len(tokens))]

    with jax.default_device(jax.devices("cpu")[0]), jax.default_matmul_precision("highest"):
        params = jax_decoder.device_weights(config, weights)
        step = jax_decoder.greedy_step(config, mixture)
        prompt, _ = step(params, np.array(tokens, np.int32), jax_decoder.rotary_tables(config, len(tokens)))
        assert int(prompt) == expected[-1]

        context = len(tokens) + 3
        cache = jax_decoder.empty_cache(config, context)
        tables = jax_decoder.rotary_tables(config, context)
        for i, token in enumerate(tokens):
            prediction, cache = step(params, np.array([token], np.int32), tables, np.int32(i), cache)
            assert int(prediction) == expected[i]
