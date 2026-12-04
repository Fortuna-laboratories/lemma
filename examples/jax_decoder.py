"""JIT-compiled prompt and single-token inference for Qwen and Granite."""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from examples.granite_weights import Config as GraniteConfig
from examples.jax_benchmark import configure


def device_weights(config, checkpoint):
    """Keep weights on device as arguments to jit. Granite widens each tensor as it is read."""
    layers = []
    for i in range(config.layers):
        prefix = f"model.layers.{i}."
        layers.append({key.removeprefix(prefix): jax.device_put(checkpoint[key])
                       for key in checkpoint if key.startswith(prefix)})
    return (jax.device_put(checkpoint["model.embed_tokens.weight"]),
            jax.device_put(checkpoint["model.norm.weight"]), tuple(layers))


def rotary_tables(config, rows):
    half = config.head_dim // 2
    inv_freq = config.rope_theta ** -(np.arange(half, dtype=np.float32) / half)
    angles = np.arange(rows, dtype=np.float32)[:, None, None] * inv_freq
    return jax.device_put((np.cos(angles), np.sin(angles)))


def empty_cache(config, context):
    shape = (context, config.kv_heads, config.head_dim)
    return tuple((jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.float32)) for _ in range(config.layers))


def rotate(x, cos, sin):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def granite_experts(x, w, config, gather):
    scores = x @ w["block_sparse_moe.router.weight"].T
    top, chosen = jax.lax.top_k(scores, config.chosen)
    weights = jax.nn.softmax(top, axis=-1)
    gate_up = w["block_sparse_moe.experts.gate_up_proj"]
    down = w["block_sparse_moe.experts.down_proj"]
    if gather:
        # A single arriving token reads only its selected matrices.
        ids = chosen[0]
        gate, up = jnp.split(gate_up[ids] @ x[0], 2, axis=-1)
        out = jnp.einsum("edh,eh->ed", down[ids], jax.nn.silu(gate) * up)
        return weights @ out
    gate, up = jnp.split(jnp.einsum("ehd,td->teh", gate_up, x), 2, axis=-1)
    out = jnp.einsum("edh,teh->ted", down, jax.nn.silu(gate) * up)
    mixture = jnp.zeros_like(scores).at[jnp.arange(x.shape[0])[:, None], chosen].set(weights)
    return jnp.einsum("te,ted->td", mixture, out)


def greedy_step(config, mixture):
    """Compile the full model with a dynamic token and position and a fixed-size KV cache."""
    granite = isinstance(config, GraniteConfig)
    attention_scale = config.attention_multiplier if granite else config.head_dim ** -0.5
    residual_scale = config.residual_multiplier if granite else 1.

    def norm(x, weight):
        return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + config.rms_norm_eps) * weight

    def project(x, w, name, heads):
        prefix = f"self_attn.{name}_proj."
        return (x @ w[prefix + "weight"].T + w.get(prefix + "bias", 0.)).reshape(-1, heads, config.head_dim)

    def step(params, tokens, tables, position=None, cache=None):
        embedding, final_norm, layers = params
        x = embedding[tokens] * (config.embedding_multiplier if granite else 1.)
        cos, sin = tables
        mask = None
        if cache is not None:
            mask = jnp.arange(cos.shape[0]) <= position
            cos, sin = cos[position], sin[position]
        next_cache = []
        for i, w in enumerate(layers):
            z = norm(x, w["input_layernorm.weight"])
            q = rotate(project(z, w, "q", config.heads), cos, sin)
            k = rotate(project(z, w, "k", config.kv_heads), cos, sin)
            v = project(z, w, "v", config.kv_heads)
            if cache is not None:
                old_k, old_v = cache[i]
                k = jax.lax.dynamic_update_slice_in_dim(old_k, k, position, axis=0)
                v = jax.lax.dynamic_update_slice_in_dim(old_v, v, position, axis=0)
                next_cache.append((k, v))
            mixed = jax.nn.dot_product_attention(q, k, v, mask=mask, scale=attention_scale,
                                                 is_causal=cache is None)
            x = x + (mixed.reshape(x.shape) @ w["self_attn.o_proj.weight"].T) * residual_scale
            z = norm(x, w["post_attention_layernorm.weight"])
            if granite:
                ff = granite_experts(z, w, config, gather=cache is not None and mixture == "gather")
            else:
                hidden = jax.nn.silu(z @ w["mlp.gate_proj.weight"].T) * (z @ w["mlp.up_proj.weight"].T)
                ff = hidden @ w["mlp.down_proj.weight"].T
            x = x + ff * residual_scale
        logits = norm(x[-1], final_norm) @ embedding.T
        if granite:
            logits = logits / config.logits_scaling
        return jnp.argmax(logits), tuple(next_cache)

    return jax.jit(step, donate_argnames=("cache",))


def benchmark(config, checkpoint, prompt, expected, mode, runs, context, mixture="gather"):
    configure()
    steps = len(prompt) + len(expected) - 1
    if mode == "decode" and context < steps:
        raise ValueError(f"--context must hold at least {steps} tokens")
    params = jax.block_until_ready(device_weights(config, checkpoint))
    tables = jax.block_until_ready(rotary_tables(config, len(prompt) if mode == "forward" else context))
    step = greedy_step(config, mixture)
    samples = []
    if mode == "forward":
        tokens = jax.device_put(np.array(prompt, dtype=np.int32)).block_until_ready()
        for i in range(5 + runs):
            start = perf_counter()
            token = int(step(params, tokens, tables)[0])
            if i >= 5:
                samples.append((perf_counter() - start) * 1e3)
            assert token == expected[0], "next token differs from Hugging Face"
    else:
        for i in range(1 + runs):
            cache = jax.block_until_ready(empty_cache(config, context))
            out = list(prompt)
            for position in range(steps):
                start = perf_counter()
                token, cache = jax.block_until_ready(step(params, np.array([out[position]], dtype=np.int32),
                                                          tables, np.int32(position), cache))
                token = int(token)
                if i:
                    samples.append((perf_counter() - start) * 1e3)
                if position >= len(prompt) - 1:
                    out.append(token)
            assert tuple(out[len(prompt):]) == tuple(expected), "greedy decoding differs from Hugging Face"
    return samples
