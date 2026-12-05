import jax.numpy as jnp


def candidate(x, query):
    scores = jnp.sum(x * query[:, 0], axis=1, keepdims=True)
    shifted = scores - jnp.max(scores, axis=0, keepdims=True)
    mass = jnp.exp(shifted)
    weights = mass / jnp.sum(mass, axis=0, keepdims=True)
    return jnp.sum(weights * x, axis=0)
