import jax.numpy as jnp


def candidate(weight, x):
    return jnp.sum(x * weight, axis=-1)
