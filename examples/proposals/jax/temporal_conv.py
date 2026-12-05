import jax.numpy as jnp


def candidate(taps, x):
    return x[:, :5, :] * taps[0] + x[:, 1:6, :] * taps[1] + x[:, 2:7, :] * taps[2]
