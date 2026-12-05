import jax
import jax.numpy as jnp
from jax import lax


def candidate(x):
    return tuple(x[:, i:i+3, :].sum(axis=1) for i in range(4))
