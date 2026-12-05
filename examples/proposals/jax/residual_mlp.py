import jax
import jax.numpy as jnp
from jax import lax

def candidate(down, bias, up, x):
    # Put each short contraction on the trailing axis.
    hidden = jnp.maximum(jnp.sum(x[:, None, :] * up.T[None, :, :], axis=-1) + bias, 0.0)
    return x + jnp.sum(hidden[:, None, :] * down.T[None, :, :], axis=-1)
