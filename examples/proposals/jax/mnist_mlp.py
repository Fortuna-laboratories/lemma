import jax
import jax.numpy as jnp
from jax import lax

def candidate(readout_bias, readout, hidden_bias, hidden, x):
    partials = jnp.sum(x.reshape(49, 16, 1) * hidden.reshape(49, 16, 128), axis=1)
    activation = jnp.maximum(jnp.sum(partials, axis=0) + hidden_bias, 0.0)
    return (jnp.sum(activation[:, None] * readout, axis=0) + readout_bias).reshape(1, 10)
