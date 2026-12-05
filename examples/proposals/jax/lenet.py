import jax
import jax.numpy as jnp
from jax import lax

def candidate(b5, w5, b4, w4, b3, w3, b2, k2_, b1, k1_, x):
    def conv_pool(a, k, b, lhs_layout):
        a = lax.conv_general_dilated(a, k, (1, 1), 'VALID', dimension_numbers=(lhs_layout, 'OIHW', 'NHWC'))
        a = jnp.maximum(a + b, 0.)
        _, h, w, c = a.shape
        return 0.25 * a.reshape(1, h // 2, 2, w // 2, 2, c).sum(axis=(2, 4))
    a = conv_pool(x, k1_, b1, 'NCHW')
    a = conv_pool(a, k2_, b2, 'NHWC').transpose((0, 3, 1, 2)).reshape(256)
    a = jnp.maximum(jnp.sum(a[:, None] * w3, axis=0) + b3, 0.)
    a = jnp.maximum(jnp.sum(a[:, None] * w4, axis=0) + b4, 0.)
    return (jnp.sum(a[:, None] * w5, axis=0) + b5)[None, :]
