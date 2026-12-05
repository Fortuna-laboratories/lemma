import jax
import jax.numpy as jnp
from jax import lax


def candidate(bias, head, stem, x, a2_, a1_, b2, b1):
    def conv(y, w):
        return lax.conv_general_dilated(
            y, w, (1, 1), 'VALID',
            dimension_numbers=('NHWC', 'OIHW', 'NHWC'),
        )

    def block(y, w1, w2):
        z = jnp.maximum(conv(y, w1), 0.0)
        return jnp.maximum(conv(z, w2) + y[:, 2:-2, 2:-2, :], 0.0)

    h = jnp.maximum(conv(x.transpose(0, 2, 3, 1), stem), 0.0)
    h = block(h, a1_, a2_)
    h = block(h, b1, b2)
    h = jnp.sum(h, axis=2) / 6.0
    h = jnp.sum(h, axis=1) / 6.0
    return jnp.sum(h[:, :, None] * head[None, :, :], axis=1) + bias
