import jax
import jax.numpy as jnp
from jax import lax


def _norm(x, gain, bias):
    z = x - (jnp.sum(x, 1) / 192.0)[:, None]
    s = jnp.sqrt(jnp.sum(z * z, 1) / 192.0 + 9.999999747378752e-06)
    return (z / s[:, None]) * gain + bias


def candidate(class_bias, classifier, bias2, gain2, down_bias, down, up_bias, up, bias1, gain1, wo, wv, positions, x, wk, wq):
    x = x + positions
    bx = jnp.broadcast_to(x, (3, 8, 192))
    def project(w):
        return bx @ w.transpose(1, 0, 2)
    v = project(wv)
    k = project(wk)
    q = project(wq)
    scores = (q @ k.swapaxes(1, 2)) * 0.125
    e = jnp.exp(scores - jnp.max(scores, 2)[:, :, None])
    p = e / jnp.sum(e, 2)[:, :, None]
    heads = p @ v
    attention = lax.dot_general(heads.transpose(1, 0, 2), wo, (((1, 2), (0, 1)), ((), ())))
    x = _norm(x + attention, gain1, bias1)
    ff = jnp.maximum(x @ up + up_bias, 0.0) @ down + down_bias
    y = _norm(x + ff, gain2, bias2)
    return (jnp.sum(y, 0) * 0.125) @ classifier + class_bias
