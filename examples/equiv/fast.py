"""The same attention with less work: one fused matmul, the scale on q, softmax divided at the end."""
import jax
import jax.numpy as jnp

H, D = 8, 64
INPUTS = {"x": (8, 256, 512), "w_qkv": (512, 1536), "w_out": (512, 512)}


def attention(x, w_qkv, w_out):
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D)
    q, k, v = qkv[:, :, 0] * 0.125, qkv[:, :, 1], qkv[:, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-1).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_out.reshape(H, D, m))


if __name__ == "__main__":                 # as a user runs it: python naive.py
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) for s in INPUTS.values()]
    print(jax.jit(attention)(*args).shape)
