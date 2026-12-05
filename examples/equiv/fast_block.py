"""block.py with the attention of fast.py: one fused QKV product, the scale on q, softmax
divided after p @ v. The LayerNorms and the MLP are unchanged."""
import jax
import jax.numpy as jnp

from block import INPUTS, D, H, layernorm, silu  # noqa: F401  (INPUTS: the shapes lemma equiv reads)


def attention(x, w_qkv, w_o):
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D)
    q, k, v = qkv[:, :, 0] * 0.125, qkv[:, :, 1], qkv[:, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-1).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_o.reshape(H, D, m))


def block(x, ln1_g, ln1_b, w_qkv, w_o, ln2_g, ln2_b, w_up, w_down):
    x = x + attention(layernorm(x, ln1_g, ln1_b), w_qkv, w_o)
    return x + silu(layernorm(x, ln2_g, ln2_b) @ w_up) @ w_down


if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) * 0.02 for s in INPUTS.values()]
    print(jax.jit(block)(*args).shape)
