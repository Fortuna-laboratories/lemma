"""Multi-head self-attention, written plainly. `lemma equiv naive.py fast.py` proves fast.py equal."""
import jax
import jax.numpy as jnp

H, D = 8, 64
INPUTS = {"x": (8, 256, 512), "w_qkv": (512, 1536), "w_out": (512, 512)}


def attention(x, w_qkv, w_out):
    b, t, m = x.shape
    wq, wk, wv = (w_qkv[:, i * m:(i + 1) * m].reshape(m, H, D) for i in range(3))

    def head(wq_h, wk_h, wv_h):
        q, k, v = x @ wq_h, x @ wk_h, x @ wv_h
        s = q @ k.swapaxes(-1, -2) / D ** 0.5
        e = jnp.exp(s - s.max(axis=-1, keepdims=True))
        return (e / e.sum(axis=-1, keepdims=True)) @ v

    o = jax.vmap(head, in_axes=1, out_axes=2)(wq, wk, wv)
    return o.reshape(b, t, m) @ w_out


if __name__ == "__main__":                 # as a user runs it: python naive.py
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) for s in INPUTS.values()]
    print(jax.jit(attention)(*args).shape)
