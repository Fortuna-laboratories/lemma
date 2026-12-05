"""One pre-LayerNorm transformer block (bidirectional self-attention, SiLU MLP), written plainly.

Not causal: Lemma's reader has no comparison of two indices (t >= s), so a causal mask is
not read yet.

    python block.py                      # runs it once, as a user would
    lemma python block.py python fast_block.py
"""
import jax
import jax.numpy as jnp

B, T, M, H = 8, 512, 768, 12
D, F = M // H, 4 * M            # head width 64 (1/sqrt(64) = 1/8 exactly), MLP width 3072
INPUTS = {"x": (B, T, M), "ln1_g": (M,), "ln1_b": (M,), "w_qkv": (M, 3 * M), "w_o": (M, M),
          "ln2_g": (M,), "ln2_b": (M,), "w_up": (M, F), "w_down": (F, M)}


def layernorm(x, g, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) * (x - mu)).mean(axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * g + b


def attention(x, w_qkv, w_o):
    b, t, m = x.shape
    wq, wk, wv = (w_qkv[:, i * m:(i + 1) * m].reshape(m, H, D) for i in range(3))

    def head(wq_h, wk_h, wv_h):
        q, k, v = x @ wq_h, x @ wk_h, x @ wv_h
        s = q @ k.swapaxes(-1, -2) / D ** 0.5
        e = jnp.exp(s - s.max(axis=-1, keepdims=True))
        return (e / e.sum(axis=-1, keepdims=True)) @ v

    o = jax.vmap(head, in_axes=1, out_axes=2)(wq, wk, wv)
    return o.reshape(b, t, m) @ w_o


def silu(x):
    return x / (1.0 + jnp.exp(-x))


def block(x, ln1_g, ln1_b, w_qkv, w_o, ln2_g, ln2_b, w_up, w_down):
    x = x + attention(layernorm(x, ln1_g, ln1_b), w_qkv, w_o)
    return x + silu(layernorm(x, ln2_g, ln2_b) @ w_up) @ w_down


if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) * 0.02 for s in INPUTS.values()]
    print(jax.jit(block)(*args).shape)
