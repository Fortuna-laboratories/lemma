"""Attention over tiles of keys, as FlashAttention computes it, in JAX, against plain attention.

`tiled(keys, block)` runs a `lax.fori_loop` over the keys `block` at a time. It carries, for
each query, a running maximum m, a running sum l and a running output o. Each tile raises
the maximum, rescales l and o by exp(m_old - m_new), and adds its own terms. One division
comes at the end:

    lemma equiv examples/jax_tiled_attention.py:plain examples/jax_tiled_attention.py:tiled_1024 \\
        --input s=f32[2,1024] --input v=f32[1024,4]

Lemma reads the loop as three recurrences, l and o reading m, and proves them by induction
on the tile. m is the maximum of the first t tiles, and l and o are sums over the first t
tiles of exp(s - m[t]), whatever m is. The loop's bound is a constant, so each number of
keys is its own program and its own claim; but the proof has the same laws whatever the
number of tiles, and the time to prove it does not grow with them.

`WRONG` holds variants with one thing changed. Each computes other numbers, and Lemma
refuses each.
"""
import jax
import jax.numpy as jnp
from jax import lax

ROWS, WIDTH = 2, 4


def plain(s, v):
    """Softmax of the scores s[i, j] over the keys j, times the values v[j, c]."""
    return jax.nn.softmax(s, axis=-1) @ v


def tiled(keys: int, block: int, wrong: str | None = None):
    """Attention over `keys // block` tiles of `block` keys each (`block` divides `keys`).
    `wrong` names one of `WRONG`."""
    if keys % block:
        raise ValueError("block must divide keys")
    tiles = keys // block
    first, count = (1, tiles) if wrong == "a tile skipped" else (0, tiles)

    def f(s, v):
        def body(t, carry):
            m, l, o = carry
            at = lax.div(t, 2) * block if wrong == "a tile read twice" else t * block
            st = lax.dynamic_slice_in_dim(s, at, block, axis=1)
            vt = lax.dynamic_slice_in_dim(v, at, block, axis=0)
            mn = jnp.maximum(m, st.max(axis=1))
            sc = jnp.exp(mn - m) if wrong == "rescaled the wrong way" else jnp.exp(m - mn)
            e = jnp.exp(st - (m if wrong == "a tile taken against the old maximum" else mn)[:, None])
            l = l * sc + e.sum(axis=1)
            o = (o if wrong == "the output not rescaled" else o * sc[:, None]) + e @ vt
            return mn, l, o

        m0 = s[:, 0]
        l0 = (jnp.ones if wrong == "the sum starting at one" else jnp.zeros)(s.shape[0])
        o0 = jnp.zeros((s.shape[0], v.shape[1]))
        _, l, o = lax.fori_loop(first, count, body, (m0, l0, o0))
        return o / l[:, None]

    f.__name__ = f"tiled_{keys}_{block}" + ("" if wrong is None else "_wrong")
    return f


WRONG = ["the output not rescaled", "rescaled the wrong way", "the sum starting at one",
         "a tile taken against the old maximum", "a tile skipped", "a tile read twice"]


def inputs(keys: int) -> dict:
    return {"s": ((ROWS, keys), "real"), "v": ((keys, WIDTH), "real")}


tiled_1024 = tiled(1024, 16)
