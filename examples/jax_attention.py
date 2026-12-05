"""Multi-head self-attention in JAX, twice: written plainly, and rewritten to do less work.

Neither is a Lemma program. The `lemma equiv` command lowers both with jax.jit, reads both
StableHLO modules into Lemma's IR, and asks Bend for the claim that they compute the same
reals:

    lemma equiv examples/jax_attention.py:naive examples/jax_attention.py:fast \\
        --input x=f32[8,256,512] --input w_qkv=f32[512,1536] --input w_out=f32[512,512]

The weights are laid out as GPT-2 stores them: one (M, 3M) matrix for queries, keys and
values, head h owning columns h*D to (h+1)*D of each third.

`fast` differs from `naive` in four ways, each fewer operations or less memory traffic on
paper (not timed here; XLA fuses both, and may already do some of this for `naive`):

* one matrix product for queries, keys and values together, instead of three;
* the 1/sqrt(D) scale applied to the T*M queries, not to the H*T*T scores;
* the softmax normalised after the product with the values: H*T*D divisions instead of
  H*T*T, and the T*T probabilities are never formed;
* the heads' outputs and the output projection in one contraction, with no reshape copy.

The `wrong_*` functions are `fast` with one line changed. Each is shape-valid and computes
other numbers, and Lemma refuses each. A refusal on its own says only "not proved", not
"proved different": each is wrong by construction, which is why it is refused here.

The proof is one direction: `fast` as the candidate against `naive` as the reference. The
other way round the proof search does not find it (the verdict on a correct pair can depend
on which side is the reference; the claim itself is symmetric).

The whiteboard form, a Python loop over the heads that adds each head's projection
(`per_head_loop`), is not proved against `naive` (or anything with the heads as an axis):
the proof search finds no proof that a sum over the head axis is the loop's four terms.
That is a false negative of the proof search; see docs/false-negatives.md.
"""
import jax
import jax.numpy as jnp

B, T, M, H = 8, 256, 512, 8
D = M // H                      # 64: 1/sqrt(D) = 1/8 is an exact FP32 number

INPUTS = {"x": (B, T, M), "w_qkv": (M, 3 * M), "w_out": (M, M)}


def naive(x, w_qkv, w_out):
    """One head at a time (vmapped), as in the paper: scores, softmax, then values."""
    b, t, m = x.shape
    wq, wk, wv = (w_qkv[:, i * m:(i + 1) * m].reshape(m, H, D) for i in range(3))

    def head(wq_h, wk_h, wv_h):                     # each (M, D)
        q, k, v = x @ wq_h, x @ wk_h, x @ wv_h      # (B, T, D)
        s = q @ k.swapaxes(-1, -2) / D ** 0.5
        e = jnp.exp(s - s.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
        return p @ v

    o = jax.vmap(head, in_axes=1, out_axes=2)(wq, wk, wv)     # (B, T, H, D)
    return o.reshape(b, t, m) @ w_out


def fast(x, w_qkv, w_out):
    """One fused projection, the scale on q, normalisation after p @ v, one output contraction."""
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D)
    q, k, v = qkv[:, :, 0] * 0.125, qkv[:, :, 1], qkv[:, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-1).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_out.reshape(H, D, m))


def wrong_layout(x, w_qkv, w_out):
    """`fast` reading the fused weights as (head, q/k/v, D), Megatron's layout, not GPT-2's."""
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, H, 3, D)
    q, k, v = qkv[:, :, :, 0] * 0.125, qkv[:, :, :, 1], qkv[:, :, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-1).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_out.reshape(H, D, m))


def wrong_axis(x, w_qkv, w_out):
    """`fast` normalising over the queries instead of the keys (T = S, so the shapes agree)."""
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D)
    q, k, v = qkv[:, :, 0] * 0.125, qkv[:, :, 1], qkv[:, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-2).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_out.reshape(H, D, m))


def wrong_scale(x, w_qkv, w_out):
    """`fast` scaling by 1/sqrt(M), the model width, instead of 1/sqrt(D), the head width."""
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D)
    q, k, v = qkv[:, :, 0] / m ** 0.5, qkv[:, :, 1], qkv[:, :, 2]
    s = jnp.einsum("bthd,bshd->bhts", q, k)
    e = jnp.exp(s - s.max(axis=-1, keepdims=True))
    o = jnp.einsum("bhts,bshd->bthd", e, v) / e.sum(axis=-1).transpose(0, 2, 1)[..., None]
    return jnp.einsum("bthd,hdm->btm", o, w_out.reshape(H, D, m))


def per_head_loop(x, w_qkv, w_out):
    """The whiteboard form: a Python loop over heads, each adding its share of the output
    projection. Equal to `naive` over the reals, but not proved (a prover false negative)."""
    b, t, m = x.shape
    out = 0.0
    for h in range(H):
        cols = slice(h * D, (h + 1) * D)
        q = x @ w_qkv[:, cols]
        k = x @ w_qkv[:, m:][:, cols]
        v = x @ w_qkv[:, 2 * m:][:, cols]
        s = q @ k.swapaxes(-1, -2) / 8.0
        e = jnp.exp(s - s.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
        out = out + (p @ v) @ w_out[cols, :]
    return out


# Equality is over the reals, so constants must be the same reals. Dividing by 8 is
# multiplying by 0.125 (an exact FP32 number), so `fast` is proved; dividing by 3 is not
# multiplying by the FP32 number nearest 1/3, so `mean_times_third` is refused against
# `mean_divide` even though the two differ by at most one rounding.
def mean_divide(x):
    return x.sum(axis=-1) / 3.0


def mean_times_third(x):
    return x.sum(axis=-1) * (1.0 / 3.0)
