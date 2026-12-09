"""One Llama-3-8B decoder layer, written in Lemma: the one-device spec that a tensor-parallel
candidate on several GPUs is proved equal to (docs/multi-gpu.md).

Pre-norm: RMSNorm, then attention with rotary positions and grouped queries (32 query heads
over 8 key/value heads of 128), an output projection and a residual; RMSNorm again, then a
gated SiLU MLP (4096 -> 14336 -> 4096) and a residual. There are no biases.

Every weight is an argument, so a candidate names the one it splits over ranks
(`// lemma: split wq 0 tp`). Two layouts of the same layer:

* `prompt` and `decode` take Hugging Face's weights: wq, wk, wv, wo, w_gate, w_up, w_down,
  each (out, in) as a Linear stores it.
* `prompt_fused` takes Megatron-LM's fused weights. `wqkv` holds, for each key/value group
  g, the group's query heads, then its key head, then its value head:
  `q1 q2 q3 q4 k1 v1 | q5 q6 q7 q8 k2 v2 | ...` (Megatron's `linear_qkv`, viewed as
  [kv_heads, group + 2, head_dim, width]). `w_fc1` holds the gate and then the up
  projection ([2, hidden, width], Megatron's `linear_fc1`, split with `torch.chunk(x, 2)`).
  Split over ranks along their first axes, these give every rank whole groups and its own
  rows of both halves, as Megatron's tensor-parallel layout does.

Positions are data, as in examples/qwen.py: the prompt pass takes every row's rotary cos
and sin and an additive causal mask; a decode step takes its own row's cos and sin, its
position (an index), and a key/value cache of fixed length into which it writes one row.
Rotary embedding keeps the two halves of a head apart, since a dot product of two rotated
vectors is the sum of the halves' products, so the cache holds two halves of every key.
"""
from dataclasses import dataclass

import numpy as np

import lemma.nn.functional as F
from lemma.types import einsum

MASKED = float(np.finfo(np.float32).min)     # what a hidden position adds to its score


@dataclass(frozen=True)
class Config:
    """Llama-3-8B's layer. Smaller values make a toy layer of the same shape."""
    width: int = 4096
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    hidden: int = 14336
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0

    @property
    def group(self) -> int:
        """Query heads that share one key/value head."""
        return self.heads // self.kv_heads


def rms_norm(x, weight, eps):
    return x / ((x * x).mean(-1, keepdim=True) + eps).sqrt() * weight


def rotate(x, cos, sin, pattern):
    """Rotary position embedding of x's last axis, returned as its two halves."""
    half = x.shape[-1] // 2
    a, b = x.narrow(-1, 0, half), x.narrow(-1, half, half)
    return (einsum(pattern, a, cos) - einsum(pattern, b, sin),
            einsum(pattern, b, cos) + einsum(pattern, a, sin))


def _mlp(c, x, ln2, w_gate, w_up, w_down):
    z = rms_norm(x, ln2, c.rms_norm_eps)
    return x + F.linear(F.silu(F.linear(z, w_gate)) * F.linear(z, w_up), w_down)


def _attend_prompt(c, x, q, k, v, mask, wo):
    """Row t attends to the rows the mask leaves visible, every query head to the key and
    value head of its group; then the output projection and the residual."""
    scores = (einsum("t g r d, s g d -> g r t s", q[0], k[0])
              + einsum("t g r d, s g d -> g r t s", q[1], k[1])) * c.head_dim ** -0.5 + mask
    mixed = einsum("g r t s, s g d -> t g r d", F.softmax(scores, -1), v).flatten(1)
    return x + F.linear(mixed, wo)


def mlp(c: Config):
    """The layer's second half over T rows: x (T, width), the norm's weight and the gated
    MLP's weights, and the residual."""

    def layer(x, ln2, w_gate, w_up, w_down):
        return _mlp(c, x, ln2, w_gate, w_up, w_down)

    return layer


def prompt(c: Config):
    """The layer over a prompt of T rows: x (T, width), cos and sin (T, head_dim / 2), mask
    (T, T), Hugging Face's weights."""

    def layer(x, cos, sin, mask, ln1, wq, wk, wv, wo, ln2, w_gate, w_up, w_down):
        z = rms_norm(x, ln1, c.rms_norm_eps)
        q = F.linear(z, wq).unflatten(-1, (c.kv_heads, c.group, c.head_dim))
        k = F.linear(z, wk).unflatten(-1, (c.kv_heads, c.head_dim))
        v = F.linear(z, wv).unflatten(-1, (c.kv_heads, c.head_dim))
        q = rotate(q, cos, sin, "t g r d, t d -> t g r d")
        k = rotate(k, cos, sin, "t g d, t d -> t g d")
        x = _attend_prompt(c, x, q, k, v, mask, wo)
        return _mlp(c, x, ln2, w_gate, w_up, w_down)

    return layer


def prompt_fused(c: Config):
    """`prompt` with Megatron-LM's fused weights: wqkv (kv_heads, group + 2, head_dim,
    width) and w_fc1 (2, hidden, width), the gate first."""

    def layer(x, cos, sin, mask, ln1, wqkv, wo, ln2, w_fc1, w_down):
        z = rms_norm(x, ln1, c.rms_norm_eps)
        q = einsum("t i, g r d i -> t g r d", z, wqkv.narrow(1, 0, c.group))
        k = einsum("t i, g d i -> t g d", z, wqkv.select(1, c.group))
        v = einsum("t i, g d i -> t g d", z, wqkv.select(1, c.group + 1))
        q = rotate(q, cos, sin, "t g r d, t d -> t g r d")
        k = rotate(k, cos, sin, "t g d, t d -> t g d")
        x = _attend_prompt(c, x, q, k, v, mask, wo)
        return _mlp(c, x, ln2, w_fc1.select(0, 0), w_fc1.select(0, 1), w_down)

    return layer


def decode(c: Config):
    """One arriving row against a cache of fixed length C: x (width,), cos and sin
    (head_dim / 2,), position (one index below C), keys_a and keys_b (C, kv_heads,
    head_dim / 2: the rotated halves) and values (C, kv_heads, head_dim). The row's key and
    value go into the cache at `position`; it attends to rows 0 .. position. Returns the
    layer's output and the three caches."""

    def layer(x, cos, sin, position, keys_a, keys_b, values, ln1, wq, wk, wv, wo, ln2, w_gate, w_up, w_down):
        z = rms_norm(x, ln1, c.rms_norm_eps)
        q = F.linear(z, wq).unflatten(-1, (c.kv_heads, c.group, c.head_dim))
        k = F.linear(z, wk).unflatten(-1, (c.kv_heads, c.head_dim))
        v = F.linear(z, wv).unflatten(-1, (c.kv_heads, c.head_dim))
        qa, qb = rotate(q, cos, sin, "g r d, d -> g r d")
        ka, kb = rotate(k, cos, sin, "g d, d -> g d")
        keys_a, keys_b = F.put_row(keys_a, position, ka), F.put_row(keys_b, position, kb)
        values = F.put_row(values, position, v)
        scores = (einsum("g r d, s g d -> s g r", qa, keys_a)
                  + einsum("g r d, s g d -> s g r", qb, keys_b)) * c.head_dim ** -0.5
        exps = (scores - F.max_upto(scores, position)).exp()
        weights = exps / F.sum_upto(exps, position)
        mixed = F.sum_upto(einsum("s g r, s g d -> s g r d", weights, values), position)
        x = x + F.linear(mixed.flatten(), wo)
        return _mlp(c, x, ln2, w_gate, w_up, w_down), keys_a, keys_b, values

    return layer


# -- data for the layer ---------------------------------------------------------------------

def rotary_tables(c: Config, rows: int, start: int = 0):
    """cos and sin of every row's rotary angles, rows start .. start + rows - 1."""
    half = c.head_dim // 2
    inv_freq = c.rope_theta ** -(np.arange(half, dtype=np.float32) / half)
    angle = np.arange(start, start + rows, dtype=np.float32)[:, None] * inv_freq[None, :]
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def causal_mask(rows: int):
    """Row t may attend to rows 0 .. t: the others add the most negative float."""
    return np.triu(np.full((rows, rows), MASKED, dtype=np.float32), 1)


def random_weights(c: Config, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights in Hugging Face's layout, named as `prompt`'s arguments."""
    rng = np.random.default_rng(seed)

    def matrix(rows, cols):
        return (rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(cols ** -0.5))

    def vector(n):
        return (1 + 0.1 * rng.standard_normal(n, dtype=np.float32)).astype(np.float32)

    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    return {"ln1": vector(c.width), "wq": matrix(q, c.width), "wk": matrix(kv, c.width), "wv": matrix(kv, c.width),
            "wo": matrix(c.width, q), "ln2": vector(c.width), "w_gate": matrix(c.hidden, c.width),
            "w_up": matrix(c.hidden, c.width), "w_down": matrix(c.width, c.hidden)}


def fused(c: Config, w: dict) -> dict[str, np.ndarray]:
    """Hugging Face's weights in Megatron-LM's fused layout, named as `prompt_fused`'s
    arguments."""
    q = w["wq"].reshape(c.kv_heads, c.group, c.head_dim, c.width)
    k = w["wk"].reshape(c.kv_heads, 1, c.head_dim, c.width)
    v = w["wv"].reshape(c.kv_heads, 1, c.head_dim, c.width)
    return {"ln1": w["ln1"], "wqkv": np.concatenate([q, k, v], axis=1), "wo": w["wo"], "ln2": w["ln2"],
            "w_fc1": np.stack([w["w_gate"], w["w_up"]]), "w_down": w["w_down"]}
