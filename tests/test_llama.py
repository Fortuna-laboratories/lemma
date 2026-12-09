"""The Llama-3-8B layer of examples/llama.py: the spec that tensor-parallel candidates are
proved equal to. Checked here against an independent NumPy layer written the way Hugging
Face's Llama computes it (rotate_half with concatenated halves, key/value heads repeated
for their groups, -inf above the diagonal), at a toy size; at Llama-3-8B's size it traces."""
import importlib

import numpy as np
import pytest

import lemma as lm
from examples import llama
lemma_tensor = importlib.import_module("lemma.tensor")      # `lemma.tensor` is also the function
from examples.llama import Config

TOY = Config(width=32, heads=4, kv_heads=2, head_dim=8, hidden=48)
ROWS = 5


def numpy_layer(c: Config, w: dict, x: np.ndarray, start: int = 0) -> np.ndarray:
    """Hugging Face's LlamaDecoderLayer, in float32, for rows start .. start + len(x) - 1
    attending to each other causally."""
    rows, dim, half = len(x), c.head_dim, c.head_dim // 2

    def norm(v, weight):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + np.float32(c.rms_norm_eps)) * weight

    cos, sin = llama.rotary_tables(c, rows, start)
    cos, sin = np.tile(cos, 2), np.tile(sin, 2)

    def turn(v):                                     # (heads, rows, dim)
        return v * cos + np.concatenate((-v[..., half:], v[..., :half]), -1) * sin

    def heads(v, count):
        return v.reshape(rows, count, dim).transpose(1, 0, 2)

    z = norm(x, w["ln1"])
    q = turn(heads(z @ w["wq"].T, c.heads))
    k = np.repeat(turn(heads(z @ w["wk"].T, c.kv_heads)), c.group, axis=0)
    v = np.repeat(heads(z @ w["wv"].T, c.kv_heads), c.group, axis=0)
    scores = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(dim))
    scores = np.where(np.tri(rows, dtype=bool), scores, -np.inf)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    x = x + (p @ v).transpose(1, 0, 2).reshape(rows, -1) @ w["wo"].T
    z = norm(x, w["ln2"])
    gate = z @ w["w_gate"].T
    return x + (gate / (1 + np.exp(-gate)) * (z @ w["w_up"].T)) @ w["w_down"].T


def inputs(c: Config, seed: int = 1):
    w = llama.random_weights(c, seed)
    x = np.random.default_rng(seed + 1).standard_normal((ROWS, c.width), dtype=np.float32)
    cos, sin = llama.rotary_tables(c, ROWS)
    return w, x, cos, sin, llama.causal_mask(ROWS)


def test_prompt_is_hugging_faces_layer():
    w, x, cos, sin, mask = inputs(TOY)
    got = llama.prompt(TOY)(*map(lm.tensor, (x, cos, sin, mask)), **{k: lm.tensor(v) for k, v in w.items()})
    np.testing.assert_allclose(got.numpy(), numpy_layer(TOY, w, x), rtol=1e-4, atol=1e-5)


def test_fused_layout_is_the_same_layer():
    w, x, cos, sin, mask = inputs(TOY)
    f = llama.fused(TOY, w)
    # Megatron's linear_qkv rows: per group, its query heads, then its key and value head
    flat, d = f["wqkv"].reshape(-1, TOY.width), TOY.head_dim
    group1 = (TOY.group + 2) * d                     # where the second group starts
    np.testing.assert_array_equal(flat[group1:group1 + d], w["wq"][TOY.group * d:][:d])        # its first query head
    np.testing.assert_array_equal(flat[group1 + TOY.group * d:][:d], w["wk"][d:2 * d])          # its key head
    got = llama.prompt_fused(TOY)(*map(lm.tensor, (x, cos, sin, mask)), **{k: lm.tensor(v) for k, v in f.items()})
    np.testing.assert_allclose(got.numpy(), numpy_layer(TOY, w, x), rtol=1e-4, atol=1e-5)


def test_decode_steps_give_the_prompt_rows():
    """Rows fed one at a time into a cache of 8: each output is the prompt's row, and the
    cache rows after the position keep what they held."""
    w, x, _, _, _ = inputs(TOY)
    want = numpy_layer(TOY, w, x)
    context, half = 8, TOY.head_dim // 2
    fill = np.float32(7.0)                            # rows not yet written hold this
    keys_a = np.full((context, TOY.kv_heads, half), fill, np.float32)
    keys_b, values = keys_a.copy(), np.full((context, TOY.kv_heads, TOY.head_dim), fill, np.float32)
    cache = [lm.tensor(a) for a in (keys_a, keys_b, values)]
    step = llama.decode(TOY)
    weights = {k: lm.tensor(v) for k, v in w.items()}
    cos, sin = llama.rotary_tables(TOY, context)
    for t in range(ROWS):
        out, *cache = step(lm.tensor(x[t]), lm.tensor(cos[t]), lm.tensor(sin[t]),
                           lm.tensor(np.array([t], np.int32)), *cache, **weights)
        np.testing.assert_allclose(out.numpy(), want[t], rtol=1e-4, atol=1e-5)
    held = cache[2].numpy()
    assert (held[ROWS:] == fill).all() and not (held[:ROWS] == fill).any()


@pytest.mark.parametrize("which", ["prompt", "prompt_fused", "decode"])
def test_traces_at_llama_3_8b_size(which):
    """At the real widths the spec traces to one program whose inputs are the function's
    arguments under their own names, the names a candidate's `split` lines use."""
    c, rows, context = Config(), 4, 16
    z = lambda *shape: lm.tensor(np.zeros(shape, np.float32))
    q, kv, half = c.heads * c.head_dim, c.kv_heads * c.head_dim, c.head_dim // 2
    w = {"ln1": z(c.width), "wq": z(q, c.width), "wk": z(kv, c.width), "wv": z(kv, c.width), "wo": z(c.width, q),
         "ln2": z(c.width), "w_gate": z(c.hidden, c.width), "w_up": z(c.hidden, c.width),
         "w_down": z(c.width, c.hidden)}
    if which == "prompt_fused":
        w = {"ln1": w["ln1"], "wqkv": z(c.kv_heads, c.group + 2, c.head_dim, c.width), "wo": w["wo"],
             "ln2": w["ln2"], "w_fc1": z(2, c.hidden, c.width), "w_down": w["w_down"]}
    if which == "decode":
        fn = llama.decode(c)
        args = {"x": z(c.width), "cos": z(half), "sin": z(half), "position": lm.tensor(np.array([3], np.int32)),
                "keys_a": z(context, c.kv_heads, half), "keys_b": z(context, c.kv_heads, half),
                "values": z(context, c.kv_heads, c.head_dim)}
    else:
        fn = getattr(llama, which)(c)
        args = {"x": z(rows, c.width), "cos": z(rows, half), "sin": z(rows, half), "mask": z(rows, rows)}
    traced = lm.compile(fn, loops=False, model="test/model", effort="high")
    # equations only: evaluating the layer's products at this size would take 3 to 5 GB
    token = lemma_tensor._equations_only.set(True)
    try:
        traced(**args, **w)
    finally:
        lemma_tensor._equations_only.reset(token)
    shapes = {i.name: i.shape for i in traced.last.ir.inputs}
    assert shapes == {name: tuple(t.shape) for name, t in {**args, **w}.items()}
    assert shapes["wo"] == (4096, 4096) and shapes["w_down"] == (4096, 14336)
