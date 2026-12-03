"""The Qwen model of examples/qwen.py at toy size, against an independent NumPy model."""
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

import lemma as lm
from lemma import clang
import lemma.nn.functional as F
from examples.qwen import Qwen
from examples.qwen_weights import Config, random_weights, read_safetensors

from conftest import HAVE_BEND

CONFIG = Config(vocab=37, width=24, layers=2, heads=6, kv_heads=2, hidden=40)
TOKENS = [3, 14, 15, 9, 2, 6]


def numpy_hidden(config, w, tokens):
    """Hugging Face's Qwen2 arithmetic: concatenated rotary halves, repeated key/value heads."""
    def norm(x, weight):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + config.rms_norm_eps) * weight

    rows, dim, half = len(tokens), config.head_dim, config.head_dim // 2
    angle = np.arange(rows)[:, None] * config.rope_theta ** -(np.arange(half) / half)[None, :]
    cos, sin = np.cos(np.tile(angle, 2)), np.sin(np.tile(angle, 2))

    def turn(x):                                     # (heads, rows, dim)
        return x * cos + np.concatenate((-x[..., half:], x[..., :half]), -1) * sin

    x = w["model.embed_tokens.weight"][tokens].astype(np.float64)
    states = [x]
    for n in range(config.layers):
        p = lambda name: w[f"model.layers.{n}.{name}"].astype(np.float64)
        z = norm(x, p("input_layernorm.weight"))
        heads = lambda name, count: (z @ p(f"self_attn.{name}_proj.weight").T
                                     + p(f"self_attn.{name}_proj.bias")).reshape(rows, count, dim).transpose(1, 0, 2)
        q = turn(heads("q", config.heads))
        k = np.repeat(turn(heads("k", config.kv_heads)), config.heads // config.kv_heads, axis=0)
        v = np.repeat(heads("v", config.kv_heads), config.heads // config.kv_heads, axis=0)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(dim)
        scores = np.where(np.tri(rows, dtype=bool), scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        x = x + (weights @ v).transpose(1, 0, 2).reshape(rows, -1) @ p("self_attn.o_proj.weight").T
        z = norm(x, p("post_attention_layernorm.weight"))
        gate = z @ p("mlp.gate_proj.weight").T
        x = x + (gate / (1 + np.exp(-gate)) * (z @ p("mlp.up_proj.weight").T)) @ p("mlp.down_proj.weight").T
        states.append(x)
    return states


def numpy_logits(config, w, tokens):
    last = numpy_hidden(config, w, tokens)[-1][-1]
    last = last / np.sqrt((last * last).mean() + config.rms_norm_eps) * w["model.norm.weight"]
    return last @ w["model.embed_tokens.weight"].T.astype(np.float64)


@pytest.fixture(scope="module")
def weights():
    return random_weights(CONFIG, seed=5)


def test_forward_matches_numpy(weights):
    model = Qwen(CONFIG, weights)
    expected = numpy_hidden(CONFIG, weights, TOKENS)
    for _ in range(2):          # the tracing call, then the installed kernels (float32 constants)
        states = model.hidden(TOKENS)
        for mine, theirs in zip(states, expected, strict=True):
            np.testing.assert_allclose(mine.numpy(), theirs, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(model(TOKENS).numpy(), numpy_logits(CONFIG, weights, TOKENS), rtol=2e-5, atol=2e-6)


def test_layers_share_one_specification(weights):
    model = Qwen(CONFIG, weights)
    model(TOKENS)
    assert len({block.last.key for block, _ in model.blocks}) == 1
    assert len({id(block.last) for block, _ in model.blocks}) == CONFIG.layers


def test_decode_with_cache_matches_forward(weights):
    model = Qwen(CONFIG, weights)
    cache = model.empty_cache(len(TOKENS) + 3)
    for position, token in enumerate(TOKENS):
        logits, cache = model.decode(token, position, cache)
        expected = numpy_logits(CONFIG, weights, TOKENS[:position + 1])
        np.testing.assert_allclose(logits.numpy(), expected, rtol=2e-5, atol=2e-6)


def test_greedy_follows_the_most_likely_token(weights):
    model = Qwen(CONFIG, weights)
    generated = model.greedy(TOKENS, 3)
    tokens = list(TOKENS)
    for token in generated:
        assert token == int(np.argmax(numpy_logits(CONFIG, weights, tokens)))
        tokens.append(token)


def test_unflatten_inverts_flatten(rng):
    a = rng.normal(size=(3, 4, 5, 2))
    x = lm.tensor(a)
    np.testing.assert_array_equal(x.flatten(1, 2).unflatten(1, (4, 5)).numpy(), a)
    np.testing.assert_array_equal(x.flatten(1).unflatten(-1, (4, 5, 2)).numpy(), a)
    with pytest.raises(ValueError):
        x.unflatten(1, (3, 2))


def test_embedding_reads_rows(rng):
    table = rng.normal(size=(7, 3))
    index = np.array([[6, 0], [2, 2]])
    np.testing.assert_array_equal(F.embedding(lm.tensor(table), lm.tensor(index)).numpy(), table[index])
    with pytest.raises(TypeError):
        F.embedding(lm.tensor(table), lm.tensor(table))


def test_silu_and_linear(rng):
    a, w, b = rng.normal(size=(4, 5)), rng.normal(size=(3, 5)), rng.normal(size=3)
    np.testing.assert_allclose(F.silu(lm.tensor(a)).numpy(), a / (1 + np.exp(-a)), rtol=1e-12)
    np.testing.assert_allclose(F.linear(lm.tensor(a), lm.tensor(w)).numpy(), a @ w.T, rtol=1e-12)
    np.testing.assert_allclose(F.linear(lm.tensor(a), lm.tensor(w), lm.tensor(b)).numpy(), a @ w.T + b, rtol=1e-12)


def test_safetensors_reader_widens_bfloat16(tmp_path):
    import json
    import struct

    values = np.array([1.0, -2.5, 0.15625, 3.0e-5], dtype=np.float32)
    halves = (values.view(np.uint32) >> 16).astype("<u2")          # bfloat16: the upper half
    plain = np.arange(6, dtype="<f4").reshape(2, 3)
    header = json.dumps({"__metadata__": {"format": "pt"},
                         "a": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
                         "b": {"dtype": "F32", "shape": [2, 3], "data_offsets": [8, 32]}}).encode()
    path = tmp_path / "toy.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + halves.tobytes() + plain.tobytes())
    out = read_safetensors(path)
    expected = (halves.astype(np.uint32) << 16).view(np.float32).reshape(2, 2)
    np.testing.assert_array_equal(out["a"], expected)
    np.testing.assert_array_equal(out["b"], plain)
    assert out["a"].dtype == np.float32 and abs(out["a"][0, 1] + 2.5) < 1e-6


@pytest.mark.skipif(not HAVE_BEND or clang.binary() is None, reason="admission needs Bend and clang")
def test_shipped_candidates_are_proved_at_full_size(monkeypatch):
    """The CUDA next to examples/qwen.py, for the real widths and vocabulary: every unit of
    the decode path and of the 24-token prompt pass finds its candidate (so the traced
    specifications still have the shipped hashes) and Bend derives its claim."""
    shipped = Path(__file__).resolve().parents[1] / "examples/.lemma"
    cache = Path(os.environ["LEMMA_CACHE"])
    for unit in ("arrive", "decode", "embed", "block", "logits"):
        for candidate in shipped.glob(f"{unit}-*/candidate.cu"):
            (cache / candidate.parent.name).mkdir(parents=True)
            shutil.copyfile(candidate, cache / candidate.parent.name / "candidate.cu")
    monkeypatch.delenv("LEMMA_DTYPE", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")

    config = Config(layers=1)
    weights = random_weights(Config(vocab=32, layers=1), seed=3)
    table = np.zeros((config.vocab, config.width), dtype=np.float32)
    table[:32] = weights["model.embed_tokens.weight"]
    weights["model.embed_tokens.weight"] = table
    model = Qwen(config, weights)
    prompt = list(range(24))

    logits, _ = model.decode(prompt[0], 0, model.empty_cache(128))
    model(prompt)
    units = {"arrive": (model.arrive(128), 1), "decode": (model.blocks[0][1], 9), "embed": (model.embed, 1),
             "block": (model.blocks[0][0], 10), "logits": (model.logits, 2)}
    for name, (unit, launches) in units.items():
        for kernel in unit.kernels.values():
            assert kernel.status == "verified", f"{name}: {kernel.detail}"
            assert (shipped / Path(kernel.dir).name / "candidate.cu").is_file()
            assert f"{launches} kernels" in kernel.detail
    assert len(model.logits.kernels) == 2                        # one row, and the last of 24
    assert len(model.blocks[0][0].last.ir.defs) == 62 and len(model.blocks[0][1].last.ir.defs) == 71
