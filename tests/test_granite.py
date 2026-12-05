"""The mixture-of-experts model of examples/granite.py at toy size, against an independent NumPy model."""
import os
from pathlib import Path
import shutil
import warnings

import numpy as np
import pytest

import lemma as lm
from lemma import clang
import lemma.nn.functional as F
from examples.granite import Granite, highest
from examples.granite_weights import Config, random_weights, read_weights

from conftest import HAVE_BEND

CONFIG = Config(vocab=37, width=24, layers=2, heads=6, kv_heads=2, hidden=10, experts=7, chosen=3)
TOKENS = [3, 14, 15, 9, 2, 6]


def numpy_hidden(config, w, tokens):
    """Hugging Face's GraniteMoe arithmetic: concatenated rotary halves, repeated key/value
    heads, and for every token a loop over the experts with the highest router scores."""
    def norm(x, weight):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + config.rms_norm_eps) * weight

    rows, dim, half = len(tokens), config.head_dim, config.head_dim // 2
    angle = np.arange(rows)[:, None] * config.rope_theta ** -(np.arange(half) / half)[None, :]
    cos, sin = np.cos(np.tile(angle, 2)), np.sin(np.tile(angle, 2))

    def turn(x):                                     # (heads, rows, dim)
        return x * cos + np.concatenate((-x[..., half:], x[..., :half]), -1) * sin

    x = w["model.embed_tokens.weight"][tokens] * config.embedding_multiplier
    states, routes = [x], []
    for n in range(config.layers):
        p = lambda name: w[f"model.layers.{n}.{name}"]
        z = norm(x, p("input_layernorm.weight"))
        heads = lambda name, count: (z @ p(f"self_attn.{name}_proj.weight").T).reshape(rows, count, dim).transpose(1, 0, 2)
        q = turn(heads("q", config.heads))
        k = np.repeat(turn(heads("k", config.kv_heads)), config.heads // config.kv_heads, axis=0)
        v = np.repeat(heads("v", config.kv_heads), config.heads // config.kv_heads, axis=0)
        scores = q @ k.transpose(0, 2, 1) * config.attention_multiplier
        scores = np.where(np.tri(rows, dtype=bool), scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        x = x + (weights @ v).transpose(1, 0, 2).reshape(rows, -1) @ p("self_attn.o_proj.weight").T * config.residual_multiplier
        z = norm(x, p("post_attention_layernorm.weight"))
        router = z @ p("block_sparse_moe.router.weight").T
        out, chosen = np.zeros_like(x), []
        for t in range(rows):
            best = sorted(range(config.experts), key=lambda e: -router[t, e])[:config.chosen]
            share = np.exp(router[t, best] - router[t, best].max())
            share /= share.sum()
            for e, s in zip(best, share):
                both = p("block_sparse_moe.experts.gate_up_proj")[e] @ z[t]
                gate, up = both[:config.hidden], both[config.hidden:]
                out[t] += s * (p("block_sparse_moe.experts.down_proj")[e] @ (gate / (1 + np.exp(-gate)) * up))
            chosen.append(best)
        x = x + out * config.residual_multiplier
        states.append(x)
        routes.append(chosen)
    return states, routes


def numpy_logits(config, w, tokens):
    last = numpy_hidden(config, w, tokens)[0][-1][-1]
    last = last / np.sqrt((last * last).mean() + config.rms_norm_eps) * w["model.norm.weight"]
    return last @ w["model.embed_tokens.weight"].T / config.logits_scaling


@pytest.fixture(scope="module")
def weights():
    return random_weights(CONFIG, seed=5)


def test_forward_matches_numpy(weights):
    model = Granite(CONFIG, weights)
    expected, routes = numpy_hidden(CONFIG, weights, TOKENS)
    for _ in range(2):          # the tracing call, then the installed kernels
        states = model.hidden(TOKENS)
        for mine, theirs in zip(states, expected, strict=True):
            np.testing.assert_allclose(mine.numpy(), theirs, rtol=2e-4, atol=2e-5)
        assert [r.numpy().tolist() for r in model.routes] == routes
        np.testing.assert_allclose(model(TOKENS).numpy(), numpy_logits(CONFIG, weights, TOKENS), rtol=2e-4, atol=2e-5)


def test_layers_share_one_specification(weights):
    model = Granite(CONFIG, weights)
    model(TOKENS)
    for unit in (0, 2):         # attention with the router and the choice, and the experts
        assert len({block[unit].last.key for block in model.blocks}) == 1
        assert len({id(block[unit].last) for block in model.blocks}) == CONFIG.layers


def test_the_chosen_experts_are_an_index_input(weights):
    """Their numbers stay below the number of experts, and the experts' weights are read at them."""
    model = Granite(CONFIG, weights)
    model(TOKENS)
    ir = model.blocks[0][2].last.ir
    chosen, = [i for i in ir.inputs if i.kind == "index"]
    assert chosen.shape == (len(TOKENS), CONFIG.chosen) and chosen.bound == CONFIG.experts
    assert "layer_gate_up[chosen[" in ir.text() and "layer_down[chosen[" in ir.text()
    # no tensor of the specification holds a copy of the chosen experts' weights
    assert max(np.prod(d.shape) for d in ir.defs) <= len(TOKENS) * CONFIG.chosen * max(CONFIG.width, 2 * CONFIG.hidden)


def test_decode_with_cache_matches_forward(weights):
    model = Granite(CONFIG, weights)
    cache = model.empty_cache(len(TOKENS) + 3)
    for position, token in enumerate(TOKENS):
        logits, cache = model.decode(token, position, cache)
        expected = numpy_logits(CONFIG, weights, TOKENS[:position + 1])
        np.testing.assert_allclose(logits.numpy(), expected, rtol=2e-4, atol=2e-5)


def test_greedy_follows_the_most_likely_token(weights):
    model = Granite(CONFIG, weights)
    generated = model.greedy(TOKENS, 3)
    tokens = list(TOKENS)
    for token in generated:
        assert token == int(np.argmax(numpy_logits(CONFIG, weights, tokens)))
        tokens.append(token)


def test_highest_scores_first():
    scores = np.array([[0.1, 0.9, -0.3, 0.9, 0.5], [2.0, -1.0, 3.0, 0.0, 1.0]], dtype=np.float32)
    assert highest(scores, 3).tolist() == [[1, 3, 4], [2, 0, 4]]


def test_the_compiled_choice_is_the_highest_scores(weights, rng):
    """An expert's rank is how many score higher, and the j-th chosen is the one of rank j: the
    same experts as sorting gives, equal scores included (the lower number wins)."""
    block = Granite(CONFIG, weights).layers[0]
    scores = rng.normal(size=(9, CONFIG.experts)).astype(np.float32)
    scores[1] = 0.25                                # every score equal
    scores[2, [0, 3, 6]] = scores[2].max() + 1.0    # three equal at the top
    scores[3, 4] = scores[3, 2]                     # two equal somewhere
    numbers = block.choose(lm.tensor(scores))
    assert numbers.shape == (9, CONFIG.chosen)
    np.testing.assert_array_equal(numbers.numpy(), highest(scores, CONFIG.chosen).astype(np.float32))
    np.testing.assert_array_equal(numbers.as_index(CONFIG.experts).numpy(), highest(scores, CONFIG.chosen))


def test_numbers_become_indices_inside_the_axis():
    """The bridge between two compiled functions rounds, and keeps what it is given inside the
    axis, whatever it is. It is not something a compiled function can do."""
    x = lm.tensor(np.array([[0.2, 2.6, -3.0, 99.0, float("nan"), 4.49, float("inf")]], dtype=np.float32))
    index = x.as_index(5)
    assert index.kind == "index" and index.numpy().tolist() == [[0, 3, 0, 4, 0, 4, 4]]

    @lm.compile(loops=False, model="test/model", effort="high")
    def inside(v):
        return F.embedding(v, v.as_index(7))

    with pytest.raises(TypeError, match="not part of what gets compiled"):
        inside(lm.tensor(np.arange(7.0, dtype=np.float32)))
    with pytest.raises(ValueError, match="length of the axis"):
        x.as_index(0)


def test_the_gpu_turns_numbers_into_indices_where_they_are(monkeypatch, tmp_path):
    """A compiled function leaves numbers on the GPU; as indices they are still there, and the
    next compiled function reads them in place."""
    from lemma import gpu
    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    monkeypatch.setenv("LEMMA_LLM", "1")          # the stand-in below answers, no model is asked
    from proposal import supply_agent
    # Lemma writes no CUDA: these stand in for the LLM's texts, and are proved like them.
    texts = {
        "def t0[v0:5] = v[v0] * 2.0": "numbers grid 1 block 5\n__global__ void numbers(float* ret, const float* v) {\n"
                                      "    int i = threadIdx.x;\n    ret[i] = v[i] * 2.0f + 0.4f;\n}\n",
        "table[index[v0], v1]": "rows grid 5 block 5\n__global__ void rows(float* ret, const float* table, const int* index) {\n"
                                "    ret[blockIdx.x * 5 + threadIdx.x] = table[index[blockIdx.x] * 5 + threadIdx.x];\n}\n",
        "v[v0] * 0.5": "halved grid 1 block 10\n__global__ void halved(float* ret, const float* v) {\n"
                       "    int i = threadIdx.x;\n    ret[i] = v[i] * 0.5f;\n}\n",
    }
    supply_agent(monkeypatch, lambda prompt: "// lemma: launch " + next(t for k, t in texts.items() if k in prompt))
    table = lm.tensor(np.arange(40.0, dtype=np.float32).reshape(8, 5))

    @lm.compile(loops=False, model="test/model", effort="high")
    def numbers(v):
        return v * 2.0 + 0.4

    @lm.compile(loops=False, model="test/model", effort="high")
    def rows(index):
        return F.embedding(table, index)

    given = np.array([0.0, 3.0, 1.0, 9.0, -2.0], dtype=np.float32)      # 0.4, 6.4, 2.4, 18.4, -3.6
    for _ in range(3):              # the tracing call, then the kernels
        doubled = numbers(lm.tensor(given))
        index = doubled.as_index(8)
        got = rows(index).numpy()
        np.testing.assert_array_equal(got, table.numpy()[[0, 6, 2, 7, 0]])
    assert isinstance(index._v.device, gpu.ResidentIndex)
    assert index.numpy().tolist() == [0, 6, 2, 7, 0]
    # Indices made for a longer axis are checked against the proof's bound, as indices from
    # the host are: 18 is past the 8 rows (Francesco215/lemma#14).
    longer = doubled.as_index(20)
    assert isinstance(longer._v.device, gpu.ResidentIndex)
    with pytest.raises(IndexError):
        rows(longer)
    inside = numbers(lm.tensor(np.array([0.0, 3.0, 1.0, 2.0, 0.0], dtype=np.float32))).as_index(20)
    np.testing.assert_array_equal(rows(inside).numpy(), table.numpy()[[0, 6, 2, 4, 0]])

    # The device and the host round the same way, halves included, and both stay inside the axis.
    @lm.compile(loops=False, model="test/model", effort="high")
    def halved(v):
        return v * 0.5

    odd = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 2.2, 80.0, -3.0, float("nan"), float("inf")], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # the tracing call notices the values that are not numbers
        for _ in range(2):
            there = halved(lm.tensor(odd))
    assert isinstance(there._v.device, gpu.Resident)
    on_host = lm.tensor(odd * np.float32(0.5)).as_index(6).numpy().tolist()
    assert there.as_index(6).numpy().tolist() == on_host == [0, 2, 2, 4, 4, 1, 5, 0, 0, 5]


def test_a_linear_layer_picked_by_index(rng):
    stack = rng.normal(size=(5, 3, 4)).astype(np.float32)
    index = np.array([[0, 4, 2], [3, 3, 1]])
    x = rng.normal(size=(2, 4)).astype(np.float32)
    shared = F.routed_linear(lm.tensor(x), lm.tensor(stack), lm.tensor(index))
    np.testing.assert_allclose(shared.numpy(), np.einsum("tjoi,ti->tjo", stack[index], x), rtol=1e-5, atol=1e-6)
    each = rng.normal(size=(2, 3, 4)).astype(np.float32)
    own = F.routed_linear(lm.tensor(each), lm.tensor(stack), lm.tensor(index))
    np.testing.assert_allclose(own.numpy(), np.einsum("tjoi,tji->tjo", stack[index], each), rtol=1e-5, atol=1e-6)
    with pytest.raises(TypeError, match="index tensor"):
        F.routed_linear(lm.tensor(x), lm.tensor(stack), lm.tensor(x))
    with pytest.raises(ValueError, match="does not go with"):
        F.routed_linear(lm.tensor(each[:, :2]), lm.tensor(stack), lm.tensor(index))
    with pytest.raises(ValueError, match="features"):
        F.routed_linear(lm.tensor(x[:, :3]), lm.tensor(stack), lm.tensor(index))


def test_lookups_in_tables_of_any_shape(rng):
    stack = rng.normal(size=(5, 3, 4)).astype(np.float32)
    index = np.array([[0, 4, 2], [3, 3, 1]])
    np.testing.assert_array_equal(F.embedding(lm.tensor(stack), lm.tensor(index)).numpy(), stack[index])
    np.testing.assert_array_equal(F.embedding(lm.tensor(stack[:, 0, 0]), lm.tensor(index)).numpy(), stack[:, 0, 0][index])
    scores = rng.normal(size=(2, 5)).astype(np.float32)
    np.testing.assert_array_equal(lm.tensor(scores).pick(lm.tensor(index)).numpy(),
                                  np.take_along_axis(scores, index, 1))
    np.testing.assert_array_equal(lm.tensor(scores).pick(lm.tensor(index[:, 0])).numpy(), scores[[0, 1], index[:, 0]])
    with pytest.raises(ValueError, match="must begin with"):
        lm.tensor(scores).pick(lm.tensor(index[:1]))


@pytest.mark.skipif(not HAVE_BEND or not clang.available(), reason="admission needs Bend and clang")
def test_shipped_candidates_are_proved_at_full_size(monkeypatch):
    """The CUDA next to examples/granite.py, for the real widths and vocabulary: every unit of the
    decode path and of the 24-token prompt pass finds its candidate (so the traced specifications
    still have the shipped hashes) and Bend derives its claim."""
    shipped = Path(__file__).resolve().parents[1] / "examples/.lemma"
    cache = Path(os.environ["LEMMA_CACHE"])
    for unit in ("arrive", "attend_decode", "attend", "embed", "experts", "logits"):
        for candidate in shipped.glob(f"{unit}-*/candidate.cu"):
            (cache / candidate.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, cache / candidate.parent.name / "candidate.cu")
    monkeypatch.delenv("LEMMA_DTYPE", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")

    config = Config(layers=1)
    weights = random_weights(Config(vocab=32, layers=1), seed=3)
    table = np.zeros((config.vocab, config.width), dtype=np.float32)
    table[:32] = weights["model.embed_tokens.weight"]
    weights["model.embed_tokens.weight"] = table
    model = Granite(config, weights)
    model.decode(7, 0, model.empty_cache(128))
    model(list(range(24)))
    units = {"arrive": (model.arrive(128), {1}), "attend_decode": (model.blocks[0][1], {8}),
             "embed": (model.embed, {1}), "attend": (model.blocks[0][0], {9}),
             "experts": (model.blocks[0][2], {3, 4}), "logits": (model.logits, {2})}      # one token, and 24
    for name, (unit, launches) in units.items():
        counts = set()
        for kernel in unit.kernels.values():
            assert kernel.status == "verified", f"{name}: {kernel.detail}"
            assert (shipped / Path(kernel.dir).name / "candidate.cu").is_file()
            counts.add(int(kernel.detail.split(" kernels")[0].split()[-1]))
        assert counts == launches, (name, counts)
    assert len(model.blocks[0][2].kernels) == 2 and len(model.logits.kernels) == 2
    assert len(model.blocks[0][1].last.ir.defs) == 82 and len(model.blocks[0][0].last.ir.defs) == 73


def write_safetensors(path, tensors):
    """A safetensors file: eight bytes of header length, a JSON header, the raw tensors."""
    import json
    import struct
    header, blobs, offset = {}, [], 0
    for name, (dtype, values) in tensors.items():
        raw = values.tobytes()
        header[name] = {"dtype": dtype, "shape": list(values.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def test_the_checkpoint_reader_joins_files_and_renames_the_experts(tmp_path, rng):
    """The checkpoint is two files in bfloat16, with the experts under the names of an older
    `transformers`. The reader returns float32 under the names the model uses."""
    def bf16(a):                    # the upper half of a float32
        return (a.view(np.uint32) >> 16).astype("<u2")

    p = "model.layers.0.block_sparse_moe."
    gate_up = rng.normal(size=(3, 4, 2)).astype(np.float32)
    down = rng.normal(size=(3, 2, 2)).astype(np.float32)
    router = rng.normal(size=(3, 2)).astype(np.float32)
    norm = rng.normal(size=(2,)).astype(np.float32)
    write_safetensors(tmp_path / "model-00001-of-00002.safetensors",
                      {p + "input_linear.weight": ("BF16", bf16(gate_up)), "model.norm.weight": ("F32", norm)})
    write_safetensors(tmp_path / "model-00002-of-00002.safetensors",
                      {p + "output_linear.weight": ("BF16", bf16(down)), p + "router.layer.weight": ("BF16", bf16(router))})
    got = read_weights(sorted(str(f) for f in tmp_path.glob("*.safetensors")))
    assert set(got) == {p + "experts.gate_up_proj", p + "experts.down_proj", p + "router.weight", "model.norm.weight"}
    rounded = lambda a: (a.view(np.uint32) & 0xFFFF0000).view(np.float32)
    np.testing.assert_array_equal(got[p + "experts.gate_up_proj"], rounded(gate_up))
    np.testing.assert_array_equal(got[p + "experts.down_proj"], rounded(down))
    np.testing.assert_array_equal(got[p + "router.weight"], rounded(router))
    np.testing.assert_array_equal(got["model.norm.weight"], norm)
    assert all(a.dtype == np.float32 for a in got.values())
