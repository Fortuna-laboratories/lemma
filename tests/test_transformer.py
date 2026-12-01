"""One-layer causal prefill versus token-by-token KV-cached inference."""
import re
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import core, gpu, llm, prove
from examples import transformer as block
from conftest import HAVE_BEND, close
from proposal import compile_proposal


def _inputs(n, rng, batch=1):
    d, head, hidden = 4, 3, 6
    layer = block.TransformerLayer(d, head, hidden)
    for projection in vars(layer).values():
        projection.weight = lm.tensor(rng.normal(scale=.5, size=projection.weight.shape))
    return lm.tensor(rng.normal(size=(batch, n, d))), layer


def _module_parameter_names(source):
    # The saved proposal predates the module API and uses dictionary argument names.
    return re.sub(r"\bweights_(q|k|v|out|up|down)\b", r"layer_\1_weight", source)


def _oracle(x, layer):
    x = x.numpy()
    w = {k: v.weight.numpy().T for k, v in vars(layer).items()}

    def norm(a):
        return a / np.sqrt(np.mean(a**2, axis=-1, keepdims=True) + 1e-5)

    z = norm(x)
    q, k, v = (z @ w[name] for name in ("q", "k", "v"))
    logits = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    logits[:, *np.triu_indices(x.shape[1], 1)] = -np.inf
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    h = x + ((exp / exp.sum(axis=-1, keepdims=True)) @ v) @ w["out"]
    y = h + np.maximum(norm(h) @ w["up"], 0) @ w["down"]
    return tuple(row for tensor in (y, k, v) for row in tensor.swapaxes(0, 1))


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize(("length", "device"), [
    (1, "cpu"), (3, "cpu"), (8, "cpu"), (16, "cpu"),
    pytest.param(3, "gpu", marks=pytest.mark.skipif(not gpu.available(), reason="needs CUDA")),
])
def test_prove_one_layer(length, device, rng, monkeypatch):
    x, layer = _inputs(length, rng)
    monkeypatch.setenv("LEMMA_DEVICE", device)
    compiled = compile_proposal(block.parallel, block.cached, (x, layer), monkeypatch)
    assert compiled.status == "verified", compiled.last.detail
    assert (Path(compiled.last.dir) / "PROOF.auto.bend").is_file()
    if device == "gpu":
        assert isinstance(compiled.last.executor, gpu.GpuProgram)
    kernel = compiled.last
    fresh = lm.tensor(rng.normal(size=x.shape))
    for result, want in zip(compiled(fresh, layer), _oracle(fresh, layer), strict=True):
        close(result, want, rtol=2e-5, atol=2e-6)
    assert compiled.last is kernel


@pytest.mark.parametrize("split", [0, 1, 4, 7])
def test_prefill_then_decode_one_token_at_a_time(split, rng):
    n = 7
    x, layer = _inputs(n, rng, batch=2)
    columns = x.numpy().swapaxes(0, 1)
    prefix = block.parallel(lm.tensor(columns[:split].swapaxes(0, 1)), layer) if split else ()
    outputs, keys, values = (list(prefix[i * split:(i + 1) * split]) for i in range(3))
    step = lm.compile(block.decode)
    for token in columns[split:]:
        output, key, value = step(lm.tensor(token), tuple(keys), tuple(values), layer)
        outputs.append(output)
        keys.append(key)
        values.append(value)
    for result, want in zip((*outputs, *keys, *values), _oracle(x, layer), strict=True):
        close(result, want)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize("which", ["key", "value"])
def test_stale_cache_is_rejected_even_when_outputs_match(which, rng, monkeypatch):
    n = 3
    x, layer = _inputs(n, rng)
    wrong = 2 * n - 1 if which == "key" else 3 * n - 1

    def stale(x, layer):
        result = list(block.cached(x, layer))
        result[wrong] = result[wrong - 1]
        return tuple(result)

    zeros = lm.zeros(*x.shape)
    for result, want in zip(stale(zeros, layer), _oracle(zeros, layer), strict=True):
        close(result, want)
    for i, (result, want) in enumerate(zip(stale(x, layer), _oracle(x, layer), strict=True)):
        if i == wrong:
            assert not np.allclose(result.numpy(), want)
        else:
            close(result, want)
    compiled = compile_proposal(block.parallel, stale, (zeros, layer), monkeypatch)
    assert compiled.status == "reference" and "candidate not proven" in compiled.last.detail
    assert compiled.last.executor is None


def _projected_tokens(program, weight, width):
    # A matrix-vector product writes width scalars per token, batched or streamed.
    return sum(int(np.prod(d.shape)) for d in program.defs if weight in core.reads_of(d.body)) // width


def test_cache_saves_prefix_projections(rng):
    n = 8
    x, layer = _inputs(n, rng)
    columns = x.numpy().swapaxes(0, 1)
    prefill, decode = lm.compile(block.parallel), lm.compile(block.decode)
    replayed, streamed = {"k": 0, "v": 0}, {"k": 0, "v": 0}
    keys, values = [], []
    for t, token in enumerate(columns, 1):
        prefill(lm.tensor(columns[:t].swapaxes(0, 1)), layer)
        _, key, value = decode(lm.tensor(token), tuple(keys), tuple(values), layer)
        for name in ("k", "v"):
            width = getattr(layer, name).weight.shape[0]
            direct = _projected_tokens(prefill.last.ir, "layer_" + name + "_weight", width)
            cached = _projected_tokens(decode.last.ir, "layer_" + name + "_weight", width)
            assert (direct, cached) == (t, 1)
            replayed[name] += direct
            streamed[name] += cached
        # Exact attention still reads each preceding key and value.
        inputs = {i.name for i in decode.last.ir.inputs}
        assert all(f"{kind}_{i}" in inputs for kind in ("keys", "values") for i in range(t - 1))
        keys.append(key)
        values.append(value)
    assert replayed == {"k": n * (n + 1) // 2, "v": n * (n + 1) // 2}
    assert streamed == {"k": n, "v": n}


def _cached_outputs(x, layer):
    return block.cached(x, layer)[:x.shape[1]]


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize("length", [3, 8])
def test_compile_entire_prefix_replay(length, rng, monkeypatch):
    x, layer = _inputs(length, rng)
    f = compile_proposal(block.replay, _cached_outputs, (x, layer), monkeypatch)
    assert f.status == "verified", f.last.detail
    for name in ("k", "v"):
        width = getattr(layer, name).weight.shape[0]
        assert _projected_tokens(f.last.ir, "layer_" + name + "_weight", width) == length * (length + 1) // 2
        assert _projected_tokens(f.last.candidate, "layer_" + name + "_weight", width) == length
    # Each live attention pair contributes one softmax exponential. Tracing
    # already drops the old output rows that the outer loop never returns.
    for program in (f.last.ir, f.last.candidate):
        pairs = sum(isinstance(d.body, core.Fn) and d.body.name == "exp" for d in program.defs)
        assert pairs == length * (length + 1) // 2
    assert core.cost(f.last.candidate) < core.cost(f.last.ir)
    fresh = lm.tensor(rng.normal(size=x.shape))
    for actual, expected in zip(f(fresh, layer), _oracle(fresh, layer)[:length], strict=True):
        close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize(("renamed", "device"), [
    (False, "cpu"), (True, "cpu"),
    pytest.param(False, "gpu", marks=pytest.mark.skipif(not gpu.available(), reason="needs CUDA")),
])
def test_saved_cuda_proves_only_observable_results(renamed, device, monkeypatch, rng):
    monkeypatch.setenv("LEMMA_DEVICE", device)

    source = (Path(__file__).parents[1] / "examples/proposals/transformer_replay_3.cu").read_text()
    source = _module_parameter_names(source)
    if renamed:
        private = set(re.findall(r"__global__ void (\w+)\(", source)) - {"ret0", "ret1", "ret2"}
        source = re.sub(r"\b\w+\b", lambda m: "local_" + m[0] if m[0] in private else m[0], source)
    monkeypatch.setattr(llm, "propose", lambda *args: source)
    monkeypatch.setenv("LEMMA_LLM", "1")
    x, layer = _inputs(3, rng)
    compiled = lm.compile(block.replay)
    compiled(x, layer)
    assert compiled.status == "verified", compiled.last.detail
    kernel = compiled.last
    if device == "gpu":
        assert isinstance(kernel.executor, gpu.GpuProgram)
    directory = Path(kernel.dir)
    certificate = (directory / "PROOF.auto.bend").read_text()
    claims = (directory / "LAWS.bend").read_text()
    assert set(re.findall(r"^law (\w+):", claims, re.M)) == {
        f"eq_ret{t}_at_{feature}" for t in range(3) for feature in range(4)
    }
    assert prove.check(kernel.ir, kernel.candidate, certificate).ok
    if not renamed and device == "cpu":
        # Token zero dropped the query and its singleton softmax. Reflexivity
        # alone does not establish that algebraic rewrite.
        broken = re.sub(r"(def L\.eq_ret0_at_0\([^\n]*\):\n)  [^\n]+", r"\1  {==}", certificate)
        assert broken != certificate
        assert not prove.check(kernel.ir, kernel.candidate, broken).ok
    fresh = lm.tensor(rng.normal(size=x.shape))
    for got, expected in zip(compiled(fresh, layer), _oracle(fresh, layer)[:3], strict=True):
        close(got, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_saved_cuda_with_wrong_attention_value_is_rejected(monkeypatch, rng):
    source = (Path(__file__).parents[1] / "examples/proposals/transformer_replay_3.cu").read_text()
    source = _module_parameter_names(source)
    read_value = "(q / d) * t87[((i * 3) + 1)]"
    assert read_value in source
    wrong = source.replace(read_value, "(q / d) * t87[(i * 3)]", 1)
    monkeypatch.setattr(llm, "propose", lambda *args: wrong)
    monkeypatch.setenv("LEMMA_LLM", "1")
    x, layer = _inputs(3, rng)
    f = lm.compile(block.replay)
    f(lm.zeros(*x.shape), layer)
    assert f.status == "reference" and "candidate not proven" in f.last.detail
    assert f.last.candidate is None
