"""One-layer causal prefill versus token-by-token KV-cached inference."""
import re
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import control, core, cuda, prove, verify
from lemma.compiler import Compiled
from examples import transformer as block
from conftest import HAVE_BEND, close
from proposal import StructuredRunner, compile_proposal, group_iterations, refused_proposal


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


class SequenceCentered(block.TransformerLayer):
    def __call__(self, x):
        return super().__call__(x - x.mean(1, keepdim=True))


@pytest.mark.parametrize("layer_type", [block.TransformerLayer, SequenceCentered])
def test_default_replay_uses_each_visible_prefix_and_live_weights(layer_type, rng):
    x = lm.tensor(rng.normal(size=(2, 4, 4)))
    layer = layer_type(4, 3, 6)
    f = lm.compile(block.replay, model="test/model", effort="high")
    f(x, layer)
    layer.k.weight.assign(lm.tensor(rng.normal(size=layer.k.weight.shape)))
    fresh = lm.tensor(rng.normal(size=x.shape))
    for end, row in enumerate(f(fresh, layer), 1):
        visible = fresh[:, :end]
        if layer_type is SequenceCentered:
            visible = visible - visible.mean(1, keepdim=True)
        close(row, _oracle(visible, layer)[end - 1])


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize("length", [1, 3, 8])
def test_prove_one_layer(length, rng, monkeypatch):
    # CPU only: the candidate is saved text that no LLM wrote (tests/saved_cuda.py), so it
    # is read and proved here and never sent to a GPU.
    x, layer = _inputs(length, rng)
    compiled = compile_proposal(block.parallel, block.cached, (x, layer), monkeypatch)
    assert compiled.status == "verified", compiled.last.detail
    assert (Path(compiled.last.dir) / "PROOF.auto.bend").is_file()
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
    if split < n:
        with pytest.raises(verify.Rejected, match="unsupported loop construct: concat of a sequence") as err:
            lm.compile(block.decode)(lm.tensor(columns[split]), tuple(keys), tuple(values), layer)
        assert err.value.kernel.status == "rejected"
    step = lm.compile(block.decode, loops=False, model="test/model", effort="high")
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
    k = refused_proposal(block.parallel, stale, (zeros, layer), monkeypatch)
    assert "candidate not proven" in k.detail
    assert k.executor is None


def _projected_tokens(program, weight, width):
    # A matrix-vector product writes width scalars per token, batched or streamed.
    return sum(int(np.prod(d.shape)) for d in program.defs if weight in core.reads_of(d.body)) // width


def test_cache_saves_prefix_projections(rng):
    n = 8
    x, layer = _inputs(n, rng)
    columns = x.numpy().swapaxes(0, 1)
    prefill, decode = lm.compile(block.parallel, loops=False, model="test/model", effort="high"), lm.compile(block.decode, loops=False, model="test/model", effort="high")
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


@pytest.mark.parametrize("fn", [block.replay, _cached_outputs])
def test_transformer_loops_are_independent_of_sequence_length(fn, rng, monkeypatch):
    def fail_trace(*args):
        pytest.fail("transformer fell back to the flat tracer")
    monkeypatch.setattr(Compiled, "_trace", fail_trace)
    compiled = StructuredRunner(fn)
    _, layer = _inputs(1, rng)
    kernels = []
    for length in (0, 3, 8):
        x = lm.tensor(rng.normal(size=(2, length, 4)))
        outputs = compiled(x, layer)
        expected = _oracle(x, layer)[:length] if length else ()
        for row, want in zip(outputs, expected, strict=True):
            close(row, want)
        kernels.append(compiled.last)
    assert kernels[0] is kernels[1] is kernels[2]
    loops = {f.name: [s.target for s in f.body if isinstance(s, control.Fold)]
             for f in compiled.spec.functions}
    if fn is block.replay:
        assert loops["replay"] == ["end"] and loops["prefill"] == ["t"]
    else:
        assert loops["cached"] == ["t"]
    assert loops["causal_attention_row"] == ["score"]
    assert any(i.op == "map" for i in compiled.last.executor.code)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_transformer_partial_unroll_has_one_certificate_across_lengths(rng, monkeypatch):
    group_iterations(monkeypatch, 2)
    replay = StructuredRunner(block.replay)
    _, layer = _inputs(1, rng)
    kernels = []
    for length in (3, 8):
        x = lm.tensor(rng.normal(size=(2, length, 4)))
        outputs = replay(x, layer)
        for row, want in zip(outputs, _oracle(x, layer)[:length], strict=True):
            close(row, want)
        kernels.append(replay.last)
    assert kernels[0] is kernels[1]
    assert replay.status == "verified", replay.last.detail
    certificate = (Path(replay.last.dir) / "Equivalence.bend").read_text()
    assert prove.check(replay.spec, replay.last.executor, certificate).ok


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


def test_flat_candidate_for_another_length_skips_tracing(monkeypatch, rng):
    x, layer = _inputs(3, rng)
    flat = lm.compile(block.replay, loops=False, model="test/model", effort="high")
    flat(x, layer)
    (Path(flat.last.dir) / "candidate.cu").write_text("candidate for three tokens")
    monkeypatch.setattr(Compiled, "_trace", lambda *args: pytest.fail("traced an incompatible shape"))
    replay = lm.compile(block.replay, model="test/model", effort="high")
    larger = lm.tensor(rng.normal(size=(1, 8, 4)))
    for row, expected in zip(replay(larger, layer), _oracle(larger, layer)[:8], strict=True):
        close(row, expected)


def _compile_saved_replay(source, x, layer):
    flat = lm.compile(block.replay, loops=False, model="test/model", effort="high")
    flat(x, layer)
    (Path(flat.last.dir) / "candidate.cu").write_text(source)
    compiled = lm.compile(block.replay, model="test/model", effort="high")
    compiled(x, layer)
    return compiled


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_a_layer_too_large_for_the_derivation_is_refused(rng, monkeypatch):
    """At 16 tokens the two programs have 3,305 definitions and Bend's machine stack overflows
    on the derivation of the claim. The fixed-shape route still checks every element, but it
    derives no claim, so nothing is installed: the compiler refuses, it does not fall back."""
    x, layer = _inputs(16, rng)
    with pytest.raises(verify.Rejected, match="did not derive the claim"):
        compile_proposal(block.parallel, block.cached, (x, layer), monkeypatch)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
@pytest.mark.parametrize("renamed", [False, True])
def test_saved_cuda_proved_only_element_by_element_is_refused(renamed, rng):
    """This saved candidate drops token zero's query and its one-term softmax. The proof writer
    does not find that rewrite, and only the fixed-shape route, which compares the programs
    element by element after Python has evaluated them, accepts it. That derives no claim,
    so the compiler refuses the candidate. The prover library still says what it checked."""
    source = (Path(__file__).parents[1] / "examples/proposals/transformer_replay_3.cu").read_text()
    source = _module_parameter_names(source)
    if renamed:
        private = set(re.findall(r"__global__ void (\w+)\(", source)) - {"ret0", "ret1", "ret2"}
        source = re.sub(r"\b\w+\b", lambda m: "local_" + m[0] if m[0] in private else m[0], source)
    x, layer = _inputs(3, rng)
    with pytest.raises(verify.Rejected, match="did not derive the claim") as e:
        _compile_saved_replay(source, x, layer)
    kernel = e.value.kernel
    assert kernel.executor is None and kernel.candidate is None
    candidate = cuda.lift(source, kernel.ir)
    checked = prove.check(kernel.ir, candidate)
    assert checked.ok and checked.claim is None
    assert set(checked.laws) == {f"eq_ret{t}_at_{feature}" for t in range(3) for feature in range(4)}
    certificate = checked.certificate
    assert prove.check(kernel.ir, candidate, certificate).ok
    if not renamed:
        # Reflexivity alone does not establish the rewrite of token zero.
        broken = re.sub(r"(def L\.eq_ret0_at_0\([^\n]*\):\n)  [^\n]+", r"\1  {==}", certificate)
        assert broken != certificate
        assert not prove.check(kernel.ir, candidate, broken).ok


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_saved_cuda_with_wrong_attention_value_is_rejected(rng):
    source = (Path(__file__).parents[1] / "examples/proposals/transformer_replay_3.cu").read_text()
    source = _module_parameter_names(source)
    read_value = "(q / d) * t87[((i * 3) + 1)]"
    assert read_value in source
    wrong = source.replace(read_value, "(q / d) * t87[(i * 3)]", 1)
    x, layer = _inputs(3, rng)
    with pytest.raises(verify.Rejected) as e:
        _compile_saved_replay(wrong, lm.zeros(*x.shape), layer)
    assert "candidate not proven" in e.value.kernel.detail
    assert e.value.kernel.candidate is None
