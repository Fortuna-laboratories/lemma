"""Verify time-parallel causal convolutions against their one-token implementations."""
from collections import Counter
from pathlib import Path
from string import Template

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, gpu, prove
from examples import causal_conv as conv
from conftest import HAVE_BEND, close
from proposal import candidate_source, compile_proposal, refused_proposal, trace_program


needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


def _geometric_signal(n):
    # A cold-start impulse with alternating signs, plus a warm-start channel.
    x = np.random.default_rng(42).standard_normal((n, 2))
    x[:, 0] = 0.
    if n:
        x[0, 0] = 1.
    return tuple(lm.tensor(row) for row in x), lm.tensor([-.5, .75]), lm.tensor([2., -1.5]), lm.tensor([0., 3.])


def _geometric_oracle(args):
    tokens, decay, gain, initial = args
    if not tokens:
        return (initial.numpy(),)
    x = np.stack([token.numpy() for token in tokens])
    a, seed = decay.numpy(), initial.numpy()
    lags = np.arange(len(tokens))
    states = np.column_stack([np.convolve(x[:, k], a[k] ** lags)[:len(tokens)] + seed[k] * a[k] ** (lags + 1)
                              for k in range(x.shape[1])])
    return (*(states * gain.numpy()), states[-1])


def _assert_outputs(outputs, expected, **tolerance):
    for actual, want in zip(outputs, expected, strict=True):
        close(actual, want, **tolerance)


@needs_bend
@pytest.mark.parametrize(("length", "device"), [
    *((length, "cpu") for length in range(1, 11)),
    pytest.param(4, "gpu", marks=pytest.mark.skipif(not gpu.available(), reason="needs CUDA")),
])
def test_dense_convolution_proves_every_output_and_the_continuation(length, device, monkeypatch):
    monkeypatch.setenv("LEMMA_DEVICE", device)
    args = _geometric_signal(length)
    f = compile_proposal(conv.geometric_parallel, conv.geometric_stream, args, monkeypatch)
    expected = _geometric_oracle(args)
    # Compilation returns the eager output on the first call. Exercise the
    # installed candidate (or the reference fallback) on the next call.
    _assert_outputs(f(*args), expected, rtol=2e-6, atol=1e-6)
    assert f.status == "verified", f.last.detail
    directory = Path(f.last.dir)
    assert (directory / "PROOF.auto.bend").is_file()
    assert (directory / "candidate.cu").is_file()
    assert len(f.last.ir.outputs) == length + 1
    assert core.cost(f.last.candidate) < core.cost(f.last.ir)
    if device == "gpu":
        assert isinstance(f.last.executor, gpu.GpuProgram)


def _one_token_parallel(token, decay, gain, state):
    return conv.geometric_parallel((token,), decay, gain, state)


@needs_bend
def test_single_token_calls_and_chunk_boundaries(monkeypatch):
    tokens, decay, gain, seed = args = _geometric_signal(11)
    expected = _geometric_oracle(args)
    step = compile_proposal(_one_token_parallel, conv.geometric_step,
                             (tokens[0], decay, gain, seed), monkeypatch)
    assert step.status == "verified", step.last.detail
    for split in (0, 1, 5, len(tokens)):
        # Prefill a prefix in parallel, then decode using only the returned state.
        *outputs, state = conv.geometric_parallel(tokens[:split], decay, gain, seed)
        for token in tokens[split:]:
            output, state = step(token, decay, gain, state)
            outputs.append(output)
        _assert_outputs((*outputs, state), expected, rtol=1e-12, atol=1e-12)
    assert len(step.kernels) == 1


def _stale_cache(tokens, decay, gain, initial):
    *outputs, _ = conv.geometric_stream(tokens, decay, gain, initial)
    return (*outputs, initial)


@needs_bend
def test_correct_outputs_with_a_stale_continuation_are_rejected(monkeypatch):
    tokens, decay, gain, seed = _geometric_signal(4)
    args = tuple(lm.zeros(2) for _ in tokens), decay, gain, lm.zeros(2)
    # Even the incorrect cache agrees on the tracing batch.
    _assert_outputs(_stale_cache(*args), _geometric_oracle(args))
    k = refused_proposal(conv.geometric_parallel, _stale_cache, args, monkeypatch)
    assert "bend rejected the proof" in k.detail, k.detail
    assert k.executor is None
    assert not (Path(k.dir) / "candidate.cu").exists()
    # Nonzero data separates the continuations while every visible token agrees.
    other = tokens, decay, gain, seed
    *outputs, stale = _stale_cache(*other)
    *expected, correct = _geometric_oracle(other)
    _assert_outputs(outputs, expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(stale.numpy(), correct)


def test_dense_and_cached_work_in_the_live_ir():
    costs = []
    for n in (4, 8, 16):
        args = _geometric_signal(n)
        dense = trace_program(conv.geometric_parallel, args).last.ir
        stream = trace_program(conv.geometric_stream, args).last.ir
        for program, expected in ((dense, range(n, 0, -1)), (stream, [1] * n)):
            reads = Counter(name for d in program.defs for name in core.reads_of(d.body))
            assert [reads[f"tokens_{i}"] for i in range(n)] == list(expected)
        costs.append((core.cost(dense), core.cost(stream)))
    for (dense, stream), (next_dense, next_stream) in zip(costs, costs[1:]):
        assert 3 * dense < next_dense <= 4 * dense
        assert next_stream == 2 * stream


def _append_in_parallel(terms, token, decay, gain):
    # Each row of terms is an old input times its old convolution coefficient.
    # Appending a token advances every old coefficient by one power of decay.
    state = token + (decay * terms).sum(0)
    return gain * state, state


def _append_from_cache(terms, token, decay, gain):
    # Instantiate the incoming invariant. Only the test harness reads history.
    return conv.geometric_step(token, decay, gain, terms.sum(0))


@pytest.fixture
def append_programs():
    args = lm.rand(4, 2), lm.rand(2), lm.rand(2), lm.rand(2)
    spec = trace_program(_append_in_parallel, args).last.ir
    return spec, cuda.lift(candidate_source(_append_from_cache, args), spec)


@needs_bend
def test_automatically_prove_the_general_cache_invariant(append_programs):
    result = prove.check(*append_programs)
    if result.reason == "bend rejected the proof of eq_ret1":
        pytest.xfail("automatic search cannot yet factor decay out of a tensor sum")
    assert result.ok, result.reason


@needs_bend
def test_general_cache_invariant_with_induction(append_programs):
    spec, candidate = append_programs
    laws = prove.laws(spec, candidate)
    assert laws.names == ["eq_ret1"]  # emitted token is the same readout of the claimed state
    em = prove._Emitter(spec, candidate)
    axis, = laws.vars["ret1"]

    def read(name, *indices):
        return em.e(core.Read(name, tuple(core.IVar(i) for i in indices)), "S")

    template = Path(__file__).parent / "proofs" / "causal_conv_append.bend.in"
    proof = Template(template.read_text()).substitute(
        params=", ".join([*laws.params, axis]), decay=read("decay", axis), token=read("token", axis),
        term=read("terms", "j", axis), length=em.i(core.IConst(spec.shape_of("terms")[0])),
    )
    result = prove.check(spec, candidate, proof)
    assert result.ok, result.output


def _fir_reference(older, previous, token, taps):
    (output,) = conv.fir_parallel((token,), taps, older, previous)
    return output, *conv.fir_cache(previous, token, taps)


def _fir_transition(older, previous, token, taps):
    return conv.fir_step(token, taps, *conv.fir_cache(older, previous, taps))


@needs_bend
def test_three_independent_taps_preserve_the_stream_invariant(monkeypatch):
    # Invariant before token t: the cache holds w1*x[t-1] + w2*x[t-2]
    # and w2*x[t-1]. Prove the output and BOTH entries of the next cache
    # for symbolic history and weights. The same step composes at any t.
    args = lm.rand(2), lm.rand(2), lm.rand(2), tuple(lm.rand(2) for _ in range(3))
    f = compile_proposal(_fir_reference, _fir_transition, args, monkeypatch)
    assert f.status == "verified", f.last.detail
    assert (Path(f.last.dir) / "PROOF.auto.bend").is_file()
    _assert_outputs(f(*args), [x.numpy() for x in _fir_reference(*args)])


def test_three_tap_prefix_replay_versus_online_decode(rng):
    n = 12
    x = rng.normal(size=n)
    tokens = tuple(lm.tensor(v) for v in x)
    weights = np.array([1.5, -2., .25])
    taps = tuple(lm.tensor(w) for w in weights)
    older, previous = lm.zeros(), lm.zeros()
    pending, following = lm.zeros(), lm.zeros()
    expected = np.convolve(x, weights)[:n]
    parallel, step = lm.compile(conv.fir_parallel, loops=False, model="test/model", effort="high"), lm.compile(conv.fir_step, loops=False, model="test/model", effort="high")
    replay_cost, decode_cost = 0, 0
    for end, token in enumerate(tokens, 1):
        prefix = parallel(tokens[:end], taps, older, previous)
        output, pending, following = step(token, taps, pending, following)
        _assert_outputs(prefix, expected[:end])
        _assert_outputs((output,), expected[end - 1:end])
        replay_cost += core.cost(parallel.last.ir)
        decode_cost += core.cost(step.last.ir)
    # Replaying each full prefix computes 1+...+N output positions.
    # The cached step does the same fixed amount of arithmetic once per token.
    assert len(step.kernels) == 1
    assert replay_cost * 2 == (n + 1) * decode_cost
