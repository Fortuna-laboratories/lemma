"""Cross-check full recurrent cells against independent batched NumPy equations."""
import shutil
from dataclasses import replace
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import lemma as lm
from conftest import HAVE_BEND
from experiments.cache_induction import recurrent_blocks as blocks, token_scan
from lemma import control_frontend, core, lower_verify, prove
from test_recurrent_step_lowering import propose


def parameters(name, rng):
    if name in ("gru", "lstm"):
        g = 3 if name == "gru" else 4
        shapes = dict(wi=(g, 3, 2), wh=(g, 3, 3), bi=(g, 3), bh=(g, 3))
    elif name == "mamba":
        shapes = dict(norm=(3,), input=(12, 3), conv=(2, 6), conv_bias=(6,),
                      select=(5, 6), dt=(6,), dt_bias=(6,), a_log=(6, 2),
                      skip=(6,), out=(3, 6))
    else:
        shapes = dict(norm=(3,), qkv=(7, 3), conv=(2, 7), a=(3,), dt_bias=(),
                      a_log=(), b=(3,), gate=(3, 3), head_norm=(3,), out=(3, 3))
    return {key: rng.normal(scale=.5, size=shape) for key, shape in shapes.items()}


def states(name, rng):
    shapes = {"lstm": ((3,), (3,)), "mamba": ((6, 2), (6,)), "gated_delta": ((2, 3), (7,))}
    return tuple(rng.normal(size=shape) for shape in shapes[name])


def logistic(x):
    return 1 / (1 + np.exp(-x))


def norm(x, weight):
    return (x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)) * weight


def oracle(name, xs, h, cache, w):
    """Project the complete sequence first. The only serial part is recurrent state."""
    if not len(xs):
        return [], (h, cache)
    outputs = []
    if name == "lstm":
        inputs = np.einsum("ti,goi->tgo", xs, w.wi) + w.bi
        for projected in inputs:
            i, f, g, o = projected + w.wh @ h + w.bh
            cache = logistic(f) * cache + logistic(i) * np.tanh(g)
            h = logistic(o) * np.tanh(cache)
            outputs.append(h)
        return outputs, (h, cache)

    normalized = norm(xs, w.norm)
    if name == "mamba":
        projected, gate = np.split(normalized @ w.input.T, 2, axis=1)
    else:
        projected = normalized @ w.qkv.T
    # Two-tap causal depthwise convolution with a supplied warm cache.
    delayed = np.concatenate((cache[None, :], projected[:-1]))
    conv = delayed * w.conv[0] + projected * w.conv[1]
    if name == "mamba":
        conv += w.conv_bias
    filtered = conv * logistic(conv)
    if name == "mamba":
        params = filtered @ w.select.T
        dt = np.logaddexp(0, params[:, :1] * w.dt + w.dt_bias)
        B, C = np.split(params[:, 1:], 2, axis=1)
        for t in range(len(xs)):
            h = np.exp(-np.outer(dt[t], np.ones(h.shape[1])) * np.exp(w.a_log)) * h + np.outer(dt[t] * filtered[t], B[t])
            y = h @ C[t] + filtered[t] * w.skip
            outputs.append(xs[t] + w.out @ (y * gate[t] * logistic(gate[t])))
    else:
        q, k, v = np.split(filtered, (h.shape[0], 2*h.shape[0]), axis=-1)
        q = q / np.sqrt((q*q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(h.shape[0])
        k = k / np.sqrt((k*k).sum(-1, keepdims=True) + 1e-6)
        decay = np.exp(-np.exp(w.a_log) * np.logaddexp(0, normalized @ w.a + w.dt_bias))
        beta = logistic(normalized @ w.b)
        gate = normalized @ w.gate.T
        for t in range(len(xs)):
            # Use the dense affine matrix, independently of the rank-one implementation.
            A = decay[t] * (np.eye(h.shape[0]) - beta[t] * np.outer(k[t], k[t]))
            h = A @ h + beta[t] * np.outer(k[t], v[t])
            y = norm(q[t] @ h, w.head_norm) * gate[t] * logistic(gate[t])
            outputs.append(xs[t] + w.out @ y)
    return outputs, (h, projected[-1])


@pytest.mark.parametrize("name", ["lstm", "mamba", "gated_delta"])
def test_warm_chunks_match_batched_reference(name, rng):
    weights = parameters(name, rng)
    step = getattr(blocks, name)
    tensor_weights = blocks.Weights(weights)
    state = states(name, rng)
    xs = rng.normal(size=(8, 2 if name == "lstm" else 3))
    for ordered in (False, True):
        carried = tuple(lm.tensor(a) for a in state)
        offset = 0
        for size in (0, 1, 3, 0, 4):
            chunk = xs[offset:offset+size]
            observed = []
            for token in chunk:
                y, *carried = step(lm.tensor(token), *carried, tensor_weights, reordered=ordered)
                observed.append(y.numpy())
            offset += size
            expected, end = oracle(name, xs[:offset], *state, SimpleNamespace(**weights))
            for actual, want in zip(observed, expected[offset-size:offset], strict=True):
                np.testing.assert_allclose(actual, want, rtol=2e-10, atol=1e-12)
            for actual, want in zip(carried, end, strict=True):
                np.testing.assert_allclose(actual.numpy(), want, rtol=2e-10, atol=1e-12)


def token_functions(name):
    step = getattr(blocks, name)
    def reference(x, h, cache, weights):
        return step(x, h, cache, weights)
    def reordered(x, h, cache, weights):
        return step(x, h, cache, weights, reordered=True)
    def stale(x, h, cache, weights):
        y, h_new, _ = step(x, h, cache, weights, reordered=True)
        return y, h_new, cache
    return reference, reordered, stale


@pytest.mark.skipif(not HAVE_BEND, reason="requires Bend")
@pytest.mark.parametrize("name", ["lstm", "mamba", "gated_delta"])
def test_induction_includes_readout_and_both_states(name, rng, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    weights = blocks.Weights(parameters(name, rng))
    h, cache = map(lm.tensor, states(name, rng))
    rows = [lm.tensor(rng.normal(size=2 if name == "lstm" else 3)) for _ in range(2)]
    programs, values = [], []
    for fn in token_functions(name):
        compiled = lm.compile(fn, loops=True)
        values.append(compiled(rows[0], h, cache, weights))
        programs.append(compiled.last.ir)
    spec, candidate, wrong = programs
    good = prove.check(spec, candidate)
    assert good.ok and good.claim, (good.reason[:300], good.output[:600])
    feedback = {"h": "ret1", "cache": "ret2"}
    checked, log = token_scan.check(spec, candidate, feedback, good)
    assert checked, log
    assert not token_scan.check(spec, wrong, feedback, good)[0]
    refused = prove.check(spec, wrong)
    assert not refused.ok and not refused.claim
    assert not prove.check(spec, wrong, proof=good.certificate).ok
    reference, _, stale = token_functions(name)
    current, missed = values[0], values[2]
    np.testing.assert_allclose(current[0].numpy(), missed[0].numpy(), rtol=1e-10, atol=1e-12)
    assert not np.allclose(current[2].numpy(), missed[2].numpy())
    expected = reference(rows[1], *current[1:], weights)[0]
    actual = stale(rows[1], *missed[1:], weights)[0]
    assert not np.allclose(actual.numpy(), expected.numpy(), rtol=1e-8, atol=1e-12)


def test_gru_matches_numpy_and_keeps_state(rng):
    arrays = parameters("gru", rng)
    h = rng.normal(size=3)
    x = rng.normal(size=(8, 2))
    bound = {key: lm.tensor(val) for key, val in arrays.items()}
    for fn in (blocks.gru, blocks.gru_interpolated):
        hidden = h
        carried = lm.tensor(h)
        offset = 0
        for n in (0, 1, 3, 4):
            xs = x[offset:offset+n]
            outputs = fn(lm.tensor(xs), carried, **bound)
            if outputs:
                carried = outputs[-1]
            for y, row in zip(outputs, xs, strict=True):
                a, b = arrays["wi"] @ row + arrays["bi"], arrays["wh"] @ hidden + arrays["bh"]
                r, z = logistic(a[:2] + b[:2])
                hidden = (1-z)*np.tanh(a[2] + r*b[2]) + z*hidden
                np.testing.assert_allclose(y.numpy(), hidden, rtol=2e-10, atol=1e-12)
            offset += n


@pytest.mark.skipif(not HAVE_BEND, reason="requires Bend")
def test_gru_interpolation_in_production_induction(rng):
    induction = None
    for length in (4, 65_536):
        bound = {key: lm.tensor(val) for key, val in parameters("gru", rng).items()}
        bound.update(x=lm.tensor(rng.normal(size=(length, 2))), h=lm.tensor(rng.normal(size=3)))
        spec = control_frontend.capture(blocks.gru, bound, []).program
        candidate = propose(blocks.gru_interpolated, bound)
        result = lower_verify.check(spec, bound, {}, candidate)
        assert result.ok and result.claim, (result.reason[:300], result.output[:600])
        proof, _ = result.certificate.split("def C.preserves(", 1)
        assert "def ind_0(" in proof
        if length == 4:
            compiled = lm.compile(blocks.gru, loops=True)
            expected = compiled(**bound)
            assert compiled.last.lowering == "checked" and compiled.last.lowering_claim
            inputs = {i.name: bound[arg].numpy()
                      for i, (_, arg) in zip(candidate.program.inputs, candidate.sources, strict=True)}
            observed = core.run(candidate.program, inputs)[candidate.program.outputs[0]]
            np.testing.assert_allclose(observed, np.stack([r.numpy() for r in expected]), rtol=2e-10, atol=1e-12)
        if induction is not None:
            assert induction == proof
        induction = proof
        assert lower_verify.check(spec, bound, {}, candidate, proof=result.certificate).ok
        # Drop the hidden-state update in the candidate IR; replay must also catch it.
        defs = [replace(d, body=replace(d.body, step=core.Prev(tuple(core.IVar(v) for v in d.vars[1:]))))
                if isinstance(d.body, core.Scan) else d for d in candidate.program.defs]
        wrong = replace(candidate, program=replace(candidate.program, defs=defs))
        assert not lower_verify.check(spec, bound, {}, wrong).ok
        assert not lower_verify.check(spec, bound, {}, wrong, proof=result.certificate).ok


@pytest.mark.skipif(not shutil.which("lean"), reason="requires Lean 4")
def test_chunked_delta_streaming_theorem():
    source = Path(__file__).resolve().parents[1] / "experiments/cache_induction/ChunkedDelta.lean"
    subprocess.run(["lean", "-DwarningAsError=true", str(source)], check=True)
