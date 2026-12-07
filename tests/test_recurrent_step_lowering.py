"""Use the single-step scalar proof to validate an alternative recurrent lowering."""
import numpy as np
import pytest

import lemma as lm
from conftest import HAVE_BEND
from lemma import control_frontend, core, lower_verify
from lemma.compiler import Compiled
from lemma.control_compile import ControlKernel


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


def delta_outputs(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        decayed = a[t] * h
        h = decayed + k[t] * (b[t] * (v[t] - (k[t] * decayed).sum(0)))
        out.append((q[t] * h).sum(0))
    return tuple(out)


def delta_outputs_reordered(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        prediction = a[t] * (h * k[t]).sum(0)
        h = (b[t] * k[t]) * (v[t] - prediction) + h * a[t]
        out.append((h * q[t]).sum(0))
    return tuple(out)


def inputs(length):
    rng = np.random.default_rng(42)
    keys = rng.normal(size=(length, 3, 1))
    return dict(q=lm.tensor(rng.normal(size=keys.shape)),
                k=lm.tensor(keys / np.linalg.norm(keys, axis=1, keepdims=True)),
                v=lm.tensor(rng.normal(size=(length, 2))),
                a=lm.tensor(rng.uniform(.25, .95, length)),
                b=lm.tensor(rng.uniform(.25, .95, length)),
                h=lm.tensor(rng.normal(size=(3, 2))))


def propose(fn, bound):
    cap = control_frontend.capture(fn, bound, [])
    kernel = ControlKernel(fn, cap, None)
    return lm.compile(fn, loops=True)._propose_lowering(cap, kernel, bound, [], normalize=True)


def delta_stale_state(q, k, v, a, b, h):
    # The current row is correct. The next iteration loses the write to memory.
    out = []
    for t in range(q.shape[0]):
        prediction = a[t] * (h * k[t]).sum(0)
        updated = (b[t] * k[t]) * (v[t] - prediction) + h * a[t]
        out.append((updated * q[t]).sum(0))
        h = h * a[t]
    return tuple(out)


def test_reordered_update_compiles(monkeypatch):
    bound = inputs(4)
    candidate = propose(delta_outputs_reordered, bound)
    monkeypatch.setattr(Compiled, "_propose_lowering", lambda *args, **kwargs: candidate)
    compiled = lm.compile(delta_outputs, loops=True)
    compiled(**bound)
    assert compiled.last.lowering == "checked" and compiled.last.lowering_claim
    assert compiled.last.ir == candidate.program
    got = core.run(compiled.last.ir, compiled.last.inputs(bound))[compiled.last.ir.outputs[0]]
    np.testing.assert_allclose(got, np.stack([r.numpy() for r in delta_outputs(**bound)]), rtol=2e-6, atol=1e-6)


def test_reordered_update_proof_replays_and_cannot_prove_stale_state():
    short_induction = None
    for length in (4, 65_536):
        bound = inputs(length)
        spec = control_frontend.capture(delta_outputs, bound, []).program
        candidate = propose(delta_outputs_reordered, bound)
        good = lower_verify.check(spec, bound, {}, candidate)
        assert good.ok and good.claim, (good.reason, good.output)
        # The specialization declares extra literal-size facts for small lengths.
        induction, entry = good.certificate.split("def C.preserves(", 1)
        assert entry and "def ind_0(" in induction
        if short_induction is None:
            short_induction = induction
            want, stale = delta_outputs(**bound), delta_stale_state(**bound)
            np.testing.assert_allclose(stale[0].numpy(), want[0].numpy(), rtol=2e-6, atol=1e-6)
            assert not np.allclose(stale[1].numpy(), want[1].numpy())
        assert induction == short_induction
        assert lower_verify.check(spec, bound, {}, candidate, proof=good.certificate).ok
        bad = propose(delta_stale_state, bound)
        assert not lower_verify.check(spec, bound, {}, bad).ok
        replay = lower_verify.check(spec, bound, {}, bad, proof=good.certificate)
        assert not replay.ok and replay.claim is None and "Bend rejected" in replay.reason


def scaled_rnn(x, w, gate, h):
    out = []
    for t in range(x.shape[0]):
        h = (x[t] + (w * (gate[t] * h)).sum(1)).relu()
        out.append(h)
    return tuple(out)


def scaled_rnn_reordered(x, w, gate, h):
    out = []
    for t in range(x.shape[0]):
        h = (gate[t] * (w * h).sum(1) + x[t]).relu()
        out.append(h)
    return tuple(out)


def test_one_token_proof_under_a_nonlinear_state_update():
    bound = dict(x=lm.rand(8, 3), w=lm.rand(3, 3), gate=lm.rand(8), h=lm.rand(3))
    spec = control_frontend.capture(scaled_rnn, bound, []).program
    candidate = propose(scaled_rnn_reordered, bound)
    result = lower_verify.check(spec, bound, {}, candidate)
    assert result.ok and result.claim, (result.reason, result.output)
