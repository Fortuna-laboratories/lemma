"""CPU experiment. Run from the repository root with PYTHONPATH=."""
import inspect
import json
import os
import tempfile

import numpy as np
import lemma as lm
from examples import causal_conv, neurons
from lemma import control_frontend, prove, verify
from experiments.cache_induction import induction


def rnn_step(x, w, h):
    new = (w @ h + x).relu()
    return new * 2, new


def rnn_step_stream(x, w, h):
    new = (x + (w * h).sum(1)).relu()
    return 2 * new, new


def rnn_replay(x, w, h):
    rows = []
    state = h
    for end in range(x.shape[0]):
        state = h
        for t in range(end + 1):
            y, state = rnn_step(x[t], w, state)
        rows.append(y)
    return (*rows, state)


def rnn_stream(x, w, h):
    rows = []
    state = h
    for t in range(x.shape[0]):
        y, state = rnn_step_stream(x[t], w, state)
        rows.append(y)
    return (*rows, state)


def delta_step(q, k, v, a, b, h):
    # K x V state, K x 1 key/query, V-dimensional value, scalar gates.
    decayed = a * h
    next_h = decayed + k * (b * (v - (k * decayed).sum(0)))
    return (q * next_h).sum(0), next_h


def delta_step_stream(q, k, v, a, b, h):
    prediction = a * (h * k).sum(0)
    next_h = (b * k) * (v - prediction) + h * a
    return (next_h * q).sum(0), next_h


def delta_replay(q, k, v, a, b, h):
    rows = []
    state = h
    for end in range(q.shape[0]):
        state = h
        for t in range(end + 1):
            y, state = delta_step(q[t], k[t], v[t], a[t], b[t], state)
        rows.append(y)
    return (*rows, state)


def delta_stream(q, k, v, a, b, h):
    rows = []
    state = h
    for t in range(q.shape[0]):
        y, state = delta_step_stream(q[t], k[t], v[t], a[t], b[t], state)
        rows.append(y)
    return (*rows, state)


def gated_stream(a, x, h):
    rows = []
    for t in range(x.shape[0]):
        h = x[t] + h * a[t]
        rows.append(h)
    return tuple(rows)


def stale_rnn(x, w, h):
    y, _ = rnn_step_stream(x, w, h)
    return y, h


def stale_delta(q, k, v, a, b, h):
    y, _ = delta_step_stream(q, k, v, a, b, h)
    return y, h


def compare_loop(ref, cand, args):
    caps = []
    for fn in (ref, cand):
        bound = inspect.signature(fn).bind(*args).arguments
        cells, _, _ = lm.compile(fn, loops=True)._discover(bound)
        cap = control_frontend.capture(fn, bound, cells)
        if cap is None:
            return {'capture_declined': fn.__name__}
        caps.append(cap.program)
    result = induction.compare(*caps)
    return {'checked': result.checked, 'stage': result.stage, 'reason': result.detail.splitlines()[0]}


def compiled_loop(fn, args):
    compiled = lm.compile(fn, loops=True)
    try:
        compiled(*args)
    except verify.Rejected as e:
        return {'refused': str(e).split('. Rewrite')[0]}
    return {'lowering': getattr(compiled.last, 'lowering', None), 'checked_lowering': bool(getattr(compiled.last, 'lowering_claim', None)), 'execution': compiled.status}


def compare_steps(functions, args):
    programs = []
    numeric = []
    for fn in functions:
        compiled = lm.compile(fn, loops=True)
        ys = compiled(*args)
        programs.append(compiled.last.ir)
        numeric.append([y.numpy() for y in ys])
    # Compare both return values independently, including the state for the next chunk.
    results = []
    for p, values in zip(programs[1:], numeric[1:], strict=True):
        verdict = prove.check(programs[0], p)
        matches = [bool(np.allclose(a, b, rtol=1e-10, atol=1e-10)) for a,b in zip(numeric[0], values, strict=True)]
        results.append({'strict_proof': verdict.ok and verdict.claim is not None, 'reason': verdict.reason, 'output_and_state_match': matches})
    assert results[0]['output_and_state_match'] == [True, True]
    assert results[1]['output_and_state_match'] == [True, False] and not results[1]['strict_proof']
    return results


def main():
    rng = np.random.default_rng(42)
    for n in (0, 1, 4, 8):
        def rand(*shape):
            return lm.tensor(rng.normal(size=shape))
        def gates(*shape):
            return lm.tensor(rng.uniform(.25, .95, size=shape))
        x, w, h = rand(n, 3), rand(3, 3), rand(3)
        keys = rng.normal(size=(n, 3, 1))
        k = lm.tensor(keys / np.linalg.norm(keys, axis=1, keepdims=True))
        d = (rand(n, 3, 1), k, rand(n, 2), gates(n), gates(n), rand(3, 2))
        gate_args = (gates(n, 3), x, h)
        geom_args = (tuple(x[t] for t in range(n)), gates(3), rand(3), h)
        for name, ref, cand, args in [('geometric', causal_conv.geometric_parallel, causal_conv.geometric_stream, geom_args), ('gated', neurons.gated, gated_stream, gate_args), ('rnn', rnn_replay, rnn_stream, (x, w, h)), ('delta', delta_replay, delta_stream, d)]:
            expected = ref(*args)
            observed = cand(*args)
            for want, got in zip(expected, observed, strict=True):
                np.testing.assert_allclose(want.numpy(), got.numpy(), rtol=1e-10, atol=1e-10)
            if name == 'delta':
                # Compose the per-token affine maps inside each chunk independently
                # of the incoming state, then apply them to the shared chunk seed.
                q, keys, values, decay, beta, initial = [u.numpy() for u in args]
                for width in (1, 3, 8):
                    state = initial
                    for start in range(0, n, width):
                        transform = np.eye(3)
                        offset = np.zeros_like(initial)
                        seed = state
                        for t in range(start, min(start + width, n)):
                            key = keys[t]
                            step = decay[t] * (np.eye(3) - beta[t] * key @ key.T)
                            transform = step @ transform
                            offset = step @ offset + beta[t] * key * values[t]
                            state = transform @ seed + offset
                            np.testing.assert_allclose(observed[t].numpy(), (q[t].T @ state)[0], rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(observed[-1].numpy(), state, rtol=1e-10, atol=1e-10)
            if n == 4:
                print(name, 'prototype', json.dumps(compare_loop(ref, cand, args)), flush=True)
                print(name, 'stock source lowering', json.dumps(compiled_loop(cand, args)), flush=True)
        if n == 4:
            print('rnn step', json.dumps(compare_steps((rnn_step, rnn_step_stream, stale_rnn), (x[1], w, h))), flush=True)
            delta_args = tuple(z[1] for z in d[:-1]) + (d[-1],)
            print('delta step', json.dumps(compare_steps((delta_step, delta_step_stream, stale_delta), delta_args)), flush=True)
    print('All numerical checks passed at lengths 0, 1, 4 and 8.')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(LEMMA_LLM='0', LEMMA_STRICT='1', LEMMA_DEVICE='cpu', LEMMA_CACHE=cache, LEMMA_QUIET='1', LEMMA_DTYPE='float64')
        main()
