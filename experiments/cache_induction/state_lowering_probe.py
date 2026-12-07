"""Check production loop lowering on state and readout histories at two sequence lengths."""
import json
import numpy as np
import lemma as lm
from lemma import control_frontend, core, lower_verify
from lemma.control_compile import ControlKernel
import os
import tempfile


def rnn_states(x, w, h):
    out = []
    for t in range(x.shape[0]):
        h = (x[t] + (w * h).sum(1)).relu()
        out.append(h)
    return tuple(out)


def delta_states(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        decayed = a[t] * h
        h = decayed + k[t] * (b[t] * (v[t] - (k[t] * decayed).sum(0)))
        out.append(h)
    return tuple(out)


def delta_outputs(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        decayed = a[t] * h
        h = decayed + k[t] * (b[t] * (v[t] - (k[t] * decayed).sum(0)))
        out.append((q[t] * h).sum(0))
    return tuple(out)


def gated_states(a, x, h):
    out = []
    for t in range(x.shape[0]):
        h = x[t] + h * a[t]
        out.append(h)
    return tuple(out)


def delta_outputs_reordered(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        prediction = a[t] * (h * k[t]).sum(0)
        h = (b[t] * k[t]) * (v[t] - prediction) + h * a[t]
        out.append((h * q[t]).sum(0))
    return tuple(out)


def delta_outputs_stale(q, k, v, a, b, h):
    out = []
    for t in range(q.shape[0]):
        old = h
        decayed = a[t] * h
        h = decayed + k[t] * (b[t] * (v[t] - (k[t] * decayed).sum(0)))
        out.append((q[t] * old).sum(0))
    return tuple(out)


def lowering(reference, candidate, bound):
    spec = control_frontend.capture(reference, bound, [])
    captured = control_frontend.capture(candidate, bound, [])
    kernel = ControlKernel(candidate, captured, None)
    compiled = lm.compile(candidate, loops=True)
    proposal = compiled._propose_lowering(captured, kernel, bound, [], normalize=True)
    verdict = lower_verify.check(spec.program, bound, {}, proposal)
    result = {'checked': bool(verdict.ok and verdict.claim), 'reason': verdict.reason.split(': add(')[0],
              'ir_defs': len(proposal.program.defs)}
    if next(iter(bound.values())).shape[0] == 4:
        data = {x.name: bound[arg].numpy() for x, (_, arg) in zip(proposal.program.inputs, proposal.sources, strict=True)}
        got = core.run(proposal.program, data)[proposal.program.outputs[0]]
        expected = np.stack([r.numpy() for r in reference(**bound)])
        result['numerical_match'] = bool(np.allclose(got, expected, rtol=1e-10, atol=1e-10))
    return result


def probe():
    rng = np.random.default_rng(42)
    def tensor(*shape):
        return lm.tensor(rng.normal(size=shape))
    for n in (4, 65_536):
        x = tensor(n, 3)
        gargs = dict(a=tensor(n, 3), x=x, h=tensor(3))
        rargs = dict(x=x, w=tensor(3,3), h=tensor(3))
        keys = rng.normal(size=(n, 3, 1))
        dargs = dict(q=tensor(n,3,1), k=lm.tensor(keys / np.linalg.norm(keys, axis=1, keepdims=True)),
                     v=tensor(n,2), a=lm.tensor(rng.uniform(.25,.95,n)), b=lm.tensor(rng.uniform(.25,.95,n)), h=tensor(3,2))
        for ref, cand, args in [(gated_states, gated_states, gargs), (rnn_states, rnn_states, rargs),
                                (delta_states, delta_states, dargs), (delta_outputs, delta_outputs, dargs),
                                (delta_outputs, delta_outputs_reordered, dargs), (delta_outputs, delta_outputs_stale, dargs)]:
            result = lowering(ref, cand, args)
            if n == 4:
                assert result['numerical_match'] == (cand is not delta_outputs_stale)
            if ref is cand:
                assert result['checked'], result
            if cand is delta_outputs_stale:
                assert not result['checked'], result
            print(n, ref.__name__, cand.__name__, json.dumps(result), flush=True)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(LEMMA_LLM='0', LEMMA_STRICT='1', LEMMA_DEVICE='cpu', LEMMA_CACHE=cache, LEMMA_QUIET='1', LEMMA_DTYPE='float64')
        probe()
