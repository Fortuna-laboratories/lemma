"""A pair the structured verifier used to accept, and must refuse. Run from the repository root with
LEMMA_LLM=0 PYTHONPATH=. .venv/bin/python examples/proofs/verifier_soundness_counterexample.py

The two programs differ in one argument and return different values. The symbolic
evaluator modelled a list by its contents, so an alias of `p` and an alias of `q`
looked equal while both were empty. The helper returns its own argument, which the
evaluator no longer treats as a fresh value, and neither program is a row loop, so
no claim can be stated for the pair (`lemma.loop_claim`).
"""
import json

from lemma import control, control_frontend, prove, structured_proposal, tensor


def observe(rows):
    for row in rows:
        return row.sum(-1, keepdim=True)
    # With zero summands Python returns the start object itself.
    return sum((), rows)


def reference(x):
    p = []
    q = []
    out = []
    view = observe(p)
    for i in range(x.shape[1]):
        p.append(x[:, i])
        q.append(x[:, i] + x[:, i])
        out.append(observe(view))
    return (*out, *p, *q)


# The candidate changes just the list passed to the first observe call.
CANDIDATE = """p = []
q = []
out = []
view = observe(q)
for i in range(x.shape[1]):
    p.append(x[:, i])
    q.append(x[:, i] + x[:, i])
    out.append(observe(view))
return (*out, *p, *q)
"""


def values(outputs):
    return tuple(row.numpy().item() for row in outputs)


def main():
    x = tensor([[[2.0]]])
    spec = control_frontend.capture(reference, {'x': x}, ()).program
    candidate, invariant = structured_proposal.decode(spec, json.dumps({
        'body': CANDIDATE,
        'align': ['i', 'i'],
        'invariant': {name: {'history': name} for name in ('p', 'q', 'out')},
    }))
    result = prove.check(spec, candidate, invariant=invariant)
    print(f'Accepted: {result.ok} ({result.reason})')
    original = values(reference(x))
    interpreted = values(control.run(control.lower(spec), (x,), {}))
    proposed = values(control.run(control.lower(candidate), (x,), {}))
    print(f'Reference outputs: {original}')
    print(f'Candidate outputs: {proposed}')
    assert original == interpreted == (2, 2, 4)
    assert proposed == (4, 2, 4)
    assert not result.ok and result.claim is None, (result.reason, result.output)
    print('Refused: the outputs differ and no claim was derived.')


if __name__ == '__main__':
    main()
