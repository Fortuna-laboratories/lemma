"""Submit structured proposals through lm.compile; all optimizer replies are local fixtures."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from proposal import supply_rewrite
import lemma as lm
from examples import transformer
from lemma import control, structured_proposal, verify
from conftest import HAVE_BEND, close


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
PROPOSAL = Path(__file__).parents[1] / "examples/proposals/transformer_replay_loop.json"


def supply(monkeypatch, raw):
    calls = []
    def propose(ir):
        calls.append(ir)
        return raw
    supply_rewrite(monkeypatch, propose)
    monkeypatch.setenv("LEMMA_LLM", "1")
    return calls


def compare_rows(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        close(got, want.numpy())


def test_transformer_proposal_executes_cached_graph_at_every_length(monkeypatch, rng):
    calls = supply(monkeypatch, PROPOSAL.read_text())
    model = transformer.TransformerLayer(4, 3, 6)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    kernels = []
    for n in (0, 3, 8):
        x = lm.tensor(rng.normal(size=(2, n, 4)))
        compare_rows(replay(x, model), transformer.replay(x, model))
        assert replay.status == "verified", replay.last.detail
        assert replay.last.relational_candidate is not None, replay.last.detail
        kernels.append(replay.last)
    kernel = kernels[0]
    assert all(k is kernel for k in kernels)
    assert len(calls) == 1
    assert (Path(kernel.dir) / "Relational.bend").is_file()
    assert "law equivalent:" in (Path(kernel.dir) / "Equivalence.bend").read_text()
    assert kernel.executor == control.lower(kernel.relational_candidate)

    projections = Counter()
    apply = control._apply
    def count(name, args, keywords):
        if name == 'linear':
            for key in ('k', 'v'):
                if args[1] is getattr(model, key).weight:
                    assert args[0].shape == (2, 4)
                    projections[key] += 1
        return apply(name, args, keywords)
    monkeypatch.setattr(control, '_apply', count)
    compare_rows(replay(x, model), transformer.replay(x, model))
    assert projections == {"k": 8, "v": 8}


def test_repeated_first_key_fails_on_an_all_zero_example(monkeypatch, rng):
    payload = json.loads(PROPOSAL.read_text())
    payload['body'] = payload['body'].replace('keys.append(key)', 'keys.append(project_qkv(x[:, 0])[1])')
    raw = json.dumps(payload)
    supply(monkeypatch, raw)
    model = transformer.TransformerLayer(4, 3, 6)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    zero = lm.zeros(2, 4, 4)
    with pytest.raises(verify.Rejected, match="without submitting") as error:
        replay(zero, model)
    rejected = error.value.kernel
    assert rejected.relational_candidate is None and replay.last is None

    # Execute the known-wrong graph here to show why the sample cannot detect it.
    bad, _ = structured_proposal.decode(rejected.spec, raw)
    graph = control.lower(bad)
    def wrong(x):
        return control.run(graph, (x, model), rejected.cells)
    compare_rows(wrong(zero), transformer.replay(zero, model))
    fresh = lm.tensor(rng.normal(size=zero.shape))
    expected = transformer.replay(fresh, model)
    assert any(not np.allclose(a.numpy(), b.numpy()) for a, b in zip(wrong(fresh), expected, strict=True))


def test_incorrect_invariant_on_uncorrupted_candidate_is_rejected(monkeypatch):
    payload = json.loads(PROPOSAL.read_text())
    payload['invariant']['keys'] = {"map": "project_qkv(row)[2]"}
    supply(monkeypatch, json.dumps(payload))
    layer = transformer.TransformerLayer(4, 3, 6)
    x = lm.zeros(1, 3, 4)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="without submitting"):
        replay(x, layer)
    assert replay.last is None



def double_rows(x):
    return x + x


def replay_doubles(x):
    rows = []
    for end in range(1, x.shape[1] + 1):
        block = double_rows(x[:, :end])
        rows.append(block[:, -1])
    return tuple(rows)


def test_same_invariant_language_proves_an_independent_row_map(monkeypatch, rng):
    proposal = {
        "body": "result = []\nfor j in range(x.shape[1]):\n    result.append(double_rows(x[:, j]))\nreturn tuple(result)",
        "align": ["end", "j"],
        "invariant": {"result": {"map": "double_rows(row)"}},
    }
    calls = supply(monkeypatch, json.dumps(proposal))
    compiled = lm.compile(replay_doubles, model="test/model", effort="high")
    x = lm.tensor(rng.normal(size=(2, 5, 3)))
    compare_rows(compiled(x), replay_doubles(x))
    assert len(calls) == 1 and compiled.last.relational_candidate is not None, compiled.last.detail
    assert compiled.status == "verified", compiled.last.detail
