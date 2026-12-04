"""Public compiler checks an asymmetric loop alignment independently of the optimizer."""
import json
import subprocess
from pathlib import Path

import pytest

from proposal import supply_rewrite
import lemma as lm
from lemma import verify, loop_claim, prove, structured_proposal
from conftest import HAVE_BEND, close


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


def replay_public_outputs(compiled):
    directory = Path(compiled.last.dir)
    if (directory / 'CLAIM.bend').is_file():
        # Two row loops: Bend derived the pair's own claim, and the saved files replay on their own.
        candidate = compiled.last.relational_candidate
        assert (directory / 'CLAIM.bend').read_text() == loop_claim.claim(compiled.spec, candidate).text
        done = subprocess.run([prove.bend_binary(), 'Equivalence.bend', '--check-only'], cwd=directory,
                              capture_output=True, text=True, timeout=120)
        assert 'ALL PROOFS CHECK' in done.stdout, done.stdout + done.stderr
        return
    certificate = (directory / 'PublicOutputs.bend').read_text()
    dependency = ('Relational.bend', (directory / 'Relational.bend').read_text())
    ok, detail = prove.check_generated('PublicOutputs.bend', certificate, (dependency,), prove.bend_binary(), 30)
    assert ok, detail
    assert 'law same_public_outputs:' in certificate


def all_rows(x):
    rows = []
    for t in range(x.shape[1]):
        rows.append(x[:, t])
    return tuple(rows)


def peeled():
    return {
        "body": ("out = []\n"
                 "if x.shape[1] > 0:\n"
                 "    out.append(x[:, 0])\n"
                 "for j in range(1, x.shape[1]):\n"
                 "    out.append(x[:, j])\n"
                 "return tuple(out)"),
        "align": {"reference": {"loop": "t", "peel": 1},
                  "candidate": {"loop": "j", "peel": 0}},
        "invariant": {"out": {"history": "rows"}},
    }


def test_one_product_certificate_for_empty_singleton_and_long_inputs(monkeypatch, rng):
    hint = peeled()
    requests = []
    def proposal(source):
        requests.append(source)
        return json.dumps(hint)
    supply_rewrite(monkeypatch, proposal)
    monkeypatch.setenv('LEMMA_LLM', '1')
    compiled = lm.compile(all_rows, model="test/model", effort="high")
    for n in (0, 1, 2, 17):
        x = lm.tensor(rng.normal(size=(2, n, 3)))
        observed = compiled(x)
        assert compiled.last.relational_candidate is not None, compiled.last.detail
        for got, want in zip(observed, all_rows(x), strict=True):
            close(got, want.numpy())
    assert len(requests) == 1
    verdict = (Path(compiled.last.dir) / 'Equivalence.bend').read_text()
    candidate, hints = structured_proposal.decode(compiled.spec, json.dumps(hint))
    assert prove.check(compiled.spec, candidate, proof=verdict, invariant=hints).ok


@pytest.mark.parametrize('defect', ['unguarded', 'wrong_first', 'omitted_tail'])
def test_bad_proposal_cannot_pass_on_matching_sample(monkeypatch, defect):
    hint = peeled()
    if defect == 'unguarded':
        hint['body'] = hint['body'].replace('if x.shape[1] > 0:\n    ', '')
    elif defect == 'wrong_first':
        hint['body'] = hint['body'].replace('x[:, 0]', 'x[:, 0] + x[:, 0]')
    else:
        hint['body'] = hint['body'].replace('range(1, x.shape[1])', 'range(1, x.shape[1] - 1)')
    supply_rewrite(monkeypatch, lambda _: json.dumps(hint))
    monkeypatch.setenv('LEMMA_LLM', '1')
    # At length one with zero input, all four candidates return exactly the reference output.
    kernel = lm.compile(all_rows, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="without submitting"):
        kernel(lm.zeros(1, 1, 2))
    assert kernel.last is None


def test_a_false_peel_hint_cannot_change_what_is_proved(monkeypatch):
    """The peel count is a hint for the proof search. This candidate is the correct program with a
    wrong count: the claim is stated over the two programs, so it is the same claim and still derived."""
    right, wrong = peeled(), peeled()
    wrong['align']['reference']['peel'] = 0
    supply_rewrite(monkeypatch, lambda _: json.dumps(wrong))
    monkeypatch.setenv('LEMMA_LLM', '1')
    monkeypatch.setenv('LEMMA_STRICT', '1')
    kernel = lm.compile(all_rows, model="test/model", effort="high")
    assert len(kernel(lm.zeros(1, 1, 2))) == 1
    assert kernel.last.relational_candidate is not None and kernel.status == 'verified', kernel.last.detail
    candidate, _ = structured_proposal.decode(kernel.spec, json.dumps(right))
    assert (Path(kernel.last.dir) / 'CLAIM.bend').read_text() == loop_claim.claim(kernel.spec, candidate).text


def test_peeled_window_proves_state_at_shifted_cutpoint(monkeypatch, rng):
    from examples import rolling_sum

    saved = Path(rolling_sum.__file__).with_name('proposals') / 'rolling_sum_loop.json'
    hint = json.loads(saved.read_text())
    hint['body'] = hint['body'].replace(
        'for j in range(3, x.shape[1]):',
        'if x.shape[1] > 3:\n'
        '    result.append(total)\n'
        '    total = total - x[:, 0] + x[:, 3]\n'
        'for j in range(4, x.shape[1]):')
    hint['align']['reference']['peel'] = 1
    hint['invariant']['total'] = {'value': 'x[:, i+1:i+4].sum(1)'}
    supply_rewrite(monkeypatch, lambda _: json.dumps(hint))
    monkeypatch.setenv('LEMMA_LLM', '1')
    compiled = lm.compile(rolling_sum.replay, model="test/model", effort="high")
    for n in (1, 3, 4, 5, 12):
        x = lm.tensor(rng.normal(size=(1, n, 3)))
        observed = compiled(x)
        assert compiled.last.relational_candidate is not None, compiled.last.detail
        for got, want in zip(observed, rolling_sum.replay(x), strict=True):
            close(got, want.numpy())
    replay_public_outputs(compiled)


def incremental(x):
    rows = []
    total = x[:, :3].sum(1)
    for end in range(3, x.shape[1]):
        rows.append(total)
        total = total - x[:, end - 3] + x[:, end]
    return tuple(rows)


@pytest.mark.parametrize('bad_reference_claim', [False, True])
def test_reference_accumulator_is_also_proved(monkeypatch, rng, bad_reference_claim):
    hint = {
        'body': ('out = []\nfor j in range(3, x.shape[1]):\n'
                 '    out.append(x[:, j-3:j].sum(1))\nreturn tuple(out)'),
        'align': {'reference': {'loop': 'end', 'peel': 0},
                  'candidate': {'loop': 'j', 'peel': 0}},
        'invariant': {'out': {'history': 'rows'}},
        'reference_invariant': {'total': {'value': 'x[:, i:i+3].sum(1)'}},
    }
    if bad_reference_claim:
        hint['reference_invariant']['total']['value'] = 'x[:, i:i+2].sum(1)'
    supply_rewrite(monkeypatch, lambda _: json.dumps(hint))
    monkeypatch.setenv('LEMMA_LLM', '1')
    f = lm.compile(incremental, model="test/model", effort="high")
    x = lm.tensor(rng.normal(size=(1, 7, 2)))
    if bad_reference_claim:
        with pytest.raises(verify.Rejected, match="without submitting"):
            f(x)
        return
    observed = f(x)
    assert f.last.relational_candidate is not None, f.last.detail
    for got, want in zip(observed, incremental(x), strict=True):
        close(got, want.numpy())


def full_windows(x):
    out = []
    for i in range(x.shape[1] - 3 + 1):
        out.append(x[:, i:i+3].sum(1))
    return tuple(out)


def test_full_windows_include_the_last_input_row(monkeypatch, rng):
    hint = {
        'body': ('rows = []\ntotal = x[:, :2].sum(1)\n'
                 'for j in range(x.shape[1] - 2):\n'
                 '    total = total + x[:, j+2]\n'
                 '    rows.append(total)\n'
                 '    total = total - x[:, j]\nreturn tuple(rows)'),
        'align': {'reference': {'loop': 'i', 'peel': 0},
                  'candidate': {'loop': 'j', 'peel': 0}},
        'invariant': {'total': {'value': 'x[:, i:i+2].sum(1)'},
                      'rows': {'history': 'out'}},
    }
    supply_rewrite(monkeypatch, lambda _: json.dumps(hint))
    monkeypatch.setenv('LEMMA_LLM', '1')
    f = lm.compile(full_windows, model="test/model", effort="high")
    for n in (0, 1, 2, 3, 10):
        x = lm.tensor(rng.normal(size=(1, n, 2)))
        observed = f(x)
        assert f.last.relational_candidate is not None, f.last.detail
        assert len(observed) == max(0, n-2)
        for got, want in zip(observed, full_windows(x), strict=True):
            close(got, want.numpy())


def test_kv_histories_remain_aligned_after_first_token(monkeypatch, rng):
    from examples import transformer

    path = Path(transformer.__file__).with_name('proposals') / 'transformer_replay_loop.json'
    hint = json.loads(path.read_text())
    hint['align'] = {side: {'loop': name, 'peel': 1}
                     for side, name in zip(('reference', 'candidate'), hint['align'], strict=True)}
    supply_rewrite(monkeypatch, lambda _: json.dumps(hint))
    monkeypatch.setenv('LEMMA_LLM', '1')
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    layer = transformer.TransformerLayer(4, 3, 6)
    for n in (0, 1, 5):
        x = lm.tensor(rng.normal(size=(1, n, 4)))
        observed = replay(x, layer)
        assert replay.last.relational_candidate is not None, replay.last.detail
        for got, want in zip(observed, transformer.replay(x, layer), strict=True):
            close(got, want.numpy())
    replay_public_outputs(replay)
