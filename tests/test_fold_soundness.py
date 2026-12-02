"""Exercise the stateful range proof with schedules the Python planner would reject."""
from dataclasses import replace

import pytest

from conftest import HAVE_BEND
from lemma import fold_coverage as f, prove


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def check(plan):
    source = 'import Base\nimport ./Fold.bend as F\n' + '\n'.join(f.generate(plan))
    return prove.check_generated('Ranges.bend', source, ((f.LIBRARY.name, f.LIBRARY.read_text()),),
                                 prove.bend_binary(), 30)


def test_alignment_covers_boundary_and_entire_steady_range():
    boundaries = (f.Boundary(0, 0, 0, ()), f.Boundary(1, 0, 1, (0,)))
    plain = f.Range(0, 0, 2, boundaries)
    peeled = f.Range(2, 0, 0, (f.Boundary(0, 2, 0, ()), f.Boundary(1, 2, 1, ())))
    plan = f.Alignment(2, 0, plain, peeled)
    assert check(plan)[0]
    for wrong in (replace(plan, extra_steps=1), replace(plan, left=replace(plain, peel=1)),
                  replace(plan, left=replace(plain, boundary=(boundaries[0], replace(boundaries[1], visited=(1,)))))):
        ok, detail = check(wrong)
        assert not ok and 'SOME PROOFS FAIL' in detail, detail
    with pytest.raises(ValueError, match='every short'):
        check(replace(plan, left=replace(plain, boundary=boundaries[:1])))


def test_asymmetric_progress_yields_a_terminating_candidate():
    progress = f.LIBRARY.with_name('Progress.bend')
    ok, detail = prove.check_generated(progress.name, progress.read_text(), (), prove.bend_binary(), 30)
    assert ok, detail


def test_wrong_python_trip_count_fails_against_original_shape_expression(monkeypatch):
    from lemma import control, product_alignment

    local = lambda name: control.Expr('local', arg=name)
    integer = lambda n: control.Expr('literal', arg=n)
    x, output = local('x'), local('outputs')
    length = control.Expr('index', (control.Expr('shape', (x,)), integer(1)))
    # Range length changes under the mutation. The body never indexes the
    # input, so separate bounds checks cannot detect a missing/extra visit.
    capture = control.Expr('capture', arg='weight')
    step = control.Bind('outputs', control.Expr('append', (output, capture)))
    loop = control.Fold('i', control.Expr('range', (length,)), (step,), ())
    body = (control.Bind('outputs', control.Expr('list', (control.Expr('pack'),))),
            loop, control.Return(control.Expr('tuple', (output,))))
    prog = control.Program((control.Function('f', ('x',), body),))
    align = {s: {'loop': 'i', 'peel': 0} for s in ('reference', 'candidate')}
    rules = {'outputs': {'history': 'outputs'}}
    normal = product_alignment.check(prog, prog, align, rules)
    assert normal.ok, normal.output
    original = product_alignment._range_bound

    def wrong(ev, expr, env):
        base, offset = original(ev, expr, env)
        return base, offset + int(expr == length)

    monkeypatch.setattr(product_alignment, '_range_bound', wrong)
    bad = product_alignment.check(prog, prog, align, rules)
    assert not bad.ok and 'coversA' in bad.output, (bad.reason,bad.output)
