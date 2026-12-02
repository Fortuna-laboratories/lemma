"""Recheck the native CUDA obligations independently of numerical outputs."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import HAVE_BEND
from lemma import core, cuda, native_loop, native_match, native_proof, native_schedule, prove


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def kernel():
    # Eleven elements exercise two full four-thread rounds and a partial round.
    # Both temporaries are live through stage 2, and the final two elements
    # occupy an address range longer than one calendar segment.
    i = core.IVar('i')
    def read(name):
        return core.Read(name, (i,))
    def stage(name, body):
        return core.Def(name, ('i',), (11,), body)
    flat = core.Program([core.Input('x', (11,))],
                        [stage('a', core.Add(read('x'), core.Const(1.0))),
                         stage('b', read('x')),
                         stage('y', core.Mul(read('a'), read('b')))], ['y'])
    groups = ((0, 1), (2,))
    offsets, workspace = native_loop._storage(flat, groups)
    return SimpleNamespace(flat=flat, groups=groups, offsets=offsets, workspace=workspace,
                           source=native_loop._source(flat, groups, offsets, workspace), threads=4)


def check(text):
    return prove.check_generated('Schedule.bend', text, native_proof.dependencies(), prove.bend_binary(), 30)


def test_native_certificate_replays_and_covers_partial_round():
    native = kernel()
    cert = native_schedule.certify(native)
    assert 'L.launch_coverage(4n, 2n, 3n, 11n' in cert
    assert check(cert)[0]
    # The producer's guessed tail omits a valid write.
    short = cert.replace('L.launch_coverage(4n, 2n, 3n', 'L.launch_coverage(4n, 2n, 2n')
    assert not check(short)[0]


def test_bend_detects_a_scalar_difference_even_if_python_matcher_misses_it(monkeypatch):
    native = kernel()
    native.source = native.source.replace(' + 1.0)', ' + 2.0)')
    monkeypatch.setattr(native_match, '_equation', lambda _: 'equal')
    with pytest.raises(cuda.Reject, match='equation0'):
        native_schedule.certify(native)


def test_bend_detects_partial_overlap_at_the_same_barrier(monkeypatch):
    native = kernel()
    native.offsets['b'] = native.offsets['a'] + 10
    native.source = native_loop._source(native.flat, native.groups, native.offsets, native.workspace)
    # Exercise Bend even if the Python pre-check fails to notice this overlap.
    monkeypatch.setattr(native_match, '_schedule', lambda *args: native.groups)
    with pytest.raises(cuda.Reject, match='certificate rejected'):
        native_schedule.certify(native)


def test_bend_detects_out_of_range_decoded_read_even_when_unused():
    native = kernel()
    decoded = native_match.check_source(native.flat, native.source, native.offsets, native.workspace, native.groups)
    stages = list(decoded.stages)
    read = native_match.Access('w0', core.IConst(11), (('i', 11),), 11)
    stages[0] = replace(stages[0], accesses=(*stages[0].accesses, read))
    cert = native_schedule.certificate(native.flat, native.source, native.groups,
                                       decoded=replace(decoded, stages=tuple(stages)), threads=native.threads)
    ok, detail = check(cert)
    assert not ok and 'access' in detail, detail


def test_coordinate_certificate_rejects_an_axis_swap(monkeypatch):
    shapes = [(2, 1, 3), (3, 5), ()]
    original = core.unflat_index
    for corrupt in (False, True):
        if corrupt:
            monkeypatch.setattr(core, 'unflat_index', lambda i, shape: tuple(reversed(original(i, shape))))
        lines = ['import Base', *native_proof.IMPORTS]
        native_proof._coordinates(lines, shapes)
        ok, detail = check('\n'.join(lines) + '\n')
        assert ok is (not corrupt), detail


def test_observable_theorem_uses_the_arguments_passed_by_cuda():
    native = kernel()
    decoded = native_match.check_source(native.flat, native.source, native.offsets, native.workspace, native.groups)
    last = replace(decoded.stages[-1], arguments=(('d0', 'd1'), ('d1', 'd0')))
    decoded = replace(decoded, stages=(*decoded.stages[:-1], last))
    cert = native_schedule.certificate(native.flat, native.source, native.groups, decoded=decoded, threads=native.threads)
    ok, detail = check(cert)
    assert not ok and 'value2' in detail, detail


def test_source_checks_integer_arithmetic_in_unused_predicate():
    native = kernel()
    good = native.source.replace('return (w0[i] +', 'double unused = (i * 3 == 0 ? 1.0 : 0.0); return (w0[i] +')
    assert good != native.source
    assert native_match.verify_source(native.flat, good, native.offsets, native.workspace, native.groups)
    bad = good.replace('i * 3 == 0', 'i * 1000000000 == 0')
    assert not native_match.verify_source(native.flat, bad, native.offsets, native.workspace, native.groups)
