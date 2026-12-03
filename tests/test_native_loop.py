"""Check the exact bytes that are eligible for NVRTC and the shared memory lifetimes."""
from dataclasses import replace
from pathlib import Path

import pytest

import lemma as lm
from conftest import HAVE_BEND
from examples import transformer
from lemma import control, core, native_loop, native_match, structured_proposal


def fixture_program():
    v = core.IVar('v')
    def read(name):
        return core.Read(name, (v,))
    def make(name, body):
        return core.Def(name, ('v',), (4,), body)
    return core.Program([core.Input('x', (4,))],
                        [make('before', core.Add(read('x'), core.Const(1e-5))),
                         make('first', core.Fn('relu', read('before'))),
                         make('after', core.Add(read('first'), read('x'))),
                         make('second', core.Mul(read('after'), read('first')))],
                        ['first', 'second'])


def test_one_block_source_lifts_the_actual_fp64_values():
    program = fixture_program()
    groups = ((0,), (1,), (2,), (3,))
    offsets, workspace = native_loop._storage(program, groups)
    source = native_loop._source(program, groups, offsets, workspace)
    assert offsets['before'] == offsets['after']
    assert native_match.verify_source(program, source, offsets, workspace, groups)
    same_value = source.replace('1e-05', '0.00001000')
    assert native_match.verify_source(program, same_value, offsets, workspace, groups)
    edits = [
        ('1e-05', '1.00000000001e-05'),          # would round to the same float32
        ('i += blockDim.x', 'i += 2'),
        ('d3[i] = stage3(i', 'd1[i] = stage3(i'),
        ('d3 = out + 4', 'd3 = out + 0'),
        ('w0 = inputs + 0', 'w0 = inputs + 1'),
        ('__syncthreads();', ''),
        ('isnan(a) || isnan(b) ? a + b : fmax(a, b)', 'fmax(a, b)'),
        ('return (w0[i] +', 'return (w0[i + 1] +'),
        ('double stage0', 'float stage0'),
    ]
    for before, after in edits:
        assert before in source
        assert not native_match.verify_source(program, source.replace(before, after, 1),
                                              offsets, workspace, groups), before


def test_native_schedule_checks_memory_and_dependencies():
    program = fixture_program()
    groups = ((0,), (1,), (2,), (3,))
    offsets = {'before': 0, 'after': 0}
    assert native_match.validate(program, offsets, 4, groups)
    assert not native_match.validate(program, offsets, 3, groups)
    assert not native_match.validate(program, offsets, 4, ((0, 1), (2,), (3,)))
    assert not native_match.validate(program, offsets, 4, ((0,), (2,), (1,), (3,)))
    assert not native_match.validate(program, offsets, 4, ((0,), (1,), (2,), (3, 3)))
    # Change stage 3 to also read the original scratch value. Its slot can
    # no longer be reused at epoch 2, even though all dependencies precede it.
    program.defs[-1] = replace(program.defs[-1], body=core.Read('before', (core.IVar('v'),)))
    assert not native_match.validate(program, offsets, 4, groups)
    assert native_match.validate(program, {'before': 0, 'after': 4}, 8, groups)
    program.defs[0] = replace(program.defs[0], body=core.Read('x', (core.IConst(-1),)))
    assert not native_match.validate(program, {'before': 0, 'after': 4}, 8, groups)


@pytest.mark.skipif(not HAVE_BEND, reason='specialization requires Bend')
def test_cached_transformer_cuda_rejects_projection_operand_change():
    model = transformer.TransformerLayer(4, 3, 6)
    x = lm.ones(2, 3, 4)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    replay(x, model)
    raw = (Path(__file__).parents[1] / 'examples/proposals/transformer_replay_loop.json').read_text()
    program, _ = structured_proposal.decode(replay.spec, raw)
    flat, _ = native_loop._specialize(program, control.lower(program), {'x': x, 'layer': model}, replay.last.cells)
    groups = native_loop.independent_groups(flat)
    offsets, space = native_loop._storage(flat, groups)
    source = native_loop._source(flat, groups, offsets, space)
    assert native_match.verify_source(flat, source, offsets, space, groups)
    swapped = source.replace('const double* w2 = inputs +', 'const double* w2 = inputs + 1 +', 1)
    assert swapped != source
    assert not native_match.verify_source(flat, swapped, offsets, space, groups)


@pytest.mark.parametrize('bad', ['x', 'tmp', 'y'])
def test_unbounded_index_duplicate_definition_and_output_are_refused(bad):
    program = fixture_program()
    if bad == 'x':
        program.defs[0] = replace(program.defs[0], body=core.Read('x', (core.IConst(4),)))
    elif bad == 'tmp':
        program.defs[1] = replace(program.defs[1], name=program.defs[0].name)
    else:
        program.outputs.append(program.outputs[0])
    assert not native_match.validate(program, {'before': 0, 'after': 0}, 4)


def test_reduction_cannot_capture_the_output_lane_or_reassociate_fp64_updates():
    # The source reduction binder named i is distinct from the CUDA output
    # index i. Renaming it before substituting the flat lane avoids capture.
    expr = core.Sum('i', 4, core.Add(core.Read('x', (core.IVar('a'),)), core.Const(1.0)))
    program = core.Program([core.Input('x', (4,))], [core.Def('y', ('a',), (4,), expr)], ['y'])
    groups = ((0,),)
    source = native_loop._source(program, groups, {}, 1)
    assert native_match.verify_source(program, source, {}, 1, groups)
    changed = source.replace('w0[i]', 'w0[k0]')
    assert changed != source and not native_match.verify_source(program, changed, {}, 1, groups)
    changed = source.replace('s0 += (w0[i] + 1.0);', 's0 += w0[i]; s0 += 1.0;')
    assert changed != source and not native_match.verify_source(program, changed, {}, 1, groups)


@pytest.mark.skipif(not HAVE_BEND, reason='specialization requires Bend')
def test_specialization_preserves_independent_inputs_after_aliasing_on_first_call():
    x = control.Expr('local', arg='x')
    weight = control.Expr('capture', arg='weight')
    row = control.Expr('add', (x, weight))
    entry = control.Function('example', ('x',), (control.Return(control.Expr('pack', (row,))),))
    program = control.Program((entry,))
    shared = lm.ones(2, 1, 3)
    flat, bindings = native_loop._specialize(program, control.lower(program), {'x': shared}, {'weight': shared})
    assert set(bindings) == {('arg', 'x'), ('cell', 'weight')}
    values = {'arg': (shared * 2).numpy(), 'cell': (shared * 5).numpy()}
    inputs = {p.name: values[kind] for p, (kind, _) in zip(flat.inputs, bindings, strict=True)}
    assert (core.run(flat, inputs)[flat.outputs[0]] == 7).all()
