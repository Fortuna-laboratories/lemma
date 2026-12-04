"""loops.py: a function that keeps its loops, read once for all iterations.

The lowering is trusted, so it is tested the direct way: the equations it writes, run on
the reference interpreter, must give the rows Python computes, at several lengths; and
what it cannot read faithfully it must refuse.
"""
import re

import numpy as np
import pytest

import lemma as lm
from lemma import core, loops
from lemma.control_compile import ControlKernel
from examples import transformer


def lowered(fn, *args):
    """`fn` as the compiler reads it: the flat program of its loops, the data of that
    program's inputs, and what Python returns."""
    compiled = lm.compile(fn, model="test/model", effort="high")
    want = compiled(*args)
    kernel = compiled.last
    assert kernel.rows == len(want)
    return kernel.ir, kernel.inputs(dict(zip(compiled.positional, args))), want


def refused(fn, *args):
    """Lower the loops of a function the compiler left to the interpreter."""
    compiled = lm.compile(fn, model="test/model", effort="high")
    compiled(*args)
    kernel = compiled.last
    assert compiled.status == "reference" and isinstance(kernel, ControlKernel)
    loops.lower(kernel.spec, args, kernel.cells)


def shape_of_text(program):
    """The program with its tensors renumbered and every number struck out."""
    names = {}
    text = re.sub(r"\bt\d+\b", lambda m: names.setdefault(m[0], f"T{len(names)}"), program.text())
    return re.sub(r"(?<![A-Za-z_])\d+(\.\d+)?(e-?\d+)?", "#", text)


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_replay_lowered_once_gives_the_rows_python_computes(n, rng):
    layer = transformer.TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, n, 16)))
    program, data, want = lowered(transformer.replay, x, layer)
    rows = core.run(program, data)[program.outputs[0]]
    assert rows.shape == (n, 2, 16) and len(want) == n
    for got, expected in zip(rows, want):
        # the normalized program holds its constants as float32, as every spec does
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-6, atol=1e-8)


def test_the_number_of_equations_does_not_depend_on_the_length(rng):
    layer = transformer.TransformerLayer(16, 8, 32)
    programs = [lowered(transformer.replay, lm.tensor(rng.normal(size=(2, n, 16))), layer)[0] for n in (3, 8, 13)]
    assert len({len(p.defs) for p in programs}) == 1 and len(programs[0].defs) < 50
    assert len({shape_of_text(p) for p in programs}) == 1
    # unrolled, the same function is 141 equations at 3 tokens and 616 at 8
    text = programs[1].text()
    assert "max[" in text and re.search(r"sum\[v\d+:v\d+ \+ 1\]", text)        # over the rows seen so far


class SequenceCentered(transformer.TransformerLayer):
    """A layer whose rows depend on the whole prefix: it subtracts the mean over the
    sequence. Run on a longer prefix, an old row changes, so a cache would be wrong."""
    def project_qkv(self, x):
        z = transformer.rms_norm(x - x.mean(1, keepdim=True))
        return self.q(z), self.k(z), self.v(z)


def centered_replay(x, layer):
    outputs = []
    for end in range(1, x.shape[1] + 1):
        outputs.append(layer(x[:, :end])[-1])
    return tuple(outputs)


def running(x, state):
    outputs = []
    for row in x:
        state = 0.5 * state + row
        outputs.append(state)
    return tuple(outputs)


def windows(x):
    outputs = []
    for end in range(3, x.shape[1] + 1):
        outputs.append(x[:, end - 3:end].sum(1))
    return tuple(outputs)


def clipped(x):
    out = []
    for end in range(1, x.shape[0] + 1):
        rows = tuple(x[t] for t in range(end))
        out.append(sum(rows[:2]))           # Python stops at one row while there is only one
    return tuple(out)


def past_the_end(x):
    out = []
    for end in range(1, x.shape[1] + 1):
        out.append(x[:, :end + 1].sum(0)[0])
    return tuple(out)


def last_two(x):
    out = []
    for end in range(1, x.shape[0] + 1):
        rows = tuple(x[t] for t in range(end))
        out.append(rows[-2])                # there is no such row on the first iteration
    return tuple(out)


def first_two_of_three(x):
    out = []
    for end in range(3, x.shape[0] + 1):
        rows = tuple(x[t] for t in range(end))
        out.append(sum(rows[:2]) + rows[-3] + rows[2])
    return tuple(out)


def test_a_slice_or_a_position_has_to_fit_at_every_iteration(rng):
    """Python cuts a slice short where its sequence ends; the equations give it the length
    that is written. So a slice that is not shown to fit is refused, not read."""
    x = lm.tensor(rng.normal(size=(4, 3)))
    with pytest.raises(loops.Unsupported, match="not shown to fit its sequence"):
        refused(clipped, x)
    with pytest.raises(loops.Unsupported, match="not shown to fit its tensor"):
        refused(past_the_end, x)
    # shown to fit: every iteration has at least three rows
    program, data, want = lowered(first_two_of_three, x)
    for got, expected in zip(core.run(program, data)[program.outputs[0]], want, strict=True):
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-6, atol=1e-8)


def test_a_position_outside_its_sequence_is_an_error_as_in_python(rng):
    with pytest.raises(IndexError):
        lm.compile(last_two, model="test/model", effort="high")(lm.tensor(rng.normal(size=(4, 3))))


def test_equations_that_do_not_give_what_the_loops_give_are_not_used(rng, monkeypatch, capsys):
    """A second line of defence for the trusted reading: on each call it is run against the
    loops it was read from."""
    real = loops.Lowered.definition

    def wrong(self, v, name):
        d = real(self, v, name)
        return core.Def(d.name, d.vars, d.shape, core.Add(d.body, core.Const(1.0))) if v is self.result else d

    monkeypatch.setattr(loops.Lowered, "definition", wrong)
    monkeypatch.delenv("LEMMA_QUIET", raising=False)
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    x, layer = lm.tensor(rng.normal(size=(2, 3, 16))), transformer.TransformerLayer(16, 8, 32)
    rows = compiled(x, layer)
    assert isinstance(compiled.last, ControlKernel) and "do not give what the loops give" in compiled.last.detail
    assert "Please report" in capsys.readouterr().err
    for end, row in enumerate(rows, 1):
        np.testing.assert_allclose(row.numpy(), layer(x[:, :end])[-1].numpy(), rtol=1e-5, atol=1e-6)


def listed(x):
    outputs = []
    for row in x:
        outputs.append(row + row)
    return outputs


def test_rows_returned_in_a_list_are_not_turned_into_a_tuple(rng):
    """A compiled function returns a tensor or a tuple of tensors, and a kernel hands its rows
    back as a tuple. The loop reading takes only `tuple(...)`, read from the function's text
    and not from a run of it, so a list is the error it is everywhere else."""
    with pytest.raises(TypeError, match="a tuple of tensors"):
        lm.compile(listed, model="test/model", effort="high")(lm.tensor(rng.normal(size=(3, 2))))


def test_what_is_not_read_faithfully_is_refused(rng):
    x = lm.tensor(rng.normal(size=(2, 4, 16)))
    # a mean along the prefix would average rows the prefix does not have
    with pytest.raises(loops.Unsupported, match="along a prefix"):
        refused(centered_replay, x, SequenceCentered(16, 8, 32))
    with pytest.raises(loops.Unsupported):
        refused(windows, x)


# -- a value carried from one iteration to the next ------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 9])
def test_a_value_carried_through_a_loop_is_read_as_a_recurrence(n, rng):
    """`state = 0.5 * state + row`: a tensor with a row for every iteration and one more, whose
    row t is what the name held on entry to iteration t. One iteration carries nothing."""
    x, state = lm.tensor(rng.normal(size=(n, 3))), lm.tensor(rng.normal(size=(3,)))
    program, data, want = lowered(running, x, state)
    rows = core.run(program, data)["ret"]
    assert rows.shape == (n, 3)
    for got, expected in zip(rows, want):
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-6, atol=1e-8)
    text = program.text()
    if n == 1:
        assert "recur" not in text
    else:
        assert f"[v0:{n + 1}, v1:3] = recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in text


def carried_twice(x, total, state):
    outputs = []
    for row in x:
        total = total + row
        state = 0.5 * state + row
        outputs.append(total * state)
    return tuple(outputs)


def used_after(x, state):
    for_later = []
    for row in x:
        state = state * row
        for_later.append(state)
    outputs = []
    for row in x:
        outputs.append(row + state)         # what the first loop left in it
    return tuple(outputs)


@pytest.mark.parametrize("fn, extra", [(carried_twice, 2), (used_after, 1)])
def test_carried_values_give_the_rows_python_computes(fn, extra, rng):
    x = lm.tensor(rng.normal(size=(5, 3)))
    more = [lm.tensor(rng.normal(size=(3,))) for _ in range(extra)]
    program, data, want = lowered(fn, x, *more)
    rows = core.run(program, data)["ret"]
    for got, expected in zip(rows, want):
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-5, atol=1e-7)
    assert program.text().count("recur(") == extra
    if fn is used_after:
        assert "[5, " in program.text()             # the last row: what the name holds after the loop


def crossed(x, a, b):
    outputs = []
    for row in x:
        a = a + b
        b = b + row
        outputs.append(a)
    return tuple(outputs)


def carried_inside(x, state):
    outputs = []
    for end in range(1, x.shape[0] + 1):
        inner = []
        for t in range(end):
            state = state + x[t]
            inner.append(state)
        outputs.append(sum(inner))
    return tuple(outputs)


def from_a_sequence(x, state):
    rows = tuple(x[t] for t in range(x.shape[0]))
    outputs = []
    for t in range(x.shape[0]):
        state = state + rows[t]
        outputs.append(state)
    return tuple(outputs)


def reshaped(x, state):
    outputs = []
    for row in x:
        state = state + x          # broadcasts to more rows than it had
        outputs.append(row)
    return tuple(outputs)


@pytest.mark.parametrize("fn, why", [
    (crossed, "the update of one carried value reads another"),
    (carried_inside, "not a list of plain assignments"),      # a loop inside the body is not read at all
    (from_a_sequence, "from a row of a sequence"),
    (reshaped, "does not stay a real tensor of one shape"),
])
def test_a_carried_value_that_is_not_read_faithfully_is_refused(fn, why, rng):
    args = [lm.tensor(rng.normal(size=(4, 3))), lm.zeros(3)] + ([lm.zeros(3)] if fn is crossed else [])
    with pytest.raises(loops.Unsupported, match=why):
        refused(fn, *args)


def test_a_function_read_this_way_still_returns_what_python_computes(rng):
    """With no CUDA for it, the function runs as written, loops and all, at every length."""
    layer = transformer.TransformerLayer(16, 8, 32)
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    for n in (3, 5, 3):
        x = lm.tensor(rng.normal(size=(2, n, 16)))
        rows = compiled(x, layer)
        assert compiled.status == "reference" and len(rows) == n
        for end, row in enumerate(rows, 1):
            np.testing.assert_allclose(row.numpy(), layer(x[:, :end])[-1].numpy(), rtol=1e-5, atol=1e-6)


def rebinds_what_it_runs_over(x):
    outputs = []
    for row in x:                   # the rows of x as it was before the loop
        x = x * 2.0
        outputs.append(row + x[0])
    return tuple(outputs)


def reads_all_of_its_state(x, state):
    outputs = []
    for row in x:
        state = 0.5 * state + state.sum() * row
        outputs.append(state)
    return tuple(outputs)


@pytest.mark.parametrize("fn, extra", [(rebinds_what_it_runs_over, 0), (reads_all_of_its_state, 1)])
def test_a_carried_value_read_where_python_reads_it(fn, extra, rng):
    """A loop runs over the tensor it was given, whatever its name is bound to afterwards;
    and a step may read the row before at other indices than its own."""
    x = lm.tensor(rng.normal(size=(4, 3)))
    more = [lm.tensor(rng.normal(size=(3,))) for _ in range(extra)]
    program, data, want = lowered(fn, x, *more)
    rows = core.run(program, data)["ret"]
    for got, expected in zip(rows, want):
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-5, atol=1e-6)
    assert program.text().count("recur(") == 1


# -- found by an outside review (2026-12-04) --------------------------------------------------------
def _reads_its_own_list(x, state):
    out = []
    for row in x:
        state = state + x[len(out)]
        out.append(state)
    return tuple(out)


def _short_prefix_out_of_one_iteration(x, state):
    tmp = []
    for t in range(1):
        state = x[:t + 1] + x[:t + 1]
        tmp.append(x[t])
    out = []
    for row in x:
        out.append(row + state[-1])
    return tuple(out)


def test_the_list_being_built_is_not_read_inside_its_loop():
    """The body is read once. The list it appends to has another length at every
    iteration; it was read as empty, so `x[len(out)]` was x[0] throughout."""
    x, state = lm.tensor(np.array([1.0, 3.0, 7.0], dtype=np.float32)), lm.tensor(np.float32(0))
    assert [float(r.numpy()) for r in _reads_its_own_list(x, state)] == [1.0, 4.0, 11.0]
    with pytest.raises(loops.Unsupported):
        refused(_reads_its_own_list, x, state)


def test_a_prefix_of_fixed_length_is_not_read_out_of_a_loop_as_the_whole_tensor():
    """After a loop of one iteration `state` is x[:1] + x[:1], one row. Its length was
    dropped, and `state[-1]` read the last row the tensor behind it holds."""
    x, state = lm.tensor(np.array([1.0, 3.0, 7.0], dtype=np.float32)), lm.tensor(np.zeros(1, dtype=np.float32))
    assert [float(r.numpy()) for r in _short_prefix_out_of_one_iteration(x, state)] == [3.0, 5.0, 9.0]
    with pytest.raises(loops.Unsupported):
        refused(_short_prefix_out_of_one_iteration, x, state)
