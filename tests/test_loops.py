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


def test_what_is_not_read_faithfully_is_refused(rng):
    x = lm.tensor(rng.normal(size=(2, 4, 16)))
    # a mean along the prefix would average rows the prefix does not have
    with pytest.raises(loops.Unsupported, match="along a prefix"):
        refused(centered_replay, x, SequenceCentered(16, 8, 32))
    # a value carried from one iteration to the next is a recurrence, not read here yet
    with pytest.raises(loops.Unsupported, match="carried from one iteration"):
        refused(running, lm.tensor(rng.normal(size=(4, 3))), lm.zeros(3))
    with pytest.raises(loops.Unsupported):
        refused(windows, x)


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
