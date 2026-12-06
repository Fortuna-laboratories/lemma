"""Structured interpretation, control-flow proofs and compiler admission."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import control, gpu, prove, verify
from lemma.compiler import Compiled
from conftest import HAVE_BEND, close
from proposal import StructuredRunner, group_iterations, square_cu


needs_bend = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def filter_rows(x, state):
    rows = []
    for i in range(x.shape[0]):
        state = state * 0.5 + x[i]
        rows.append(state)
    return tuple(rows)


def until_small(x):
    count = x * 0
    while x.item() > 1:
        x = x * 0.5
        count = count + 1
    return count, x


def tail(x, n):
    if n <= 0:
        return x
    return tail(x + 1, n - 1)


def fibonacci(x, n):
    if n < 2:
        return x * n
    return fibonacci(x, n - 1) + fibonacci(x, n - 2)


def even(x, other, n):
    if n == 0:
        return x
    return odd(x, other, n - 1)


def odd(x, other, n):
    if n == 0:
        return other
    return even(x, other, n - 1)


def no_flat(monkeypatch):
    monkeypatch.setattr(Compiled, '_trace', lambda *args: pytest.fail('unrolled the source in Python'))


@needs_bend
def test_scan_induction_and_partial_unroll_across_lengths(monkeypatch, rng):
    no_flat(monkeypatch)
    group_iterations(monkeypatch, 3)
    f = StructuredRunner(filter_rows)
    certs = []
    kernels = []
    for n in (0, 1, 8, 257):
        a = rng.normal(size=(n, 2))
        seed = rng.normal(size=2)
        out = f(lm.tensor(a), lm.tensor(seed))
        expected = seed
        assert len(out) == n
        for got, row in zip(out, a, strict=True):
            expected = expected * 0.5 + row
            close(got, expected)
        assert isinstance(f.spec.functions[0].body[1], control.Fold)
        assert f.status == 'verified', f.last.detail
        kernels.append(f.last)
        code = f.last.candidate
        assert len(code.code) > len(control.lower(f.spec).code)
        proof = (Path(f.last.dir) / 'Equivalence.bend').read_text()
        assert prove.check(f.spec, code, proof).ok
        certs.append(proof)
    assert len(set(certs)) == 1
    assert all(k is kernels[0] for k in kernels)


@needs_bend
def test_while_rechecks_live_guard_in_each_copy(monkeypatch):
    no_flat(monkeypatch)
    group_iterations(monkeypatch, 4)
    f = StructuredRunner(until_small)
    for x, steps in ((0.75, 0), (16., 4), (19., 5), (2., 1)):
        n, out = f(lm.tensor(x))
        close(n, steps)
        close(out, x * 0.5**steps)
    assert len(f.kernels) == 1
    assert isinstance(f.spec.functions[0].body[1], control.While)
    assert f.status == 'verified'


def test_calls_retain_recursive_definitions_and_continuations(monkeypatch):
    no_flat(monkeypatch)
    deep = StructuredRunner(tail)
    close(deep(lm.tensor(3.), 2000), 2003)
    assert len(deep.spec.functions) == 1
    assert any(i.op == 'tail' for i in deep.last.executor.code)
    tree = StructuredRunner(fibonacci)
    close(tree(lm.tensor(3.), 8), 63)
    assert sum(i.op == 'call' for i in tree.last.executor.code) == 2
    parity = StructuredRunner(even)
    for n in (0, 1, 2001):
        close(parity(lm.tensor(4.), lm.tensor(6.), n), 4 if n % 2 == 0 else 6)
    assert len(parity.spec.functions) == 2


@needs_bend
def test_different_programs_and_wrong_candidates(monkeypatch):
    no_flat(monkeypatch)
    def half_until(a):
        k = a * 0
        while a.item() > 1:
            a = a * 0.5
            k = k + 1
        return k, a

    group_iterations(monkeypatch, 3)
    a, b = StructuredRunner(until_small), StructuredRunner(half_until)
    a(lm.tensor(0.))
    b(lm.tensor(0.))
    assert prove.check(a.spec, b.spec).ok
    graph = b.last.candidate
    def changed(i, ins):
        return replace(graph, code=(*graph.code[:i], ins, *graph.code[i + 1:]))
    i, branch = next((i, ins) for i, ins in enumerate(graph.code) if ins.op == 'branch')
    assert not prove.check(a.spec, changed(i, replace(branch, edges=branch.edges[::-1]))).ok
    i, value = next((i, ins) for i, ins in enumerate(graph.code) if ins.op == 'literal' and ins.arg == 0.5)
    assert not prove.check(a.spec, changed(i, replace(value, arg=0.25))).ok
    proof = (Path(b.last.dir) / 'Equivalence.bend').read_text()
    assert not prove.check(a.spec, graph, proof + ' ').ok


def test_nested_loops_loop_else_break_continue_and_simultaneous_assignment(monkeypatch):
    no_flat(monkeypatch)
    @StructuredRunner
    def run(x, n):
        a, b = x, x + 1
        for i in range(n, -1, -2):
            j = 0
            while j < i:
                j += 1
                if j == 2:
                    continue
                if j == 4:
                    break
                a, b = b, a + b
            else:
                a = a - 1
        return a, b

    for n in (0, 1, 7):
        a, b = run(lm.tensor(2.), n)
        x, y = run.fn(lm.tensor(2.), n)
        close(a, x.numpy())
        close(b, y.numpy())


def test_unproved_unroll_uses_structured_reference(monkeypatch):
    no_flat(monkeypatch)
    monkeypatch.setenv('LEMMA_BEND', '/nonexistent/lemma-test-bend')
    group_iterations(monkeypatch, 2)
    f = StructuredRunner(until_small)
    result, x = f(lm.tensor(10.))
    assert f.status == 'reference' and f.last.candidate is None
    assert f.last.executor == control.lower(f.spec)
    close(result, 4)
    close(x, 0.625)


@pytest.mark.parametrize("supplied", [False, True])
def test_compile_rejects_a_while_loop_that_cannot_be_flat_traced(supplied):
    x = lm.tensor(10.)
    if supplied:
        direct = StructuredRunner(until_small)
        direct(x)
        (Path(direct.last.dir) / "candidate.cu").write_text("candidate requiring a flat trace")
    with pytest.raises(verify.Rejected, match="tensor IR.*unsupported loop construct: a while statement") as err:
        lm.compile(until_small)(x)
    assert err.value.kernel.status == "rejected"


def test_saved_flat_cuda_can_handle_an_unsupported_loop(monkeypatch):
    def square(x):
        for i in range(1):
            result = x * x
        return result

    x = lm.tensor([2., -3.])
    with pytest.raises(verify.Rejected, match="unsupported loop construct") as err:
        lm.compile(square)(x)
    assert err.value.kernel.status == "rejected"
    flat = lm.compile(square, loops=False)
    close(flat(x), [4., 9.])
    (Path(flat.last.dir) / "candidate.cu").write_text(square_cu(2))
    monkeypatch.setattr(Compiled, "_lowered", lambda *a, **kw: pytest.fail("missed the existing flat candidate"))
    compiled = lm.compile(square)
    close(compiled(x), [4., 9.])
    assert compiled.status == "verified" and compiled.spec == flat.spec


def test_live_closure_and_lazy_branch(monkeypatch):
    no_flat(monkeypatch)
    weight = lm.tensor(1.0)
    @StructuredRunner
    def summed(x, n):
        for i in range(n):
            x = x + (weight if i == 0 or i > 0 else 1 / 0)
        return x
    close(summed(lm.tensor(2.), 3), 5)
    original = summed.last
    weight.assign(lm.tensor(4.0))
    close(summed(lm.tensor(2.), 3), 14)
    assert summed.last is original


def test_observable_list_alias_keeps_python_semantics():
    @StructuredRunner
    def aliases(x):
        rows = []
        alias = rows
        for i in range(3):
            rows.append(x + i)
        return tuple(alias)
    assert [v.item() for v in aliases(lm.tensor(1.))] == [1, 2, 3]
    assert isinstance(aliases.spec, control.Program)


def test_local_lists_preserve_aliases_and_snapshot_starred_operands(monkeypatch):
    no_flat(monkeypatch)
    def extend(rows, x):
        rows += [x]
        return x
    @StructuredRunner
    def snapshot(x):
        rows = [x]
        alias = rows
        for i in range(2):
            rows.append(x + i)
        return (*rows, extend(rows, x + 2), *alias)
    assert [v.item() for v in snapshot(lm.tensor(5.))] == [5, 5, 6, 7, 5, 5, 6, 7]


def test_modules_specialize_methods_and_read_current_linear_parameters(monkeypatch):
    no_flat(monkeypatch)
    class Layer(lm.nn.Module):
        def __init__(self, shift):
            self.linear = lm.nn.Linear(2, 2)
            self.shift = shift
        def __call__(self, x):
            return self.linear(x) + self.shift
    @StructuredRunner
    def apply_layers(x, first, second):
        for i in range(2):
            x = second(first(x))
        return x
    first, second = Layer(1.), Layer(-3.)
    x = lm.tensor([1., 2.])
    for layer in (first, second):
        layer.linear.weight.assign(lm.tensor([[0., 1.], [1., 0.]]))
    second.linear.bias.assign(lm.tensor([2., 3.]))
    for a, b in ((first, second), (second, first)):
        close(apply_layers(x, a, b), b(a(b(a(x)))).numpy())
    first.linear.weight = lm.tensor([[0., 2.], [1., 1.]])
    close(apply_layers(x, first, second), second(first(second(first(x)))).numpy())


def repeated_add(x, delta, n):
    while n > 0:
        x = x + delta
        n = n - 1
    return x


def repeated_add_recursive(state, increment, remaining):
    if remaining > 0:
        after = state + increment
        return repeated_add_recursive(after, increment, remaining - 1)
    return state


@needs_bend
def test_while_and_tail_recursion_prove_the_same_input_output_function(monkeypatch):
    no_flat(monkeypatch)
    a = StructuredRunner(repeated_add)
    b = StructuredRunner(repeated_add_recursive)
    inputs = lm.tensor(2.), lm.tensor(3.), 7
    close(a(*inputs), 23.)
    close(b(*inputs), 23.)
    verdict = prove.check(a.spec, b.spec)
    assert verdict.ok, verdict.output
    assert prove.check(a.spec, b.spec, verdict.certificate).ok

    def stale(x, delta, n):
        if n > 0:
            after = x + delta
            return stale(x, delta, n - 1)
        return x
    wrong = StructuredRunner(stale)
    close(wrong(lm.tensor(0.), lm.tensor(0.), 7), 0.)
    assert not prove.check(a.spec, wrong.spec).ok


@pytest.mark.skipif(not gpu.available(), reason='needs CUDA')
def test_a_loop_that_stays_a_loop_does_not_reach_the_gpu(monkeypatch, rng):
    """A `while` is not read as equations, so no LLM writes its CUDA and Lemma writes none:
    with the GPU asked for the call raises, on a machine that has one. A running filter is
    read as a recurrence, and then needs proved CUDA like any other function."""
    monkeypatch.setenv('LEMMA_DEVICE', 'gpu')
    no_flat(monkeypatch)
    f = lm.compile(filter_rows, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="no proved CUDA"):
        f(lm.tensor(rng.normal(size=(11, 3))), lm.ones(3))
    g = lm.compile(until_small, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="unsupported loop construct: a while statement") as err:
        g(lm.tensor(33.))
    assert err.value.kernel.status == "rejected"


def test_local_recursion_lifts_captured_tensor(monkeypatch):
    no_flat(monkeypatch)
    @StructuredRunner
    def prefix_sum(x):
        def total(n):
            if n == 0:
                return lm.zeros(x.shape[1])
            return total(n - 1) + x[n - 1]
        return total(x.shape[0])
    x = np.arange(1200., dtype=np.float64).reshape(-1, 1)
    close(prefix_sum(lm.tensor(x)), x.sum(0))
    assert len(prefix_sum.spec.functions) == 2


def test_typed_loop_checks_input_and_result_shapes(monkeypatch):
    no_flat(monkeypatch)
    @StructuredRunner
    def add_rows[N, D](x: lm.Tensor[N, D], initial: lm.Tensor[D]) -> lm.Tensor[D]:
        for i in range(x.shape[0]):
            initial = initial + x[i]
        return initial
    close(add_rows(lm.ones(3, 2), lm.ones(2)), [4., 4.])
    with pytest.raises(lm.ShapeError):
        add_rows(lm.ones(3, 2), lm.ones(1))


def test_invalid_graph_edges_are_rejected(monkeypatch):
    no_flat(monkeypatch)
    f = StructuredRunner(until_small)
    f(lm.tensor(4.))
    graph = f.last.executor
    head = replace(graph.code[0], edges=(-1,))
    assert not prove.check(f.spec, replace(graph, code=(head, *graph.code[1:]))).ok


def divide_sum(x):
    length = x.shape[0]
    if length <= 1:
        return x.sum(0)
    mid = length // 2
    return divide_sum(x[:mid]) + divide_sum(x[mid:])


def test_divide_and_conquer_retains_two_calls_at_every_input_size(monkeypatch, rng):
    no_flat(monkeypatch)
    f = StructuredRunner(divide_sum)
    for n in (0, 1, 23, 128):
        x = rng.normal(size=(n, 3))
        close(f(lm.tensor(x)), x.sum(0))
        assert len(f.spec.functions) == 1
        assert sum(ins.op == 'call' for ins in f.last.executor.code) == 2


@needs_bend
@pytest.mark.parametrize('flat_dir', [True, False])
def test_supplied_cuda_is_still_checked_for_a_general_loop(flat_dir):
    x = lm.ones(3, 2)
    state = lm.zeros(2)
    f = lm.compile(filter_rows, loops=not flat_dir, model="test/model", effort="high")
    f(x, state)
    (Path(f.last.dir) / 'candidate.cu').write_text('invalid CUDA')
    checked = lm.compile(filter_rows, model="test/model", effort="high")
    with pytest.raises(verify.Rejected) as e:
        checked(x, state)
    assert 'front-end' in e.value.kernel.detail
    assert isinstance(e.value.kernel.spec, lm.core.Program)


@needs_bend
def test_bend_checks_the_actual_step_table(tmp_path, monkeypatch):
    import subprocess
    group_iterations(monkeypatch, 2)
    f = StructuredRunner(until_small)
    f(lm.tensor(9.))
    path = Path(f.last.dir)
    text = (path / 'Equivalence.bend').read_text()
    before, table = text.split('def codeB', 1)
    head, tail = table.split('C.At{', 1)
    _, rest = tail.split(',', 1)
    (tmp_path / 'Equivalence.bend').write_text(before + 'def codeB' + head + 'C.At{999n,' + rest)
    (tmp_path / 'Control.bend').write_text((path / 'Control.bend').read_text())
    checked = subprocess.run([prove.bend_binary(), 'Equivalence.bend', '--verdict'], cwd=tmp_path,
                             capture_output=True, text=True, timeout=30)
    assert checked.returncode != 0 and 'SOME PROOFS FAIL' in checked.stdout + checked.stderr
