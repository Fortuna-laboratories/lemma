"""No-map graph certificates establish returned values with a saved caller stack."""
from dataclasses import replace

import pytest

from conftest import HAVE_BEND
from lemma import control as ir, control_execution, prove, raw_tail


pytestmark = pytest.mark.skipif(not HAVE_BEND, reason='needs Bend')


def recursive_count():
    n = ir.Expr('local', arg='n')
    zero, one = (ir.Expr('literal', arg=i) for i in (0, 1))
    base = ir.If(ir.Expr('le', (n, zero)), (ir.Return(zero),), ())
    previous = ir.Expr('call', (ir.Expr('sub', (n, one)),), 0)
    return ir.lower(ir.Program((ir.Function('count', ('n',), (base, ir.Return(ir.Expr('add', (one, previous))))),)))


def renumber(g):
    order = [0, *range(len(g.code) - 1, 0, -1)]
    addr = {old: new for new, old in enumerate(order)}
    return ir.Graph(g.arity, tuple(replace(g.code[i], edges=tuple(addr[j] for j in g.code[i].edges)) for i in order))


def test_non_tail_recursion_proves_returns_and_rejects_a_bad_saved_continuation():
    reference = recursive_count()
    graph = renumber(reference)
    assert ir.run(graph, (5,), {}) == ir.run(reference, (5,), {}) == 5
    verdict = prove.check(reference, graph)
    assert verdict.ok and 'same_return' in verdict.laws, verdict.output
    assert 'M.EnterCall{}' in verdict.auxiliary_files['Returned.bend']
    assert prove.check(reference, graph, verdict.certificate).ok

    i, call = next((i, op) for i, op in enumerate(graph.code) if op.op == 'call')
    ret = next(i for i, op in enumerate(graph.code) if op.op == 'return')
    wrong = replace(call, edges=(call.edges[0], ret))
    bad = replace(graph, code=(*graph.code[:i], wrong, *graph.code[i + 1:]))
    assert ir.run(bad, (0,), {}) == 0 and ir.run(bad, (5,), {}) == 0
    assert not prove.check(reference, bad).ok


EXAMPLE = """import Base
import ./Control.bend as C
import ./ControlMachine.bend as M

def graph(+pc: Nat) -> C.Node:
  match pc:
    case 0n: C.At{0n, 1n, 2n}
    case 1n: C.At{1n, 1n, 1n}
    case 2n+p: C.At{2n, 1n, 1n}

def kind(tag: Nat) -> M.ControlKind:
  match tag:
    case 0n: M.EnterCall{}
    case 1n: M.LeaveCall{}
    case 2n+p: M.NextPc{}

def effect(tag: Nat, +frame: Nat) -> M.Effect<Nat,Nat>:
  match tag:
    case 0n: M.EffectOf{1n+frame,5n,True{},0n}
    case 1n: M.EffectOf{0n,0n,True{},frame}
    case 2n+t: M.EffectOf{Nat.add(frame,frame),0n,True{},0n}

def observe(+n: Nat) -> M.Observation<Nat>:
  M.observed_run(~Nat, ~Nat, ~kind, ~(t => f => effect(t,f)), ~Nat.add, ~graph, n, 10n)

def concrete_returns() -> {observe(4n) == M.Returned{32n} : M.Observation<Nat>}:
  {==}
"""


def test_bend_executor_reaches_the_actual_saved_address():
    src = control_execution.LIBRARY
    deps = tuple((path.name, path.read_text()) for path in
                 (src, src.with_name('Control.bend'), src.with_name('Progress.bend')))
    def check(code):
        return prove.check_generated('Example.bend', code, deps, prove.bend_binary(), 30)
    ok, detail = check(EXAMPLE)
    assert ok, detail
    # Send the return to the callee's return immediately and skip the caller's doubling.
    ok, detail = check(EXAMPLE.replace('C.At{0n, 1n, 2n}', 'C.At{0n, 1n, 1n}'))
    assert not ok and 'Location: concrete_returns' in detail, detail


def summing_loops():
    x, n = (ir.Expr('local', arg=v) for v in ('x', 'n'))
    one, zero = (ir.Expr('literal', arg=i) for i in (1, 0))
    guard = ir.Expr('gt', (n, zero))
    add, sub = ir.Expr('add', (x, n)), ir.Expr('sub', (n, one))
    body = (ir.Bind('x', add), ir.Bind('n', sub))
    left = (ir.While(guard, body, ()), ir.Return(x))
    right = (ir.If(guard, (ir.Bind('next_x', add),
                           ir.Return(ir.Expr('call', (ir.Expr('local', arg='next_x'), sub), 0))), ()), ir.Return(x))
    return tuple(ir.lower(ir.Program((ir.Function('sum', ('x', 'n'), p),))) for p in (left, right))


def test_while_and_tail_recursion_connect_every_finite_raw_return():
    left, right = summing_loops()
    verdict = prove.check(left, right)
    assert verdict.ok and 'terminating_simulation' in verdict.laws, (verdict.reason, verdict.output)
    raw = verdict.auxiliary_files['RawLoops.bend']
    assert 'law terminating_simulation:' in raw and 'R.TailCall{2n,0n}' in raw
    assert 'R.walk(' in raw and 'def codeA(' in raw and 'def codeB(' in raw
    assert ir.run(left, (5, 3), {}) == ir.run(right, (5, 3), {}) == 11

    idx, load = next((i, op) for i, op in enumerate(right.code)
                     if op.op == 'load' and right.code[op.edges[0]].op == 'return')
    wrong = replace(right, code=(*right.code[:idx], replace(load, arg=1), *right.code[idx + 1:]))
    assert ir.run(wrong, (0, 0), {}) == ir.run(left, (0, 0), {}) == 0
    assert ir.run(wrong, (5, 3), {}) != 11
    # The independent proof reads the raw graph even if the previous
    # value-forwarding stage were to endorse the wrong graph.
    failed = raw_tail.check(left, wrong, prove.Result(True, 'normalized graphs agree'), 30)
    assert not failed.ok and 'raw while/tail-loop simulation failed' in failed.reason
