"""Express a tail-call graph in terms of values crossing control-flow edges.

Local slots and the operand stack are private to the interpreter. At each
observable operation, symbolically forward their contents. An edge records
which live values it carries, in order of production. This gives independent
programs a common state representation even when one uses locals and the
other passes recursive arguments. Arithmetic and guards remain opaque.
"""
from collections import deque
from dataclasses import dataclass

from .control import Graph, Instruction
from .source import Unsupported


def _live_locals(code):
    """Backward liveness. A tail call has already evaluated its arguments
    and starts a fresh frame, so it kills every local in the old frame.
    """
    live = [set() for _ in code]
    predecessors = [[] for _ in code]
    for pc, ins in enumerate(code):
        for edge in ins.edges:
            predecessors[edge].append(pc)
    work = deque(reversed(range(len(code))))
    while work:
        pc = work.popleft()
        ins = code[pc]
        need = set()
        if ins.op != 'tail':
            for j in ins.edges:
                need.update(live[j])
        if ins.op == 'store':
            need.discard(ins.arg)
        elif ins.op in ('next', 'load'):
            need.add(ins.arg)
        if need != live[pc]:
            live[pc] = need
            work.extend(predecessors[pc])
    return live


@dataclass(frozen=True)
class _State:
    pc: int
    locals: tuple
    stack: tuple


def observable(graph: Graph) -> Graph:
    if any(ins.op in ('call', 'map') for ins in graph.code):
        raise Unsupported('state forwarding requires a tail-call graph')
    live = _live_locals(graph.code)

    def advance(pc, slots, stack):
        """Run frame operations up to the next primitive. Values are symbolic.
        Ascending integer IDs denote previous primitive results. Inputs and
        constants have separate stable identities and never occupy a carry slot.
        """
        visited = set()
        while True:
            ins = graph.code[pc]
            if ins.op not in ('literal', 'capture', 'load', 'store', 'jump', 'tail'):
                break
            key = pc, tuple(stack), tuple(sorted(slots.items()))
            if key in visited:
                raise Unsupported('cycle of administrative instructions')
            visited.add(key)
            if ins.op == 'literal':
                stack.append(ins.label())
            elif ins.op == 'capture':
                stack.append(('capture', ins.arg))
            elif ins.op == 'load':
                if ins.arg not in slots:
                    raise Unsupported('possibly unbound loop state')
                stack.append(slots[ins.arg])
            elif ins.op == 'store':
                slots[ins.arg] = stack.pop()
            elif ins.op == 'tail':
                slots = dict(enumerate(stack[-ins.arg:] if ins.arg else ()))
                stack = []
            pc = ins.edges[0]
        used = [(k, v) for k, v in sorted(slots.items()) if k in live[pc]]
        carry = tuple(sorted({v for v in [*stack, *(v for _, v in used)] if type(v) is int}))
        ids = {v: i for i, v in enumerate(carry)}
        state = _State(pc, tuple((k, ids.get(v, v)) for k, v in used), tuple(ids.get(v, v) for v in stack))
        return state, carry

    start, initial = advance(0, {i: ('input', i) for i in range(graph.arity)}, [])
    assert not initial
    # Nodes describe an operation followed by a transport on each outgoing
    # edge. A transport selects exactly the operands for the next induction step.
    nodes, ids, work = [None], {start: 0}, deque([start])
    while work:
        state = work.popleft()
        pc, slots, stack = state.pc, dict(state.locals), list(state.stack)
        ins = graph.code[pc]
        previous = [v for v in [*slots.values(), *stack] if type(v) is int]
        fresh = max(previous, default=-1) + 1
        arg = ins.arg
        if ins.op == 'apply':
            _, n, _ = arg
            operands = tuple(stack[-n:]) if n else ()
            if n:
                del stack[-n:]
        elif ins.op == 'next':
            operands, arg = (slots[arg],), None
        else:
            operands = (stack[-1],)
        edges = []
        for j, dest in enumerate(ins.edges):
            outgoing = stack.copy()
            if ins.op == 'apply' or (ins.op == 'next' and j == 0):
                outgoing.append(fresh)
            elif ins.op == 'branch' or (ins.op == 'short' and j == 0):
                outgoing.pop()
            elif ins.op == 'unpack':
                outgoing.pop()
                outgoing.extend(reversed(range(fresh, fresh + arg)))
            elif ins.op not in ('next', 'short'):
                raise Unsupported(f'unknown state transition {ins.op}')
            following, carry = advance(dest, slots.copy(), outgoing)
            if following not in ids:
                if len(ids) >= 4096:
                    raise Unsupported('symbolic control-flow state limit')
                ids[following] = len(nodes)
                nodes.append(None)
                work.append(following)
            edges.append(len(nodes))
            nodes.append(Instruction('carry', carry, (ids[following],)))
        nodes[ids[state]] = Instruction(ins.op, (arg, operands), tuple(edges))
    return Graph(graph.arity, tuple(nodes))
