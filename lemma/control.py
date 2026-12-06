"""Structured, first-order tensor programs. Locals belong to a call frame.
A fold retains its iterable and body, a while retains its guard, and calls
refer to functions by number, so recursive calls never expand their callee.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import operator

from .nn import functional
from .tensor import Tensor, Value, _TRACE, _equations_only, ones, tensor, zeros


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple[Expr, ...] = ()
    arg: object = None


@dataclass(frozen=True)
class Bind:
    target: str | tuple
    value: Expr


@dataclass(frozen=True)
class Return:
    value: Expr


@dataclass(frozen=True)
class If:
    guard: Expr
    body: tuple
    otherwise: tuple


@dataclass(frozen=True)
class Fold:
    target: str | tuple
    iterable: Expr
    body: tuple
    otherwise: tuple


@dataclass(frozen=True)
class While:
    guard: Expr
    body: tuple
    otherwise: tuple


@dataclass(frozen=True)
class Exit:
    kind: str  # break or continue


@dataclass(frozen=True)
class Function:
    name: str
    params: tuple[str, ...]
    body: tuple


@dataclass(frozen=True)
class Program:
    functions: tuple[Function, ...]

    def text(self):
        def expr(e):
            if e.op == 'local':
                return e.arg
            if e.op == 'literal':
                return repr(e.arg)
            op = self.functions[e.arg].name if e.op == 'call' else e.op
            arg = '' if e.op == 'call' or e.arg is None else f'[{e.arg!r}]'
            return op + arg + '(' + ', '.join(map(expr, e.args)) + ')'

        def target(t):
            return t if isinstance(t, str) else '(' + ', '.join(map(target, t)) + ')'

        lines = []
        def block(stmts, indent):
            for s in stmts:
                match s:
                    case Bind(t, v): line = f'{target(t)} = {expr(v)}'
                    case Return(v): line = f'return {expr(v)}'
                    case Fold(t, it, _, _): line = f'fold {target(t)} in {expr(it)}'
                    case If(g, _, _): line = f'if {expr(g)}'
                    case While(g, _, _): line = f'while {expr(g)}'
                    case Exit(k): line = k
                lines.append(indent + line)
                if isinstance(s, (If, Fold, While)):
                    block(s.body, indent + '  ')
                    if s.otherwise:
                        lines.append(indent + 'else')
                        block(s.otherwise, indent + '  ')
        for f in self.functions:
            lines.append(f'def {f.name}({", ".join(f.params)})')
            block(f.body, '  ')
        return '\n'.join(lines) + '\n'


@dataclass(frozen=True)
class Instruction:
    """The opcode and its operands determine all effects on values and frames.
    Edges are ordered (true/false, or function entry/return address).
    """
    op: str
    arg: object
    edges: tuple[int, ...]

    def label(self):
        # Python considers True, 1 and 1.0 equal. The language distinguishes them.
        return (self.op, type(self.arg).__name__,
                self.arg.hex() if type(self.arg) is float else repr(self.arg))


@dataclass(frozen=True)
class Graph:
    arity: int
    code: tuple[Instruction, ...]  # pc 0 is the public entry


class _Lower:
    def __init__(self, program, unroll):
        self.code = []
        self.labels = {}
        self.entries = [object() for _ in program.functions]
        self.unroll = unroll

    def mark(self, label):
        self.labels[label] = len(self.code)

    def put(self, op, arg=None, *edges):
        self.code.append((op, arg, edges))

    def slot(self, name):
        return self.slots.setdefault(name, len(self.slots))

    def expr(self, e, *, tail=False):
        if e.op == 'map':
            iterable, element = e.args
            self.expr(iterable)
            entry, after = object(), object()
            self.put('map', None, entry, after)
            self.mark(entry)
            self.store(e.arg)
            self.expr(element)
            self.put('return')
            self.mark(after)
            return
        if e.op == 'choose':
            guard, yes, no = e.args
            other, end = object(), object()
            self.expr(guard)
            self.put('branch', None, other)
            self.expr(yes)
            self.put('jump', None, end)
            self.mark(other)
            self.expr(no)
            self.mark(end)
            return
        if e.op in ('and', 'or'):
            end = object()
            for value in e.args[:-1]:
                self.expr(value)
                self.put('short', e.op, end)
            self.expr(e.args[-1])
            self.mark(end)
            return
        for arg in e.args:
            self.expr(arg)
        if e.op == 'local':
            self.put('load', self.slot(e.arg))
        elif e.op == 'call':
            self.put('tail' if tail else 'call', len(e.args), self.entries[e.arg])
        elif e.op == 'literal' or e.op == 'capture':
            self.put(e.op, e.arg)
        else:
            self.put('apply', (e.op, len(e.args), e.arg))

    def store(self, target):
        if isinstance(target, str):
            self.put('store', self.slot(target))
            return
        self.put('unpack', len(target))
        for t in target:
            self.store(t)

    def block(self, body, exits=None):
        for s in body:
            match s:
                case Bind(t, v):
                    self.expr(v)
                    self.store(t)
                case Return(v):
                    self.expr(v, tail=True)
                    if v.op != 'call':
                        self.put('return')
                case If(g, yes, no):
                    other, end = object(), object()
                    self.expr(g)
                    self.put('branch', None, other)
                    self.block(yes, exits)
                    self.put('jump', None, end)
                    self.mark(other)
                    self.block(no, exits)
                    self.mark(end)
                case Fold() | While():
                    self.loop(s, exits)
                case Exit(kind):
                    self.put('jump', None, exits[0 if kind == 'break' else 1])
                case _:
                    raise ValueError(f'unknown statement {s!r}')

    def loop(self, s, outer_exits):
        head, exhausted, end = object(), object(), object()
        if isinstance(s, Fold):
            self.expr(s.iterable)
            self.put('apply', ('iter', 1, None))
            self.put('store', self.slot(('iter', id(s))))
        self.mark(head)
        # Each copy keeps its own guard and its own continue destination.
        # Inner loops keep their own back edge without multiplying code size.
        copies, self.unroll = self.unroll, 1
        for _ in range(copies):
            following = object()
            if isinstance(s, Fold):
                self.put('next', self.slot(('iter', id(s))), exhausted)
                self.store(s.target)
            else:
                self.expr(s.guard)
                self.put('branch', None, exhausted)
            self.block(s.body, (end, following))
            self.mark(following)
        self.unroll = copies
        self.put('jump', None, head)
        self.mark(exhausted)
        self.block(s.otherwise, outer_exits)
        self.mark(end)

    def function(self, i, f):
        self.mark(self.entries[i])
        self.slots = {name: j for j, name in enumerate(f.params)}
        self.block(f.body)
        self.put('literal', None)
        self.put('return')

    def finish(self, arity):
        # Thread unconditional jumps, discard unreachable instructions, and
        # give the remaining graph deterministic entry-first numbering.
        def resolve(pc):
            path = set()
            while self.code[pc][0] == 'jump' and pc not in path:
                path.add(pc)
                pc = self.labels[self.code[pc][2][0]]
            return pc

        entry = resolve(0)
        order, ids, out = [entry], {entry: 0}, []
        for pc in order:
            op, arg, labels = self.code[pc]
            targets = tuple(self.labels[l] for l in labels)
            if op in ('branch', 'next', 'short'):
                targets = (pc + 1, *targets)
            elif op == 'call':
                targets = (*targets, pc + 1)
            elif op not in ('return', 'tail', 'jump', 'map'):
                targets = (pc + 1,)
            edges = []
            for dest in targets:
                dest = resolve(dest)
                if dest not in ids:
                    ids[dest] = len(order)
                    order.append(dest)
                edges.append(ids[dest])
            out.append(Instruction(op, arg, tuple(edges)))
        return Graph(arity, tuple(out))


def lower(program: Program, *, unroll=1) -> Graph:
    if type(unroll) is not int or unroll < 1:
        raise ValueError('unroll must be a positive integer')
    lowerer = _Lower(program, unroll)
    for i, f in enumerate(program.functions):
        lowerer.function(i, f)
    return lowerer.finish(len(program.functions[0].params))


def _append(rows, value):
    # Mutable lists originate inside this call. Preserve aliases across helpers.
    list.append(rows, value)
    return rows


_BINARY = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul, 'div': operator.truediv,
           'floordiv': operator.floordiv, 'mod': operator.mod, 'pow': operator.pow, 'matmul': operator.matmul,
           'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le, 'gt': operator.gt,
           'ge': operator.ge}
_INPLACE = {'iadd': operator.iadd, 'isub': operator.isub, 'imul': operator.imul, 'idiv': operator.itruediv,
            'ifloordiv': operator.ifloordiv, 'imod': operator.imod, 'ipow': operator.ipow, 'imatmul': operator.imatmul}
_PRIMITIVES = {**_BINARY, **_INPLACE, 'neg': operator.neg, 'pos': operator.pos, 'not': operator.not_,
               'index': operator.getitem, 'slice': slice, 'tuple': tuple, 'list': list, 'pack': lambda *xs: xs,
               'builtin_sum': sum, 'zip': zip, 'zip_strict': lambda *args: zip(*args[:-1], strict=args[-1]),
               'linear': functional._linear, 'affine': functional._affine, 'functional_linear': functional.linear,
               'maximum': functional._maximum,
               'range': range, 'len': len, 'iter': iter, 'append': _append,
               'concat': lambda *parts: tuple(chain.from_iterable(parts)),
               'tensor': tensor, 'zeros': zeros, 'ones': ones,
               'shape': operator.attrgetter('shape'), 'ndim': operator.attrgetter('ndim')}
METHODS = frozenset(('sum', 'mean', 'sqrt', 'relu', 'step', 'exp', 'log', 'flatten', 'select', 'narrow', 'pick', 'item'))


def _apply(name, args, keywords):
    if name in METHODS:
        x, *pos = args
        if type(x) is not Tensor:
            raise TypeError(f'{name} needs a tensor')
        n = len(pos) - len(keywords)
        result = getattr(Tensor, name)(x, *pos[:n], **dict(zip(keywords, pos[n:], strict=True)))
    else:
        result = _PRIMITIVES[name](*args)
    if not _TRACE and not _equations_only.get() and type(result) is Tensor and not (name == 'index' and
                                       (type(args[0]) is not Tensor or result is args[0])):
        # Only the current values are live between steps of a compiled call.
        # Never detach an input handle or alter its existing eager graph.
        return Tensor(Value(result.shape, result.kind, result._v.data), result.axes)
    return result


def run(graph, args, captures):
    """Execute the checked graph. Tail edges reuse the frame. An ordinary call
    saves its continuation explicitly, including non-tail and mutual recursion.
    """
    return _run(graph, captures, 0, dict(enumerate(args)), [])


def _mapped(graph, captures, entry, outer, iterable):
    # Each element has Python's comprehension scope. Only the iteration
    # target is bound inside it. Generator consumers pull one value at a time.
    return (_run(graph, captures, entry, outer.copy(), [item]) for item in iterable)


def _run(graph, captures, pc, locals_, stack):
    frames = []
    def take(n):
        if not n:
            return []
        values = stack[-n:]
        del stack[-n:]
        return values

    while True:
        ins = graph.code[pc]
        op, arg, edges = ins.op, ins.arg, ins.edges
        if op == 'return':
            value = stack.pop()
            if not frames:
                return value
            pc, locals_, stack = frames.pop()
            stack.append(value)
            continue
        if op == 'map':
            stack.append(_mapped(graph, captures, edges[0], locals_, stack.pop()))
            pc = edges[1]
            continue
        if op in ('call', 'tail'):
            inputs = take(arg)
            if op == 'call':
                frames.append((edges[1], locals_, stack))
            locals_, stack = dict(enumerate(inputs)), []
        elif op == 'branch':
            pc = edges[0 if stack.pop() else 1]
            continue
        elif op == 'short':
            if bool(stack[-1]) == (arg == 'or'):
                pc = edges[1]
                continue
            stack.pop()
        elif op == 'next':
            try:
                stack.append(next(locals_[arg]))
            except StopIteration:
                pc = edges[1]
                continue
        elif op == 'literal':
            stack.append(arg)
        elif op == 'capture':
            stack.append(captures[arg])
        elif op == 'load':
            if arg not in locals_:
                raise UnboundLocalError('read of an unbound local in a compiled function')
            stack.append(locals_[arg])
        elif op == 'store':
            locals_[arg] = stack.pop()
        elif op == 'unpack':
            values = tuple(stack.pop())
            if len(values) != arg:
                raise ValueError('wrong number of values to unpack')
            stack.extend(reversed(values))
        elif op == 'apply':
            name, argc, kw = arg
            stack.append(_apply(name, take(argc), kw))
        elif op != 'jump':
            raise ValueError(f'unknown control instruction {op!r}')
        pc = edges[0]
