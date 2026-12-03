"""Decode a loop replacement as data. All calls refer to existing IR functions or primitives."""
import ast
import json

from . import control as ir
from .source import Unsupported


class Reader:
    def __init__(self, spec):
        self.spec = spec
        self.helpers = {}
        for i, f in enumerate(spec.functions[1:], 1):
            self.helpers[f.name] = i if f.name not in self.helpers else None

    def expr(self, n):
        if n is None or isinstance(n, ast.Constant) and type(n.value) in (type(None), int):
            return ir.Expr('literal', arg=None if n is None else n.value)
        if isinstance(n, ast.Name):
            return ir.Expr('local', arg=n.id)
        if isinstance(n, ast.Attribute) and n.attr == 'shape':
            return ir.Expr('shape', (self.expr(n.value),))
        if isinstance(n, ast.List) and not n.elts:
            return ir.Expr('list', (ir.Expr('pack'),))
        if isinstance(n, ast.Tuple):
            if any(isinstance(v, ast.Starred) for v in n.elts):
                chunks = tuple(ir.Expr('tuple', (self.expr(v.value),)) if isinstance(v, ast.Starred)
                               else ir.Expr('pack', (self.expr(v),)) for v in n.elts)
                return ir.Expr('concat', chunks)
            return ir.Expr('pack', tuple(map(self.expr, n.elts)))
        if isinstance(n, ast.Subscript):
            return ir.Expr('index', (self.expr(n.value), self.expr(n.slice)))
        if isinstance(n, ast.Slice):
            return ir.Expr('slice', tuple(map(self.expr, (n.lower, n.upper, n.step))))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return ir.Expr('neg', (self.expr(n.operand),))
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub):
            return ir.Expr('add' if isinstance(n.op, ast.Add) else 'sub', (self.expr(n.left), self.expr(n.right)))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            op = {ast.Gt: 'gt', ast.GtE: 'ge', ast.Lt: 'lt', ast.LtE: 'le',
                  ast.Eq: 'eq', ast.NotEq: 'ne'}.get(type(n.ops[0]))
            if op:
                return ir.Expr(op, (self.expr(n.left), self.expr(n.comparators[0])))
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == 'sum' and len(n.args) == 1 and not n.keywords):
            return ir.Expr('sum', (self.expr(n.func.value), self.expr(n.args[0])), ())
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            name = n.func.id
            args = tuple(map(self.expr, n.args))
            if name in ('range', 'tuple'):
                return ir.Expr(name, args)
            i = self.helpers.get(name)
            if i is not None and len(args) == len(self.spec.functions[i].params):
                return ir.Expr('call', args, i)
        raise Unsupported(f'unsupported proposal expression {ast.dump(n)[:120]}')

    def target(self, n):
        if isinstance(n, ast.Name):
            return n.id
        if isinstance(n, (ast.List, ast.Tuple)):
            return tuple(map(self.target, n.elts))
        raise Unsupported('expected a local assignment')

    def stmt(self, n):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            return ir.Bind(self.target(n.targets[0]), self.expr(n.value))
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and not n.orelse:
            return ir.Fold(n.target.id, self.expr(n.iter), tuple(map(self.stmt, n.body)), ())
        if isinstance(n, ast.If):
            branches = tuple(map(self.stmt, n.body)), tuple(map(self.stmt, n.orelse))
            if all(isinstance(s, ir.Bind) for branch in branches for s in branch):
                return ir.If(self.expr(n.test), *branches)
            raise Unsupported('a proposal guard must contain only assignments and appends')
        if isinstance(n, ast.Return):
            return ir.Return(self.expr(n.value))
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            c = n.value
            if (isinstance(c.func, ast.Attribute) and c.func.attr == 'append' and
                    isinstance(c.func.value, ast.Name) and len(c.args) == 1 and not c.keywords):
                name = c.func.value.id
                return ir.Bind(name, ir.Expr('append', (ir.Expr('local', arg=name), self.expr(c.args[0]))))
        raise Unsupported(f'unsupported proposal statement {type(n).__name__}')


def _used(e):
    if e.op == 'local':
        yield e.arg
    for child in e.args:
        yield from _used(child)


def _names(target):
    if type(target) is str:
        yield target
    else:
        for part in target:
            yield from _names(part)


def _live(body, live, *, check):
    # Iterate backwards through a loop until uses carried over its back edge
    # stabilize. An unobservable cache must not justify its own computation.
    for s in reversed(body):
        if isinstance(s, ir.Bind):
            written = set(_names(s.target))
            if written.isdisjoint(live):
                if check:
                    raise Unsupported('unused computation in loop proposal')
                continue
            live = (live - written) | set(_used(s.value))
        elif isinstance(s, ir.Return):
            live = set(_used(s.value))
        elif isinstance(s, ir.If):
            live = (_live(s.body, live, check=check) | _live(s.otherwise, live, check=check)
                    | set(_used(s.guard)))
        elif isinstance(s, ir.Fold):
            head = live
            while True:
                previous = head
                head = live | (_live(s.body, head, check=False) - {s.target})
                if head == previous:
                    break
            if check:
                _live(s.body, head, check=True)
            live = head | set(_used(s.iterable))
    return live


def decode(spec, raw):
    if len(raw) > 65536 + 1024:  # room for the compiler-added transcript path
        raise Unsupported('proposal exceeds 64 KiB')
    data = json.loads(raw)
    if isinstance(data, dict) and 'pi_session' in data:
        data.pop('pi_session')  # cache provenance is outside the proof language
        raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    if len(raw) > 65536:
        raise Unsupported('proposal exceeds 64 KiB')
    required = {'body', 'align', 'invariant'}
    if type(data) is not dict or not required <= data.keys() <= required | {'reference_invariant'}:
        raise Unsupported('expected body, align, invariant and an optional reference_invariant')
    reader = Reader(spec)
    body = tuple(map(reader.stmt, ast.parse(data['body']).body))
    if type(data['invariant']) is not dict:
        raise Unsupported('expected a mapping of loop-carried variables')
    if (sum(isinstance(s, ir.Fold) for s in body) != 1 or not body or not isinstance(body[-1], ir.Return)
            or any(isinstance(s, ir.Return) for s in body[:-1])
            or any(not isinstance(child, ir.Bind) for s in body if isinstance(s, ir.Fold) for child in s.body)):
        raise Unsupported('expected one outer loop with a straight-line body and final return')
    _live(body, set(), check=True)
    entry = spec.functions[0]
    candidate = ir.Program((ir.Function(entry.name, entry.params, body), *spec.functions[1:]))
    return candidate, {k: v for k, v in data.items() if k != 'body'}
