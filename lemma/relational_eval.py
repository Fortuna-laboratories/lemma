"""Symbolic execution of the structured IR over rank-three sequence inputs.

Rows represents a batch/sequence/channel tensor as a sequence of batch/channel
slices. Seq and ListValue represent Python sequences of tensors; only the latter
can be mutated. Unsupported instructions stop proof search.
"""
from contextlib import contextmanager
from dataclasses import dataclass

from . import control, sequence_certificate
from . import relational_terms as rt
from .source import Unsupported


@dataclass(frozen=True)
class Rows:
    seq: rt.Term
    # Present only for the input or an unmodified prefix of it. An empty
    # sequence still retains its batch/channel shape through this identity.
    input_id: int | None = None


@dataclass(frozen=True)
class _InputSlice:
    input_id: int
    start: rt.Term
    stop: rt.Term
    size: rt.Term


@dataclass(frozen=True)
class Seq:
    seq: rt.Term


@dataclass
class ListValue:
    seq: rt.Term


@dataclass(frozen=True)
class Range:
    start: rt.Term
    stop: rt.Term


@dataclass(frozen=True)
class _Shape:
    value: object


@dataclass(frozen=True)
class _Slice:
    start: rt.Term
    stop: rt.Term
    step: rt.Term


def _scalar(value):
    if not isinstance(value, rt.Term):
        raise Unsupported('expected a scalar or tensor row')
    return value


def _nat(value):
    return isinstance(value, rt.Term) and (
        value.op in ('var', 'bound', 'length', 'succ', 'nat_add') or
        value.op == 'literal' and type(value.arg) is int and value.arg >= 0)


def _number(value):
    return _nat(value) or (isinstance(value, rt.Term) and value.op == 'literal'
                           and type(value.arg) in (float, int))


def _tensor(value):
    # A mapped input row has batch/channel axes. These operations produce
    # tensors; Python scalar arithmetic enters only through explicit numbers.
    return isinstance(value, rt.Term) and value.op in {
        'input_row', 'pure_call', 'capture', 'linear', 'affine', 'add', 'sub', 'mul', 'div',
        'neg', 'mean', 'sum', 'maximum', 'sqrt', 'relu', 'exp', 'log', 'row_sum',
    }


def _sequence(value):
    if isinstance(value, (Seq, ListValue)):
        return value.seq
    if isinstance(value, tuple):
        return rt.concat(tuple(rt.singleton(_scalar(v)) for v in value))
    raise Unsupported('expected a finite sequence of tensor rows')


def _exprs(e):
    yield e
    for a in e.args:
        yield from _exprs(a)


def _freeze(value, sequence_only=False):
    """Include the argument's kind unless every use simply iterates its items."""
    if isinstance(value, rt.Term):
        return value
    if isinstance(value, (Seq, ListValue, tuple)):
        kind = 'list_value' if isinstance(value, ListValue) else 'tuple_value'
        if sequence_only:
            kind = 'iterable_value'
        return rt.Term(kind, (_sequence(value),))
    raise Unsupported('unsupported argument to a shared helper')


def _only_iterates(body, name):
    def reads(e, iteration):
        if e.op == 'local' and e.arg == name:
            return iteration
        return all(reads(a, (e.op == 'map' and i == 0) or e.op == 'zip'
                         or (e.op == 'zip_strict' and i < len(e.args) - 1))
                   for i, a in enumerate(e.args))
    for stmt in body:
        if isinstance(stmt, control.Fold):
            if not reads(stmt.iterable, True) or not _only_iterates(stmt.body, name):
                return False
        elif not reads(stmt.value, False):
            return False
    return True


def _contains_list(value):
    return isinstance(value, ListValue) or isinstance(value, tuple) and any(map(_contains_list, value))


def _pure_reduction(fn):
    """A closed, call-free reduction can be compared by congruence on its inputs.
    Its entire body is part of the term. Never hide a mutation or a helper call.
    """
    if not fn.body or not isinstance(fn.body[-1], control.Return):
        return False
    if not any(isinstance(s, control.Fold) for s in fn.body):
        return False
    pure = {'literal', 'local', 'capture', 'index', 'shape', 'slice', 'pack', 'range', 'map',
            'tuple', 'list', 'zip', 'zip_strict', 'builtin_sum', 'add', 'sub', 'mul', 'div',
            'pow', 'neg', 'sum', 'mean', 'sqrt', 'exp', 'log', 'relu', 'maximum', 'linear', 'affine'}
    fresh = {'builtin_sum', 'sum', 'mean', 'maximum'}
    def safe(body):
        for s in body:
            if isinstance(s, (control.Bind, control.Return)):
                e = s.value
            elif isinstance(s, control.Fold) and not s.otherwise and safe(s.body):
                e = s.iterable
            else:
                return False
            # Every return, early ones included, must build a new tensor.
            if isinstance(s, control.Return) and e.op not in fresh:
                return False
            # sum(items, start) returns `start` itself when there are no items.
            if any(n.op not in pure or n.op == 'builtin_sum' and len(n.args) != 1 for n in _exprs(e)):
                return False
        return True
    # The symbolic value of a helper is an atomic tensor row. Never assign
    # that interpretation to a function that might return a container, a view,
    # or one of its own arguments.
    return safe(fn.body)


class Evaluator:
    def __init__(self, program, bounds=(), on_fold=None, *, canonical_indices=False):
        self.canonical_indices = canonical_indices
        self.program = program
        self.bounds = tuple(bounds)
        self.on_fold = on_fold
        self._active = set()
        self._serial = 0

    @contextmanager
    def assuming(self, *facts):
        old = self.bounds
        self.bounds = (*old, *facts)
        try:
            yield
        finally:
            self.bounds = old

    def _index_var(self):
        self._serial += 1
        return rt.var(('evaluation_index', self._serial))

    def call(self, index, args):
        if type(index) is not int or not 0 <= index < len(self.program.functions) or index in self._active:
            raise Unsupported('invalid or recursive symbolic call')
        fn = self.program.functions[index]
        if len(args) != len(fn.params) or not fn.body or not isinstance(fn.body[-1], control.Return):
            raise Unsupported('expected a function with one final return')
        if self._active and self.on_fold is None and _pure_reduction(fn):
            operands = tuple(_freeze(v, _only_iterates(fn.body, p))
                             for p, v in zip(fn.params, args, strict=True))
            return rt.Term('pure_call', operands, repr(fn))
        self._active.add(index)
        try:
            env = dict(zip(fn.params, args, strict=True))
            self.block(fn.body[:-1], env)
            return self.expr(fn.body[-1].value, env)
        finally:
            self._active.remove(index)

    def bind(self, target, value, env):
        if type(target) is str:
            env[target] = value
        elif isinstance(target, tuple) and isinstance(value, tuple) and len(target) == len(value):
            for name, item in zip(target, value, strict=True):
                self.bind(name, item, env)
        else:
            raise Unsupported('unsupported unpacking in symbolic execution')

    def block(self, body, env):
        for s in body:
            if isinstance(s, control.Bind):
                self.bind(s.target, self.expr(s.value, env), env)
            elif isinstance(s, control.Fold) and not s.otherwise:
                if self.on_fold is not None:
                    hook, self.on_fold = self.on_fold, None
                    hook(self, s, env)
                else:
                    self._map_fold(s, env)
            else:
                raise Unsupported(f'unsupported symbolic statement {type(s).__name__}')

    def _map_fold(self, fold, env):
        # A local list built by appending one independent element per iteration.
        # Neither the loop target nor a temporary has a last value for an empty range.
        domain = self.expr(fold.iterable, env)
        if (not isinstance(domain, Range) or domain.start != rt.lit(0) or not fold.body
                or not isinstance(fold.target, str)):
            raise Unsupported('nested fold requires a zero-based map')
        end = fold.body[-1]
        if (not isinstance(end, control.Bind) or not isinstance(end.target, str)
                or end.value.op != 'append' or len(end.value.args) != 2
                or end.value.args[0] != control.Expr('local', arg=end.target)):
            raise Unsupported('nested fold requires a single append')
        output = env.get(end.target)
        if not isinstance(output, ListValue) or output.seq != rt.empty():
            raise Unsupported('nested map requires a fresh empty output')
        local = {k: v for k, v in env.items() if not _contains_list(v)}
        index = self._index_var()
        self.bind(fold.target, index, local)
        if end.target == fold.target:
            raise Unsupported('map target aliases its output')
        # The body may introduce temporaries. Disallow overwriting the builder
        # or keeping any of the loop-carried temporaries for the next iteration.
        changed = set()
        for s in fold.body[:-1]:
            if not isinstance(s, control.Bind) or not isinstance(s.target, str) or s.target == end.target:
                raise Unsupported('unsupported map body')
            changed.add(s.target)
        for k in changed - {fold.target}:
            local.pop(k, None)
        with self.assuming((rt.succ(index), domain.stop)):
            self.block(fold.body[:-1], local)
            value = _scalar(self.expr(end.value.args[1], local))
        for k in changed | {fold.target}:
            env.pop(k, None)
        output.seq = rt.tabulate(domain.stop, index, value)

    def expr(self, e, env):
        op = e.op
        if op in ('local', 'literal', 'capture') and e.args:
            raise Unsupported('unexpected operands on symbolic leaf')
        if op == 'local':
            if e.arg not in env:
                raise Unsupported(f'unsupported or unbound symbolic local {e.arg}')
            return env[e.arg]
        if op == 'literal':
            if type(e.arg) not in (type(None), int, float, bool):
                raise Unsupported('unsupported symbolic literal')
            return rt.lit(e.arg)
        if op == 'capture':
            return rt.Term('capture', (), e.arg)
        # Generator evaluation can be delayed across mutations. Here the
        # comprehension has an immediate tuple/list consumer and a pure body.
        if (op in ('list', 'tuple') and len(e.args) == 1 and e.args[0].op == 'map'):
            mapped, = e.args
            domain = self.expr(mapped.args[0], env)
            if not isinstance(domain, Range) or domain.start != rt.lit(0):
                raise Unsupported('comprehension requires a zero-based range')
            reads = {n.arg for n in _exprs(mapped.args[1]) if n.op == 'local'}
            if any(_contains_list(env.get(k)) for k in reads):
                raise Unsupported('comprehension reads mutable state')
            index = self._index_var()
            local = env.copy()
            self.bind(mapped.arg, index, local)
            with self.assuming((rt.succ(index), domain.stop)):
                value = _scalar(self.expr(mapped.args[1], local))
            seq = rt.tabulate(domain.stop, index, value)
            return ListValue(seq) if op == 'list' else Seq(seq)
        args = tuple(self.expr(a, env) for a in e.args)
        if op == 'call':
            return self.call(e.arg, args)
        if op == 'pack':
            return args
        if op in ('tuple', 'list') and len(args) == 1:
            return (Seq if op == 'tuple' else ListValue)(_sequence(args[0]))
        if op == 'concat':
            return Seq(rt.concat(tuple(map(_sequence, args)), self.bounds))
        if op == 'append' and len(args) == 2 and isinstance(args[0], ListValue):
            args[0].seq = rt.append(args[0].seq, _scalar(args[1]), self.bounds)
            return args[0]
        if op == 'range' and len(args) in (1, 2) and all(map(_nat, args)):
            return Range(_scalar(args[0]) if len(args) == 2 else rt.lit(0), _scalar(args[-1]))
        if op == 'slice' and len(args) == 3:
            return _Slice(*map(_scalar, args))
        if op == 'shape' and len(args) == 1 and isinstance(args[0], Rows):
            return _Shape(args[0])
        if op == 'index' and len(args) == 2:
            return self._index(*args)
        if op == 'sum' and e.arg == () and len(args) == 2 and args[1] == rt.lit(1):
            source = args[0]
            if isinstance(source, Rows) and source.input_id is not None:
                size = rt.length(source.seq)
                return rt.input_sum(source.input_id, rt.lit(0), size, size, self.bounds)
            if isinstance(source, _InputSlice):
                return rt.input_sum(source.input_id, source.start, source.stop,
                                    source.size, self.bounds)
        if any(isinstance(v, Rows) for v in args):
            return self._rowwise(op, args, e.arg)
        if op in ('linear', 'affine'):
            valid = (len(args) == (2 if op == 'linear' else 3) and _tensor(args[0])
                     and all(isinstance(v, rt.Term) and v.op == 'capture' for v in args[1:]))
        elif op in ('mean', 'sum'):
            valid = self._feature_reduction(args, e.arg) and _tensor(args[0])
        elif op in ('sqrt', 'exp', 'log', 'relu'):
            valid = len(args) == 1 and _tensor(args[0]) and e.arg == ()
        elif op == 'neg':
            valid = len(args) == 1 and (_tensor(args[0]) or _number(args[0]))
        elif op == 'add' and len(args) == 2 and all(map(_nat, args)):
            if self.canonical_indices and e.arg is None:
                for v, offset in (args, args[::-1]):
                    if offset.op == 'literal':
                        return rt.shift_index(v, offset.arg)
            valid = True
        elif (op == 'sub' and e.arg is None and len(args) == 2 and _nat(args[0])
              and isinstance(args[1], rt.Term) and args[1].op == 'literal' and type(args[1].arg) is int):
            return rt.shift_index(args[0], -args[1].arg)
        elif op in ('add', 'sub', 'div', 'mul'):
            valid = (len(args) == 2 and any(map(_tensor, args))
                     and all(_tensor(v) or _number(v) for v in args))
            if op == 'div' and valid and _number(args[1]):
                valid = args[1].op == 'literal' and args[1].arg != 0
        elif op == 'maximum':
            valid = len(args) == 2 and all(map(_tensor, args))
        else:
            valid = False
        if valid:
            return rt.prim(op, args, e.arg)
        raise Unsupported(f'unsupported symbolic operation {op}')

    def _index(self, value, key):
        if isinstance(value, _Shape) and isinstance(value.value, Rows) and key == rt.lit(1):
            return rt.normalize(rt.length(value.value.seq), self.bounds)
        if isinstance(value, tuple) and isinstance(key, rt.Term) and key.op == 'literal' and type(key.arg) is int:
            if not -len(value) <= key.arg < len(value):
                raise Unsupported('out of range tuple item')
            return value[key.arg]
        none = rt.lit(None)
        if isinstance(value, Rows):
            if (not isinstance(key, tuple) or len(key) != 2 or key[0] != _Slice(none, none, none)):
                raise Unsupported('tensor index must preserve the batch axis')
            key = key[1]
        elif not isinstance(value, (Seq, ListValue)):
            raise Unsupported('unsupported index operand')
        if isinstance(key, _Slice):
            if (isinstance(value, Rows) and value.input_id is not None and
                    key.step == none and _nat(key.start) and _nat(key.stop)):
                return _InputSlice(value.input_id, key.start, key.stop, rt.length(value.seq))
            if key.start != none or key.step != none or not _nat(key.stop):
                raise Unsupported('expected a prefix slice')
            result = rt.prefix(value.seq, key.stop, self.bounds)
            if isinstance(value, Rows):
                return Rows(result, value.input_id)
            return type(value)(result)
        item = rt.at(value.seq, _scalar(key), self.bounds)
        if item.op == 'at':
            raise Unsupported('sequence read lacks a proven in-bounds index')
        return item

    @staticmethod
    def _feature_reduction(args, kw):
        return len(args) == 3 and args[1:] == (rt.lit(-1), rt.lit(True)) and kw in ((), ('keepdim',))

    def _rowwise(self, op, args, kw):
        seqs = [x.seq for x in args if isinstance(x, Rows)]
        size = rt.normalize(rt.length(seqs[0]), self.bounds)
        if any(rt.normalize(rt.length(s), self.bounds) != size for s in seqs[1:]):
            raise Unsupported('rowwise operation has different sequence lengths')
        def scalar_literal(v):
            return isinstance(v, rt.Term) and v.op == 'literal' and type(v.arg) in (int, float)
        if op in ('linear', 'affine'):
            valid = (len(args) == (2 if op == 'linear' else 3) and isinstance(args[0], Rows)
                     and all(isinstance(a, rt.Term) and a.op == 'capture' for a in args[1:]))
        elif op in ('mean', 'sum'):
            valid = self._feature_reduction(args, kw) and isinstance(args[0], Rows)
        elif op in ('sqrt', 'exp', 'relu', 'log', 'neg'):
            valid = len(args) == 1 and not kw
        else:
            valid = (op in ('add', 'sub', 'div', 'mul') and len(args) == 2 and not kw
                     and all(isinstance(a, Rows) or scalar_literal(a) for a in args))
        if op == 'div' and valid and scalar_literal(args[1]) and args[1].arg == 0:
            valid = False
        if not valid:
            raise Unsupported(f'operation does not preserve independent rows: {op}')
        i = self._index_var()
        with self.assuming((rt.succ(i), size)):
            values = tuple(rt.at(a.seq, i, self.bounds) if isinstance(a, Rows) else a for a in args)
            value = rt.prim(op, values, kw)
        result = rt.tabulate(size, i, value)
        if (audit := sequence_certificate.active.get()) is not None:
            # Compare the returned row, at a universally quantified valid index,
            # with the original operation applied to the operand rows.
            if size == rt.lit(0):
                audit.record('equal', rt.empty(), None, result)
            else:
                pos = rt.lit(0) if size == rt.lit(1) else i
                with self.assuming((rt.succ(pos), size)):
                    operands = tuple(rt.at(a.seq, pos, self.bounds) if isinstance(a, Rows) else a for a in args)
                    audit.record('equal', rt.Term(op, operands, kw), None, rt.at(result, pos, self.bounds))
            fixed = tuple(None if isinstance(a, Rows) else a for a in args)
            audit.maps[((op, kw, fixed), tuple(seqs), size)] = None
        return Rows(result)
