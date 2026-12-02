"""Check each additive row rewrite in the real additive-group model.

The untrusted tactic reassociates, permutes, and cancels signed prefixes. A
Bend rewrite checks every move in the original equation. Each use of a group
law is an ordinary proof argument, since Bend's type checker is affine.
"""
from pathlib import Path

from . import algebra, core, prove
from . import sequence_order
from .source import Unsupported


LIBRARY = Path(__file__).with_name('bend') / 'RowSum.bend'
PRELUDE = LIBRARY.with_name('Prelude.bend')
_GROUP = {
    'assoc': '@x:R -> @y:R -> @v:R -> {add(add(x,y),v) == add(x,add(y,v)) : R}',
    'comm': '@x:R -> @y:R -> {add(x,y) == add(y,x) : R}',
    'unit': '@x:R -> {add(x,z) == x : R}',
    'left_unit': '@x:R -> {add(z,x) == x : R}',
    'inv': '@x:R -> {add(x,neg(x)) == z : R}',
    'left_inv': '@x:R -> {add(neg(x),x) == z : R}',
    'neg_zero': '{neg(z) == z : R}',
    'neg_neg': '@x:R -> {neg(neg(x)) == x : R}',
    'neg_add': '@x:R -> @y:R -> {neg(add(x,y)) == add(neg(x),neg(y)) : R}',
}
ZERO = core.ZERO


class _Equation:
    def __init__(self):
        self.indices = {}
        self.laws = []
        self.rows = {}
        self.intervals = {}

    def index(self, t):
        if t.op == 'literal' and type(t.arg) is int and t.arg >= 0:
            return f'{t.arg}n'
        if t.op == 'succ':
            return f'1n+{self.index(t.args[0])}'
        if t.op == 'nat_add':
            a, b = t.args
            # Recurse on the constant so a successor chain reduces even when
            # the other operand is an arbitrary natural.
            if b.op == 'literal':
                a, b = b, a
            return f'Nat.add({self.index(a)}, {self.index(b)})'
        return f'index({self.indices.setdefault(t, len(self.indices))}n)'

    def prefix(self, src, index):
        if index == '0n':
            return ZERO
        return core.Read(f'P.sum(~R,~add,~z,~(+k => row({src}n,k)),{index})', ())

    def expression(self, t):
        if t.op == 'interval':
            src, empty = t.arg
            if type(src) is not int or src < 0 or type(empty) is not bool:
                raise Unsupported('invalid row interval')
            lo, hi = map(self.index, t.args)
            row = f'~(+k => row({src}n,k))'
            x = core.Read(f'S.interval(~R,~add,~z,{row},{lo},Nat.sub({hi},{lo}))', ())
            self.intervals[x] = src, empty, lo, hi, row
            return x
        if t.op == 'row_sum':
            src, coefficients = t.arg
            if type(src) is not int or src < 0:
                raise Unsupported('invalid row-sum input')
            result = ZERO
            for index, c in zip(t.args, coefficients, strict=True):
                if type(c) is not int or abs(c) > 256:
                    raise Unsupported('row-sum coefficient exceeds the explicit group proof budget')
                val = self.prefix(src, self.index(index))
                for _ in range(abs(c)):
                    term = val if c > 0 else core.Neg(val)
                    result = core.Add(result, term)
            return result
        if t.op == 'input_row':
            i = self.index(t.args[0])
            src = t.arg
            if type(src) is not int or src < 0:
                raise Unsupported('invalid input row')
            x = core.Read(f'row({src}n,{i})', ())
            value = t.args[0]
            successor = f'{value.arg + 1}n' if value.op == 'literal' else '1n+' + i
            self.rows[x] = self.prefix(src, i), self.prefix(src, successor)
            return x
        if t.op in ('sub', 'add') and len(t.args) == 2:
            a, b = map(self.expression, t.args)
            return core.Add(a, b if t.op == 'add' else core.Neg(b))
        raise Unsupported('unsupported expression in row sum proof')

    def render(self, e):
        if e == ZERO:
            return 'z'
        if isinstance(e, core.Read):
            return e.tensor
        if isinstance(e, core.Neg):
            return f'neg({self.render(e.a)})'
        return f'add({self.render(e.a)}, {self.render(e.b)})'

    def parameter(self, kind, ty):
        name = f'{kind}{len(self.laws)}'
        self.laws.append(f'{name}: {ty}')
        return name

    def law(self, kind, *args):
        name = self.parameter(kind, _GROUP[kind])
        params = ','.join(self.render(x) for x in args)
        return f'{name}({params})' if args else name

    def next(self, value, path=()):
        """Return a local equational change with evidence in its forward direction."""
        add, neg = core.Add, core.Neg

        def move(target, kind, *args):
            return path, target, self.law(kind, *args)

        if isinstance(value, core.Read) and value in self.intervals:
            src, empty, lo, hi, row = self.intervals[value]
            if empty:
                h = self.parameter('bound', f'O.Le({hi},{lo})')
                return path, ZERO, f'S.empty_slice(~R,~add,~z,{row},{lo},{hi},{h})'
            h = self.parameter('bound', f'O.Le({lo},{hi})')
            unit, left, inv = (self.parameter(k, _GROUP[k]) for k in ('unit', 'left_unit', 'left_inv'))
            expected = add(neg(self.prefix(src, lo)), self.prefix(src, hi))
            eq = f'S.slice_prefixes(~R,~add,~neg,~z,{row},~associative,{unit},{left},{inv},{lo},{hi},{h})'
            return path, expected, eq
        if isinstance(value, core.Read) and value in self.rows:
            p, q = self.rows[value]
            new = add(neg(p), q)
            a = self.render(p)
            x = self.render(value)
            # q = p + row[i] by the definition of the prefix fold.
            unit, inv = (self.parameter(k, _GROUP[k]) for k in ('left_unit', 'left_inv'))
            undo = f'S.undo(~R,~add,~neg,~z,associative,{unit},{inv},{a},{x})'
            return path, new, f'Equal.sym(R,{self.render(new)},{x},{undo})'
        if isinstance(value, neg):
            a = value.a
            if a == ZERO:
                return move(ZERO, 'neg_zero')
            if isinstance(a, neg):
                return move(a.a, 'neg_neg', a.a)
            if isinstance(a, add):
                return move(add(neg(a.a), neg(a.b)), 'neg_add', a.a, a.b)
            return self.next(a, path + (0,))
        if not isinstance(value, add):
            return None
        a, b = value.a, value.b
        if a == ZERO:
            return move(b, 'left_unit', b)
        if b == ZERO:
            return move(a, 'unit', a)
        if b == neg(a):
            return move(ZERO, 'inv', a)
        if a == neg(b):
            return move(ZERO, 'left_inv', b)
        if isinstance(a, add):
            return move(add(a.a, add(a.b, b)), 'assoc', a.a, a.b, b)
        inner = self.next(a, path + (0,)) or self.next(b, path + (1,))
        if inner:
            return inner
        y = b.a if isinstance(b, add) else b

        def key(term):
            return (self.render(term.a if isinstance(term, neg) else term), isinstance(term, neg))

        if isinstance(b, add) and (y == neg(a) or a == neg(y) or key(a) > key(y)):
            # Expose just this pair. Swap/cancel it before reassociating.
            grouped = add(add(a, y), b.b)
            evidence = self.law('assoc', a, y, b.b)
            first = (path, grouped, f'Equal.sym(R,{self.render(grouped)},{self.render(value)},{evidence})')
            if y == neg(a):
                second = path + (0,), ZERO, self.law('inv', a)
            elif a == neg(y):
                second = path + (0,), ZERO, self.law('left_inv', y)
            else:
                second = path + (0,), add(y, a), self.law('comm', a, y)
            return [first, second]
        if not isinstance(b, add) and key(a) > key(b):
            return move(add(b, a), 'comm', a, b)
        return None

    def proof(self, left, right, number):
        sides = [self.expression(left), self.expression(right)]
        goal = f'{{{self.render(sides[0])} == {self.render(sides[1])} : R}}'
        body = []
        for i in (0, 1):
            while sides[0] != sides[1]:
                change = self.next(sides[i])
                if not change:
                    break
                for path, dest, forward in change if isinstance(change, list) else [change]:
                    before = sides[i]
                    placeholder = algebra._context(before, path, '_', self.render)
                    sides[i] = algebra._context(before, path, dest, None)
                    original = before
                    for child in path:
                        original = original.b if child else original.a
                    back = f'Equal.sym(R,{self.render(original)},{self.render(dest)},{forward})'
                    goal_parts = [self.render(v) for v in sides]
                    goal_parts[i] = placeholder
                    body.append(f'  %{back} : {{{goal_parts[0]} == {goal_parts[1]} : R}}')
        if sides[0] != sides[1]:
            raise Unsupported('row prefix coefficients or input identities differ')
        params = ['~R: Data', '~add: R -> R -> R', '~neg: R -> R', '~z: R',
                  '~row: Nat -> Nat -> R', '~index: Nat -> Nat', '~associative: ' + _GROUP['assoc'], *self.laws]
        return [f'def equality{number}({", ".join(params)}) -> {goal}:', *body, '  {==}', '']


def certificate(steps):
    lines = ['import Base', 'import ./RowSum.bend as S', 'import ./Prelude.bend as P',
             'import ./SequenceOrder.bend as O', '']
    for i, (left, right) in enumerate(steps):
        lines.extend(_Equation().proof(left, right, i))
    return '\n'.join(lines)


def check_steps(steps, timeout):
    try:
        text = certificate(steps)
    except (ValueError, RecursionError) as e:
        return False, str(e)
    return prove.check_generated('RowSums.bend', text,
                                 tuple((p.name, p.read_text()) for p in (LIBRARY, PRELUDE, sequence_order.LIBRARY)),
                                 prove.bend_binary(), timeout)
