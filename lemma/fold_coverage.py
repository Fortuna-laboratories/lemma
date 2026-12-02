"""Generate state-parametric Bend proofs for the ranges traversed by a product.

A short case records the indices actually sent to the symbolic executor. For
the remaining lengths the schedule peels a constant number of iterations and
then takes synchronized steps. Bend checks that each traversal computes the
entire range fold for arbitrary state and a body that can observe its index.
"""
from dataclasses import dataclass
from pathlib import Path

from . import control
from .source import Unsupported


LIBRARY = Path(__file__).with_name('bend') / 'Fold.bend'


@dataclass(frozen=True)
class Boundary:
    length: int
    start: int
    stop: int
    visited: tuple[int, ...]


@dataclass(frozen=True)
class Range:
    start: int
    offset: int
    peel: int
    boundary: tuple[Boundary, ...]
    endpoints: tuple[str, str] | None = None


@dataclass(frozen=True)
class Alignment:
    threshold: int
    extra_steps: int
    left: Range
    right: Range


def source_endpoints(side):
    """Reflect literal/shape arithmetic directly from the original range.

    Straight-line bindings can name the length or an endpoint. A bound that
    depends on a different operation is handled by the symbolic executor.
    """
    input_name = side.program.functions[0].params[0]
    length = control.Expr('index', (control.Expr('shape', (control.Expr('local', arg=input_name),)),
                                     control.Expr('literal', arg=1)))
    input_tensor = object()
    locals_ = {input_name: input_tensor}

    def term(e):
        if e.op == 'local':
            v = locals_.get(e.arg)
            return None if v is input_tensor else v
        if e == length and type(e.args[1].arg) is int and locals_.get(input_name) is input_tensor:
            return 'F.Length{}', True
        if e.op == 'literal' and type(e.arg) is int:
            return f'F.Literal{{F.Diff{{{max(0,e.arg)}n,{max(0,-e.arg)}n}}}}', False
        if e.op == 'neg' and len(e.args) == 1:
            e = control.Expr('sub', (control.Expr('literal', arg=0), e.args[0]))
        if e.op not in ('add', 'sub') or len(e.args) != 2 or e.arg is not None:
            return None
        a, b = map(term, e.args)
        if a is None or b is None:
            return None
        if e.op == 'sub':
            node = f'F.Minus{{{a[0]},{b[0]}}}'
        else:
            flag = 'True{}' if a[1] else 'False{}'
            node = f'F.Plus{{{a[0]},{b[0]},{flag}}}'
        return node, a[1] or b[1]

    def forget(stmt):
        if isinstance(stmt, control.Bind):
            targets = [stmt.target]
            while targets:
                target = targets.pop()
                if isinstance(target, str):
                    locals_.pop(target, None)
                else:
                    targets.extend(target)
        elif isinstance(stmt, control.If):
            for child in (*stmt.body, *stmt.otherwise):
                forget(child)

    for stmt in side.pre:
        if isinstance(stmt, control.Bind) and isinstance(stmt.target, str):
            locals_[stmt.target] = term(stmt.value)
        else:
            forget(stmt)
    args = side.loop.iterable.args
    first = control.Expr('literal', arg=0) if len(args) == 1 else args[0]
    ends = [term(e) for e in (first, args[-1])]
    if all(v is not None for v in ends):
        return tuple(v[0] for v in ends)
    return None


def _cases(name, inputs, result, threshold, small, steady):
    # Avoid a redundant match for the frequent unpeeled, zero-threshold case.
    head = f'def {name}({inputs}) -> {result}:'
    if not threshold:
        return [head, '  ' + steady.replace('rest', 'n'), '']
    return [head, '  match n:',
            *(f'    case {i}n: {rhs}' for i, rhs in enumerate(small)),
            f'    case {threshold}n+rest: {steady}', '']


def generate(alignment):
    limit, extra = alignment.threshold, alignment.extra_steps
    if type(limit) is not int or type(extra) is not int or min(limit, extra) < 0:
        raise Unsupported('invalid length partition')
    result = []
    binders = '~S: Data, ~body: @+i: Nat -> S -> S, +n: Nat, +s: S'
    for label, side in [('A', alignment.left), ('B', alignment.right)]:
        if tuple(b.length for b in side.boundary) != tuple(range(limit)):
            raise Unsupported('every short input length needs its own range proof')
        if min(side.start, side.peel) < 0:
            raise Unsupported('negative start or peel in a natural range proof')
        original, aligned, short_proofs = [], [], []
        for b in side.boundary:
            if b.start < 0 or any(i < 0 for i in b.visited):
                raise Unsupported('negative iteration index in range certificate')
            # Only the stop is clipped here. A negative signed stop has no
            # visits from a nonnegative start, exactly as with Python range.
            count = f'F.drop({b.start}n, {max(0, b.stop)}n)'
            original.append(f'F.run(~S, ~body, {count}, {b.start}n, s)')
            state = 's'
            for i in b.visited:
                state = f'body({i}n, {state})'
            aligned.append(state)
            short_proofs.append('{==}')
        size = f'Nat.add({limit}n, rest)'
        steps = f'Nat.add({extra}n, rest)'
        trips = f'F.trips({side.start}n, {max(0, side.offset)}n, {max(0, -side.offset)}n, {size})'
        peel = f'F.run(~S, ~body, {side.peel}n, {side.start}n, s)'
        run = f'F.run(~S, ~body, {trips}, {side.start}n, s)'
        schedule = f'F.run(~S, ~body, {steps}, {side.start + side.peel}n, {peel})'
        if side.endpoints is None:
            result.extend(_cases(f'range{label}', binders, 'S', limit, original, run))
        else:
            lo, hi = side.endpoints
            result += [f'def start{label}() -> F.Endpoint:', f'  {lo}', '',
                       f'def stop{label}() -> F.Endpoint:', f'  {hi}', '',
                       f'def range{label}({binders}) -> S:',
                       f'  F.run(~S, ~body, F.range_count(start{label}(),stop{label}(),n),',
                       f'        F.clipped(F.endpoint(start{label}(),n)),s)', '']
        result.extend(_cases(f'schedule{label}', binders, 'S', limit, aligned, schedule))
        equality = f'{{range{label}(~S, ~body, n, s) == schedule{label}(~S, ~body, n, s) : S}}'
        proof = f'F.split(~S, ~body, {side.peel}n, {steps}, {side.start}n, s)'
        result.extend(_cases(f'covers{label}', binders, equality, limit, short_proofs, proof))
    return result
