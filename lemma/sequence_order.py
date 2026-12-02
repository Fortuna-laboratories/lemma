"""Generate Bend proofs for the inequalities used by sequence rewrites.

Python finds a path of difference constraints. Each edge in the resulting
proof comes from an actual side condition or a natural number's lower bound.
Bend checks its endpoints against the original index expressions.
"""
from pathlib import Path

from . import prove
from .source import Unsupported


LIBRARY = Path(__file__).with_name('bend') / 'SequenceOrder.bend'


def _literal(t):
    return t.arg if t.op == 'literal' and type(t.arg) is int else None


class _Indices:
    def __init__(self):
        self.params = {}
        self.nodes = {}
        self.defs = []

    def term(self, t):
        if t in self.nodes:
            return self.nodes[t]
        literal = _literal(t)
        if literal is not None and literal >= 0:
            expr, coord = f'O.Number{{{literal}n}}', (None, literal)
        elif t.op == 'succ':
            name, (base, offset) = self.term(t.args[0])
            expr, coord = f'O.PlusLeft{{1n, {name}}}', (base, offset + 1)
        elif t.op == 'nat_add' and any(_literal(a) is not None for a in t.args):
            a, b = t.args
            if _literal(a) is not None:
                k = _literal(a)
                name, (base, offset) = self.term(b)
                expr = f'O.PlusLeft{{{k}n, {name}}}'
            else:
                k = _literal(b)
                name, (base, offset) = self.term(a)
                expr = f'O.PlusRight{{{name}, {k}n}}'
            if k < 0:
                raise Unsupported('negative displacement in natural order proof')
            coord = base, offset + k
        elif t.op in ('var', 'bound', 'length', 'nat_add'):
            base = self.params.setdefault(t, len(self.params))
            expr, coord = f'O.Param{{{base}n}}', (base, 0)
        else:
            raise Unsupported('non-natural expression in sequence order proof')
        name = f'i{len(self.nodes)}()'
        self.defs.append(f'def {name} -> O.Index:\n  {expr}')
        self.nodes[t] = name, coord
        return name, coord


def _path(start, target, limits):
    edges = [(l, r, i) for i, (l, r) in enumerate(limits)]
    nodes = {start[0], target[0]}
    for (a, _), (b, _), _ in edges:
        nodes.update((a, b))
    edges.extend((((None, 0), (i, 0), None) for i in nodes if i is not None))
    nodes.add(None)
    distance, paths = {start[0]: 0}, {start[0]: ()}
    for _ in range(len(nodes) - 1):
        changed = False
        for edge in edges:
            (a, i), (b, j), _ = edge
            if a in distance and (b not in distance or distance[a] + j - i < distance[b]):
                distance[b] = distance[a] + j - i
                paths[b] = (*paths[a], edge)
                changed = True
        if not changed:
            break
    if target[0] not in paths or distance[target[0]] > target[1] - start[1]:
        raise Unsupported('no proof of the sequence index bound')
    return paths[target[0]]


def _coordinate(base, offset):
    if base is None:
        return f'{offset}n'
    value = f'env({base}n)'
    return f'Nat.add({offset}n, {value})' if offset else value


def _sequence_rules(ix, rules, proved):
    bodies = {}
    lines = []

    def row_fn(body):
        symbol = bodies.setdefault(body, len(bodies))
        return f'~(+i => rows({symbol}n, i))'

    def val(t):
        name, _ = ix.term(t)
        return f'O.value(~env, {name})'

    for i, (rule, n, before, k, m, after, claim) in enumerate(rules):
        env = ['~R: Data', '~rows: Nat -> @+i: Nat -> R', '~env: Nat -> Nat']
        f = row_fn(before)
        size = val(n)
        at = val(k)
        xs = f'S.tabulate(~R, {f}, {size}, 0n)'
        if claim is not None:
            number, h = proved[claim]
            env.extend(h)
            args = ''.join(f', h{j}' for j in range(len(h)))
            bound = f'bound{number}(~env{args})'
        if rule == 'read':
            result = f'Some{{rows({bodies[before]}n, {at})}}'
            ty = f'{{S.read(~R, {at}, {xs}) == {result} : Maybe<&2,R>}}'
            proof = [f'S.read_inside(~R, {f}, {at}, {size}, O.strict({at}, {size}, {bound}))']
        else:
            ys = f'S.tabulate(~R, {row_fn(after)}, {val(m)}, 0n)'
            if rule == 'extend':
                append = f'List.append(&2, R, {xs}, [rows({bodies[before]}n, {at})])'
                ty = f'{{{append} == {ys} : List<&2,R>}}'
                proof = [f'S.extend(~R, {f}, {size})']
            elif rule in ('take_left', 'take_right'):
                target = at if rule == 'take_left' else size
                lemma = 'min_left' if rule == 'take_left' else 'min_right'
                minimum = f'Nat.min({at}, {size})'
                middle = f'S.tabulate(~R, {f}, {minimum}, 0n)'
                prefix = f'S.take(~R, {at}, {xs})'
                ty = f'{{{prefix} == {ys} : List<&2,R>}}'
                proof = [f'p = S.take_tabulate(~R, {f}, {at}, {size}, 0n)',
                         f'q = Equal.cong(Nat, List<&2,R>, t => S.tabulate(~R, {f}, t, 0n),'
                         f' {minimum}, {target}, O.{lemma}({at}, {size}, {bound}))',
                         f'Equal.trans(List<&2,R>, {prefix}, {middle}, {ys}, p, q)']
            else:
                raise Unsupported('unknown finite sequence rule')
        lines += [f'def {rule}{i}({", ".join(env)}) -> {ty}:', *('  ' + line for line in proof)]
    return lines


def _map_rules(ix, maps):
    lines = []
    for i, (op, seqs, size) in enumerate(maps):
        n = f'O.value(~env, {ix.term(size)[0]})'
        if len(seqs) == 1:
            params = '~op: R -> R, ~f: @+i: Nat -> R'
            actual = f'S.pointwise(~R, ~R, ~op, S.tabulate(~R, ~f, {n}, 0n))'
            expected = f'S.tabulate(~R, ~(+i => op(f(i))), {n}, 0n)'
            lemma = f'S.map_tabulate(~R, ~R, ~op, ~f, {n}, 0n)'
        elif len(seqs) == 2:
            params = '~op: R -> R -> R, ~f: @+i: Nat -> R, ~g: @+i: Nat -> R'
            actual = f'S.pointwise2(~R, ~R, ~R, ~op, S.tabulate(~R, ~f, {n}, 0n), S.tabulate(~R, ~g, {n}, 0n))'
            expected = f'S.tabulate(~R, ~(+i => op(f(i), g(i))), {n}, 0n)'
            lemma = f'S.map2_tabulate(~R, ~R, ~R, ~op, ~f, ~g, {n}, 0n)'
        else:
            raise Unsupported('expected a unary or binary rowwise operation')
        lines += [f'# Rowwise operation {op[0]}',
                  f'def row_map{i}(~R: Data, {params}, ~env: Nat -> Nat) ->',
                  f'    {{{actual} == {expected} : List<&2,R>}}:', f'  {lemma}']
    return lines


def _list_rules(ix, rules, proved):
    lines = []
    for i, (rule, k, n, claim) in enumerate(rules):
        size = f'O.value(~env, {ix.term(n)[0]})'
        pos = f'O.value(~env, {ix.term(k)[0]})'
        length = 'List.length(&2, R, xs)'
        number, hypotheses = proved[claim]
        args = ''.join(f', h{j}' for j in range(len(hypotheses)))
        h = f'bound{number}(~env{args})'
        env = ['~R: Data', '~env: Nat -> Nat', '+xs: List<&2,R>', '+ys: List<&2,R>',
               f'shape: {{{size} == {length} : Nat}}', *hypotheses]
        if rule == 'read_one':
            env = ['~R: Data', '~env: Nat -> Nat', '+x: R', *hypotheses]
            ty = f'{{S.read(~R, {pos}, [x]) == Some{{x}} : Maybe<&2,R>}}'
            proof = f'L.read_one(~R, {pos}, x, {h})'
        elif rule == 'take_all':
            ty = f'{{S.take(~R, {pos}, xs) == xs : List<&2,R>}}'
            bound = f'O.transport({size}, {pos}, {length}, {pos}, shape, {{==}}, {h})'
            proof = f'L.take_all(~R, {pos}, xs, {bound})'
        elif rule in ('take_left', 'read_left'):
            op, result, limit = ('read', 'Maybe<&2,R>', f'1n+{pos}') if rule == 'read_left' else (
                'take', 'List<&2,R>', pos)
            ty = f'{{S.{op}(~R, {pos}, List.append(&2, R, xs, ys)) == S.{op}(~R, {pos}, xs) : {result}}}'
            bound = f'O.transport({limit}, {size}, {limit}, {length}, {{==}}, shape, {h})'
            proof = f'L.{rule}(~R, {pos}, xs, ys, {bound})'
        else:
            raise Unsupported('unknown list prefix rule')
        lines += [f'def list_{rule}{i}({", ".join(env)}) -> {ty}:', '  ' + proof]
    return lines


def certificate(claims, sequence_rules=(), maps=(), list_rules=()):
    ix = _Indices()
    defs = []
    proved = {}
    for i, (left, right, bounds) in enumerate(claims):
        lhs, start = ix.term(left)
        rhs, end = ix.term(right)
        limits = [(ix.term(a), ix.term(b)) for a, b in bounds]
        path = _path(start, end, [(a[1], b[1]) for a, b in limits])
        params = ['~env: Nat -> Nat']
        for j, ((a, _), (b, _)) in enumerate(limits):
            params.append(f'+h{j}: O.Le(O.value(~env, {a}), O.value(~env, {b}))')
        proved[(left, right, bounds)] = i, params[1:]
        defs.append(f'def bound{i}({", ".join(params)}) -> O.Le(O.value(~env, {lhs}), O.value(~env, {rhs})):')
        base, left_shift, right_shift = start[0], 0, 0
        defs.append(f'  p0 = O.refl({_coordinate(base, 0)})')
        previous = 'p0'
        for step, ((a, l), (b, r), j) in enumerate(path, 1):
            common = max(l, right_shift)
            left_shift += common - right_shift
            right_shift = r + common - l
            if j is None:
                edge = f'O.zero_le({_coordinate(b, 0)})'
            else:
                (ai, _), (bi, _) = limits[j]
                edge = f'O.canonical_le(~env, {ai}, {bi}, h{j})'
            left_arg = _coordinate(base, left_shift)
            mid_arg = _coordinate(a, common)
            right_arg = _coordinate(b, right_shift)
            defs.append(f'  p{step} = O.trans({left_arg}, {mid_arg}, {right_arg}, {previous}, {edge})')
            previous = f'p{step}'
        slack = end[1] - start[1] - right_shift + left_shift
        if slack:
            a, b = _coordinate(base, left_shift), _coordinate(end[0], right_shift)
            defs.append(f'  widened = O.weaken_by({slack}n, {a}, {b}, {previous})')
            previous = 'widened'
        defs.append(f'  O.from_canonical(~env, {lhs}, {rhs}, {previous})')
    rules = _sequence_rules(ix, sequence_rules, proved)
    rules.extend(_map_rules(ix, maps))
    rules.extend(_list_rules(ix, list_rules, proved))
    imports = ['import Base', 'import ./SequenceOrder.bend as O']
    if rules:
        imports.append('import ./Sequence.bend as S')
    if list_rules:
        imports.append('import ./SequenceLists.bend as L')
    return '\n'.join([*imports, '', *ix.defs, *defs, *rules, ''])


def check(claims, timeout):
    return prove.check_generated('Bounds.bend', certificate(claims), ((LIBRARY.name, LIBRARY.read_text()),),
                                 prove.bend_binary(), timeout)
