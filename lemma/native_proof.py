"""Bend certificates for the supported one-block CUDA grammar at a fixed shape.

The source decoder supplies scalar expressions, every read (including unused
loads), actual pointer offsets and stage arguments. The certificate checks
row-major address formulas, all read bounds, the ordered packed ABI, the
strided loop guard and exact output coverage. A calendar for each interval of
scratch storage records when a stage owns it. Every scratch read resolves to
its expected producer in every interval it can access. The dependency-order
proof uses the uniform barriers matched by the decoder.

For each public output Bend proves that interpreting the flat operand DAG
and the CUDA operand DAG yields equal tensors for arbitrary input values and
any common interpretation of the shape-tagged scalar equations. The claim is
about the decoded program. It trusts CUDA parsing, reduction lifting, IR
serialization and the correspondence of the host ABI and CTA semantics to
the CUDA implementation. It gives no hardware floating-point error bound.
"""
from dataclasses import fields
from math import prod
from pathlib import Path

from . import core, native_match


LIBRARIES = tuple(Path(__file__).with_name('bend') / f'{name}.bend'
                  for name in ('NativeLanes', 'NativeStorage', 'NativeIndex', 'NativeLayout', 'NativeGraph', 'SequenceOrder'))
IMPORTS = ('import ./NativeLanes.bend as L', 'import ./NativeStorage.bend as S',
           'import ./NativeIndex.bend as I', 'import ./NativeLayout.bend as M', 'import ./NativeGraph.bend as G',
           'import ./SequenceOrder.bend as O')


def dependencies():
    return tuple((path.name, path.read_text()) for path in LIBRARIES)


def projections(flat):
    names = {p.name: f'w{i}' for i, p in enumerate(flat.inputs)}
    names.update((d.name, f'd{i}') for i, d in enumerate(flat.defs))
    shapes = {p.name: p.shape for p in (*flat.inputs, *flat.defs)}
    return tuple(native_match._flat_body(d, shapes, names) for d in flat.defs)


class ExpressionEncoder:
    """Encode the expression forest from the source and flat IR in one alphabet."""
    def __init__(self):
        self.atoms = {}
        self.nodes = {}
        self.lines = []

    def encode(self, value):
        if isinstance(value, (core.Expr, core.IExpr)):
            value = (type(value).__name__, *(getattr(value, f.name) for f in fields(value)))
        if isinstance(value, tuple):
            children = tuple(self.encode(v) for v in value)
            if children not in self.nodes:
                expr = 'G.End{}'
                for child in reversed(children):
                    expr = f'G.Args{{{child}, {expr}}}'
                name = f'expr{len(self.nodes)}'
                self.nodes[children] = name + '()'
                self.lines += [f'def {name}() -> G.ScalarCode:', '  ' + expr]
            return self.nodes[children]
        symbol = type(value).__name__, value.hex() if type(value) is float else value
        if symbol not in self.atoms:
            self.atoms[symbol] = len(self.atoms)
            self.lines.append(f'# atom {self.atoms[symbol]} = {symbol!r}')
        return f'G.Atom{{{self.atoms[symbol]}n}}'


def _lanes(lines, sizes, threads):
    for size in sorted(set(sizes)):
        count, tail = divmod(size, threads)
        args = f'{threads}n, {count}n, {tail}n'
        lines += [
            f'def covers{size}() -> {{L.wave({args}, L.rounds({threads}n, {count}n)) == L.sequential({size}n) : L.Stores}}:',
            f'  L.launch_coverage({args}, {size}n, {{==}}, {{==}})',
            f'def guard{size}(+round: Nat, +lane: Nat, +worker: {{Nat.is_lt(lane,{threads}n) == True{{}} : Bool}}) ->',
            f'    {{Nat.is_lt(L.strided({threads}n,lane,round),{size}n) == L.within(round,{count}n,lane,{tail}n) : Bool}}:',
            f'  L.guard(round,{count}n,{threads}n,lane,{tail}n,worker,{{==}})',
        ]


def _read_bound(index, variables):
    """Derive a natural-number bound. Bend checks each arithmetic inference."""
    if isinstance(index, core.IConst):
        x = f'{index.value}n'
        return x, index.value, f'O.refl({x})'
    if isinstance(index, core.IVar):
        name, limit = variables[index.name]
        return name, limit, f'bound{name}'
    a, high, proof = _read_bound(index.a, variables)
    if index.op in ('+', '*'):
        b, limit, other = _read_bound(index.b, variables)
        if index.op == '+':
            op, law, upper = 'add', 'plus', high + limit
        else:
            op, law, upper = 'mul', 'times', high * limit
        return (f'Nat.{op}({a},{b})', upper, f'I.{law}({a},{high}n,{b},{limit}n,{proof},{other})')
    divisor = index.b.value
    if index.op == '//':
        return f'Nat.div({a},{divisor}n)', high // divisor, f'I.divide({a},{high}n,{divisor-1}n,{proof})'
    if index.op == '%' and high < divisor:
        return (f'Nat.mod({a},{divisor}n)', high, f'I.modulo_small({a},{high}n,{divisor-1}n,{proof},{{==}})')
    if index.op == '%':
        return f'Nat.mod({a},{divisor}n)', divisor - 1, f'I.modulo({a},{divisor-1}n)'
    raise ValueError(f'unsupported native subscript {index!r}')


def _accesses(lines, stages):
    known = {}
    for i, stage in enumerate(stages):
        seen = []
        for read in stage.accesses:
            variables = {name: (f'axis{j}', size - 1) for j, (name, size) in enumerate(read.ranges)}
            x, upper, proof = _read_bound(read.index, variables)
            binders = ', '.join(f'+{v}: Nat, +bound{v}: O.Le({v},{n}n)' for v, n in variables.values())
            goal = f'({binders}) -> O.Le({x},{read.size - 1}n)'
            if goal not in known:
                name = f'access{len(known)}'
                known[goal] = name
                lines.extend([f'def {name}{goal}:',
                              f'  O.trans({x},{upper}n,{read.size-1}n,{proof},{{==}})'])
            seen.append(f'{read.buffer} {known[goal]}')
        lines.append(f'# stage {i} reads: ' + ', '.join(seen))


def _as_nat(expr):
    if isinstance(expr, core.IConst):
        return f'{expr.value}n'
    if isinstance(expr, core.IVar):
        return expr.name
    symbol = {'+': 'add', '*': 'mul', '//': 'div', '%': 'mod'}[expr.op]
    return f'Nat.{symbol}({_as_nat(expr.a)},{_as_nat(expr.b)})'


def _coordinates(lines, shapes):
    """Compare actual axis expressions to the row-major ABI at every valid lane."""
    for s, shape in enumerate(sorted(set(shapes))):
        coords = tuple(core.IVar(f'x{axis}') for axis in range(len(shape)))
        binders = ', '.join(f'+{x.name}: Nat' for x in coords)
        axes = 'M.Scalar{}'
        inner = axes
        for width, x in reversed(list(zip(shape, coords, strict=True))):
            inner = axes
            axes = f'M.Axis{{{width}n,{x.name},{axes}}}'
        flat = _as_nat(core.flat_index(coords, shape))
        proof = f'M.packed_ok({inner}, x0)' if coords else '{==}'
        lines += [f'def address{s}({binders}) -> {{{flat} == M.address({axes},0n) : Nat}}:', '  ' + proof]

        largest = prod(shape) - 1
        actual = core.unflat_index(core.IVar('i'), shape)
        first = True
        for axis, (width, expr) in enumerate(zip(shape, actual, strict=True)):
            stride = prod(shape[axis + 1:])
            q = f'Nat.div(i,{stride}n)'
            goal = f'M.coordinate(i,{width}n,{stride}n)'
            if width == 1:
                proof = f'M.unit_axis(i,{stride}n)'
            elif first:
                upper = largest // stride
                bound = f'O.trans({q},{upper}n,{width-1}n,I.divide(i,{largest}n,{stride-1}n,limit),{{==}})'
                proof = f'M.unsplit({q},{width-1}n,{bound})'
                if stride == 1:
                    proof = f'Equal.trans(Nat,i,{q},{goal},Equal.sym(Nat,{q},i,M.div_one(i)),{proof})'
                first = False
            elif stride == 1:
                proof = f'Equal.cong(Nat,Nat,z => Nat.mod(z,{width}n),i,{q},Equal.sym(Nat,{q},i,M.div_one(i)))'
            else:
                proof = '{==}'
            lines += [f'def coordinate{s}axis{axis}(+i: Nat, +limit: O.Le(i,{largest}n)) ->',
                      f'    {{{_as_nat(expr)} == {goal} : Nat}}:', '  ' + proof]


def _storage(lines, flat, groups, offsets, workspace):
    """Prove all scratch allocations are booked for every live epoch."""
    times = {idx: ep for ep, group in enumerate(groups) for idx in group}
    defs = {d.name: i for i, d in enumerate(flat.defs)}
    last = dict(times)
    deps = []
    for i, d in enumerate(flat.defs):
        for label in sorted(set(core.reads_of(d.body)) & defs.keys()):
            j = defs[label]
            deps.append((j, i))
            last[j] = max(last[j], times[i])
    nodes = []
    for i, d in enumerate(flat.defs):
        lines.append(f'def last{i}() -> Nat: {last[i]}n')
        if d.name not in offsets:
            continue
        lo, size = offsets[d.name], prod(d.shape)
        box = times[i], last[i], lo, lo + size
        nodes.append((box, i))
        lines += [
            f'def limit{i}() -> Nat: Nat.add({lo}n, {size}n)',
            f'def fits{i}() -> {{Nat.is_le(limit{i}(), {workspace}n) == True{{}} : Bool}}: {{==}}',
        ]
    for j, i in deps:
        lines.append(f'def live{j}at{i}() -> {{Nat.is_le(epoch{i}(), last{j}()) == True{{}} : Bool}}: {{==}}')
    if not nodes:
        return
    cuts = sorted({n for box, _ in nodes for n in box[2:]})
    calendars = [[] for _ in cuts[:-1]]
    claims = {}
    rank = {address: i for i, address in enumerate(cuts)}
    for (birth, end, lo, hi), i in sorted(nodes):
        claims[i] = []
        lines.append(f'def owner{i}() -> S.Booking: S.Reserved{{epoch{i}(), last{i}(), {i}n}}')
        for region in range(rank[lo], rank[hi]):
            calendar = calendars[region]
            claims[i].append((region, len(calendar)))
            calendar.append(i)
    for r, calendar in enumerate(calendars):
        entries = 'S.Free{}'
        for i in calendar:
            entries = f'S.Book{{{entries}, owner{i}()}}'
        lines.append(f'def leaf{r}() -> S.Atlas: S.Single{{S.Span{{{cuts[r]}n, {cuts[r + 1]}n, {entries}}}}}')

    paths = {}
    def atlas(lo, hi, path):
        if hi - lo == 1:
            paths[lo] = '[' + ','.join(b + '{}' for b in path) + ']'
            return f'leaf{lo}()', '{==}'
        mid = (lo + hi) // 2
        a, pa = atlas(lo, mid, (*path, 'False'))
        b, pb = atlas(mid, hi, (*path, 'True'))
        name = f'atlas{lo}to{hi}'
        lines.append(f'def {name}() -> S.Atlas: S.Adjacent{{{a}, {b}}}')
        lines.append(f'def valid{name}() -> {{S.valid_atlas({name}()) == True{{}} : Bool}}:')
        lines.append(f'  S.join_valid({a}, {b}, {{==}}, {pa}, {pb})')
        return name + '()', f'valid{name}()'

    root, good = atlas(0, len(calendars), ())
    lines.append(f'def memory_ok() -> {{S.valid_atlas({root}) == True{{}} : Bool}}: {good}')
    for r, path in paths.items():
        lines.append(f'def piece{r}() -> S.Region: S.locate({root}, {path})')
    for (_, _, lo, _), i in nodes:
        pieces = 'S.Covered{}'
        for r, position in reversed(claims[i]):
            index = len(calendars[r]) - position - 1
            pieces = f'S.More{{piece{r}(), {index}n, {pieces}}}'
        lines.append(f'def pieces{i}() -> S.Pieces: {pieces}')
        lines.append(f'def occupied{i}() -> {{S.booked(pieces{i}(), owner{i}(), {lo}n, limit{i}()) == True{{}} : Bool}}: {{==}}')
    for j, i in deps:
        name = flat.defs[j].name
        if name in offsets:
            lines.append(f'def read{j}at{i}() -> {{S.resolves(pieces{j}(), owner{j}(), epoch{i}(),'
                         f' {offsets[name]}n, limit{j}()) == True{{}} : Bool}}: {{==}}')



def _abi(lines, name, offsets, sizes):
    """Relate each source pointer to the host's ordered, contiguous tensor ABI."""
    cursor = '0n'
    for i, (start, size) in enumerate(zip(offsets, sizes, strict=True)):
        base = f'{name}base{i}()'
        lines += [f'def {base} -> Nat: {start}n',
                  f'def {name}offset{i}() -> {{{base} == {cursor} : Nat}}: {{==}}']
        cursor = f'Nat.add({size}n,{base})'
    lines.append(f'def {name}size() -> {{{cursor} == {sum(sizes)}n : Nat}}: {{==}}')


def _dataflow(lines, flat, equations, expected, decoded):
    """Reconstruct the read graph independently on each side and prove each output."""
    for i, ((a, b), ref, stage) in enumerate(zip(equations, expected, decoded.stages, strict=True)):
        binding = dict(stage.arguments)
        logical = tuple(dict.fromkeys(core.reads_of(ref)))
        physical = tuple(binding[n] for n in dict.fromkeys(core.reads_of(stage.expression)))
        lhs = rhs = 'G.Operands{}'
        equal = '{==}'
        for x, y in reversed(list(zip(logical, physical, strict=True))):
            left = f'ref{x[1:]}()' if x[0] == 'd' else f'G.Input{{{int(x[1:])}n}}'
            right = f'gpu{y[1:]}()' if y[0] == 'd' else f'G.Input{{{int(y[1:])}n}}'
            value = f'value{x[1:]}()' if x[0] == 'd' else '{==}'
            equal = f'G.operand_eq({left},{right},{lhs},{rhs},{value},{equal})'
            lhs, rhs = f'G.Operand{{{left},{lhs}}}', f'G.Operand{{{right},{rhs}}}'
        lines += [f'def ref{i}() -> G.Graph: G.Compute{{{a},{lhs}}}',
                  f'def gpu{i}() -> G.Graph: G.Compute{{{b},{rhs}}}',
                  f'def value{i}() -> {{ref{i}() == gpu{i}() : G.Graph}}:',
                  f'  G.stage_eq({a},{b},{lhs},{rhs},equation{i}(),{equal})']
    defs = {d.name: i for i, d in enumerate(flat.defs)}
    for output, name in enumerate(flat.outputs):
        i = defs[name]
        args = '~V,~input,~empty,~cons,~apply'
        lines += [f'def output{output}(~V: Data, ~input: Nat -> V, ~empty: V, ~cons: V -> V -> V,',
                  f'            ~apply: G.ScalarCode -> V -> V) ->',
                  f'    {{G.interpret({args},ref{i}()) == G.interpret({args},gpu{i}()) : V}}:',
                  f'  G.observable({args},ref{i}(),gpu{i}(),value{i}())']


def obligations(flat, decoded, groups, threads):
    lines = []
    expected = projections(flat)
    encoder = ExpressionEncoder()
    eqs = []
    def encode(body, shape):
        scalar = core.canon(core.Def('scalar', ('i',), (1,), body)).body
        return encoder.encode((shape, scalar))
    for i, (ref, stage) in enumerate(zip(expected, decoded.stages, strict=True)):
        shape = flat.defs[i].shape
        a, b = encode(ref, shape), encode(stage.expression, shape)
        eqs.append((a, b))
    lines.extend(encoder.lines)
    lines.extend(f'def equation{i}() -> {{{a} == {b} : G.ScalarCode}}: {{==}}'
                 for i, (a, b) in enumerate(eqs))
    _abi(lines, 'input', decoded.inputs, [prod(p.shape) for p in flat.inputs])
    _abi(lines, 'output', decoded.outputs, [prod(flat.shape_of(n)) for n in flat.outputs])
    _coordinates(lines, (p.shape for p in (*flat.inputs, *flat.defs)))
    _accesses(lines, decoded.stages)
    _lanes(lines, (prod(d.shape) for d in flat.defs), threads)
    _storage(lines, flat, groups, decoded.offsets, decoded.workspace)
    _dataflow(lines, flat, eqs, expected, decoded)
    return '\n'.join(lines) + '\n'
