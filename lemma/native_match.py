"""Validate the one-block CUDA schedule and recover its scalar output equations.

The kernel ABI gives inputs and outputs disjoint storage. A barrier separates
each pair of epochs; within an epoch no stage may read a value another stage
produces, or overwrite storage for a still-live value.
"""
from __future__ import annotations

import math
import re

from . import core, cuda

# Leave room for the final increment of a block-strided int induction variable.
_MAX_SIZE = (1 << 31) - 1 - 1024


def _need(condition, reason):
    if not condition:
        raise cuda.Reject(reason)


def _size(shape):
    _need(type(shape) is tuple and all(type(n) is int and n > 0 for n in shape), 'invalid native tensor shape')
    n = math.prod(shape)
    _need(n <= _MAX_SIZE, 'native shape exceeds int indexing')
    return n


def _index_hi(index, ranges):
    if type(index) is core.IVar:
        return ranges[index.name] - 1
    if type(index) is core.IConst:
        _need(type(index.value) is int and 0 <= index.value <= _MAX_SIZE, 'invalid natural index constant')
        return index.value
    _need(type(index) is core.IBin, 'native subscripts require bounded integer arithmetic')
    a, b = _index_hi(index.a, ranges), _index_hi(index.b, ranges)
    if index.op in ('//', '%'):
        _need(type(index.b) is core.IConst and b > 0, 'index division requires a positive literal')
        return a // b if index.op == '//' else min(a, b - 1)
    _need(index.op in ('+', '*'), 'unsupported index operation')
    hi = a + b if index.op == '+' else a * b
    _need(hi <= _MAX_SIZE, 'index may overflow')
    return hi


def _check_expr(e, ranges, shapes):
    if type(e) is core.Read:
        shape = shapes[e.tensor]
        _need(len(e.idx) == len(shape), 'read rank differs from buffer')
        for index, n in zip(e.idx, shape, strict=True):
            _need(_index_hi(index, ranges) < n, 'native read can escape its axis')
    elif type(e) is core.Const:
        _need(type(e.value) in (float, int) and math.isfinite(e.value), 'nonfinite or unrepresentable literal')
    elif type(e) in (core.Sum, core.Max):
        _need(type(e.size) is int and 0 < e.size <= _MAX_SIZE and e.var not in ranges, 'invalid reduction')
        _check_expr(e.init, ranges, shapes)
        _check_expr(e.body, {**ranges, e.var: e.size}, shapes)
    elif type(e) is core.Select:
        _index_hi(e.i, ranges)
        _index_hi(e.j, ranges)
        _check_expr(e.a, ranges, shapes)
        _check_expr(e.b, ranges, shapes)
    elif type(e) in (core.Add, core.Mul):
        _check_expr(e.a, ranges, shapes)
        _check_expr(e.b, ranges, shapes)
    elif type(e) is core.Neg or type(e) is core.Fn and e.name in core.FNS:
        _check_expr(e.a, ranges, shapes)
    else:
        raise cuda.Reject('unsupported native scalar operation')


def _schedule(program, offsets, workspace, groups):
    _need(type(workspace) is int and 1 <= workspace <= _MAX_SIZE, 'invalid scratch size')
    sizes, shapes = {}, {}
    for arg in program.inputs:
        _need(arg.name not in shapes and arg.kind == 'real', 'native inputs must be unique real buffers')
        sizes[arg.name] = _size(arg.shape)
        shapes[arg.name] = arg.shape
    _need(sum(sizes.values()) <= _MAX_SIZE, 'packed inputs exceed int indexing')
    times = {}
    groups = tuple((i,) for i in range(len(program.defs))) if groups is None else tuple(map(tuple, groups))
    for epoch, group in enumerate(groups):
        _need(len(group) > 0, 'empty schedule epoch')
        for i in group:
            _need(type(i) is int and 0 <= i < len(program.defs) and i not in times, 'invalid or repeated stage')
            times[i] = epoch
    _need(len(times) == len(program.defs), 'schedule omits stages')
    endpoints = set(program.outputs)
    _need(endpoints and len(endpoints) == len(program.outputs), 'invalid output interface')
    birth, end = {}, {}
    for i, d in enumerate(program.defs):
        _need(d.name not in shapes, 'redefined native buffer')
        _need(len(d.vars) == len(d.shape) and len(set(d.vars)) == len(d.vars), 'invalid tensor binder')
        _check_expr(d.body, dict(zip(d.vars, d.shape, strict=True)), shapes)
        for name in core.reads_of(d.body):
            if name in birth:
                _need(birth[name] < times[i], 'missing barrier between producer and consumer')
                end[name] = max(end[name], times[i])
        birth[d.name] = end[d.name] = times[i]
        sizes[d.name] = _size(d.shape)
        shapes[d.name] = d.shape
    _need(endpoints <= birth.keys() and set(offsets) == birth.keys() - endpoints, 'invalid scratch/output partition')
    _need(sum(sizes[name] for name in endpoints) <= _MAX_SIZE, 'packed outputs exceed int indexing')
    intervals = []
    for name, lo in offsets.items():
        _need(type(lo) is int and 0 <= lo and lo + sizes[name] <= workspace, 'scratch allocation is out of bounds')
        intervals.append((birth[name], end[name], lo, lo + sizes[name]))
    live = []
    for start, finish, lo, hi in sorted(intervals):
        live = [buffer for buffer in live if buffer[0] >= start]
        _need(all(hi <= left or right <= lo for _, left, right in live), 'overlapping live scratch allocations')
        live.append((finish, lo, hi))
    return groups


def validate(program, offsets, workspace, groups=None):
    """Check all reads and the memory schedule, independently of the allocator."""
    try:
        _schedule(program, offsets, workspace, groups)
        return True
    except (cuda.Reject, KeyError, TypeError, ValueError, OverflowError):
        return False


_DOUBLE = re.compile(r'(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+')


def _tokens(source):
    """Use CUDA's token boundaries; native kernels use unsuffixed FP64 literals."""
    tokens = []
    pos = 0
    while pos < len(source):
        if source.startswith('"C"', pos):
            tokens.append(('string', '"C"'))
            pos += 3
            continue
        m = _DOUBLE.match(source, pos)
        if m is None:
            m = cuda._TOKEN.match(source, pos)
            _need(m is not None, 'invalid native CUDA token')
            kind = m.lastgroup
            _need(kind != 'float', 'FP32 literal in FP64 kernel')
        else:
            kind = 'float'
            _need(math.isfinite(float(m[0])), 'nonfinite native CUDA literal')
        pos = m.end()
        if kind in ('float', 'int'):
            _need(pos == len(source) or not (source[pos].isalnum() or source[pos] in '._'), 'invalid native number')
        if kind == 'int':
            _need(int(m[0]) <= _MAX_SIZE, 'native integer does not fit')
        if kind != 'ws':
            tokens.append((kind, m[0]))
    return tokens


class _Parser(cuda._Parser):
    def expect(self, text):
        for _, tok in _tokens(text):
            self.take(tok)

    def atom(self):
        if self.kind() == 'float':
            return ('float', float(self.take()))
        call = self.kind() == 'id' and self.peek(1) == '('
        tree = super().atom()
        if call:
            # The existing scalar lifter names operations after its FP32 CUDA
            # grammar. Map only these exact FP64 operations into that algebra.
            names = {'exp': 'expf', 'sqrt': 'sqrtf', 'log': 'logf', 'lemma_max': 'fmaxf'}
            _need(tree[1] in names, 'unrecognized native function')
            return ('call', names[tree[1]], tree[2])
        return tree

    def unary(self):
        if self.peek() == '-':
            self.take('-')
            if self.kind() == 'float':
                return ('float', -float(self.take()))
            return ('neg', self.unary())
        return self.atom()

    def stmt(self):
        if self.peek() == 'double':
            self.take('double')
            name = self.take_kind('id')
            self.take('=')
            e = self.expr()
            self.take(';')
            return ('decl', 'float', name, e)
        _need(self.peek() != 'float', 'unexpected precision change')
        return super().stmt()


class _Lifter(cuda._Lifter):
    """Lift only updates with the same FP64 operation order as one core fold."""
    def fx(self, e):
        if e[0] == '/':
            _need(e[1] == ('float', 1.0), 'native division must implement reciprocal')
        if e[0] == 'call' and e[1] == 'fmaxf':
            args = e[2]
            _need(len(args) == 2 and args[1] == ('float', 0.0) and math.copysign(1, args[1][1]) > 0,
                  'native relu requires positive zero')
        if e[0] == '?' and e[1][0] == '>':
            _need(e[3] == ('float', 0.0) and math.copysign(1, e[3][1]) > 0, 'native step requires positive zero')
        return super().fx(e)

    def run(self, stmts, loop=None, local=None):
        for st in stmts:
            if st[0] == 'for':
                body = st[3]
                targets = cuda._assigned(body) - cuda._declared(body)
                _need(body and len(targets) == 1 and body[-1][0] == 'assign' and body[-1][1] in targets and
                      not (targets & cuda._assigned(body[:-1])), 'expected exactly one final reduction update')
        return super().run(stmts, loop, local)


def _flat_body(d, shapes, names):
    # Express the specification at the same arbitrary flat lane i used by
    # the disassembled element function. Flatten logical reads before replacing
    # the definition's coordinates. The two sides can now use different locals.
    d = core.canon(d)  # Keep generated lane i free under every reduction binder.

    def flatten(r):
        return core.Read(names[r.tensor], (core.flat_index(r.idx, shapes[r.tensor]),))

    body = core.map_reads(d.body, flatten, flatten)
    coordinates = core.unflat_index(core.IVar('i'), d.shape)
    return core.subst(body, dict(zip(d.vars, coordinates, strict=True)))


def _equation(body):
    # Canonicalize loop binders, preserving FP64 literals (including -0.0).
    # repr also distinguishes signed zeros which ordinary dataclass == conflates.
    return repr(core.canon(core.Def('scalar', ('i',), (1,), body)).body)


def _check_stage(parser, index, d, shapes, names):
    read = [names[n] for n in dict.fromkeys(core.reads_of(d.body))]
    parser.expect(f'__device__ double stage{index}(int i')
    for n in read:
        parser.expect(f', const double* {n}')
    parser.expect(') {')
    statements = []
    while parser.peek() != 'return':
        statements.append(parser.stmt())
    parser.take('return')
    result = parser.expr()
    parser.expect('; }')
    available = {names[n]: shapes[n] for n in dict.fromkeys(core.reads_of(d.body))}
    lifter = _Lifter(d.name, available, dict.fromkeys(read, 'real'), _size(d.shape), {})
    lifter.run(statements, None, {'i'})
    actual = lifter.fx(result)
    _need(_equation(actual) == _equation(_flat_body(d, shapes, names)),
          f'stage {index} computes a different scalar equation')
    return read


def check_source(program, source, offsets, workspace, groups=None):
    """Raise Reject unless the supplied bytes realize the requested equations and schedule.

    NVRTC receives the same checked string, unchanged, in native_loop.Native.
    The host must provide one block and disjoint, correctly sized ABI buffers.
    """
    groups = _schedule(program, offsets, workspace, groups)
    parser = _Parser(_tokens(cuda._strip(source)))
    parser.expect('__device__ double lemma_max(double a, double b) { '
                  'return isnan(a) || isnan(b) ? a + b : fmax(a, b); }')
    names = {p.name: f'w{i}' for i, p in enumerate(program.inputs)}
    names.update((d.name, f'd{i}') for i, d in enumerate(program.defs))
    shapes = {p.name: p.shape for p in (*program.inputs, *program.defs)}
    params = [_check_stage(parser, i, d, shapes, names) for i, d in enumerate(program.defs)]

    parser.expect('extern "C" __global__ void lemma_loop(double* out, const double* inputs) {')
    parser.expect(f'__shared__ double scratch[{workspace}];')
    position = 0
    for p in program.inputs:
        parser.expect(f'const double* {names[p.name]} = inputs + {position};')
        position += _size(p.shape)
    output_positions = {}
    position = 0
    for name in program.outputs:
        output_positions[name] = position
        position += _size(shapes[name])
    for d in program.defs:
        parser.expect(f'double* {names[d.name]} =')
        if d.name in output_positions:
            parser.expect(f'out + {output_positions[d.name]};')
        else:
            parser.expect(f'scratch + {offsets[d.name]};')
    for group in groups:
        for i in group:
            size = _size(program.defs[i].shape)
            parser.expect(f'for (int i = threadIdx.x; i < {size}; i += blockDim.x) {{')
            parser.expect(f'd{i}[i] = stage{i}(i')
            for n in params[i]:
                parser.expect(f', {n}')
            parser.expect('); }')
        parser.expect('__syncthreads();')
    parser.expect('}')
    _need(parser.peek() is None, 'unexpected additional native code')


def verify_source(program, source, offsets, workspace, groups=None):
    """Certify the actual CUDA bytes; any other source is ineligible for execution."""
    try:
        check_source(program, source, offsets, workspace, groups)
        return True
    except (cuda.Reject, KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError):
        return False
