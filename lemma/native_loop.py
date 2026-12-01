"""One-block CUDA lowering for small, shape-specialized structured programs.

The trace executes the admitted graph and records the actual tensor equations.
Each CUDA stage computes one equation. A group can run between two barriers
only when none of its members needs another member's result or storage.
"""
from __future__ import annotations

from dataclasses import replace
from math import prod

import numpy as np

from . import control, core, cuda
from .tensor import Tensor, Value


class _OutsideDomain(cuda.Reject):
    """The structured interpreter handles this size or type."""


def _clone(tensor):
    return Tensor(Value(tensor.shape, tensor.kind, tensor._v.data), tensor.axes)


def _specialize(program, graph, bound, captures):
    from .compiler import Compiled

    canonical = control.lower(program)
    if (canonical.arity != graph.arity or len(canonical.code) != len(graph.code)
            or any(a.label() != b.label() or a.edges != b.edges
                   for a, b in zip(canonical.code, graph.code))):
        raise cuda.Reject('expected the lowered graph of the admitted program')
    params = program.functions[0].params
    name = params[0]
    x = bound[name]
    if type(x) is not Tensor or x.kind != 'real' or x.ndim != 3:
        raise _OutsideDomain('expected a real batch of sequences')
    if not 0 < x.shape[1] <= 32 or x._v.data.size > 16384:
        raise _OutsideDomain('outside the small single-block lowering domain')
    if any(t.kind != 'real' or t._v.data.size > 65536 for t in captures.values()):
        raise _OutsideDomain('unsupported capture for the small single-block lowering')
    # A separate leaf per binding keeps this shape specialization usable after
    # assign(), on fresh inputs, and when aliases change between calls.
    x = _clone(x)
    cells = {key: _clone(value) for key, value in captures.items()}
    keys = {id(v): k for k, v in cells.items()}

    def evaluate(x):
        return control.run(graph, (x, *(None for _ in params[1:])), cells)

    _, kernel = Compiled(evaluate, loops=False)._trace((x,), {}, {'x': x}, list(cells.items()))
    if type(kernel.ret) is not int or not kernel.ret:
        raise _OutsideDomain('expected a nonempty tuple of outputs')
    flat = kernel.spec
    if len(flat.defs) > 2048:
        raise _OutsideDomain('specialization is too large for a fused kernel')
    bindings = []
    for kind, value in kernel.sources:
        if kind == 'arg':
            bindings.append(('arg', name))
        elif kind == 'cell':
            bindings.append(('cell', keys[id(value)]))
        else:
            bindings.append(('const', value))
    return flat, tuple(bindings)


def independent_groups(program):
    """Schedule each definition at its earliest available dependency level."""
    levels, groups = {}, []
    for idx, d in enumerate(program.defs):
        level = 1 + max((levels.get(n, -1) for n in core.reads_of(d.body)), default=-1)
        if level == len(groups):
            groups.append([])
        groups[level].append(idx)
        levels[d.name] = level
    return tuple(map(tuple, groups))


def _storage(program, groups):
    """First-fit placement of live temporaries. Endpoints share the whole group."""
    if sorted(i for group in groups for i in group) != list(range(len(program.defs))) or not all(groups):
        raise cuda.Reject('schedule needs each stage exactly once')
    last = {}
    for epoch, group in enumerate(groups):
        for i in group:
            d = program.defs[i]
            last[d.name] = max(last.get(d.name, epoch), epoch)
            for name in core.reads_of(d.body):
                last[name] = max(last.get(name, epoch), epoch)
    offsets, active, workspace = {}, [], 1
    outputs = set(program.outputs)
    for epoch, group in enumerate(groups):
        active = [a for a in active if a[2] >= epoch]
        for i in group:
            d = program.defs[i]
            if d.name in outputs:
                continue
            size = prod(d.shape)
            offset = 0
            for start, stop, _ in sorted(active):
                if offset + size <= start:
                    break
                offset = stop
            offsets[d.name] = offset
            active.append((offset, offset + size, last[d.name]))
            workspace = max(workspace, offset + size)
    return offsets, workspace


def _source(program, groups, offsets, workspace):
    names = {p.name: f'w{i}' for i, p in enumerate(program.inputs)}
    names.update((d.name, f'd{i}') for i, d in enumerate(program.defs))
    shapes = {names[p.name]: p.shape for p in (*program.inputs, *program.defs)}
    bodies, reads = [], []
    def rename(r):
        return replace(r, tensor=names[r.tensor])
    for i, d in enumerate(program.defs):
        new = replace(d, name=names[d.name], body=core.map_reads(d.body, rename, rename))
        deps = tuple(dict.fromkeys(core.reads_of(new.body)))
        reads.append(deps)
        args = ''.join(f', const double* {n}' for n in deps)
        statements, value = cuda.element(new, shapes, fp64=True)
        bodies.extend((f'__device__ double stage{i}(int i{args}) {{', *statements, f'    return {value};', '}'))

    lines = ['__device__ double lemma_max(double a, double b) { return isnan(a) || isnan(b) ? a + b : fmax(a, b); }',
             *bodies, 'extern "C" __global__ void lemma_loop(double* out, const double* inputs) {',
             f'    __shared__ double scratch[{workspace}];']
    offset = 0
    for p in program.inputs:
        lines.append(f'    const double* {names[p.name]} = inputs + {offset};')
        offset += prod(p.shape)
    out_offsets, offset = {}, 0
    for n in program.outputs:
        out_offsets[n] = offset
        offset += prod(shapes[names[n]])
    for d in program.defs:
        pointer = f'out + {out_offsets[d.name]}' if d.name in out_offsets else f'scratch + {offsets[d.name]}'
        lines.append(f'    double* {names[d.name]} = {pointer};')
    for group in groups:
        for i in group:
            args = ''.join(f', {n}' for n in reads[i])
            lines.extend((f'    for (int i = threadIdx.x; i < {prod(program.defs[i].shape)}; i += blockDim.x) {{',
                          f'        d{i}[i] = stage{i}(i{args});', '    }'))
        lines.append('    __syncthreads();')
    return '\n'.join([*lines, '}', ''])


class Native:
    def __init__(self, flat, bindings, shape, groups, threads):
        from . import native_match
        import cupy as cp

        if type(threads) is not int or not 1 <= threads <= 1024:
            raise cuda.Reject('invalid single-block thread count')
        self.groups = tuple(map(tuple, groups))
        self.threads = threads
        self.flat, self.bindings, self.shape = flat, bindings, shape
        offsets, workspace = _storage(flat, self.groups)
        if workspace * 8 > 48 * 1024:
            raise _OutsideDomain('single-block scratch exceeds 48 KiB')
        if not native_match.validate(flat, offsets, workspace, self.groups):
            raise cuda.Reject('single-block storage or scheduling constraints failed')
        self.source = _source(flat, self.groups, offsets, workspace)
        if not native_match.verify_source(flat, self.source, offsets, workspace, self.groups):
            raise cuda.Reject('fused CUDA source did not verify')
        self.device = cp.cuda.runtime.getDevice()
        self.kernel = cp.RawKernel(self.source, 'lemma_loop', options=('--std=c++14', '--fmad=false'))
        self.kernel.compile()
        if self.threads > self.kernel.attributes['max_threads_per_block']:
            raise cuda.Reject('thread count exceeds compiled kernel resource limits')
        self.cp = cp
        self.out_shapes = tuple(flat.shape_of(n) for n in flat.outputs)
        self.out_sizes = tuple(map(prod, self.out_shapes))

    def with_schedule(self, groups, threads):
        return type(self)(self.flat, self.bindings, self.shape, groups, threads)

    def run(self, bound, captures):
        cp = self.cp
        if cp.cuda.runtime.getDevice() != self.device:
            raise cuda.Reject('fused kernel belongs to a different device')
        arrays = []
        for (kind, key), p in zip(self.bindings, self.flat.inputs, strict=True):
            if kind == 'const':
                a = key
            else:
                value = (bound if kind == 'arg' else captures)[key]
                a = value._v.data
            if a.shape != p.shape or a.dtype != np.float64:
                raise cuda.Reject('fused input shape or dtype changed')
            arrays.append(a.ravel())
        if all(isinstance(a, np.ndarray) for a in arrays):
            packed = cp.asarray(np.concatenate(arrays))
        else:
            packed = cp.concatenate([cp.asarray(a) for a in arrays])
        out = cp.empty(sum(self.out_sizes), dtype=cp.float64)
        self.kernel((1,), (self.threads,), (out, packed))
        host = cp.asnumpy(out)
        results, offset = [], 0
        for shape, size in zip(self.out_shapes, self.out_sizes, strict=True):
            results.append(Tensor(Value(shape, 'real', host[offset:offset + size].reshape(shape))))
            offset += size
        return tuple(results)


def build(program, graph, bound, captures):
    """Return one verified CUDA executable, or decline an unsupported specialization."""
    try:
        flat, bindings = _specialize(program, graph, bound, captures)
        return Native(flat, bindings, bound[program.functions[0].params[0]].shape, independent_groups(flat), 128)
    except (_OutsideDomain, NotImplementedError):
        return None
