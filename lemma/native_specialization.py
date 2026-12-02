"""Translation validation of fixed-shape loop specialization before native CUDA.

Re-execute the structured source with tensor shapes and immutable element
equations. Input values are absent. Independently read the flat SSA program
and relate their output DAGs in Bend, for every interpretation of the common
element functions and bound inputs. Primitive tensor equation construction,
IR traversal and serialization are part of the trusted front end.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import control, core, cuda, fold_coverage, native_proof, prove
from .tensor import Tensor, Value, _equations_only


def _bind(target, value, env):
    if isinstance(target, str):
        env[target] = value
    else:
        for name, child in zip(target, value, strict=True):
            _bind(name, child, env)


class _Returned(Exception):
    pass


class _Source:
    def __init__(self, program, captures):
        self.program = program
        self.captures = captures
        self.traversals = set()

    def call(self, index, args):
        fn = self.program.functions[index]
        env = dict(zip(fn.params, args, strict=True))
        try:
            self.block(fn.body, env)
        except _Returned as ret:
            return ret.args[0]
        raise cuda.Reject('expected a return in structured specialization')

    def expr(self, expr, env):
        op = expr.op
        if op == 'local':
            return env[expr.arg]
        if op == 'literal':
            return expr.arg
        if op == 'capture':
            return self.captures[expr.arg]
        if op == 'map':
            it, body = expr.args
            def values(iterable):
                for item in iterable:
                    local = env.copy()
                    _bind(expr.arg, item, local)
                    yield self.expr(body, local)
            return values(self.expr(it, env))
        if op == 'choose':
            cond, yes, no = expr.args
            return self.expr(yes if self.expr(cond, env) else no, env)
        if op in ('and', 'or'):
            for arg in expr.args[:-1]:
                value = self.expr(arg, env)
                if (op == 'and' and not value) or (op == 'or' and value):
                    return value
            return self.expr(expr.args[-1], env)
        args = tuple(self.expr(a, env) for a in expr.args)
        if op == 'call':
            return self.call(expr.arg, args)
        return control._apply(op, args, expr.arg)

    def block(self, body, env):
        for stmt in body:
            if isinstance(stmt, control.Bind):
                _bind(stmt.target, self.expr(stmt.value, env), env)
            elif isinstance(stmt, control.Return):
                raise _Returned(self.expr(stmt.value, env))
            elif isinstance(stmt, control.If):
                self.block(stmt.body if self.expr(stmt.guard, env) else stmt.otherwise, env)
            elif isinstance(stmt, control.Fold):
                domain = self.expr(stmt.iterable, env)
                indices = []
                for item in domain:
                    if type(domain) is range:
                        indices.append(item)
                    _bind(stmt.target, item, env)
                    self.block(stmt.body, env)
                if type(domain) is range:
                    if domain.step != 1 or domain.start < 0:
                        raise cuda.Reject('unsupported native range specialization')
                    self.traversals.add((domain.start, domain.stop, tuple(indices)))
                self.block(stmt.otherwise, env)
            else:
                raise cuda.Reject('unsupported native specialization statement')


def _constant(data):
    a = np.ascontiguousarray(data)
    return ('const', a.dtype.str, a.tobytes().hex())


@dataclass(frozen=True)
class _Node:
    kind: str
    label: tuple
    parents: tuple[int, ...]


class _DAG:
    """Ordered operands and the alpha-renamed scalar equation of each tensor."""
    def __init__(self):
        self.nodes = []
        self.defs = {}

    def add(self, name, kind, label, parents=()):
        self.defs[name] = len(self.nodes)
        self.nodes.append(_Node(kind, label, parents))

    def leaf(self, name, binding, shape, kind):
        self.add(name, 'input', (binding, shape, kind))

    def equation(self, d, shapes):
        names = tuple(dict.fromkeys(core.reads_of(d.body)))
        # A returned input or a repeated return can get an explicit full copy
        # in flat SSA. Its scalar definition must be the identity at every axis.
        if (isinstance(d.body, core.Read) and shapes[d.body.tensor] == d.shape
                and d.body.idx == tuple(map(core.IVar, d.vars))):
            self.defs[d.name] = self.defs[d.body.tensor]
            return
        slots = {name: str(i) for i, name in enumerate(names)}
        def rename(read):
            return type(read)(slots[read.tensor], read.idx)
        body = core.map_reads(d.body, rename, rename)
        canonical = core.canon(core.Def('_', d.vars, d.shape, body))
        label = (d.shape, canonical.body, tuple(shapes[n] for n in names))
        self.add(d.name, 'tensor', label, tuple(self.defs[n] for n in names))

    def outputs(self, names):
        self.result = tuple(self.defs[n] for n in names)
        return self


def _reference(program, name, tensor, captures):
    inputs = {}
    dag = _DAG()
    def leaf(t, key):
        v = Value(t.shape, t.kind, None)
        inputs[v.name] = key
        return Tensor(v, t.axes)
    x = leaf(tensor, ('arg', name))
    cells = {key: leaf(t, ('cell', key)) for key, t in captures.items()}
    source = _Source(program, cells)
    args = (x, *(None for _ in program.functions[0].params[1:]))
    token = _equations_only.set(True)
    try:
        results = source.call(0, args)
    finally:
        _equations_only.reset(token)
    if type(results) is not tuple or not all(type(v) is Tensor for v in results):
        raise cuda.Reject('expected a tuple of tensor observations')
    shapes = {}
    stack = [(out._v, False) for out in results]
    while stack:
        v, emit = stack.pop()
        if v.name in dag.defs:
            continue
        shapes[v.name] = v.shape
        if v.body is None:
            key = inputs.get(v.name)
            if key is None:
                if v.data is None:
                    raise cuda.Reject('unbound tensor in shape specialization')
                key = _constant(v.data)
            dag.leaf(v.name, key, v.shape, v.kind)
        elif emit:
            dag.equation(v.as_def(), shapes)
        else:
            stack.append((v, True))
            stack.extend((v.parents[n], False) for n in dict.fromkeys(core.reads_of(v.body)))
    return dag.outputs(tuple(t._v.name for t in results)), source.traversals


def _candidate(flat, bindings):
    dag = _DAG()
    shapes = {}
    for p, (kind, key) in zip(flat.inputs, bindings, strict=True):
        binding = _constant(key) if kind == 'const' else (kind, key)
        dag.leaf(p.name, binding, p.shape, p.kind)
        shapes[p.name] = p.shape
    for d in flat.defs:
        if d.name in shapes:
            raise cuda.Reject('redefined specialized buffer')
        dag.equation(d, shapes)
        shapes[d.name] = d.shape
    return dag.outputs(flat.outputs)


def _operands(nodes):
    tree = 'G.Operands{}'
    for ref in reversed(nodes):
        tree = f'G.Operand{{{ref},{tree}}}'
    return tree


def _graph_proof(a, b):
    # Each graph keeps its own topological ordering and equation bodies. The
    # pairing proposes only parent correspondences, which Bend checks locally.
    enc = native_proof.ExpressionEncoder()
    bindings, lines, equations = {}, [], {}
    for graph, side in [(a, 'source'), (b, 'flat')]:
        for i, node in enumerate(graph.nodes):
            name = f'{side}{i}()'
            if node.kind == 'input':
                k = bindings.setdefault(node.label, len(bindings))
                rhs = f'G.Input{{{k}n}}'
            else:
                code = enc.encode(node.label)
                args = _operands([f'{side}{j}()' for j in node.parents])
                rhs = f'G.Compute{{{code},{args}}}'
                equations[side, i] = code, args
            lines.append(f'def {name} -> G.Graph: {rhs}')
        lines.append('')

    def args_equal(xs, ys):
        left = right = 'G.Operands{}'
        proof = '{==}'
        for x, y in reversed(list(zip(xs, ys, strict=True))):
            a, b = f'source{x}()', f'flat{y}()'
            proof = f'G.operand_eq({a},{b},{left},{right},{proved[x, y]},{proof})'
            left = f'G.Operand{{{a},{left}}}'
            right = f'G.Operand{{{b},{right}}}'
        return proof

    if len(a.result) != len(b.result):
        raise cuda.Reject('specialized public output counts disagree')
    proved = {}
    pending = [(x, y, False) for x, y in zip(a.result, b.result, strict=True)]
    while pending:
        x, y, ready = pending.pop()
        if (x, y) in proved:
            continue
        left, right = a.nodes[x], b.nodes[y]
        if left.kind != right.kind or len(left.parents) != len(right.parents):
            raise cuda.Reject('specialized equation operands disagree with the rolled program')
        if left.parents and not ready:
            pending.append((x, y, True))
            pending.extend((p, q, False) for p, q in zip(left.parents, right.parents, strict=True))
            continue
        term = '{==}'
        if left.kind != 'input':
            source_code, source_args = equations['source', x]
            flat_code, flat_args = equations['flat', y]
            parents = args_equal(left.parents, right.parents)
            term = f'G.stage_eq({source_code},{flat_code},{source_args},{flat_args},{{==}},{parents})'
        proof = f'node{len(proved)}()'
        lines += [f'def {proof} -> {{source{x}() == flat{y}() : G.Graph}}:', '  ' + term]
        proved[x, y] = proof
    src = _operands([f'source{x}()' for x in a.result])
    flat = _operands([f'flat{y}()' for y in b.result])
    args = '~V,~input,~empty,~cons,~apply'
    lines += [f'def source_outputs() -> G.Graph: {src}', f'def flat_outputs() -> G.Graph: {flat}',
              'def outputs_equal() -> {source_outputs() == flat_outputs() : G.Graph}:',
              '  ' + args_equal(a.result, b.result), '',
              'law same_outputs:', '  for ~V: Data', '  for ~input: Nat -> V',
              '  for ~empty: V', '  for ~cons: V -> V -> V', '  for ~apply: G.ScalarCode -> V -> V',
              f'  {{G.interpret({args},source_outputs()) == G.interpret({args},flat_outputs()) : V}}', '',
              'def same_outputs(V,input,empty,cons,apply):',
              f'  G.observable({args},source_outputs(),flat_outputs(),outputs_equal())', '']
    return '\n'.join(['import Base', 'import ./NativeGraph.bend as G', 'import ./Fold.bend as F',
                      *(f'# input {k} = {v!r}' for v, k in bindings.items()), *enc.lines, *lines])


def dependencies():
    graph_library = Path(__file__).with_name('bend') / 'NativeGraph.bend'
    return tuple((p.name, p.read_text()) for p in (graph_library, fold_coverage.LIBRARY))


def check(program, bound, captures, flat, bindings, timeout=60):
    name = program.functions[0].params[0]
    a, traversals = _reference(program, name, bound[name], captures)
    proof = _graph_proof(a, _candidate(flat, bindings))
    for i, (start, stop, visits) in enumerate(sorted(traversals)):
        state = 's'
        for index in visits:
            state = f'body({index}n,{state})'
        proof += (f'\ndef visits{i}(~S: Data, ~body: @+i: Nat -> S -> S, +s: S) ->\n'
                  f'    {{F.run(~S,~body,F.drop({start}n,{max(0,stop)}n),{start}n,s) == {state} : S}}:\n  {{==}}\n')
    ok, detail = prove.check_generated('Specialization.bend', proof, dependencies(), prove.bend_binary(), timeout)
    if not ok:
        raise cuda.Reject(f'specialized equations disagree or proof failed: {detail[:500]}')
    return proof
