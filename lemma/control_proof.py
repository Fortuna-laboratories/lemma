"""A certificate relates program counters. It checks every instruction and
both successors, including the continuation of a non-tail call. Equal labels
perform exactly the same operation on the value stack and local slots.
Thus the same inputs choose corresponding successors and recursive returns
pop corresponding continuations. A relation may pair one loop head with
multiple unrolled copies. Its size depends only on the two programs.
"""
from hashlib import sha256
from pathlib import Path

from . import control, control_state
from .prove import Result, bend_binary, check_generated
from .source import Unsupported

LIBRARY = Path(__file__).with_name('bend') / 'Control.bend'


def _graph(program):
    return control.lower(program) if isinstance(program, control.Program) else program


def _validate(graph):
    if type(graph.arity) is not int or graph.arity < 0 or not graph.code:
        raise Unsupported('invalid control-flow entry')
    for ins in graph.code:
        op, arg = ins.op, ins.arg
        edges = 0 if op == 'return' else 2 if op in ('branch', 'short', 'next', 'call', 'map') else 1
        if len(ins.edges) != edges or any(type(i) is not int or not 0 <= i < len(graph.code) for i in ins.edges):
            raise Unsupported('invalid control-flow edge')
        if op == 'apply':
            if not isinstance(arg, tuple) or len(arg) != 3:
                raise Unsupported('invalid primitive')
            name, argc, kw = arg
            valid = (type(name) is str and type(argc) is int and argc >= 0 and
                     ((name in control._PRIMITIVES and kw is None) or
                      (name in control.METHODS and type(kw) is tuple and all(type(k) is str for k in kw))))
        elif op == 'literal':
            valid = type(arg) in (type(None), int, float, bool)
        elif op in ('load', 'store', 'unpack', 'tail', 'call', 'next'):
            valid = type(arg) is int and arg >= 0
        elif op in ('branch', 'return', 'jump', 'map'):
            valid = arg is None
        elif op == 'short':
            valid = arg in ('and', 'or')
        else:
            valid = op == 'capture' and type(arg) is str
        if not valid:
            raise Unsupported(f'invalid control instruction {op!r}')


def _certificate(a, b):
    pairs, indices, related = [(0, 0)], {(0, 0): 0}, []
    labels = {}
    for p, q in pairs:
        left, right = a.code[p], b.code[q]
        if left.label() != right.label() or len(left.edges) != len(right.edges):
            raise Unsupported(f'different instruction at {p}/{q}: {left.op} {left.arg!r} vs {right.op} {right.arg!r}')
        labels.setdefault(left.label(), len(labels))
        edges = []
        for edge in zip(left.edges, right.edges, strict=True):
            if edge not in indices:
                indices[edge] = len(pairs)
                pairs.append(edge)
            edges.append(indices[edge])
        related.append((labels[left.label()], edges))

    def instructions(graph):
        return [(labels.setdefault(ins.label(), len(labels)), ins.edges) for ins in graph.code]

    out = ['import Base', 'import ./Control.bend as C', '']
    left, right = instructions(a), instructions(b)
    out.extend(f'# {i} {op!r}' for op, i in labels.items())

    def cases(name, ret, bodies):
        bodies = list(bodies)
        out.append(f'def {name}(+p: Nat) -> {ret}:')
        # Bend bounds the offset in a successor pattern. Match longer tables
        # in chunks and keep the final default definitionally equal to row zero.
        indent, arg = '  ', 'p'
        for start in range(0, len(bodies), 128):
            rows = bodies[start:start + 128]
            out.append(f'{indent}match {arg}:')
            out.extend(f'{indent}  case {i}n: {body}' for i, body in enumerate(rows))
            tail = f'{indent}  case {len(rows)}n+rest:'
            if start + len(rows) == len(bodies):
                out.extend([f'{tail} {bodies[0]}', ''])
            else:
                out.append(tail)
                indent, arg = indent + '    ', 'rest'

    def table(prefix, rows):
        nodes = []
        for i, (tag, edges) in enumerate(rows):
            l = edges[0] if edges else i
            r = edges[1] if len(edges) == 2 else l
            nodes.append(f'C.At{{{tag}n, {l}n, {r}n}}')
        cases(f'code{prefix}', 'C.Node', nodes)

    table('A', left)
    table('B', right)
    table('W', related)
    for k, side in enumerate(('A', 'B')):
        cases(f'to{side}', 'Nat', (f'{pq[k]}n' for pq in pairs))
        claim = f'{{code{side}(to{side}(p)) == C.project(~to{side}, codeW(p)) : C.Node}}'
        cases(f'step{side}', claim, ('{==}' for _ in pairs))

        out.extend(_simulation(side))

    def observe(side):
        return f'C.observe(~code{side}, path, 0n)'

    out += ['law equivalent:', '  for +path: List<&2,Bool>',
            f'  {{{observe("A")} == {observe("B")} : Nat}}', '',
            'def equivalent(path):']
    for side in ('A', 'B'):
        out.append(f'  eq{side} = sim{side}(path, 0n)')
    out.append(f'  Equal.trans(Nat, {observe("A")}, {observe("W")}, {observe("B")},')
    out.append(f'              eqA, Equal.sym(Nat, {observe("B")}, {observe("W")}, eqB))')
    return '\n'.join(out) + '\n'


def _equivalence(a, b):
    try:
        return _certificate(a, b)
    except Unsupported as direct:
        try:
            forwarded = _certificate(control_state.observable(a), control_state.observable(b))
        except Unsupported:
            raise direct
        digest = sha256(repr((a, b)).encode()).hexdigest()
        return f'# Value forwarding for {digest}\n' + forwarded


def _simulation(side):
    # Specialize the induction to the actual functions. In particular the
    # local instruction equalities are checked definitions, never hypotheses.
    return f"""def sim{side}(+path: List<&2,Bool>, +pc: Nat) ->
    {{C.observe(~code{side}, path, to{side}(pc)) == C.observe(~codeW, path, pc) : Nat}}:
  match path:
    case []:
      +actual = code{side}(to{side}(pc))
      +expected = C.project(~to{side}, codeW(pc))
      same = Equal.cong(C.Node, Nat, n => C.label(n), actual, expected, step{side}(pc))
      Equal.trans(Nat, C.label(actual), C.label(expected), C.label(codeW(pc)),
                  same, C.project_label(~to{side}, codeW(pc)))
    case +bit <> +rest:
      +actual = code{side}(to{side}(pc))
      +expected = C.project(~to{side}, codeW(pc))
      +next = C.edge(codeW(pc), bit)
      same = Equal.cong(C.Node, Nat, n => C.edge(n, bit), actual, expected, step{side}(pc))
      moved = Equal.trans(Nat, C.edge(actual, bit), C.edge(expected, bit), to{side}(next),
                          same, C.project_edge(~to{side}, codeW(pc), bit))
      rec = sim{side}(rest, next)
      Equal.trans(Nat, C.observe(~code{side}, rest, C.edge(actual, bit)), C.observe(~code{side}, rest, to{side}(next)),
                  C.observe(~codeW, rest, next),
                  Equal.cong(Nat, Nat, q => C.observe(~code{side}, rest, q), C.edge(actual, bit), to{side}(next), moved), rec)
""".splitlines() + ['']


def check(spec, candidate, proof=None, timeout=60):
    try:
        a, b = _graph(spec), _graph(candidate)
        _validate(a)
        _validate(b)
        if a.arity != b.arity:
            raise Unsupported('different entry arities')
        # Compare typed operands explicitly. Dataclass equality would equate
        # Python literals such as False and 0, or 0.0 and -0.0.
        identical = proof is None and (a is b or len(a.code) == len(b.code) and
                all(x.label() == y.label() and x.edges == y.edges for x, y in zip(a.code, b.code)))
        generated = _equivalence(a, b)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return Result(False, str(e))
    if proof is not None and proof != generated:
        return Result(False, 'certificate differs from the regenerated control-flow proof')
    bend = bend_binary()
    if not bend:
        return Result(False, 'Bend is not installed')
    ok, detail = check_generated('Equivalence.bend', generated, (('Control.bend', LIBRARY.read_text()),), bend, timeout)
    if identical:
        # Same instructions and edges. Still an accept, so still Bend's to give.
        return Result(ok, 'identical control-flow graph' if ok else 'control-flow induction failed',
                      identical=['entry'], output=detail)
    verdict = Result(ok, 'ALL PROOFS CHECK' if ok else 'control-flow induction failed', ['equivalent'],
                     output=detail, certificate=generated if ok else None)
    from . import control_execution
    return control_execution.check(a, b, verdict, timeout)
