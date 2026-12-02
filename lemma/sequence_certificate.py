"""Recheck the binder changes made while deriving a relational certificate.

A generated equality interprets the original body in its substituted
environment and the actual Python result in its original environment. Bend
introduces a fresh binder for every nested tabulation. The proof quantifies over
every interpretation of the uninterpreted primitives, row values and indices.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from . import prove, sequence_order, sequence_shape
from .source import Unsupported


active = ContextVar('sequence_scope_audit', default=None)
LIBRARY = Path(__file__).with_name('bend') / 'SequenceScope.bend'
_DECL = ('~V: Data, ~atom: Nat -> V, ~free: Nat -> V, ~outer: Nat -> V, '
         '~app: V -> V -> V, ~tab: V -> (@+x: V -> V) -> V')
_ARGS = '~V, ~atom, ~free, ~outer, ~app, ~tab'


class _Terms:
    def __init__(self):
        self.nodes = {}
        self.tags = {}
        self.lines = []

    def encode(self, term):
        if term in self.nodes:
            return self.nodes[term]
        if term.op == 'tabulate':
            n, body = term.args
            expr = f'S.Tab{{{self.encode(n)}, {self.encode(body)}}}'
        elif term.op == 'bound':
            if term.args or type(term.arg) is not int or term.arg < 0:
                raise Unsupported('invalid bound variable')
            expr = f'S.Bound{{{term.arg}n}}'
        elif term.op == 'var':
            if term.args:
                raise Unsupported('invalid free variable')
            tag = self.tags.setdefault(term, len(self.tags))
            expr = f'S.Free{{{tag}n}}'
        else:
            tag = self.tags.setdefault(term._label(), len(self.tags))
            expr = f'S.Atom{{{tag}n}}'
            for child in term.args:
                expr = f'S.ApplyTerm{{{expr}, {self.encode(child)}}}'
        name = f'e{len(self.nodes)}'
        self.lines.append(f'def {name}() -> S.Expr:\n  {expr}\n')
        self.nodes[term] = name + '()'
        return name + '()'


def certificate(steps):
    enc = _Terms()
    checks = []

    def evaluate(term, env='env', change='S.Keep{}'):
        return f'S.eval({_ARGS}, {enc.encode(term)}, {env}, {change})'

    for i, (kind, body, arg, out) in enumerate(steps):
        if kind == 'instantiate':
            left = evaluate(body, f'{evaluate(arg)} <> env')
            right = evaluate(out)
        elif kind == 'substitute':
            var, value = arg
            if var.op != 'var':
                raise Unsupported('expected substitution for a free index')
            enc.encode(var)
            change = f'S.Replace{{{enc.tags[var]}n, {evaluate(value)}}}'
            left, right = evaluate(body, change=change), evaluate(out)
        elif kind == 'shift':
            if type(arg) is not int or arg < 0:
                raise Unsupported('expected a natural environment shift')
            left, right = evaluate(body), evaluate(out, 'fresh <> ' * arg + 'env')
        elif kind == 'equal':
            left, right = evaluate(body), evaluate(out)
        else:
            raise Unsupported('unknown binder operation')
        checks.append(f'def {kind}{i}({_DECL}, +env: List<&2,V>, +fresh: V) ->\n'
                      f'    {{{left} == {right} : V}}:\n  {{==}}\n')
    return '\n'.join(['import Base', 'import ./SequenceScope.bend as S', '', *enc.lines, *checks])


def concat_certificate(steps):
    rows = {}
    lines = ['import Base', 'import ./SequenceConcat.bend as C', '']
    for i, (parts, result, substitutions) in enumerate(steps):
        merged = dict(substitutions)

        def join(parts):
            acc = 'C.NoRows{}'
            for part in reversed(parts):
                acc = f'C.Join{{{part}, {acc}}}'
            return acc

        def encode(t):
            # Each fused leaf already has a tabulation-extension proof. Expose
            # its original operands to the order/multiplicity check.
            if t in merged:
                a, b = merged[t]
                return f'C.Join{{{encode(a)}, {encode(b)}}}'
            if t.op == 'empty':
                return 'C.NoRows{}'
            if t.op == 'concat':
                return join(tuple(map(encode, t.args)))
            return f'C.Rows{{{rows.setdefault(t, len(rows))}n}}'

        a = join(tuple(map(encode, parts)))
        b = encode(result)
        lines += [f'def before{i}() -> C.Parts:\n  {a}', f'def after{i}() -> C.Parts:\n  {b}',
                  f'def concat{i}(~R: Data, ~rows: Nat -> List<&2,R>) ->',
                  f'    {{C.run(~R, ~rows, before{i}()) == C.run(~R, ~rows, after{i}()) : List<&2,R>}}:',
                  f'  C.equal(~R, ~rows, before{i}(), after{i}(), {{==}})', '']
    return '\n'.join(lines)


class Audit:
    def __init__(self, normalize, timeout):
        # A previous proof or a different assumption set cannot hide a rewrite.
        self.normalize = lru_cache(maxsize=4096)(normalize)
        self.steps = {}
        self.orders = {}
        self.arrays = {}
        self.maps = {}
        self.joins = {}
        self.list_rules = {}
        self.lengths = {}
        self.sums = {}
        self.files = {}
        self.timeout = timeout

    def add_block(self, source, library):
        digest = sha256(source.encode()).hexdigest()
        self.files[f'Block-{digest}.bend'] = source
        self.files['SymbolicBlock.bend'] = library

    def record(self, kind, body, arg, out):
        self.steps[(kind, body, arg, out)] = None

    def read(self, seq, index, bounds, out):
        from . import relational_terms as rt
        n = rt.length(seq)
        if rt._int(index) == -1:
            if n.op == 'succ':
                index, = n.args
            elif rt._int(n) is not None and n.arg > 0:
                index = rt.lit(n.arg - 1)
            elif out.op != 'at':
                raise Unsupported('last row requires a nonempty sequence')
        if out.op == 'at':
            expected = rt.Term('at', (seq, index))
        elif seq.op == 'tabulate':
            n, body = seq.args
            claim = (rt.succ(index), n, tuple(bounds))
            self.orders[claim] = None
            self.arrays[('read', n, body, index, None, None, claim)] = None
            expected = rt._normalize(rt._instantiate(body, index), bounds)
        elif seq.op == 'singleton':
            zero = rt.lit(0)
            claim = (index, zero, tuple(bounds))
            self.orders[claim] = None
            self.list_rules[('read_one', index, zero, claim)] = None
            expected, = seq.args
        elif seq.op == 'concat':
            left = seq.args[0]
            length = rt.length(left)
            claim = (rt.succ(index), length, tuple(bounds))
            self.orders[claim] = None
            self.list_rules[('read_left', index, length, claim)] = None
            expected = rt._at(left, index, bounds)
        else:
            raise Unsupported('unproved sequence read')
        self.record('equal', expected, None, out)

    def take(self, seq, end, bounds, out):
        from . import relational_terms as rt
        n = rt.length(seq)
        if out.op == 'prefix':
            self.record('equal', rt.Term('prefix', (seq, end)), None, out)
            return
        if seq.op == 'tabulate':
            n, body = seq.args
            if rt._le(end, n, bounds):
                claim, rule = (end, n, tuple(bounds)), 'take_left'
            elif rt._le(n, end, bounds):
                claim, rule = (n, end, tuple(bounds)), 'take_right'
            else:
                raise Unsupported('prefix rewrite requires a proved clipping bound')
            if out.op == 'tabulate':
                m, after = out.args
            elif out.op == 'empty':
                m, after = rt.lit(0), body
            elif out.op == 'singleton':
                m, after = rt.lit(1), body
                first = rt._normalize(rt._instantiate(body, rt.lit(0)), bounds)
                self.record('equal', first, None, out.args[0])
            else:
                raise Unsupported('unexpected normalized tabulation prefix')
            self.arrays[(rule, n, body, end, m, after, claim)] = None
            return
        if rt._int(end) == 0:
            expected = rt.empty()
        elif rt._le(n, end, bounds):
            claim = (n, end, tuple(bounds))
            self.list_rules[('take_all', end, n, claim)] = None
            expected = seq
        elif seq.op == 'concat':
            left = seq.args[0]
            length = rt.length(left)
            claim = (end, length, tuple(bounds))
            self.orders[claim] = None
            self.list_rules[('take_left', end, length, claim)] = None
            expected = rt._prefix(left, end, bounds)
        else:
            raise Unsupported('unproved sequence prefix')
        self.record('equal', expected, None, out)

    def check(self, timeout):
        from . import feature_proof, row_sum_proof
        checks = [('Bindings.bend', certificate(self.steps), (LIBRARY,)),
                  ('Bounds.bend', sequence_order.certificate(self.orders, self.arrays, self.maps, self.list_rules),
                   (sequence_order.LIBRARY, LIBRARY.with_name('Sequence.bend'), LIBRARY.with_name('SequenceLists.bend')))]
        if self.joins:
            checks.append(('Concats.bend', concat_certificate(self.joins),
                           (LIBRARY.with_name('SequenceConcat.bend'),)))
        if self.lengths:
            checks.append(('Lengths.bend', sequence_shape.certificate(self.lengths),
                           (sequence_shape.LIBRARY, sequence_order.LIBRARY, LIBRARY.with_name('SequenceConcat.bend'))))
        if self.maps:
            checks.append(('FeatureRows.bend', feature_proof.certificate(self.maps), (feature_proof.LIBRARY,)))
        if self.sums:
            checks.append(('RowSums.bend', row_sum_proof.certificate(self.sums),
                           (row_sum_proof.LIBRARY, row_sum_proof.PRELUDE, sequence_order.LIBRARY)))
        for name, source, libraries in checks:
            deps = tuple((path.name, path.read_text()) for path in libraries)
            ok, detail = prove.check_generated(name, source, deps, prove.bend_binary(), timeout)
            if not ok:
                return False, f'{name}: {detail}'
            self.files[name] = source
            self.files.update(deps)
        return True, 'ALL PROOFS CHECK'


@contextmanager
def recording(normalize, timeout=60):
    audit = Audit(normalize, timeout)
    token = active.set(audit)
    try:
        yield audit
    finally:
        active.reset(token)
        audit.normalize.cache_clear()
