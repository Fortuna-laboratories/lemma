"""Symbolic rows and finite sequences for the relational loop checker.

A tabulation stores its length and an expression in a bound natural index.
De Bruijn indices make tabulations independent of the frontend's local names.
The normalizer implements natural index arithmetic, sequence construction,
in-bounds reads and the additive algebra of real row sums. Other tensor
primitives are opaque.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import sequence_certificate


def _metadata(value):
    if type(value) is tuple:
        return tuple, tuple(map(_metadata, value))
    return type(value), value.hex() if type(value) is float else value


@dataclass(frozen=True, eq=False)
class Term:
    op: str
    args: tuple[Term, ...] = ()
    arg: object = None

    def _label(self):
        # Distinguish bools from ints and preserve negative floating-point zero.
        return self.op, _metadata(self.arg)

    def __eq__(self, other):
        return type(other) is Term and self._label() == other._label() and self.args == other.args

    def __hash__(self):
        return hash((self._label(), self.args))


def lit(value):
    return Term('literal', arg=value)


def var(name):
    """A free natural number, used for dimensions and iteration counters."""
    return Term('var', arg=name)


def empty():
    return Term('empty')


def singleton(item):
    return Term('singleton', (item,))


def _int(t):
    return t.arg if t.op == 'literal' and type(t.arg) is int else None


def _nat(t):
    k = _int(t)
    return (k is not None and k >= 0) or t.op in ('var', 'bound', 'length', 'succ', 'nat_add')


def succ(t):
    k = _int(t)
    return lit(k + 1) if k is not None else Term('succ', (t,))


def _add(a, b):
    if _int(a) == 0:
        return b
    if _int(b) == 0:
        return a
    if _int(b) == 1:
        return succ(a)
    if _int(a) == 1:
        return succ(b)
    if _int(a) is not None and _int(b) is not None:
        return lit(a.arg + b.arg)
    return Term('nat_add', (a, b))


def prim(op, args, arg=None):
    """Form an uninterpreted primitive, except for literal index arithmetic."""
    args = tuple(args)
    if arg is None and op == 'neg' and len(args) == 1 and _int(args[0]) is not None:
        return lit(-args[0].arg)
    if arg is None and op == 'add' and len(args) == 2 and all(map(_nat, args)):
        return _add(*args)
    return Term(op, args, arg)


def _walk(t, visit, depth=0):
    replaced = visit(t, depth)
    if replaced is not None:
        return replaced
    args = tuple(_walk(child, visit, depth + int(t.op == 'tabulate' and i == 1))
                 for i, child in enumerate(t.args))
    return Term(t.op, args, t.arg) if args else t


def _shift(t, by):
    if by == 0:
        return t
    def visit(node, depth):
        if node.op == 'bound' and node.arg >= depth:
            return Term('bound', arg=node.arg + by)
    result = _walk(t, visit)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.record('shift', t, by, result)
    return result


def subst(t, old, new):
    """Capture-avoiding replacement, including under nested tabulations."""
    def visit(node, depth):
        if node == _shift(old, depth):
            return _shift(new, depth)
    result = _walk(t, visit)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.record('substitute', t, (old, new), result)
    return result


def tabulate(n, index, body):
    if index.op != 'var':
        raise ValueError('tabulation needs a fresh natural index')
    return _tab(n, subst(_shift(body, 1), index, Term('bound', arg=0)))


def _instantiate(body, value):
    def visit(node, depth):
        if node.op == 'bound':
            if node.arg == depth:
                return _shift(value, depth)
            if node.arg > depth:
                return Term('bound', arg=node.arg - 1)
    result = _walk(body, visit)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.record('instantiate', body, value, result)
    return result


def _tab(n, body, bounds=()):
    if _int(n) is not None and n.arg <= 0:
        return empty()
    if _int(n) == 1:
        return singleton(_normalize(_instantiate(body, lit(0)), bounds))
    return Term('tabulate', (n, body))


def length(seq):
    result = _length(seq)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.lengths[(seq, result)] = None
    return result


def _length(seq):
    if seq.op == 'tabulate':
        return seq.args[0]
    if seq.op == 'empty':
        return lit(0)
    if seq.op == 'singleton':
        return lit(1)
    if seq.op == 'concat':
        result = lit(0)
        for part in seq.args:
            result = _add(result, length(part))
        return result
    return Term('length', (seq,))


def _offset(t):
    """Represent a successor chain as (symbol, integer displacement)."""
    offset = 0
    while True:
        if t.op == 'succ':
            t, = t.args
            offset += 1
        elif t.op == 'nat_add' and _int(t.args[1]) is not None:
            t, displacement = t.args
            offset += displacement.arg
        elif t.op == 'nat_add' and _int(t.args[0]) is not None:
            displacement, t = t.args
            offset += displacement.arg
        else:
            break
    k = _int(t)
    return (None, offset + k) if k is not None else (t, offset)


def shift_index(t, displacement):
    """Translate a natural index when the result is manifestly nonnegative."""
    base, old = _offset(t)
    offset = old + displacement
    if offset < 0:
        raise ValueError('index subtraction may be negative')
    if base is None:
        return lit(offset)
    if offset > 32:
        return Term('nat_add', (base, lit(offset)))
    for _ in range(offset):
        base = succ(base)
    return base


def clip_index(i, n, bounds):
    if _le(i, n, bounds):
        return i
    if _le(n, i, bounds):
        return n
    raise ValueError('slice endpoint cannot be ordered against the sequence length')


def _row_sum(input_id, endpoints):
    """Canonical integer combination of sums of x[:, :end], in real arithmetic."""
    audit = sequence_certificate.active.get()
    if audit is not None:
        endpoints = tuple(endpoints)
    coefficients = {}
    for end, coefficient in endpoints:
        end = shift_index(end, 0)
        if _int(end) != 0:
            coefficients[end] = coefficients.get(end, 0) + coefficient
    terms = tuple(sorted((end for end, c in coefficients.items() if c), key=repr))
    result = Term('row_sum', terms, (input_id, tuple(coefficients[end] for end in terms)))
    if audit is not None:
        before = Term('row_sum', tuple(e for e, _ in endpoints), (input_id, tuple(c for _, c in endpoints)))
        audit.sums[before, result] = None
    return result


def input_sum(input_id, start, stop, size, bounds):
    """Nonnegative Python slice endpoints, including empty and clipped slices."""
    start = clip_index(start, size, bounds)
    stop = clip_index(stop, size, bounds)
    if _le(stop, start, bounds):
        empty_slice = True
        result = _row_sum(input_id, ())
    else:
        if not _le(start, stop, bounds):
            raise ValueError('slice boundaries cannot be ordered')
        empty_slice = False
        result = _row_sum(input_id, ((start, -1), (stop, 1)))
    if (audit := sequence_certificate.active.get()) is not None:
        audit.sums[Term('interval', (start, stop), (input_id, empty_slice)), result] = None
    return result


def _sum_parts(t):
    if t.op == 'input_row':
        i, = t.args
        return t.arg, ((i, -1), (succ(i), 1))
    if t.op == 'row_sum':
        input_id, coefficients = t.arg
        return input_id, tuple(zip(t.args, coefficients, strict=True))


def _le(a, b, bounds):
    proven = _derive_le(a, b, bounds)
    if proven and (audit := sequence_certificate.active.get()) is not None:
        audit.orders[(a, b, tuple(bounds))] = None
    return proven


def _derive_le(a, b, bounds):
    # A hypothesis u+i <= v+j contributes the difference bound u-v <= j-i.
    # A path composes such bounds by addition (zero is the constant vertex).
    u, i = _offset(a)
    v, j = _offset(b)
    if u == v and i <= j:
        return True
    nodes = {u, v, None}
    edges = []
    for left, right in bounds:
        p, k = _offset(left)
        q, l = _offset(right)
        nodes.update((p, q))
        edges.append((p, q, l - k))
    edges.extend((None, p, 0) for p in nodes if p is not None and _nat(p))
    distance = {u: 0}
    for _ in range(len(nodes) - 1):
        changed = False
        for p, q, weight in edges:
            if p in distance and (q not in distance or distance[p] + weight < distance[q]):
                distance[q] = distance[p] + weight
                changed = True
        if not changed:
            break
    return v in distance and distance[v] <= j - i


def _at(seq, index, bounds):
    result = _read(seq, index, bounds)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.read(seq, index, bounds, result)
    return result


def _read(seq, index, bounds):
    n = length(seq)
    if _int(index) == -1:
        if n.op == 'succ':
            index, = n.args
        elif _int(n) is not None and n.arg > 0:
            index = lit(n.arg - 1)
    if seq.op == 'singleton' and _nat(index) and _le(index, lit(0), bounds):
        return seq.args[0]
    if seq.op == 'tabulate' and _nat(index) and _le(succ(index), n, bounds):
        return _normalize(_instantiate(seq.args[1], index), bounds)
    if seq.op == 'concat' and _nat(index) and _le(succ(index), length(seq.args[0]), bounds):
        return _at(seq.args[0], index, bounds)
    return Term('at', (seq, index))


def _prefix(seq, end, bounds):
    result = _take(seq, end, bounds)
    if (audit := sequence_certificate.active.get()) is not None:
        audit.take(seq, end, bounds, result)
    return result


def _take(seq, end, bounds):
    n = length(seq)
    if _int(end) == 0:
        return empty()
    if _nat(end) and _le(n, end, bounds):
        return seq
    if _nat(end) and _le(end, n, bounds) and seq.op == 'tabulate':
        return _tab(end, seq.args[1], bounds)
    if seq.op == 'concat' and _nat(end) and _le(end, length(seq.args[0]), bounds):
        return _prefix(seq.args[0], end, bounds)
    return Term('prefix', (seq, end))


def _concat(parts, bounds):
    audit = sequence_certificate.active.get()
    if audit is None:
        return _join(parts, bounds, None)
    parts = tuple(parts)
    merges = {}
    result = _join(parts, bounds, merges)
    audit.joins[(parts, result, tuple(merges.items()))] = None
    return result


def _join(parts, bounds, merges):
    flat = []
    for part in parts:
        if part.op == 'empty':
            continue
        chunks = part.args if part.op == 'concat' else (part,)
        for chunk in chunks:
            if flat and flat[-1].op == 'tabulate' and chunk.op == 'singleton':
                n, body = flat[-1].args
                if _normalize(_instantiate(body, n), bounds) == chunk.args[0]:
                    previous = flat[-1]
                    flat[-1] = _tab(succ(n), body, bounds)
                    if (audit := sequence_certificate.active.get()) is not None:
                        if flat[-1].op != 'tabulate':
                            raise ValueError('unexpected normalized tabulation extension')
                        size, after = flat[-1].args
                        expected = _normalize(_instantiate(body, n), bounds)
                        audit.record('equal', expected, None, chunk.args[0])
                        audit.arrays[('extend', n, body, n, size, after, None)] = None
                        merges[flat[-1]] = (previous, chunk)
                    continue
            flat.append(chunk)
    if not flat:
        return empty()
    return flat[0] if len(flat) == 1 else Term('concat', tuple(flat))


@lru_cache(maxsize=4096)
def _normalize_cached(t, bounds):
    return _normalize_body(t, bounds)


def _normalize(t, bounds):
    audit = sequence_certificate.active.get()
    return _normalize_cached(t, bounds) if audit is None else audit.normalize(t, bounds)


def _normalize_body(t, bounds):
    if t.op == 'tabulate':
        n, body = t.args
        n = _normalize(n, bounds)
        local = tuple((_shift(a, 1), _shift(b, 1)) for a, b in bounds)
        bound = Term('bound', arg=0)
        local += ((succ(bound), _shift(n, 1)),)
        return _tab(n, _normalize(body, local), bounds)
    args = tuple(_normalize(x, bounds) for x in t.args)
    if t.op == 'at':
        return _at(*args, bounds)
    if t.op == 'prefix':
        return _prefix(*args, bounds)
    if t.op == 'concat':
        return _concat(args, bounds)
    if t.op == 'length':
        return length(args[0])
    if t.op == 'succ':
        return succ(args[0])
    if t.op == 'nat_add':
        return _add(*args)
    if t.op == 'row_sum':
        return _row_sum(t.arg[0], zip(args, t.arg[1], strict=True))
    if (t.op in ('add', 'sub') and t.arg is None and len(args) == 2
            and any(a.op == 'row_sum' for a in args)):
        a, b = map(_sum_parts, args)
        if a is not None and b is not None and a[0] == b[0]:
            sign = 1 if t.op == 'add' else -1
            right = tuple((end, sign * c) for end, c in b[1])
            result = _row_sum(a[0], a[1] + right)
            audit = sequence_certificate.active.get()
            if audit is not None:
                audit.sums[Term(t.op, args), result] = None
            return result
    return prim(t.op, args, t.arg)


def normalize(t, bounds=()):
    return _normalize(t, tuple(bounds))


def at(seq, index, bounds=()):
    return normalize(Term('at', (seq, index)), bounds)


def prefix(seq, end, bounds=()):
    return normalize(Term('prefix', (seq, end)), bounds)


def concat(parts, bounds=()):
    return normalize(Term('concat', tuple(parts)), bounds)


def append(seq, item, bounds=()):
    return concat((seq, singleton(item)), bounds)
