"""Check the normalized obligations for an append-only loop simulation.

The symbolic executor proves that each slot appends one row and evaluates
that row with the proposed prefix invariant substituted for the old slots.
Tensor normalization, induction-variable bounds and this transfer from the
source IR to terms are trusted. Bend compares actual and proposed terms and
proves equality of the accumulated row histories for every natural length.
An exit obligation compares the two programs' observations under the invariant.
"""
from pathlib import Path

from .prove import Result, bend_binary, check_generated
from .source import Unsupported

LIBRARY = Path(__file__).with_name('bend') / 'Relational.bend'


def _tag(value):
    """Distinguish typed literal metadata (including -0.0, False and 0)."""
    if isinstance(value, tuple):
        return ('tuple', tuple(map(_tag, value)))
    if type(value) not in (str, int, float, bool, type(None)):
        raise Unsupported(f'unsupported relational term metadata {type(value).__name__}')
    return type(value).__name__, value.hex() if type(value) is float else value


class _Encoder:
    """Emit the actual term DAG, sharing subexpressions across all obligations."""
    def __init__(self, counter):
        self.counter = counter
        self.tags = {}
        self.nodes = {}
        self.encoded = {}
        self.lines = []

    @staticmethod
    def pack(items):
        result = 'R.Empty{}'
        for item in reversed(items):
            result = f'R.Pair{{{item}, {result}}}'
        return result

    def term(self, value):
        if value == self.counter:
            return 'R.Time{t}'
        if id(value) in self.encoded:
            return self.encoded[id(value)]
        tag = value.op, _tag(value.arg)
        index = self.tags.setdefault(tag, len(self.tags))
        children = tuple(self.term(child) for child in value.args)
        key = index, children
        if key not in self.nodes:
            name = f'node{len(self.nodes)}'
            self.nodes[key] = name
            self.lines.extend((f'def {name}(+t: Nat) -> R.Term:',
                               f'  R.Op{{{index}n, {self.pack(children)}}}', ''))
        result = self.nodes[key] + '(t)'
        self.encoded[id(value)] = result
        return result

    def obligations(self, name, pairs):
        for side, label in enumerate(('A', 'B')):
            values = [self.term(pair[side]) for pair in pairs]
            self.lines.extend((f'def {name}{label}(+t: Nat) -> R.Term:',
                               '  ' + self.pack(values), ''))


def _certificate(base, step, exit, counter, context):
    if not base or len(base) != len(step) or not exit:
        raise Unsupported('relational induction needs an initial value and new row per slot, and an output')
    enc = _Encoder(counter)
    for name, pairs in (('initial', base), ('row', step), ('exit', exit)):
        enc.obligations(name, pairs)
    # A tag table makes tensor symbols inspectable and fixes their meanings
    # when the certificate is regenerated against another program or hint.
    out = ['import Base', 'import ./Relational.bend as R', '', f'# Problem {context!r}']
    out.extend(f'# {index} {tag!r}' for tag, index in enc.tags.items())
    out.extend(enc.lines)
    out.extend("""def base_ok() -> {initialA(0n) == initialB(0n) : R.Term}:
  {==}

def step_ok(+t: Nat) -> {rowA(t) == rowB(t) : R.Term}:
  {==}

def exit_ok(+t: Nat) -> {exitA(t) == exitB(t) : R.Term}:
  {==}

def stateA(+t: Nat) -> R.Term:
  R.prefix(~rowA, initialA(0n), t)

def stateB(+t: Nat) -> R.Term:
  R.prefix(~rowB, initialB(0n), t)

law equivalent:
  for +n: Nat
  {R.Pair{stateA(n), exitA(n)} == R.Pair{stateB(n), exitB(n)} : R.Term}

def equivalent(n):
  states = R.prefix_eq(~rowA, ~rowB, ~step_ok, initialA(0n), initialB(0n), base_ok(), n)
  R.pair_eq(stateA(n), stateB(n), exitA(n), exitB(n), states, exit_ok(n))
""".splitlines())
    return '\n'.join(out) + '\n'


def check(base, step, exit, *, counter, context='', proof=None, timeout=60):
    """Each step pair is an appended row evaluated under the claimed invariant."""
    try:
        generated = _certificate(base, step, exit, counter, context)
    except Unsupported as e:
        return Result(False, str(e))
    if proof is not None and proof != generated:
        return Result(False, 'certificate differs from the regenerated relational proof')
    bend = bend_binary()
    if not bend:
        return Result(False, 'Bend is not installed')
    ok, detail = check_generated('Equivalence.bend', generated,
                                 (('Relational.bend', LIBRARY.read_text()),), bend, timeout)
    return Result(ok, 'relational loop induction' if ok else 'relational induction failed',
                  ['equivalent'], output=detail, certificate=generated if ok else None)
