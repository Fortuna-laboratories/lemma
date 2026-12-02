"""Bend certificates for invariant checks at aligned program points.

The Python symbolic executor selects cutpoints and translates them into
initiation, preservation and observation obligations. Bend checks their
equalities. Product certificates replay each short traversal and prove
the peeled range decomposition for arbitrary loop bodies and states.
The caller also certifies the supported block, bounds and rewrite steps.
"""
from pathlib import Path

from . import fold_coverage
from .prove import Result, bend_binary, check_generated
from .relational_terms import Term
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
    def __init__(self, counter, length):
        self.counter = counter
        self.length = length
        self.binders = '+t: Nat' if length is None else '+size: Nat, +t: Nat'
        self.args = 't' if length is None else 'size, t'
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
        if value == self.length:
            return 'R.Size{size}'
        if id(value) in self.encoded:
            return self.encoded[id(value)]
        tag = value.op, _tag(value.arg)
        index = self.tags.setdefault(tag, len(self.tags))
        children = tuple(self.term(child) for child in value.args)
        key = index, children
        if key not in self.nodes:
            name = f'node{len(self.nodes)}'
            self.nodes[key] = name
            self.lines.extend((f'def {name}({self.binders}) -> R.Term:',
                               f'  R.Op{{{index}n, {self.pack(children)}}}', ''))
        result = f'{self.nodes[key]}({self.args})'
        self.encoded[id(value)] = result
        return result

    def obligations(self, name, pairs):
        for side, label in enumerate(('A', 'B')):
            values = [self.term(pair[side]) for pair in pairs]
            self.lines.extend((f'def {name}{label}({self.binders}) -> R.Term:',
                               '  ' + self.pack(values), ''))


# Keep existing append-only certificates replayable from disk.
_HISTORY = """def base_ok() -> {initialA(0n) == initialB(0n) : R.Term}:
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
"""

_PRODUCT = """# size is the length parameter for the unbounded case. cuts counts synchronized steps.
# The transfer and domain checks in the symbolic executor produce the normalized obligations.
def base_ok(+size: Nat) -> {initialA(size, 0n) == initialB(size, 0n) : R.Term}:
  {==}

def step_ok(+size: Nat, +t: Nat) -> {preserveA(size, t) == preserveB(size, t) : R.Term}:
  {==}

def exit_ok(+size: Nat, +t: Nat) -> {exitA(size, t) == exitB(size, t) : R.Term}:
  {==}

law equivalent:
  for +size: Nat
  for +cuts: Nat
  {R.product_trace(~preserveA, ~exitA, initialA(size, 0n), size, cuts) ==
   R.product_trace(~preserveB, ~exitB, initialB(size, 0n), size, cuts) : R.Term}

def equivalent(size, cuts):
  R.product_eq(~preserveA, ~preserveB, ~step_ok,
               ~exitA, ~exitB, ~exit_ok,
               initialA(size, 0n), initialB(size, 0n), base_ok(size), size, cuts)
"""


def _certificate(base, step, exit, counter, context, length, schedule=None):
    if not base or not step or not exit:
        raise Unsupported('product induction requires initiation, preservation and exit obligations')
    product = length is not None
    enc = _Encoder(counter, length)
    transition = 'preserve' if product else 'row'
    for name, pairs in (('initial', base), (transition, step), ('exit', exit)):
        enc.obligations(name, pairs)
    # A tag table makes tensor symbols inspectable and fixes their meanings
    # when the certificate is regenerated against another program or hint.
    out = ['import Base', 'import ./Relational.bend as R', '', f'# Problem {context!r}']
    if schedule is not None:
        if not product or len(exit) != schedule.threshold + 1:
            raise Unsupported('expected one observation per boundary and one steady-state observation')
        out.insert(2, 'import ./Fold.bend as F')
    out.extend(f'# {index} {tag!r}' for tag, index in enc.tags.items())
    out.extend(enc.lines)
    out.extend((_PRODUCT if product else _HISTORY).splitlines())
    if schedule is not None:
        out.extend(fold_coverage.generate(schedule))
    return '\n'.join(out) + '\n'


def _check(base, step, exit, *, counter, context, proof, timeout, length, schedule=None):
    try:
        generated = _certificate(base, step, exit, counter, context, length, schedule)
    except Unsupported as e:
        return Result(False, str(e))
    if proof is not None and proof != generated:
        # A saved pre-coverage certificate still has to pass today's gates.
        if schedule is None or proof != _certificate(base, step, exit, counter, context, length):
            return Result(False, 'certificate differs from the regenerated relational proof')
    bend = bend_binary()
    if not bend:
        return Result(False, 'Bend is not installed')
    dependencies = [('Relational.bend', LIBRARY.read_text())]
    if schedule is not None:
        dependencies.append(('Fold.bend', fold_coverage.LIBRARY.read_text()))
    ok, detail = check_generated('Equivalence.bend', generated, tuple(dependencies), bend, timeout)
    return Result(ok, 'relational loop induction' if ok else 'relational induction failed',
                  ['equivalent'], output=detail, certificate=generated if ok else None)


def check(base, step, exit, *, counter, context='', proof=None, timeout=60):
    """For an append-only history the executor derives one new row per slot."""
    if len(base) != len(step):
        return Result(False, 'history induction requires an initial value and new row per slot')
    return _check(base, step, exit, counter=counter, context=context, proof=proof, timeout=timeout, length=None)


def check_product(base, step, exit, *, counter, length, context='', proof=None, timeout=60, schedule=None):
    """Check all normalized obligations produced by a product traversal."""
    if length == counter or not all(isinstance(v, Term) and v.op == 'var' for v in (length, counter)):
        return Result(False, 'product induction needs independent length and cutpoint variables')
    return _check(base, step, exit, counter=counter, context=context, proof=proof,
                  timeout=timeout, length=length, schedule=schedule)
