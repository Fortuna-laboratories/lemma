"""Generate an end-to-end induction for unpeeled row maps from both named IR programs.

Each function initializes owned lists, visits x[:, i] for i in range(N),
and returns tuple(one_history). Temporaries may be rebound. An auxiliary cache
can store a value computed on the current iteration and supply its newest row.
Pure tensor primitives retain their tags and argument order across programs.
"""
from pathlib import Path

from . import control as ir, fold_coverage, prove, symbolic_block


LIBRARY = Path(__file__).with_name('bend') / 'SymbolicLoop.bend'
_ROW = ir.Expr('$slot', arg=0)
_EMPTY = ir.Expr('list', (ir.Expr('pack'),))
_NULL = ir.Expr('literal')
_FULL = ir.Expr('slice', (_NULL, _NULL, _NULL))
_OPS = frozenset(('literal', 'capture', 'add', 'sub', 'mul', 'div', 'neg', 'mean', 'sum',
                  'linear', 'affine', 'maximum', 'sqrt', 'exp', 'log', 'relu'))


class _OutsideFragment(Exception):
    pass


def _require(test):
    if not test:
        raise _OutsideFragment()


def _is_int(e, n):
    return e.op == 'literal' and not e.args and type(e.arg) is int and e.arg == n


class _Loop:
    def __init__(self, p):
        fn = p.functions[0]
        _require(len(fn.params) == 1 and len(fn.body) >= 3)
        x = fn.params[0]
        pre, fold, ret = fn.body[:-2], fn.body[-2], fn.body[-1]
        _require(isinstance(fold, ir.Fold) and type(fold.target) is str and not fold.otherwise and
                 all(isinstance(s, ir.Bind) and type(s.target) is str and s.value == _EMPTY for s in pre))
        names = {s.target for s in pre}
        _require(len(names) == len(pre) and x != fold.target and not names.intersection((x, fold.target)))
        self.ids = {s.target: i + 1 for i, s in enumerate(pre)}
        local = lambda k: ir.Expr('local', arg=k)
        extent = ir.Expr('index', (ir.Expr('shape', (local(x),)), ir.Expr('literal', arg=1)))
        args = fold.iterable.args
        _require(fold.iterable.op == 'range' and (len(args) == 1 or len(args) == 2 and _is_int(args[0], 0)) and
                 len(args[-1].args) == 2 and _is_int(args[-1].args[1], 1) and args[-1] == extent)
        _require(isinstance(ret, ir.Return) and ret.value.op == 'tuple' and len(ret.value.args) == 1)
        out = ret.value.args[0]
        _require(out.op == 'local' and out.arg in names)
        self.output = self.ids[out.arg]
        self.pre = [(self.ids[s.target], ir.Expr('$empty')) for s in pre]
        token = ir.Expr('index', (local(x), ir.Expr('pack', (_FULL, local(fold.target)))))
        seen = set()
        self.body = []

        def expression(e):
            if e == token:
                return _ROW
            if e.op == 'local':
                _require(e.arg in self.ids and e.arg not in names and not e.args)
                return ir.Expr('$slot', arg=self.ids[e.arg])
            if e.op == 'index' and len(e.args) == 2:
                target, i = e.args
                _require(target.op == 'local' and target.arg in seen and
                         (_is_int(i, -1) or i.op == 'neg' and len(i.args) == 1 and _is_int(i.args[0], 1)))
                return ir.Expr('$last', (ir.Expr('$slot', arg=self.ids[target.arg]),))
            _require(e.op in _OPS)
            return ir.Expr(e.op, tuple(expression(a) for a in e.args), e.arg)

        for s in fold.body:
            _require(isinstance(s, ir.Bind) and type(s.target) is str and s.target not in (x, fold.target))
            k, e = s.target, s.value
            if k in names:
                _require(k not in seen and e.op == 'append' and len(e.args) == 2 and e.args[0] == local(k))
                expr = ir.Expr('$append', (ir.Expr('$slot', arg=self.ids[k]), expression(e.args[1])))
                seen.add(k)
            else:
                expr = expression(e)
                self.ids.setdefault(k, len(self.ids) + 1)
            self.body.append((self.ids[k], expr))
        _require(seen == names)


_DECL = '~V: Data, ~row: Nat -> V, ~constant: Nat -> V, ~op: Nat -> L.Value<V> -> L.Value<V> -> V'
_ARGS = '~V, ~row, ~constant, ~op'
_STATE = 'S.Store<L.Value<V>>'
_MACHINE = ('~L.Value<V>, ~(k => L.unbound(~V, k)), ~(k => L.atom(~V, ~constant, k)), '
            '~(k => a => b => L.apply(~V, ~op, k, a, b))')


def certificate(spec, candidate):
    """Return None outside the syntax above. For eligible bodies the proof must check."""
    try:
        cases = (_Loop(spec), _Loop(candidate))
    except _OutsideFragment:
        return None
    enc = symbolic_block._Encoder()
    for name, arity in [('$append', 2), ('$last', 1), ('$empty', 0)]:
        label = name, 'NoneType', 'None', arity
        enc.tags[label] = len(enc.tags) + 1
    definitions = []
    for side, loop in zip('AB', cases, strict=True):
        definitions.append(f'# {side} local names {loop.ids!r}. Slot 0 supplies the current input row.')
        for name, body in [('init', loop.pre), ('body', loop.body)]:
            code = 'S.EndNamed{}'
            for k, e in reversed(body):
                code = f'S.Assign{{{k}n, {enc.term(e)}, {code}}}'
            definitions.extend([f'def {name}{side}() -> S.NamedBlock:', f'  {code}', ''])
        definitions.extend(f"""def start{side}({_DECL}) -> {_STATE}:
  L.execute({_MACHINE}, init{side}(), S.Initial{{}})

def step{side}({_DECL}, +i: Nat, s: {_STATE}) -> {_STATE}:
  L.execute({_MACHINE}, body{side}(), S.Write{{0n, L.Datum{{row(i)}}, s}})

def observe{side}({_DECL}, s: {_STATE}) -> L.Value<V>:
  S.named_read(~L.Value<V>, ~(k => L.unbound(~V, k)), s, {loop.output}n)

def program{side}({_DECL}, n: Nat) -> L.Value<V>:
  end = F.run(~{_STATE}, ~(+i => s => step{side}({_ARGS}, i, s)), n, 0n, start{side}({_ARGS}))
  observe{side}({_ARGS}, end)
""".splitlines())
    decl = ['import Base', 'import ./SymbolicBlock.bend as S', 'import ./SymbolicLoop.bend as L',
            'import ./Fold.bend as F', '# tuple(history) observes all rows in append order.',
            f'# Reference {spec.functions[0]!r}', f'# Candidate {candidate.functions[0]!r}']
    decl.extend(f'# {tag} {label!r}' for label, tag in enc.tags.items())
    out = decl + enc.lines + definitions
    out.extend(f"""def next_output({_DECL}, +i: Nat, old: L.Value<V>) -> L.Value<V>:
  seeded = {{S.Write{{{cases[0].output}n, old, S.Initial{{}}}} : {_STATE}}}
  observeA({_ARGS}, stepA({_ARGS}, i, seeded))

def invariant({_DECL}, i: Nat, +a: {_STATE}, +b: {_STATE}) -> Type:
  {{observeA({_ARGS}, a) == observeB({_ARGS}, b) : L.Value<V>}}

def preserve({_DECL}, +i: Nat, +a: {_STATE}, +b: {_STATE}, h: invariant({_ARGS}, i, a, b)) ->
    invariant({_ARGS}, 1n+i, stepA({_ARGS}, i, a), stepB({_ARGS}, i, b)):
  Equal.cong(L.Value<V>, L.Value<V>, y => next_output({_ARGS}, i, y),
             observeA({_ARGS}, a), observeB({_ARGS}, b), h)

law same_outputs:
  for ~V: Data
  for ~row: Nat -> V
  for ~constant: Nat -> V
  for ~op: Nat -> L.Value<V> -> L.Value<V> -> V
  for +n: Nat
  {{programA({_ARGS}, n) == programB({_ARGS}, n) : L.Value<V>}}

def same_outputs(V, row, constant, op, n):
  F.same_observation(~{_STATE}, ~{_STATE}, ~L.Value<V>,
    ~(+i => s => stepA({_ARGS}, i, s)), ~(+i => s => stepB({_ARGS}, i, s)),
    ~(+i => a => b => invariant({_ARGS}, i, a, b)),
    ~(+i => +a => +b => h => preserve({_ARGS}, i, a, b, h)),
    ~(s => observeA({_ARGS}, s)), ~(s => observeB({_ARGS}, s)), ~(+i => +a => +b => h => h),
    n, 0n, startA({_ARGS}), startB({_ARGS}), {{==}})
""".splitlines())
    return '\n'.join(out) + '\n'


def check(spec, candidate, verdict, timeout=60):
    if not verdict.ok:
        return verdict
    source = certificate(spec, candidate)
    if source is None:
        return verdict
    files = {p.name: p.read_text() for p in (LIBRARY, symbolic_block.LIBRARY, fold_coverage.LIBRARY)}
    ok, detail = prove.check_generated('RowLoops.bend', source, tuple(files.items()), prove.bend_binary(), timeout)
    if not ok:
        return prove.Result(False, 'named row-loop induction failed', output=detail)
    verdict.auxiliary_files.update(files)
    verdict.auxiliary_files['RowLoops.bend'] = source
    verdict.laws.append('same_outputs')
    return verdict
