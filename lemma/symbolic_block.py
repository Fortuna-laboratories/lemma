"""Checked assignment order and substitution for the straight-line bodies of range folds.

A finite block is translated to a stack of assignments. Bend checks that the
residual expressions supplied to the evaluator are exactly the ones produced by
symbolic execution of that block. Its block_sound theorem quantifies over every
interpretation of the pure operations and every initial valuation. Tensor
primitive semantics, name-to-slot encoding and helper evaluation are bridges
to the structured interpreter. Mutable histories have distinct owners.
"""
from dataclasses import dataclass
from pathlib import Path

from . import control, prove, relational_terms as rt
from .relational_eval import ListValue
from .source import Unsupported


LIBRARY = Path(__file__).with_name('bend') / 'SymbolicBlock.bend'


def _need(condition, reason):
    if not condition:
        raise Unsupported(reason)


def _leaves(target):
    if type(target) is str:
        yield target
    elif type(target) is tuple and target:
        for item in target:
            yield from _leaves(item)
    else:
        raise Unsupported('expected a local or nonempty unpacking target')


def _free(expr, bound=frozenset()):
    if expr.op == 'local':
        return set() if expr.arg in bound else {expr.arg}
    if expr.op == 'map':
        iterable, body = expr.args
        return _free(iterable, bound) | _free(body, bound | set(_leaves(expr.arg)))
    return set().union(*(_free(a, bound) for a in expr.args))


def _source_expr(expr):
    if expr.op in ('list', 'tuple') and len(expr.args) == 1 and expr.args[0].op == 'map':
        names = tuple(sorted(_free(expr)))
        return control.Expr('$comprehension', tuple(control.Expr('local', arg=n) for n in names), (expr, names))
    _need(expr.op != 'append' and not expr.op.startswith('$'), 'unexpected nested effect in symbolic block')
    return control.Expr(expr.op, tuple(_source_expr(a) for a in expr.args), expr.arg)


def _number_locals(expr, binder):
    if expr.op == 'local':
        _need(not expr.args and expr.arg in binder, 'unbound local in symbolic block')
        return control.Expr('$slot', arg=binder[expr.arg])
    return control.Expr(expr.op, tuple(_number_locals(a, binder) for a in expr.args), expr.arg)


def _resolve(expr, prior):
    if expr.op == '$slot':
        i = expr.arg
        return prior[-1 - i] if i < len(prior) else control.Expr('$slot', arg=i - len(prior))
    return control.Expr(expr.op, tuple(_resolve(a, prior) for a in expr.args), expr.arg)


class _Encoder:
    """Serialize shared expression DAGs with type-distinct operator labels."""
    def __init__(self):
        self.lines = []
        self.tags = {}
        self.nodes = {}
        self.ids = {}

    def node(self, body):
        if body not in self.nodes:
            name = f'e{len(self.nodes)}'
            self.nodes[body] = name
            self.lines.extend((f'def {name}() -> S.Expr:', f'  {body}', ''))
        return self.nodes[body] + '()'

    def term(self, e):
        if id(e) in self.ids:
            return self.ids[id(e)]
        if e.op == '$slot':
            result = self.node(f'S.Local{{{e.arg}n}}')
        else:
            label = (e.op, type(e.arg).__name__, repr(e.arg), len(e.args))
            tag = self.tags.setdefault(label, len(self.tags) + 1)
            args = [self.term(a) for a in e.args]
            if not args:
                result = self.node(f'S.Atom{{{tag}n}}')
            elif len(args) == 2:
                result = self.node(f'S.Op{{{tag}n, {args[0]}, {args[1]}}}')
            else:
                tail = 'S.Atom{0n}'
                for arg in reversed(args[1:]):
                    tail = self.node(f'S.Op{{0n, {arg}, {tail}}}')
                result = self.node(f'S.Op{{{tag}n, {args[0]}, {tail}}}')
        self.ids[id(e)] = result
        return result


@dataclass
class Summary:
    names: tuple
    # In source order, including a temporary for the result of each unpack.
    targets: list
    source: list
    instructions: list
    residuals: list
    appends: dict

    def certificate(self):
        enc = _Encoder()
        named = 'S.EndNamed{}'
        for name, expr in reversed(self.source):
            named = f'S.Assign{{{name}n, {enc.term(expr)}, {named}}}'
        program = 'S.EndBlock{}'
        for expr in reversed(self.instructions):
            program = f'S.Bind{{{enc.term(expr)}, {program}}}'
        summary = 'S.Entry{}'
        for expr in self.residuals:
            summary = f'S.Push{{{enc.term(expr)}, {summary}}}'
        lines = ['import Base', 'import ./SymbolicBlock.bend as S', '',
                 f'# Input slots {self.names!r}', f'# Assignments {self.targets!r}']
        lines.extend(f'# {tag} {label!r}' for label, tag in enc.tags.items())
        lines += enc.lines + ['def source() -> S.NamedBlock:', f'  {named}', '',
                             'def body() -> S.Block:', f'  {program}', '',
                             'def summary() -> S.Frame<S.Expr>:', f'  {summary}', '']
        lines.extend("""def names_checked() -> {S.lower(source(), S.Entry{}) == body() : S.Block}:
  {==}

def residuals_checked() -> {S.symbolic(body(), S.Entry{}) == summary() : S.Frame<S.Expr>}:
  {==}

def stack_summary(~V: Data, ~input: Nat -> V, ~atom: Nat -> V, ~op: Nat -> V -> V -> V) ->
    {S.denote(~V, ~input, ~atom, ~op, summary()) ==
     S.run(~V, ~input, ~atom, ~op, body(), S.Entry{}) : S.Frame<V>}:
  %residuals_checked() : {S.denote(~V, ~input, ~atom, ~op, _) ==
    S.run(~V, ~input, ~atom, ~op, body(), S.Entry{}) : S.Frame<V>}
  S.block_sound(~V, ~input, ~atom, ~op, body(), S.Entry{})

law executable_summary:
  for ~V: Data
  for ~input: Nat -> V
  for ~atom: Nat -> V
  for ~op: Nat -> V -> V -> V
  {S.denote(~V, ~input, ~atom, ~op, summary()) ==
   S.named_run(~V, ~input, ~atom, ~op, source(), S.Initial{}) : S.Frame<V>}

def executable_summary(V, input, atom, op):
  actual = S.named_run(~V, ~input, ~atom, ~op, source(), S.Initial{})
  %stack_summary(~V, ~input, ~atom, ~op) : {_ == actual : S.Frame<V>}
  %names_checked() : {S.run(~V, ~input, ~atom, ~op, _, S.Entry{}) == actual : S.Frame<V>}
  S.lower_sound(~V, ~input, ~atom, ~op, source(), S.Initial{})
""".splitlines())
        return '\n'.join(lines) + '\n'

    def check(self, timeout=None):
        from . import sequence_certificate
        source, library = self.certificate(), LIBRARY.read_text()
        audit = sequence_certificate.active.get()
        if timeout is None:
            timeout = getattr(audit, 'timeout', 60)
        ok, detail = prove.check_generated('Block.bend', source, ((LIBRARY.name, library),),
                                           prove.bend_binary(), timeout)
        if ok and audit is not None:
            audit.add_block(source, library)
        return ok, detail


def prepare(body, entry_names, histories=(), carried=()):
    """Derive a block and its proposed residuals from actual named control.Bind nodes."""
    names = tuple(sorted(entry_names))
    _need(len(set(names)) == len(names), 'duplicate entry slot')
    # Negative positions address the initial valuation after popping the local frame.
    available = {name: -i - 1 for i, name in enumerate(names)}
    aligned = histories is not None
    histories, carried = set(histories or ()), set(carried)
    identifiers = {name: i for i, name in enumerate(names)}
    source, instructions, residuals, targets, appends = [], [], [], [], {}

    def push(target, expr):
        n = len(instructions)
        key = ('unpack', n) if target is None else target
        raw = _number_locals(expr, identifiers)
        resolved = _number_locals(expr, {k: n - off - 1 for k, off in available.items()})
        name = identifiers.setdefault(key, len(identifiers))
        source.append((name, raw))
        instructions.append(resolved)
        residuals.append(_resolve(resolved, residuals))
        targets.append(target)
        available[key] = n
        return key

    def unpack(target, parent):
        if type(target) is tuple:
            for i, child in enumerate(target):
                src = control.Expr('local', arg=parent)
                projection = control.Expr('$field', (src,), (i, len(target)))
                key = push(child if type(child) is str else None, projection)
                if type(child) is tuple:
                    unpack(child, key)

    for stmt in body:
        _need(isinstance(stmt, control.Bind), 'expected assignments in an aligned step')
        target, expr = stmt.target, stmt.value
        writes = set(_leaves(target))
        if expr.op == 'append' or type(target) is str and target in histories:
            _need(type(target) is str and (not aligned or target in histories and target not in appends) and
                  expr.op == 'append' and len(expr.args) == 2 and
                  expr.args[0] == control.Expr('local', arg=target), 'history must append exactly one row')
            children = tuple(_source_expr(a) for a in expr.args)
            appends[target] = len(instructions)
            push(target, control.Expr('$append', children))
        else:
            _need(not aligned or writes.isdisjoint(histories) and writes.intersection(names) <= carried,
                  'loop carries an undeclared value')
            rhs = _source_expr(expr)
            n = push(target if type(target) is str else None, rhs)
            unpack(target, n)
    _need(not aligned or set(appends) == histories, 'every history must advance at the cutpoint')
    return Summary(names, targets, source, instructions, residuals, appends)


def _cells(value):
    if isinstance(value, ListValue):
        yield value
    elif type(value) is tuple:
        for item in value:
            yield from _cells(item)


def _evaluate(ev, summary, env):
    ok, detail = summary.check()
    _need(ok, 'symbolic block proof failed: ' + detail[:500])
    inputs = tuple(env[k] for k in summary.names)
    memo = {}

    def value(e):
        if id(e) in memo:
            return memo[id(e)]
        if e.op == '$slot':
            result = inputs[e.arg]
        else:
            args = tuple(value(a) for a in e.args)
            if e.op == '$append':
                old, row = args
                _need(isinstance(old, ListValue) and isinstance(row, rt.Term), 'expected a history and tensor row')
                result = ListValue(rt.append(old.seq, row, ev.bounds))
            elif e.op == '$field':
                packed, = args
                i, arity = e.arg
                _need(type(packed) is tuple and len(packed) == arity, 'unpacking arity differs')
                result = packed[i]
            else:
                # The operation interpretation is pure. A helper may allocate
                # its own histories, but may not append to an argument.
                cells = [(cell, cell.seq) for arg in args for cell in _cells(arg)]
                if e.op == '$comprehension':
                    original, names = e.arg
                    result = ev.expr(original, dict(zip(names, args, strict=True)))
                else:
                    locals_ = dict(enumerate(args))
                    refs = tuple(control.Expr('local', arg=i) for i in locals_)
                    result = ev.expr(control.Expr(e.op, refs, e.arg), locals_)
                _need(all(cell.seq == old for cell, old in cells), 'helper mutates a history argument')
        memo[id(e)] = result
        return result

    # Evaluate all assignments, even a dead local, to preserve definedness
    # checks made by the underlying expression evaluator.
    for k, rhs, expr in zip(summary.targets, summary.instructions, summary.residuals, strict=True):
        result = value(expr)
        appended = value(expr.args[1]) if rhs.op == '$append' else None
        yield k, result, appended


def assignments(ev, body, env):
    """Check all ordinary assignments between two synchronization points."""
    if not body:
        return
    summary = prepare(body, env, histories=None)
    owners = {id(v): k for k, v in env.items() if isinstance(v, ListValue)}
    _need(len(owners) == sum(isinstance(v, ListValue) for v in env.values()),
          'aliased input histories between cutpoints')
    for k, result, _ in _evaluate(ev, summary, env):
        if k is None:
            _need(not any(_cells(result)), 'unpacking a tuple containing mutable histories')
            continue
        if isinstance(env.get(k), ListValue):
            owners.pop(id(env[k]), None)
        if isinstance(result, ListValue):
            _need(id(result) not in owners, 'a history has more than one owner')
            owners[id(result)] = k
        else:
            _need(not any(_cells(result)), 'history escapes to a container')
        env[k] = result


def transfer(ev, fold, entry, index, slots):
    """Use only the summary that Bend checked, evaluated at this symbolic cutpoint."""
    histories = {name: v for name, v in entry.items() if isinstance(v, ListValue)}
    _need(type(fold.target) is str and fold.target not in entry and
          len({id(v) for v in histories.values()}) == len(histories), 'invalid iteration or aliased history')
    env = {**entry, fold.target: index}
    summary = prepare(fold.body, env, histories, slots)
    results = {}
    writes = {}
    for k, result, appended in _evaluate(ev, summary, env):
        if appended is not None:
            results[k] = appended
            writes[k] = result
        else:
            _need(not any(_cells(result)), 'history escapes to a temporary in an aligned step')
            if k in slots:
                _need(isinstance(result, rt.Term), 'expected a carried tensor value')
                writes[k] = result
    for k, result in writes.items():
        if k in histories:
            histories[k].seq = result.seq
        else:
            entry[k] = result
    return results
