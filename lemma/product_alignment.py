"""Synchronize two finite range folds after a checked number of independent steps.

A schedule peels a constant number of iterations on each side. For short inputs
we evaluate the whole (bounded) path symbolically. For all remaining lengths
we establish equality at entry, after one arbitrary paired step and at exit.
"""
import ast
import json
from dataclasses import dataclass

from . import control, fold_coverage, public_history, relational_proof
from . import relational_terms as rt
from .product_state import value as invariant_value
from .prove import Result
from .relational_eval import Evaluator, ListValue, Rows, Seq
from .source import Unsupported
from .structured_proposal import Reader


# Bound proof construction (peeling and small-length cases), not the input length.
_MAX_PEEL = 32


def _need(condition, reason):
    if not condition:
        raise Unsupported(reason)


def _guard(ev, expr, env):
    _need(expr.op in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') and len(expr.args) == 2,
          'expected a guard comparing sequence lengths')
    x, y = (ev.expr(a, env) for a in expr.args)
    _need(all(isinstance(v, rt.Term) and rt._nat(v) for v in (x, y)), 'expected natural guard operands')
    if expr.op in ('gt', 'ge'):
        x, y = y, x
    if expr.op in ('eq', 'ne'):
        if rt._le(x, y, ev.bounds) and rt._le(y, x, ev.bounds):
            return expr.op == 'eq'
        if rt._le(rt.succ(x), y, ev.bounds) or rt._le(rt.succ(y), x, ev.bounds):
            return expr.op == 'ne'
    else:
        strict = expr.op in ('lt', 'gt')
        if rt._le(rt.succ(x) if strict else x, y, ev.bounds):
            return True
        if rt._le(y if strict else rt.succ(y), x, ev.bounds):
            return False
    raise Unsupported('length case does not decide the proposed guard')


def _block(ev, stmts, env):
    from . import symbolic_block
    pending = []
    for stmt in stmts:
        if isinstance(stmt, control.If):
            symbolic_block.assignments(ev, pending, env)
            pending.clear()
            _block(ev, stmt.body if _guard(ev, stmt.guard, env) else stmt.otherwise, env)
        else:
            _need(isinstance(stmt, control.Bind), 'expected straight-line assignments between cutpoints')
            pending.append(stmt)
    symbolic_block.assignments(ev, pending, env)


def _range_bound(ev, expr, env):
    """Signed affine endpoints are valid for range even when no tensor index is."""
    if expr.op in ('add', 'sub') and len(expr.args) == 2 and expr.arg is None:
        x, i = _range_bound(ev, expr.args[0], env)
        y, j = _range_bound(ev, expr.args[1], env)
        if y is None:
            return x, i + j if expr.op == 'add' else i - j
        if x is None and expr.op == 'add':
            return y, i + j
        raise Unsupported('range endpoint must be a length plus an integer constant')
    value = ev.expr(expr, env)
    _need(isinstance(value, rt.Term) and
          (rt._nat(value) or value.op == 'literal' and type(value.arg) is int),
          'range endpoints must be integers')
    return rt._offset(value)


@dataclass
class _Side:
    program: control.Program
    loop: control.Fold
    peel: int
    pre: tuple
    post: tuple
    output: control.Expr

    @classmethod
    def parse(cls, program, hint):
        _need(type(hint) is dict and set(hint) == {'loop', 'peel'} and type(hint['loop']) is str and
              type(hint['peel']) is int and 0 <= hint['peel'] <= _MAX_PEEL, 'invalid loop or peel count')
        body = program.functions[0].body
        folds = [i for i, stmt in enumerate(body) if isinstance(stmt, control.Fold)]
        _need(len(folds) == 1 and isinstance(body[-1], control.Return), 'expected one top-level fold and final return')
        i, = folds
        fold = body[i]
        _need(fold.target == hint['loop'] and not fold.otherwise,
              'proposed cutpoint does not identify the actual fold')
        return cls(program, fold, hint['peel'], body[:i], body[i + 1:-1], body[-1].value)

    def start(self, length, bounds=()):
        pos = rt.var('position')
        rows = Rows(rt.tabulate(length, pos, rt.Term('input_row', (pos,), 0)), input_id=0)
        params = self.program.functions[0].params
        args = dict.fromkeys(params)
        args[params[0]] = rows
        env = args.copy()
        ev = Evaluator(self.program, bounds, canonical_indices=True)
        # Drive the entry frame explicitly to intercept the actual outer fold.
        ev._active.add(0)
        _block(ev, self.pre, env)
        it = self.loop.iterable
        _need(it.op == 'range' and len(it.args) in (1, 2) and self.loop.target not in env,
              'expected a unit-stride range with a fresh counter')
        endpoints = tuple(_range_bound(ev, expr, env) for expr in it.args)
        start = (None, 0) if len(endpoints) == 1 else endpoints[0]
        return ev, env, args, (start, endpoints[-1])

    def layout(self, length):
        # This speculative evaluation only proposes a case split. Every real
        # path re-evaluates the range from its actual state and checks coverage.
        _, _, _, ((start, a), (end, b)) = self.start(length, ((rt.lit(_MAX_PEEL), length),))
        _need(start is None and end == length and 0 <= a <= _MAX_PEEL and abs(b) <= _MAX_PEEL,
              'alignment requires range(constant, length + constant)')
        return a, b

    def observe(self, ev, env):
        _block(ev, self.post, env)
        out = ev.expr(self.output, env)
        _need(isinstance(out, Seq), 'product must observe a tuple of tensor rows')
        return rt.normalize(out.seq, ev.bounds)

    def short(self, n):
        ev, env, _, ((x, start), (y, stop)) = self.start(rt.lit(n))
        _need(x is None and y is None, 'small length case requires concrete bounds')
        _need(stop - start <= 3 * _MAX_PEEL, 'small length path exceeds proof budget')
        visited = []
        for index in range(start, stop):
            visited.append(index)
            env[self.loop.target] = rt.lit(index)
            _block(ev, self.loop.body, env)
        return self.observe(ev, env), fold_coverage.Boundary(n, start, stop, tuple(visited))


def _transfer(side, ev, frame, index, slots):
    from . import symbolic_block
    return symbolic_block.transfer(ev, side.loop, frame, index, slots)


def _copy(frame):
    return {k: ListValue(v.seq) if isinstance(v, ListValue) else v for k, v in frame.items()}


def _summarize(side, start, stop_offset, length, remaining, time, patterns, reference_rows=None):
    """Symbolic transfer from one synchronization point to the next."""
    ev, frame, args, domain = side.start(length)
    length_var, length_offset = rt._offset(length)
    _need(domain == ((None, start), (length_var, length_offset + stop_offset)),
          'actual range does not agree with the proposed alignment')
    lists = {k for k, v in frame.items() if isinstance(v, ListValue)}
    _need(lists and len({id(frame[k]) for k in lists}) == len(lists), 'expected distinct histories')
    _need(all(v is None or isinstance(v, (Rows, rt.Term, ListValue)) for v in frame.values()),
          'unsupported live product state')
    _need(type(patterns) is dict, 'expected a product state invariant')
    values = {k: rule for k, rule in patterns.items() if type(rule) is dict and set(rule) == {'value'}}
    expected_histories = set() if reference_rows is None else lists
    _need(set(patterns) - values.keys() == expected_histories and
          all(isinstance(frame.get(k), rt.Term) for k in values),
          'invariant does not describe the actual loop state')
    for i in range(side.peel):
        _transfer(side, ev, frame, rt.lit(start + i), values)
    initial = _copy(frame)

    def claimed(k, t):
        return invariant_value(values[k], side.program, args, t, ev.bounds)

    # A mapped history is indexed by its list position, including any rows
    # already produced during the independent prologue.
    position = rt.var('history_index')
    mapped = {}
    initial_claim = {k: initial[k].seq for k in lists}

    def map_size(k, t):
        n = rt.normalize(rt.length(initial[k].seq), ev.bounds)
        if n.op == 'literal' and type(n.arg) is int:
            return rt.shift_index(t, n.arg)
        return rt.prim('add', (n, t))

    def at_cutpoint(t):
        env = _copy(initial)
        for k in lists:
            if k in mapped:
                env[k].seq = rt.tabulate(map_size(k, t), position, mapped[k])
            else:
                env[k].seq = rt.concat((env[k].seq, rt.tabulate(t, time, rows[k])), ev.bounds)
        env.update({k: claimed(k, t) for k in values})
        return env

    if reference_rows is not None:
        reader = Reader(side.program)
        src = args[side.program.functions[0].params[0]]
        for k in sorted(lists):
            rule = patterns[k]
            _need(type(rule) is dict, 'invalid history invariant')
            if set(rule) == {'history'} and rule['history'] in reference_rows:
                initial_claim[k] = reference_rows[rule['history']][0]
            elif set(rule) == {'map'} and type(rule['map']) is str:
                expr = reader.expr(ast.parse(rule['map'], mode='eval').body)
                with ev.assuming((rt.succ(position), length)):
                    mapped[k] = ev.expr(expr, {'row': rt.at(src.seq, position, ev.bounds)})
                _need(isinstance(mapped[k], rt.Term), 'map must describe a tensor row')
                n = map_size(k, rt.lit(0))
                _need(rt._le(n, length, ev.bounds), 'initial map exceeds the input length')
                if n.op == 'literal' and 0 <= n.arg <= _MAX_PEEL:
                    initial_claim[k] = rt.concat(tuple(rt.singleton(rt.subst(mapped[k], position, rt.lit(i)))
                                                       for i in range(n.arg)), ev.bounds)
                else:
                    initial_claim[k] = rt.tabulate(n, position, mapped[k])
            else:
                raise Unsupported('unknown product history invariant')

    index = rt.shift_index(time, start + side.peel)
    with ev.assuming((rt.succ(time), remaining)):
        if reference_rows is None:
            # Infer only a row template. Its generality is checked again below
            # with arbitrary prior histories installed at the cutpoint.
            trial = _copy(initial)
            trial.update({k: claimed(k, time) for k in values})
            rows = _transfer(side, ev, trial, index, values)
        else:
            rows = {}
            for k in lists:
                if k in mapped:
                    pos = map_size(k, time)
                    _need(rt._le(rt.succ(pos), length, ev.bounds), 'map row lacks an in-bounds index')
                    rows[k] = rt.subst(mapped[k], position, pos)
                else:
                    rows[k] = reference_rows[patterns[k]['history']][1]

        state = at_cutpoint(time)
        actual = _transfer(side, ev, state, index, values)
        pairs = [(actual[k], rows[k]) for k in sorted(lists)]
        pairs.extend((state[k], claimed(k, rt.succ(time))) for k in values)
        step = [(rt.normalize(a, ev.bounds), rt.normalize(b, ev.bounds)) for a, b in pairs]
    first = at_cutpoint(rt.lit(0))
    base = [(initial[k].seq, initial_claim[k]) for k in sorted(lists)]
    base.extend((initial[k], first[k]) for k in values)
    out = side.observe(ev, at_cutpoint(remaining))
    histories = {k: (initial[k].seq, rows[k]) for k in lists}
    return histories, [(rt.normalize(a), rt.normalize(b)) for a, b in base], step, out


def check(spec, candidate, align, patterns, proof=None, timeout=60, *, reference_invariant=None):
    """Verify the product for every length of the public rank-three tensor input."""
    try:
        _need(type(align) is dict and set(align) == {'reference', 'candidate'}, 'invalid product alignment')
        _need(spec.functions[0].params and spec.functions[0].params == candidate.functions[0].params,
              'product entry arguments differ')
        sides = (_Side.parse(spec, align['reference']), _Side.parse(candidate, align['candidate']))
        raw_length, time = rt.var('length'), rt.var('iteration')
        layouts = [side.layout(raw_length) for side in sides]
        deltas = [b - a - side.peel for side, (a, b) in zip(sides, layouts, strict=True)]
        _need(deltas[0] == deltas[1], 'aligned loops do not cover the same remaining iteration count')
        threshold = max(0, -deltas[0])
        # n = threshold + m partitions all lengths disjointly from 0..threshold-1.
        length = rt.shift_index(raw_length, threshold)
        remaining = rt.shift_index(raw_length, threshold + deltas[0])
        boundaries = [[side.short(n) for n in range(threshold)] for side in sides]
        exits = [(a[0], b[0]) for a, b in zip(*boundaries, strict=True)]
        ranges = [fold_coverage.Range(start, offset, side.peel, tuple(path for _, path in small),
                                      fold_coverage.source_endpoints(side))
                  for side, (start, offset), small in zip(sides, layouts, boundaries, strict=True)]
        schedule = fold_coverage.Alignment(threshold, threshold + deltas[0], *ranges)
        a, b = sides
        ref_patterns = {} if reference_invariant is None else reference_invariant
        rows, abase, astep, ao = _summarize(a, *layouts[0], length, remaining, time, ref_patterns)
        candidate_rows, bbase, bstep, bo = _summarize(b, *layouts[1], length, remaining, time, patterns, rows)
        exits.append((ao, bo))
        context = repr((spec, candidate, json.dumps([align, patterns, reference_invariant], sort_keys=True)))
        verdict = relational_proof.check_product(abase + bbase, astep + bstep, exits, counter=time,
                                                  length=raw_length, context=context, proof=proof,
                                                  timeout=timeout, schedule=schedule)
        public = (public_history.observed(a, rows, abase, astep),
                  public_history.observed(b, candidate_rows, bbase, bstep))
        verdict = public_history.check(verdict, public, exits[:-1], schedule, raw_length, time, timeout)
        from . import symbolic_loop
        return symbolic_loop.check(spec, candidate, verdict, timeout)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, SyntaxError, RecursionError) as e:
        return Result(False, str(e))
