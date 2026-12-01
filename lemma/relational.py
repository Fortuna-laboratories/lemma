"""Align two finite folds after each emitted row. Check proposed histories on the actual IR."""
import ast
import json
from dataclasses import dataclass

from . import control, relational_proof
from . import relational_terms as rt
from .prove import Result
from .relational_eval import Evaluator, ListValue, Range, Rows, Seq
from .source import Unsupported
from .structured_proposal import Reader


def _require(test, reason):
    if not test:
        raise Unsupported(reason)


@dataclass
class Obligations:
    rows: dict
    base: list
    step: list
    output: rt.Term


def _iterations(ev, fold, env, n, t):
    domain = ev.expr(fold.iterable, env)
    _require(isinstance(domain, Range), 'alignment requires range')
    if domain.start == rt.lit(0) and domain.stop == n:
        return t
    if domain.start == rt.lit(1) and domain.stop == rt.succ(n):
        return rt.succ(t)
    raise Unsupported('loop must visit exactly the N input positions')


def _step(ev, fold, env, lists, index):
    # Every side is run in its own frame. Observe each actual append, including
    # updates read later in the same step. Reject hidden changes to a carried list.
    local = env.copy()
    local.update({k: ListValue(seq) for k, seq in lists.items()})
    cells = {k: local[k] for k in lists}
    local[fold.target] = index
    rows = {}
    for s in fold.body:
        _require(isinstance(s, control.Bind), 'expected assignments in the aligned loop')
        v = s.value
        if isinstance(s.target, str) and s.target in lists:
            name = s.target
            _require(name not in rows and v.op == 'append' and len(v.args) == 2 and
                     v.args[0] == control.Expr('local', arg=name), 'each history must append one row')
            item = ev.expr(v.args[1], local)
            _require(isinstance(item, rt.Term), 'expected a tensor row')
            rows[name] = item
            cells[name].seq = rt.append(cells[name].seq, item, ev.bounds)
        else:
            def fresh(k):
                return all(map(fresh, k)) if isinstance(k, tuple) else k not in env and k != fold.target
            _require(fresh(s.target), 'unsupported loop-carried assignment')
            ev.block((s,), local)
    _require(rows.keys() == lists.keys(), 'every history must advance on each iteration')
    for k in lists:
        _require(local[k] is cells[k] and cells[k].seq == rt.append(lists[k], rows[k], ev.bounds),
                 'history was mutated outside its declared append')
    return rows


def _obligations(program, original, aligned, patterns, reference_rows, n, t):
    j = rt.var('position')
    token = rt.Term('input_row', (j,), 0)
    inputs = Rows(rt.tabulate(n, j, token))
    reader = Reader(original)
    rows, base, steps = {}, [], []

    def loop(ev, fold, env):
        _require(fold.target == aligned and fold.target not in env and not fold.otherwise,
                 'alignment must name the fresh induction variable of the outer fold')
        index = _iterations(ev, fold, env, n, t)
        lists = {k: v for k, v in env.items() if isinstance(v, ListValue)}
        _require(lists and len({id(v) for v in lists.values()}) == len(lists), 'expected distinct histories')
        _require(all(v is None or isinstance(v, (Rows, rt.Term, ListValue)) for v in env.values()),
                 'unsupported live loop state')
        _require(all(v.seq == rt.empty() for v in lists.values()), 'histories must start empty')
        base.extend((v.seq, rt.empty()) for v in lists.values())
        with ev.assuming((rt.succ(t), n)):
            if patterns is None:
                # Infer a reference row template. It must still pass the actual
                # arbitrary-prefix step below, so this guess carries no authority.
                rows.update(_step(ev, fold, env, {k: rt.empty() for k in lists}, index))
            else:
                _require(type(patterns) is dict and patterns.keys() == lists.keys(),
                         'invariant must describe every candidate history')
                for k, rule in patterns.items():
                    _require(type(rule) is dict, 'invalid history rule')
                    if set(rule) == {'history'} and rule['history'] in reference_rows:
                        rows[k] = reference_rows[rule['history']]
                    elif set(rule) == {'map'} and type(rule['map']) is str:
                        expr = reader.expr(ast.parse(rule['map'], mode='eval').body)
                        hint_eval = Evaluator(original, bounds=ev.bounds)
                        value = hint_eval.expr(expr, {'row': rt.at(inputs.seq, t, ev.bounds)})
                        _require(isinstance(value, rt.Term), 'invariant expression must produce a row')
                        rows[k] = value
                    else:
                        raise Unsupported('unknown invariant expression')
            histories = {k: rt.tabulate(t, t, row) for k, row in rows.items()}
            actual = _step(ev, fold, env, histories, index)
            steps.extend((rt.normalize(actual[k], ev.bounds), rt.normalize(rows[k], ev.bounds)) for k in lists)
        for k in lists:
            lists[k].seq = rt.tabulate(n, t, rows[k])

    evaluator = Evaluator(program, on_fold=loop)
    args = (inputs, *(None for _ in program.functions[0].params[1:]))
    output = evaluator.call(0, args)
    _require(evaluator.on_fold is None and isinstance(output, Seq), 'expected a tuple of output rows')
    return Obligations(rows, base, steps, rt.normalize(output.seq))


def supports_reference(program):
    for fold in program.functions[0].body:
        if isinstance(fold, control.Fold):
            try:
                _obligations(program, program, fold.target, None, {}, rt.var('length'), rt.var('iteration'))
                return True
            except (ValueError, KeyError, TypeError, IndexError, RecursionError):
                return False
    return False


def check(spec, candidate, invariant, proof=None, timeout=60):
    """Equality on shape-compatible real [batch, length, channel] inputs and pure helpers."""
    try:
        _require(isinstance(spec, control.Program) and isinstance(candidate, control.Program),
                 'relational checking requires two structured specifications')
        _require(spec.functions[0].params == candidate.functions[0].params, 'entry arguments differ')
        _require(type(invariant) is dict and set(invariant) == {'align', 'invariant'}, 'invalid alignment hint')
        align = invariant['align']
        _require(type(align) is list and len(align) == 2 and all(type(k) is str for k in align),
                 'expected two loop variable names')
        n, t = rt.var('length'), rt.var('iteration')
        a = _obligations(spec, spec, align[0], None, {}, n, t)
        b = _obligations(candidate, spec, align[1], invariant['invariant'], a.rows, n, t)
        return relational_proof.check(a.base + b.base, a.step + b.step,
                                      [(rt.subst(a.output, n, t), rt.subst(b.output, n, t))],
                                      counter=t, context=repr((spec, candidate, json.dumps(invariant, sort_keys=True))), proof=proof,
                                      timeout=timeout)
    except (ValueError, KeyError, TypeError, IndexError, SyntaxError, RecursionError) as e:
        return Result(False, str(e))
