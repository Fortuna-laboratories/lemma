"""Verify structured loop proposals. Replay also accepts the original history certificates."""
import ast
import json
from dataclasses import dataclass

from . import control, product_alignment, relational_proof, sequence_certificate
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
    from . import symbolic_block
    local = dict(env)
    local.update({k: ListValue(seq) for k, seq in lists.items()})
    return symbolic_block.transfer(ev, fold, local, index, ())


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
    """Eligibility for requesting a proposal. Admission separately checks both programs."""
    body = program.functions[0].body
    folds = [s for s in body if isinstance(s, control.Fold)]
    return (len(folds) == 1 and not folds[0].otherwise
            and folds[0].iterable.op == 'range'
            and any(isinstance(s, control.Bind) and s.value.op == 'append' for s in folds[0].body)
            and isinstance(body[-1], control.Return) and body[-1].value.op in ('tuple', 'concat', 'pack'))


def _exprs(e):
    yield e
    for a in e.args:
        if isinstance(a, control.Expr):
            yield from _exprs(a)


def _statements(body):
    for s in body:
        yield s
        if isinstance(s, (control.If, control.Fold, control.While)):
            yield from _statements(s.body)
            yield from _statements(s.otherwise)


def _names(target):
    return [target] if isinstance(target, str) else [n for t in target for n in _names(t)]


def _blocks(body):
    yield body
    for s in body:
        if isinstance(s, (control.If, control.Fold, control.While)):
            yield from _blocks(s.body)
            yield from _blocks(s.otherwise)


def _several(e):
    """Whether indexing this expression can leave a computed value behind."""
    if e.op == 'call':
        return True
    if e.op in ('tuple', 'list') and len(e.args) == 1:
        return _several(e.args[0])
    return e.op in ('pack', 'concat') and len(e.args) != 1


_NEWEST = (control.Expr('neg', (control.Expr('literal', arg=1),)), control.Expr('literal', arg=-1))


def screen(candidate):
    """Refuse the known ways a candidate can hide a value from the symbolic evaluator.

    The evaluator compares the values a candidate returns. A value the
    candidate computes and then drops is never compared, so an operation
    that raises there (an index, a shape) goes unseen. This refuses the ways
    we know the IR can drop a value in code the candidate runs: projecting a
    call or a tuple, a local or a parameter that is never read, and a list
    that is not returned, passed on whole, or read as its newest row right
    after each append.

    It is a syntactic screen for a route that derives no claim, not a proof.
    The evaluator behind it still never runs an opaque helper and never
    checks a shape, so a pair it lets through is accepted only on Python's
    reading of the two programs. It also refuses some equivalent candidates,
    such as one with an unread loop variable or a list read at another row.
    """
    if not isinstance(candidate, control.Program) or not candidate.functions:
        return 'not a structured program'
    reachable, order = {0}, [0]
    for index in order:
        for s in _statements(candidate.functions[index].body):
            for root in (getattr(s, 'value', None), getattr(s, 'guard', None), getattr(s, 'iterable', None)):
                for e in _exprs(root) if isinstance(root, control.Expr) else ():
                    if e.op == 'call' and type(e.arg) is int and 0 <= e.arg < len(candidate.functions) \
                            and e.arg not in reachable:
                        reachable.add(e.arg)
                        order.append(e.arg)
    for index in order:
        fn = candidate.functions[index]
        roots = [root for s in _statements(fn.body)
                 for root in (getattr(s, 'value', None), getattr(s, 'guard', None), getattr(s, 'iterable', None))
                 if isinstance(root, control.Expr)]
        read = {e.arg for root in roots for e in _exprs(root) if e.op == 'local'}
        bound = {n for s in _statements(fn.body) if isinstance(s, (control.Bind, control.Fold))
                 for n in _names(s.target)}
        dead = sorted((bound | set(fn.params if index else ())) - read)
        if dead:
            return f'{fn.name} computes {dead[0]} and never reads it'
        for root in roots:
            for e in _exprs(root):
                if e.op == 'index' and e.args and _several(e.args[0]):
                    return f'{fn.name} keeps one component of a {e.args[0].op} and drops the rest'
        # A list is whole where it is appended to, passed to a helper, or spread into a tuple.
        lists = {s.target for s in _statements(fn.body) if isinstance(s, control.Bind)
                 and isinstance(s.target, str) and s.value.op in ('list', 'append')}
        whole = set()
        for root in roots:
            for e in _exprs(root):
                if e.op in ('call', 'tuple', 'builtin_sum', 'zip_strict', 'map'):
                    whole.update(a.arg for a in e.args if isinstance(a, control.Expr) and a.op == 'local')
        for block in _blocks(fn.body):
            appended = set()
            for s in block:
                for root in (getattr(s, 'value', None), getattr(s, 'guard', None), getattr(s, 'iterable', None)):
                    for e in _exprs(root) if isinstance(root, control.Expr) else ():
                        if (e.op == 'index' and len(e.args) == 2 and e.args[0].op == 'local'
                                and e.args[0].arg in appended and e.args[1] in _NEWEST
                                and type(e.args[1].arg) is not bool):
                            whole.add(e.args[0].arg)
                if isinstance(s, control.Bind) and isinstance(s.target, str) and s.value.op == 'append':
                    appended.add(s.target)
        partial = sorted(lists - whole)
        if partial:
            return f'{fn.name} builds the list {partial[0]} and never returns or passes it whole'
    return None


def check(spec, candidate, invariant, proof=None, timeout=60):
    """Equality on shape-compatible real [batch, length, channel] inputs and pure helpers.

    Two row loops are settled by Bend deriving their claim (`prove.row_loops`).
    Every other pair goes to the symbolic evaluator below, which derives no
    claim: `Result.claim` stays empty and LEMMA_STRICT refuses the accept.
    """
    from . import prove
    try:
        derived = prove.row_loops(spec, candidate, invariant, proof, timeout)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError) as e:
        derived = Result(False, str(e)) if proof is not None and proof.startswith(prove.ROW_MARK) else None
    if derived is not None:
        return derived
    with sequence_certificate.recording(rt._normalize_body, timeout) as audit:
        result = _check_programs(spec, candidate, invariant, proof, timeout)
        if result.ok:
            try:
                ok, detail = audit.check(timeout)
            except (OSError, ValueError, RecursionError) as exc:
                return Result(False, str(exc))
            if not ok:
                return Result(False, 'sequence normalization proof failed', output=detail)
            result.auxiliary_files.update(audit.files)
            # Last, so that every refusal the evaluator can explain is reported as its own.
            refused = screen(candidate)
            if refused:
                return Result(False, f'refused by the legacy screen: {refused}')
        return result


def _check_programs(spec, candidate, invariant, proof, timeout):
    try:
        _require(isinstance(spec, control.Program) and isinstance(candidate, control.Program),
                 'relational checking requires two structured specifications')
        _require(spec.functions[0].params == candidate.functions[0].params, 'entry arguments differ')
        required = {'align', 'invariant'}
        _require(type(invariant) is dict and required <= invariant.keys() <= required | {'reference_invariant'},
                 'invalid alignment hint')
        if 'reference_invariant' in invariant:
            _require(type(invariant['reference_invariant']) is dict, 'expected a reference invariant mapping')
        align = invariant['align']
        patterns = invariant['invariant']
        if type(align) is list:
            _require(len(align) == 2 and all(type(k) is str for k in align),
                     'expected two loop variable names')
            # Saved optimizer replies predate explicit peel counts. Use the same
            # product verifier for them. The original certificate used a different
            # normalized problem. Authenticate it, then apply today's checks.
            if ('reference_invariant' not in invariant and proof is not None
                    and '\ndef stateA(+t: Nat) -> R.Term:\n' in proof):
                previous = _replay_histories(spec, candidate, invariant, proof, timeout)
                if not previous.ok:
                    return previous
                proof = None
            align = {side: {'loop': name, 'peel': 0}
                     for side, name in zip(('reference', 'candidate'), align, strict=True)}
        return product_alignment.check(spec, candidate, align, patterns, proof=proof, timeout=timeout,
                                       reference_invariant=invariant.get('reference_invariant'))
    except (ValueError, KeyError, TypeError, IndexError, SyntaxError, RecursionError) as e:
        return Result(False, str(e))


def _replay_histories(spec, candidate, invariant, proof, timeout):
    align = invariant['align']
    n, t = rt.var('length'), rt.var('iteration')
    a = _obligations(spec, spec, align[0], None, {}, n, t)
    b = _obligations(candidate, spec, align[1], invariant['invariant'], a.rows, n, t)
    return relational_proof.check(a.base + b.base, a.step + b.step,
                                  [(rt.subst(a.output, n, t), rt.subst(b.output, n, t))],
                                  counter=t, context=repr((spec, candidate, json.dumps(invariant, sort_keys=True))),
                                  proof=proof, timeout=timeout)
