"""Reconstruct the normal-form output loop from the history each program returns."""
from . import prove, relational_proof


_PARAMS = '~H: Data, ~V: Data, ~prefix: R.Term -> H, ~row: R.Term -> V, ~push: H -> V -> H'
_ARGS = '~H,~V,~prefix,~row,~push'


def observed(side, histories, bases, steps):
    ret = side.output
    if side.post or ret.op != 'tuple' or len(ret.args) != 1:
        return None
    local, = ret.args
    if local.op != 'local' or local.arg not in histories:
        return None
    slot = sorted(histories).index(local.arg)
    # The left term in each obligation is the state actually computed by the
    # program. The right term is the proposed invariant or inferred history.
    return bases[slot][0], steps[slot][0]


def check(verdict, slots, short, schedule, size, index, timeout):
    if not verdict.ok or any(slot is None for slot in slots):
        return verdict
    enc = relational_proof._Encoder(index, size)
    definitions = []
    expressions = []
    for i, side in enumerate('AB'):
        base, step = slots[i]
        init, row = enc.term(base), enc.term(step)
        definitions.extend((f'def base{side}(+size: Nat, +t: Nat) -> R.Term:', '  ' + init, '',
                            f'def row{side}(+size: Nat, +t: Nat) -> R.Term:', '  ' + row, ''))
        boundaries = [enc.term(pair[i]) for pair in short]
        # The encoder's lexical parameters are size and t. Short expressions
        # are fully specialized to their particular input length.
        for j, exp in enumerate(boundaries):
            definitions += [f'def short{side}{j}(+size: Nat,+t: Nat) -> R.Term:', '  ' + exp, '']
        body = f'R.collect(~H,~V,~row,~push,~row{side},rest,Nat.add({schedule.extra_steps}n,rest),prefix(base{side}(rest,0n)))'
        lines = [f'def public{side}({_PARAMS}, +n: Nat) -> H:']
        if schedule.threshold:
            lines += ['  match n:', *(f'    case {j}n: prefix(short{side}{j}({j}n,0n))' for j in range(len(short))),
                      f'    case {schedule.threshold}n+rest: {body}']
        else:
            lines.append('  ' + body.replace('rest','n'))
        expressions.extend([*lines, ''])
    expressions += ['def rows_equal(+size: Nat,+t: Nat) -> {rowA(size,t) == rowB(size,t) : R.Term}:',
                    '  {==}', '', 'law same_public_outputs:', '  for ~H: Data', '  for ~V: Data',
                    '  for ~prefix: R.Term -> H', '  for ~row: R.Term -> V', '  for ~push: H -> V -> H',
                    '  for +n: Nat', f'  {{publicA({_ARGS},n) == publicB({_ARGS},n) : H}}', '',
                    'def same_public_outputs(H,V,prefix,row,push,n):']
    answer = (f'R.collect_eq(~H,~V,~row,~push,~rowA,~rowB,~rows_equal,rest,Nat.add({schedule.extra_steps}n,rest),'
              'prefix(baseA(rest,0n)),prefix(baseB(rest,0n)),{==})')
    if schedule.threshold:
        expressions += ['  match n:', *(f'    case {j}n: {{==}}' for j in range(len(short))),
                        f'    case {schedule.threshold}n+rest: {answer}']
    else:
        expressions.append('  ' + answer.replace('rest','n'))
    source = '\n'.join(['import Base', 'import ./Relational.bend as R', '',
                        *(f'# {i} {v!r}' for v, i in enc.tags.items()), *enc.lines,
                        *definitions, *expressions, ''])
    dep = (relational_proof.LIBRARY.name, relational_proof.LIBRARY.read_text())
    ok, detail = prove.check_generated('PublicOutputs.bend', source, (dep,), prove.bend_binary(), timeout)
    if not ok:
        return prove.Result(False, 'equivalence of returned histories failed', output=detail)
    verdict.auxiliary_files['PublicOutputs.bend'] = source
    verdict.laws.append('same_public_outputs')
    return verdict
