"""Returned-value semantics for no-map graph certificates.

The two original graphs, or their explicitly identified forwarded graphs, use
the same complete instruction label to interpret data effects. Bend follows
their own edges, evaluates guards, retains a return stack and runs each machine
for the same arbitrary amount of fuel.
"""
import ast
from pathlib import Path

from . import prove


LIBRARY = Path(__file__).with_name('bend') / 'ControlMachine.bend'


def _label_cases(certificate, graphs):
    kinds = {'branch': 'Guard', 'short': 'Guard', 'next': 'Guard', 'call': 'EnterCall', 'return': 'LeaveCall'}
    actual = {i.label() for g in graphs for i in g.code}
    decoded = {}
    for line in certificate.splitlines():
        if line.startswith('# '):
            tag, _, text = line[2:].partition(' ')
            if tag.isdecimal():
                label = ast.literal_eval(text)
                if label not in actual or int(tag) in decoded:
                    raise ValueError('invalid instruction-label table in control certificate')
                decoded[int(tag)] = label
    if set(decoded.values()) != actual or len(decoded) != len(actual) or set(decoded) != set(range(len(decoded))):
        raise ValueError('incomplete instruction-label table in control certificate')
    rows = []
    indent, var = '  ', 'tag'
    for start in range(0, len(decoded), 128):
        count = min(128, len(decoded) - start)
        rows.append(f'{indent}match {var}:')
        rows.extend(f'{indent}  case {i}n: M.{kinds.get(decoded[start + i][0], "NextPc")}{{}}'
                    for i in range(count))
        tail = f'{indent}  case {count}n+rest:'
        if count + start == len(decoded):
            rows.append(tail + ' M.NextPc{}')
        else:
            rows.append(tail)
            indent, var = indent + '    ', 'rest'
    return rows


def check(left, right, result, timeout):
    if not result.ok or any(i.op == 'map' for g in (left, right) for i in g.code):
        return result
    table = result.certificate
    original = left, right
    forwarded = table.startswith('# Value forwarding for ')
    if forwarded:
        from . import control_state
        left, right = control_state.observable(left), control_state.observable(right)
    scope = 'forwarded graphs' if forwarded else 'source control graphs'
    rows = ['import Base', 'import ./Equivalence.bend as E', 'import ./ControlMachine.bend as M',
            f'# Equal returned values, failures and pending execution at every fuel for the {scope}.',
            'def kind(tag: Nat) -> M.ControlKind:', *_label_cases(table, (left,right)), '']
    rows.extend("""law same_return:
  for ~F: Data
  for ~V: Data
  for ~effect: Nat -> F -> M.Effect<F,V>
  for ~resume: F -> V -> F
  for +fuel: Nat
  for +initial: F
  {M.observed_run(~F,~V,~kind,~effect,~resume,~E.codeA,fuel,initial) ==
   M.observed_run(~F,~V,~kind,~effect,~resume,~E.codeB,fuel,initial) : M.Observation<V>}

def same_return(F,V,effect,resume,fuel,initial):
  a = M.observed_run(~F,~V,~kind,~effect,~resume,~E.codeA,fuel,initial)
  b = M.observed_run(~F,~V,~kind,~effect,~resume,~E.codeB,fuel,initial)
  w = M.observed_run(~F,~V,~kind,~effect,~resume,~E.codeW,fuel,initial)
  left = M.observed_map(~F,~V,~kind,~effect,~resume,~E.codeA,~E.codeW,~E.toA,~E.stepA,fuel,initial)
  right = M.observed_map(~F,~V,~kind,~effect,~resume,~E.codeB,~E.codeW,~E.toB,~E.stepB,fuel,initial)
  Equal.trans(M.Observation<V>,a,w,b,left,Equal.sym(M.Observation<V>,b,w,right))
""".splitlines())
    source = '\n'.join(rows) + '\n'
    libraries = {p.name: p.read_text() for p in (LIBRARY, LIBRARY.with_name('Progress.bend'),
                                                  LIBRARY.with_name('Control.bend'))}
    deps = {'Equivalence.bend': table, **libraries}
    ok, detail = prove.check_generated('Returned.bend', source, tuple(deps.items()), prove.bend_binary(), timeout)
    if not ok:
        return prove.Result(False, 'control execution proof failed', output=detail)
    result.laws.append('same_return_forwarded' if forwarded else 'same_return')
    result.auxiliary_files.update(libraries)
    result.auxiliary_files['Returned.bend'] = source
    if forwarded:
        from . import raw_tail
        return raw_tail.check(*original, result, timeout)
    return result
