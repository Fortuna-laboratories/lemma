"""Reify the operand kinds and axes used to move a tensor operation through a sequence slice."""
from pathlib import Path

from . import relational_terms as rt
from .source import Unsupported

LIBRARY = Path(__file__).with_name('bend') / 'Feature.bend'
_FOLD_PARAMS = ('~R: Data, ~add: R -> R -> R, ~z: R, ~x: Nat -> Nat -> Nat -> R, '
                '~term: Nat -> Nat -> R -> R, ~finish: Nat -> R -> R, +width: Nat, +b: Nat, +t: Nat, +c: Nat')


def certificate(maps):
    lines = ['import Base', 'import ./Feature.bend as F', '']
    operations = dict.fromkeys(operation for operation, sequences, size in maps)
    for i, (op, kw, fixed) in enumerate(operations):
        lines.append(f'# {op}, operands and keywords {fixed!r} {kw!r}')
        if op in ('linear', 'affine', 'sum', 'mean'):
            axis = '2n'
            if op in ('sum', 'mean'):
                if (len(fixed) != 3 or fixed[0] is not None or not isinstance(fixed[1], rt.Term)
                        or fixed[1].op != 'literal' or type(fixed[1].arg) is not int
                        or fixed[2] != rt.lit(True) or kw not in ((), ('keepdim',))):
                    raise Unsupported('expected a feature reduction with a retained axis')
                dimension = fixed[1].arg
                if not -3 <= dimension < 3:
                    raise Unsupported('invalid reduction axis for a rank-three input')
                axis = f'F.axis3({"True{}" if dimension < 0 else "False{}"}, {abs(dimension)}n)'
            elif (len(fixed) != (2 if op == 'linear' else 3) or fixed[0] is not None
                  or any(v is None or v.op != 'capture' for v in fixed[1:]) or kw):
                raise Unsupported('expected row-independent affine weights and bias')
            args = '~R,~add,~z,~x,~term'
            lines += [f'def feature{i}({_FOLD_PARAMS}) ->',
                      f'    {{finish(c,F.fold3({args},{axis},width,b,t,c)) ==',
                      f'     finish(c,F.fold_row({args},width,b,t,c)) : R}}:',
                      f'  F.projection({args},~finish,width,b,t,c)', '']
        else:
            unary = op in ('sqrt', 'exp', 'log', 'relu', 'neg')
            if kw or (not unary and op not in ('add', 'sub', 'mul', 'div')) or len(fixed) != (1 if unary else 2):
                raise Unsupported('unknown pointwise operation in feature proof')
            params = ['~R: Data', '~op: ' + ('R -> R' if unary else 'R -> R -> R')]
            inputs, rows = [], []
            for j, v in enumerate(fixed):
                if v is None:
                    params.append(f'~x{j}: Nat -> Nat -> Nat -> R')
                    inputs.append(f'x{j}(b,t,c)')
                    rows.append(f'F.selected(~R,~x{j},b,t,c)')
                elif v.op == 'literal' and type(v.arg) in (float, int):
                    params.append(f'~x{j}: R')
                    inputs.append(f'x{j}')
                    rows.append(f'x{j}')
                else:
                    raise Unsupported('unsupported pointwise operand broadcasting')
            params.extend(['+b: Nat', '+t: Nat', '+c: Nat'])
            lines += [f'def feature{i}({", ".join(params)}) ->',
                      f'    {{op({",".join(inputs)}) == op({",".join(rows)}) : R}}:', '  {==}', '']
    return '\n'.join(lines)
