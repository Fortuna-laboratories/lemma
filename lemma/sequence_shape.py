"""Reify finite sequence constructors and their reported symbolic lengths."""
from pathlib import Path

from .source import Unsupported


LIBRARY = Path(__file__).with_name('bend') / 'SequenceShape.bend'


def certificate(lengths):
    tags, counts, sequences = {}, {}, {}
    lines = ['import Base', 'import ./SequenceShape.bend as S', '']

    def label(t):
        return tags.setdefault(t, len(tags))

    def define(table, t, prefix, typ, expr):
        name = f'{prefix}{len(table)}()'
        lines.append(f'def {name} -> S.{typ}:\n  {expr}')
        table[t] = name
        return name

    def count(t):
        if t in counts:
            return counts[t]
        if t.op == 'literal' and type(t.arg) is int and t.arg >= 0:
            expr = f'S.Known{{{t.arg}n}}'
        elif t.op == 'succ':
            expr = f'S.Increment{{{count(t.args[0])}}}'
        elif t.op == 'nat_add':
            a, b = map(count, t.args)
            expr = f'S.Addition{{{a}, {b}}}'
        elif t.op == 'length':
            seq, = t.args
            expr = f'S.SegmentLength{{{label(seq)}n}}'
        elif t.op in ('var', 'bound'):
            expr = f'S.Dimension{{{label(t)}n}}'
        else:
            raise Unsupported('expected a natural sequence length')
        return define(counts, t, 'c', 'Count', expr)

    def shape(t):
        if t in sequences:
            return sequences[t]
        if t.op == 'empty':
            expr = 'S.ShapeEmpty{}'
        elif t.op == 'singleton':
            expr = f'S.ShapeRow{{{label(t.args[0])}n}}'
        elif t.op == 'tabulate':
            n, body = t.args
            expr = f'S.ShapeTab{{{count(n)}, {label(body)}n}}'
        elif t.op == 'concat':
            expr = 'S.ShapeEmpty{}'
            for part in t.args:
                expr = f'S.ShapeJoin{{{expr}, {shape(part)}}}'
        else:
            expr = f'S.ShapeSegment{{{label(t)}n}}'
        return define(sequences, t, 's', 'ShapeSeq', expr)

    for i, (seq, actual) in enumerate(lengths):
        lhs, rhs = shape(seq), count(actual)
        lines.extend([f'def length{i}(~R: Data, ~dim: Nat -> Nat, ~segment: Nat -> List<&2,R>, ~row: Nat -> Nat -> R) ->',
                      f'    {{List.length(&2,R,S.run(~R,~dim,~segment,~row,{lhs})) == S.value(~R,~dim,~segment,{rhs}) : Nat}}:',
                      f'  S.size_ok(~R,~dim,~segment,~row,{lhs})', ''])
    return '\n'.join(lines)
