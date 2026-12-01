"""Read a CUDA schedule template. Only the independently checked expanded kernel can run."""
from hashlib import sha256
from math import prod
import re

from . import core, cuda


def key(flat):
    return sha256(repr(flat).encode()).hexdigest()[:16]


def describe(flat):
    ids = {d.name: i for i, d in enumerate(flat.defs)}
    lines = ["stage element_count prerequisite_stages"]
    for i, d in enumerate(flat.defs):
        deps = sorted({ids[name] for name in core.reads_of(d.body) if name in ids})
        lines.append(f"{i} {prod(d.shape)} " + ",".join(map(str, deps)))
    return "\n".join(lines)


def decode(source, count):
    if len(source) > 65536 or not source.isascii():
        raise cuda.Reject('invalid native schedule text')
    header = re.fullmatch(r'\s*__launch_bounds__\(\s*([0-9]+)\s*\)\s*'
                          r'void\s+schedule\s*\(\s*\)\s*\{([^{}]*)\}\s*', source, re.S)
    if header is None:
        raise cuda.Reject('expected a schedule function with a thread count')
    threads = int(header[1])
    if threads not in (32, 64, 128, 256, 512, 1024):
        raise cuda.Reject('unsupported thread count')
    group = re.compile(r'\s*phase\s*<\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*>\s*\(\s*\)\s*;')
    body = header[2].strip()
    groups = []
    pos = 0
    while pos < len(body):
        match = group.match(body, pos)
        if match is None:
            raise cuda.Reject('unrecognized schedule operation')
        groups.append(tuple(int(n) for n in match[1].split(',')))
        pos = match.end()
    if sorted(i for g in groups for i in g) != list(range(count)):
        raise cuda.Reject('schedule must emit every stage exactly once')
    return tuple(groups), threads


def _all(items):
    if not items:
        return 'True{}'
    if len(items) == 1:
        return items[0]
    split = len(items) // 2
    return f'Bool.and({_all(items[:split])}, {_all(items[split:])})'


def certificate(flat, source, groups):
    """Check that the actual barrier epochs respect every defining-equation edge.

    verify_source has already lifted the scalar functions and matched these
    groups, buffer addresses, and uniform barriers against the exact CUDA bytes.
    """
    epochs = {idx: ep for ep, group in enumerate(groups) for idx in group}
    if set(epochs) != set(range(len(flat.defs))) or sum(map(len, groups)) != len(epochs):
        raise cuda.Reject('schedule does not cover the traced equations')
    ids = {d.name: i for i, d in enumerate(flat.defs)}
    digest = sha256(source.encode()).hexdigest()
    lines = ['import Base', '', f'# SHA-256 of checked CUDA: {digest}',
             '# epoch is the number of CTA barriers preceding a stage.', '']
    checks = []
    for i, d in enumerate(flat.defs):
        lines.append(f'def epoch{i}() -> Nat: {epochs[i]}n')
        deps = sorted({ids[n] for n in core.reads_of(d.body) if n in ids})
        if deps:
            before = [f'Nat.is_lt(epoch{j}(), epoch{i}())' for j in deps]
            name = f'ready{i}()'
            lines.append(f'def {name} -> Bool: {_all(before)}')
            checks.append(name)
    lines += ['', f'def ordered() -> Bool: {_all(checks)}',
              'def checked() -> {ordered() == True{} : Bool}:', '  {==}', '']
    return '\n'.join(lines)


def certify(native):
    from . import prove
    text = certificate(native.flat, native.source, native.groups)
    ok, detail = prove.check_generated('Schedule.bend', text, (), prove.bend_binary(), 60)
    if not ok:
        raise cuda.Reject(f'CUDA dependency-order certificate rejected: {detail[:500]}')
    return text
