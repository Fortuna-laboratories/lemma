"""Propose inlining one elementwise producer into its only consumer, a sum."""
from dataclasses import replace

from . import core


def _elementwise(e: core.Expr) -> bool:
    if isinstance(e, (core.Add, core.Mul)):
        return _elementwise(e.a) and _elementwise(e.b)
    if isinstance(e, (core.Fn, core.Neg)):
        return _elementwise(e.a)
    return isinstance(e, (core.Const, core.Read))


def propose(spec: core.Program) -> core.Program | None:
    if len(spec.defs) != 2:
        return None
    producer, consumer = spec.defs
    s = consumer.body
    if (spec.outputs != [consumer.name] or not isinstance(s, core.Sum) or s.init != core.ZERO
            or not isinstance(s.body, core.Read) or s.body.tensor != producer.name
            or not _elementwise(producer.body)):
        return None
    # The producer contains no binders. Its element at s.body.idx is its
    # defining expression with those indices substituted simultaneously.
    term = core.subst(producer.body, dict(zip(producer.vars, s.body.idx, strict=True)))
    fused = replace(consumer, body=replace(s, body=term))
    return core.Program(spec.inputs, [fused], spec.outputs)
