"""Programs over several devices, as both readers of them give them: the shard_map reader
(stablehlo.py) and the CUDA reader on several ranks (kernels.py, docs/multi-gpu.md).

A value that every device holds, and that the reader finds depends on the device, is one
more output of the candidate, `<output>__on_devices[device coordinates, index]`. `widen`
gives the spec the same output: its own equation for that output at every device. The
claim then says that every device's copy is the spec's value, not device 0's alone.
"""
from __future__ import annotations

from . import core
from .clang import Reject
from .core import Def, Expr, Program

ON_DEVICES = "__on_devices"


def widen(spec: Program, cand: Program) -> Program:
    """The spec with an output for each output over the devices that `lift` added to the
    candidate: the spec's own output at every device, `out__on_devices[u..., idx] = out[idx]`.
    The claim then says that the candidate's value on every device is the spec's."""
    defs, outputs = list(spec.defs), list(spec.outputs)
    for name in cand.outputs:
        if name in spec.outputs:
            continue
        if not name.endswith(ON_DEVICES) or name[:-len(ON_DEVICES)] not in spec.outputs:
            raise Reject(f"the candidate has an output {name} the spec has not")
        d, base = cand.get(name), name[:-len(ON_DEVICES)]
        k = len(d.shape) - len(spec.shape_of(base))
        if any(isinstance(x, core.Scan) for x in [spec.get(base).body]) or "Prev(" in repr(spec.get(base).body):
            # a recurrence's first axis is its step: device axes cannot go in front
            raise Reject(f"{base} is a recurrence in the spec: its value over devices is not stated")
        if k < 1 or tuple(d.shape[k:]) != tuple(spec.shape_of(base)):
            raise Reject(f"{name} does not have the shape of {base} over devices")
        # the spec's own equation for that output, over device axes it does not depend on (a
        # read of the output would be an opaque tensor the claim takes as given)
        own = spec.get(base)
        devices = tuple(f"d{j}" for j in range(k))
        if set(devices) & ({x for x in own.vars} | {r for r in _bound_vars(own.body)}):
            raise Reject(f"the spec's {base} uses the names of device axes")
        defs.append(Def(name, devices + tuple(own.vars), d.shape, own.body))
        outputs.append(name)
    return Program(list(spec.inputs), defs, outputs)


def _bound_vars(e) -> set:
    """The variables reductions in e bind."""
    found = set()

    def walk(x):
        if isinstance(x, core.Reduction):
            found.add(x.var)
        for child in (getattr(x, "a", None), getattr(x, "b", None), getattr(x, "body", None),
                      getattr(x, "init", None), getattr(x, "base", None), getattr(x, "step", None)):
            if isinstance(child, Expr):
                walk(child)
    walk(e)
    return found
