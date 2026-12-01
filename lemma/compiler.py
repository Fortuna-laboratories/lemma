"""`@lm.compile`: the unit that is lowered, optimized and proven.

The first call with a given set of shapes runs the function as written and
records it.  Torch-style mutation is desugared on the way: every tensor the
function read but did not create becomes an input, and every handle it
re-assigned (`opt.step()`) becomes an output.  The result is a pure `Program`
in the core calculus: the spec.

The spec is lowered naively to the flat IR and written next to your code
(`.lemma/<name>-<hash>/`).  If a `candidate.cu` and a `PROOF.bend` are there,
the CUDA is lifted to the same IR, Bend checks the proof that the two programs
are equal, and only then does the candidate run.  Otherwise, or if anything
fails, the spec itself runs.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import sys

import numpy as np

from . import core, types
from .core import Def, IRead, Input, Program, Read
from .tensor import Tensor, Trace, Value


_TAKEN = re.compile(r"((t|ret|const)[0-9]*|[ask][0-9]+)\Z")


def _ident(path: str) -> str:
    """A tensor's name in the program: its path, as an identifier that cannot
    collide with a generated name or with a name CUDA kernels use."""
    from .cuda import RESERVED
    name = re.sub(r"\W", "_", path)
    return name + "_" if name in RESERVED or _TAKEN.match(name) else name


_SCALARS = (int, float, bool, str, type(None))


def _settings(obj, path: str, out: list, seen: set, depth: int = 0) -> None:
    """Plain Python values a trace bakes in (lr, betas, ...): part of the cache key."""
    from .nn import Module
    from .optim import Optimizer
    if depth > 8 or id(obj) in seen:
        return
    if isinstance(obj, (Module, Optimizer)):
        seen.add(id(obj))
        for k, x in vars(obj).items():
            if isinstance(x, _SCALARS) or (isinstance(x, tuple) and all(isinstance(y, _SCALARS) for y in x)):
                out.append((f"{path}.{k}", x))
            else:
                _settings(x, f"{path}.{k}", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for k, x in enumerate(obj):
            _settings(x, f"{path}.{k}", out, seen, depth + 1)


def _walk(obj, path: str, out: list, seen: set, depth: int = 0) -> None:
    from .nn import Module
    from .optim import Optimizer
    if depth > 8 or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, Tensor):
        out.append((path, obj))
    elif isinstance(obj, (list, tuple)):
        for k, x in enumerate(obj):
            _walk(x, f"{path}_{k}", out, seen, depth + 1)
    elif isinstance(obj, dict):
        for k, x in obj.items():
            _walk(x, f"{path}_{k}", out, seen, depth + 1)
    elif isinstance(obj, (Module, Optimizer)):
        for k, x in vars(obj).items():
            _walk(x, f"{path}_{k}", out, seen, depth + 1)


def discover(fn, bound: dict) -> tuple[list[tuple[str, Tensor]], list]:
    """Every tensor handle the function can reach through modules and
    optimizers: its arguments, its closure and the globals it names."""
    from .nn import Module
    from .optim import Optimizer
    roots: list[tuple[str, object]] = [(n, v) for n, v in bound.items() if not isinstance(v, Tensor)]
    code = fn.__code__
    if fn.__closure__:
        roots += [(n, c.cell_contents) for n, c in zip(code.co_freevars, fn.__closure__)]
    roots += [(n, fn.__globals__[n]) for n in code.co_names if n in fn.__globals__]
    out: list[tuple[str, Tensor]] = []
    seen: set[int] = set()
    roots = [(n, v) for n, v in roots if isinstance(v, (Module, Optimizer, Tensor, list, tuple, dict))]
    for first in (True, False):                  # modules first: their names are the nicest
        for name, value in roots:
            if isinstance(value, Module) == first:
                _walk(value, name, out, seen)
    settings: list = []
    seen2: set[int] = set()
    for name, value in roots:
        _settings(value, name, settings, seen2)
    return out, settings


class Kernel:
    """One traced shape-specialization of a compiled function."""

    def __init__(self, name: str, spec: Program, sources: list, sinks: list, ret):
        self.name = name
        self.spec = spec
        try:
            self.ir = core.normalize(core.live(spec))   # what candidates are compared against
            self.unsupported = None
        except ValueError as e:                         # e.g. a constant float32 cannot hold
            self.ir, self.unsupported = None, str(e)
        self.sources = sources      # per input: ("arg", name) | ("cell", Tensor) | ("const", ndarray)
        self.sinks = sinks          # per output: ("ret", k) | ("cell", Tensor)
        self.ret = ret              # None | "one" | n
        self.status = "reference"
        self.detail = "no candidate"
        self.executor = None        # callable(inputs: dict) -> dict of flat arrays, when verified
        self.candidate: Program | None = None
        self.first = None

    @property
    def key(self) -> str:
        return hashlib.sha256((self.ir or self.spec).text().encode()).hexdigest()[:12]

    def run(self, bound: dict):
        inputs = {}
        for inp, (how, what) in zip(self.spec.inputs, self.sources):
            inputs[inp.name] = bound[what]._v.data if how == "arg" else what._v.data if how == "cell" else what
        if self.executor is not None:
            out = self.executor(inputs)
            env = {n: np.asarray(out[n], dtype=np.float64).reshape(self.spec.shape_of(n)) for n in self.spec.outputs}
        else:
            env = core.run(self.spec, inputs)
        rets = {}
        for name, (how, what) in zip(self.spec.outputs, self.sinks):
            v = Value(env[name].shape, "real", env[name])
            if how == "cell":
                what._v = v
            else:
                rets[what] = Tensor(v)
        if self.ret is None:
            return None
        if self.ret == "one":
            return rets[0]
        return tuple(rets[k] for k in range(self.ret))


class Compiled:
    def __init__(self, fn):
        self.fn = fn
        self.checked = types.checked(fn)
        self.sig = inspect.signature(fn)
        self.kernels: dict[tuple, Kernel] = {}
        self.last: Kernel | None = None
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __call__(self, *args, **kwargs):
        from .tensor import _TRACE
        if _TRACE:                       # called from inside another compiled function: just part of it
            return self.checked(*args, **kwargs)
        ba = self.sig.bind(*args, **kwargs)
        ba.apply_defaults()
        bound = dict(ba.arguments)
        cells, settings = discover(self.fn, bound)
        tensors = [(n, v) for n, v in bound.items() if isinstance(v, Tensor)]
        plain = []
        for n, v in bound.items():
            if isinstance(v, _SCALARS) or (isinstance(v, tuple) and all(isinstance(y, _SCALARS) for y in v)):
                plain.append((n, v))
        # which handles hold the very same value: a trace would merge them into one input
        held = [id(v._v) for _, v in tensors] + [id(c._v) for _, c in cells]
        key = (tuple(id(c) for _, c in cells),
               tuple((n, v.shape, v.kind) for n, v in tensors),
               tuple(plain), tuple(settings), tuple(held.index(h) for h in held))
        for _, c in cells:
            if c.is_param and c.grad is not None:
                raise RuntimeError(
                    f"{self.fn.__name__}: a parameter enters with a gradient; gradients are local to a "
                    "compiled call, so clear them first (opt.zero_grad())")
        k = self.kernels.get(key)
        if k is None:
            out, k = self._trace(args, kwargs, bound, cells)
            self.kernels[key] = k
            self.last = k
            from . import verify
            verify.attach(k, self.fn)
            return out
        self.last = k
        return k.run(bound)

    @property
    def spec(self) -> Program | None:
        return self.last.spec if self.last else None

    @property
    def status(self) -> str | None:
        return self.last.status if self.last else None

    def _trace(self, args, kwargs, bound, cells):
        before = {id(c): c._v for _, c in cells}
        arg_before = {n: v._v for n, v in bound.items() if isinstance(v, Tensor)}
        with Trace() as tr:
            out = self.checked(*args, **kwargs)
        created = {v.name: v for v in tr.values}
        literal = {v.name for v in tr.literals}
        for n, v in arg_before.items():
            if bound[n]._v is not v:
                raise NotImplementedError(
                    f"{self.fn.__name__}: assigns to its tensor argument {n!r}; return the new value instead")

        if out is None:
            rets, ret = [], None
        elif isinstance(out, Tensor):
            rets, ret = [out], "one"
        elif isinstance(out, tuple) and all(isinstance(t, Tensor) for t in out):
            rets, ret = list(out), len(out)
        else:
            raise TypeError("a compiled function returns a tensor, a tuple of tensors, or None")

        names: dict[str, str] = {}          # value name -> program name
        values: dict[str, Value] = {}       # value name -> value
        extra: list[Def] = []
        outputs, sinks = [], []

        values_by_output: dict[str, Value] = {}

        def output(name: str, v: Value, sink):
            values_by_output[name] = v
            if v.kind != "real":
                raise TypeError(f"output {name} is an index tensor; only real outputs are supported")
            values[v.name] = v
            if v.name in created and v.name not in names:
                names[v.name] = name
            else:                               # an input passed through, or one value under two names
                vs = tuple(f"v{d}" for d in range(len(v.shape)))
                extra.append((name, vs, v))
            outputs.append(name)
            sinks.append(sink)

        for k, t in enumerate(rets):
            output("ret" if ret == "one" else f"ret{k}", t._v, ("ret", k))
        for path, c in cells:
            if c._v is not before[id(c)]:
                output(_ident(path) + "_new", c._v, ("cell", c))

        # everything the outputs depend on, back to values this call did not create
        order: list[Value] = []
        leaves: dict[str, Value] = {}
        state: dict[str, int] = {}

        def visit(v: Value):
            stack = [(v, False)]
            while stack:
                v, done = stack.pop()
                if done:
                    order.append(v)
                    continue
                if v.name in state:
                    continue
                state[v.name] = 1
                if v.name not in created:
                    leaves[v.name] = v
                    continue
                stack.append((v, True))
                for name in dict.fromkeys(core.reads_of(v.body)):
                    stack.append((v.parents[name], False))

        for v in list(values.values()):
            visit(v)

        arg_of = {v._v.name: n for n, v in bound.items() if isinstance(v, Tensor)}
        cell_of: dict[str, tuple[str, Tensor]] = {}
        for path, c in cells:
            cell_of.setdefault(before[id(c)].name, (path, c))
        inputs, sources = [], []
        nconst = 0
        for vname, v in leaves.items():
            if vname in arg_of:
                names[vname] = _ident(arg_of[vname])
                sources.append(("arg", arg_of[vname]))
            elif vname in cell_of:
                names[vname] = _ident(cell_of[vname][0])
                sources.append(("cell", cell_of[vname][1]))
            elif vname in literal:
                names[vname] = f"const{nconst}"
                nconst += 1
                sources.append(("const", v.data))
            else:
                raise RuntimeError(
                    f"{self.fn.__name__} reads a tensor of shape {list(v.shape)} that is neither an argument nor "
                    "reachable from its arguments, closure or globals through a Module or Optimizer; "
                    "pass it (or the object holding it) as an argument")
            inputs.append(Input(names[vname], v.shape, v.kind))
        n = 0
        for v in order:
            if v.name not in names:
                names[v.name] = f"t{n}"
                n += 1
        if len(set(names.values())) != len(names):
            raise RuntimeError("compile: two tensors got the same name")

        def fr(r: Read) -> Read:
            return Read(names[r.tensor], r.idx)

        def fi(r: IRead) -> IRead:
            return IRead(names[r.tensor], r.idx)

        defs = []
        for v in order:
            body = core.map_reads(v.body, fr, fi)
            if _has_rand(body):
                raise NotImplementedError("lm.rand inside @lm.compile is not supported yet")
            defs.append(core.canon(Def(names[v.name], v.vars, v.shape, body)))
        for name, vs, v in extra:
            defs.append(Def(name, vs, v.shape, Read(names[v.name], tuple(core.IVar(x) for x in vs))))

        prog = Program(_bounds(inputs, defs), defs, outputs)

        # the handles now hold plain values: nothing outside remembers the trace
        for path, c in cells:
            if c._v is not before[id(c)]:
                c._v = Value(c._v.shape, c._v.kind, c._v.data)      # each handle its own value
            c.grad = None
        for t in rets:
            t._v = Value(t._v.shape, t._v.kind, t._v.data)
        k = Kernel(self.fn.__name__, prog, sources, sinks, ret)
        # kept until the candidate (if any) has been cross-checked on real data
        k.first = ({names[n]: v.data for n, v in leaves.items()},
                   {name: values_by_output[name].data for name in outputs})
        return out, k


def _has_rand(e) -> bool:
    found = []

    def g(x):
        if isinstance(x, core.Rand):
            found.append(x)
        for f in ("a", "b", "body", "init"):
            y = getattr(x, f, None)
            if isinstance(y, core.Expr):
                g(y)

    g(e)
    return bool(found)


def _bounds(inputs: list[Input], defs: list[Def]) -> list[Input]:
    """An index tensor used to look up an axis of size n holds values below n."""
    shapes = {i.name: i.shape for i in inputs} | {d.name: d.shape for d in defs}
    bound: dict[str, int] = {}

    def fr(r: Read):
        for e, n in zip(r.idx, shapes[r.tensor]):
            if isinstance(e, IRead):
                bound[e.tensor] = min(bound.get(e.tensor, n), n)
        return r

    for d in defs:
        core.map_reads(d.body, fr, lambda r: r)
    return [Input(i.name, i.shape, i.kind, bound.get(i.name)) for i in inputs]


def compile(fn):
    """Mark the unit that gets compiled to GPU code and proven equal to what is written."""
    return Compiled(fn)
