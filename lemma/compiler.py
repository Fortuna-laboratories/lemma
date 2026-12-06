"""`@lm.compile`: the unit that is lowered, optimized and proven.

Pure Python loops and calls can be lowered to structured control flow.
The flat path runs the function and records its tensor equations on the first
call for a set of shapes. Torch-style mutation is desugared on the way: every tensor the
function read but did not create becomes an input, and every handle it
re-assigned (`opt.step()`) becomes an output.  The result is a pure `Program`
in the core calculus: the spec.

The spec is lowered to the flat IR and written next to your code
(`.lemma/<name>-<hash>/`). Lemma writes no CUDA: an LLM does. The compiler lifts its `candidate.cu`
to the same IR and derives a certificate for any changed equations. Bend
checks the certificate before admission. Pi may check and submit repeatedly.
Compilation uses the last explicit submission after the agent stops.
"""
from __future__ import annotations

import dis
import functools
import hashlib
import inspect
import os
import re
from contextlib import contextmanager
from types import CodeType

import numpy as np

from . import control, control_frontend, core, llm, lower_claim, types
from .control_compile import ControlKernel
from .core import Def, IRead, Input, Program, Read
from .tensor import Tensor, Trace, Value


_TAKEN = re.compile(r"((t|ret|const)[0-9]*|[ask][0-9]+)\Z")
_CROSS_CHECK = 2_000_000_000    # scalar operations: up to here a loop reading is run against its loops


def _ident(path: str) -> str:
    """A tensor's name in the program: its path, as an identifier that cannot
    collide with a generated name or with a name CUDA kernels use."""
    from .cuda import RESERVED
    name = re.sub(r"\W", "_", path)
    return name + "_" if name in RESERVED or _TAKEN.match(name) else name


_SCALARS = (int, float, bool, str, type(None))
# These primitives can observe ambient Python state or the identity of a particular call.
_DYNAMIC_BUILTINS = {"globals", "locals", "eval", "exec", "__import__", "vars", "getattr", "hasattr",
                     "open", "input", "id", "hash"}


@functools.lru_cache(maxsize=512)
def _loads(code):
    """Referenced globals and the literal attribute paths that follow a name load."""
    globals_used, paths = {}, {}
    instructions = list(dis.get_instructions(code))
    for k, ins in enumerate(instructions):
        if ins.opname == "LOAD_GLOBAL":
            globals_used[ins.argval] = None
        if ins.opname not in ("LOAD_GLOBAL", "LOAD_DEREF", "LOAD_FAST", "LOAD_FAST_BORROW"):
            continue
        attrs = []
        k += 1
        while k < len(instructions) and instructions[k].opname == "LOAD_ATTR":
            attrs.append(instructions[k].argval)
            k += 1
        paths.setdefault(ins.argval, set()).add(tuple(attrs))
    for const in code.co_consts:
        if isinstance(const, CodeType):
            nested_globals, nested_paths = _loads(const)
            globals_used.update(dict.fromkeys(nested_globals))
            for name, attrs in nested_paths.items():
                paths.setdefault(name, set()).update(attrs)
    return tuple(globals_used), paths


def _captures(fn):
    globals_used, paths = _loads(fn.__code__)
    roots = [(n, c.cell_contents) for n, c in zip(fn.__code__.co_freevars, fn.__closure__ or ())]
    roots.extend((n, fn.__globals__[n]) for n in globals_used if n in fn.__globals__)
    # Reflective lookups can reach mutable state absent from the lexical names.
    roots.extend((n, fn.__builtins__[n]) for n in globals_used
                 if n in _DYNAMIC_BUILTINS and n not in fn.__globals__ and n in fn.__builtins__)
    result = []
    for name, obj in roots:
        if not inspect.ismodule(obj):
            result.append((name, obj))
            continue
        for attrs in sorted(paths.get(name, {()})):
            path, value = name, obj
            for attr in attrs:
                if not inspect.ismodule(value) or attr not in vars(value):
                    break
                path, value = f"{path}_{attr}", vars(value)[attr]
            result.append((path, value))
    return result


def _method_dependencies(obj):
    """Class attributes and helper methods read by a module or optimizer."""
    from .nn import Module
    entrypoints = ("__call__",) if isinstance(obj, Module) else ("zero_grad", "step")
    cls = type(obj)
    pending = [n for n in entrypoints if inspect.isfunction(inspect.getattr_static(cls, n, None))]
    visited = set()
    missing = object()
    while pending:
        name = pending.pop()
        if name in visited or name in vars(obj):
            continue
        visited.add(name)
        member = inspect.getattr_static(cls, name, missing)
        if member is missing:
            continue
        yield name, member
        if inspect.isfunction(member):
            body = inspect.unwrap(member)
            package = body.__globals__.get("__package__") or ""
            if package != "lemma" and not package.startswith("lemma."):
                pending.extend(body.__code__.co_names)


def _identities(d) -> tuple:
    return tuple(zip(d.keys(), map(id, d.values())))


def _function_state(fn) -> tuple:
    """What a walk reads of a user function: its code, defaults and captured values."""
    return (fn.__code__, id(fn.__defaults__), id(fn.__kwdefaults__),
            tuple(id(v) for _, v in _captures(fn)))


def _class_state(cls) -> tuple:
    """What `_method_dependencies` reads of a class: its MRO and their attributes."""
    return cls.__mro__, tuple(_identities(c.__dict__) for c in cls.__mro__ if c is not object)


def _holds(guards) -> bool:
    """Is every object a walk read still as it was? Identity, not equality: a value
    rebound to an equal one fails, which only costs a fresh walk."""
    for kind, obj, saved in guards:
        if kind == "vars":
            now = (type(obj), _identities(vars(obj)))
        elif kind == "dict":
            now = _identities(obj)
        elif kind == "list":
            now = tuple(map(id, obj))
        elif kind == "function":
            now = _function_state(obj)
        elif kind == "class":
            now = _class_state(obj)
        else:                            # "compiled"
            now = obj.fn
        if now != saved if kind != "compiled" else now is not saved:
            return False
    return True


def discover(fn, bound: dict, guards: list | None = None) -> tuple[list[tuple[str, Tensor]], tuple, str | None]:
    """Collect tensor handles and snapshot the Python settings the trace specializes on.
    With `guards`, also list what the walk read, for `_holds` to check later."""
    from .nn import Module
    from .optim import Optimizer
    guard = guards.append if guards is not None else lambda g: None

    cells: list[tuple[str, Tensor]] = []
    seen: dict[int, int] = {}
    opaque = None

    def walk(obj, path):
        nonlocal opaque
        # Include type: Python branches can distinguish True, 1 and 1.0.
        if type(obj) in _SCALARS:
            value = obj.hex() if isinstance(obj, float) else obj
            return type(obj), value
        if id(obj) in seen:
            return "ref", seen[id(obj)]
        seen[id(obj)] = len(seen)
        if isinstance(obj, Tensor):
            cells.append((path, obj))
            return Tensor, obj
        if type(obj) in (tuple, list):
            if type(obj) is list:
                guard(("list", obj, tuple(map(id, obj))))
            return type(obj), tuple(walk(x, f"{path}_{k}") for k, x in enumerate(obj))
        if type(obj) is dict or isinstance(obj, (Module, Optimizer)):
            if type(obj) is dict:
                guard(("dict", obj, _identities(obj)))
            else:
                guard(("vars", obj, (type(obj), _identities(vars(obj)))))
                guard(("class", type(obj), _class_state(type(obj))))
            items = obj.items() if isinstance(obj, dict) else vars(obj).items()
            # Preserve insertion order: Python code may iterate through the entries.
            fields = tuple((walk(k, f"{path}_key"), walk(x, f"{path}_{k}")) for k, x in items)
            members = _method_dependencies(obj) if isinstance(obj, (Module, Optimizer)) else ()
            return type(obj), fields, tuple((n, walk(v, f"{path}_{n}")) for n, v in members)
        if isinstance(obj, Compiled):
            guard(("compiled", obj, obj.fn))
            return walk(obj.fn, path)  # nested compiled calls are traced inline
        if inspect.isfunction(obj):
            # Lemma primitives implement the language. Only user Python functions
            # specialize on their environment, including ones wrapped by types.checked.
            package = obj.__globals__.get("__package__") or ""
            if package == "lemma" or package.startswith("lemma."):
                if hasattr(obj, "__wrapped__"):
                    return walk(obj.__wrapped__, path)
                return obj
            env = _captures(obj)
            guard(("function", obj, _function_state(obj)))
            env.extend((("defaults", obj.__defaults__), ("kwdefaults", obj.__kwdefaults__)))
            return obj, obj.__code__, tuple((n, walk(v, f"{path}_{n}")) for n, v in env)
        # Axis types and lemma's typed rearrange/einsum objects are language primitives.
        if obj is types.rearrange or obj is types.einsum or isinstance(obj, (types.TypeVar, types.TypeVarTuple)):
            return obj
        if isinstance(obj, type) and (obj.__module__ == "builtins" or obj.__module__.startswith("lemma.")):
            return obj
        if inspect.ismethod(obj):
            return walk(obj.__self__, path), walk(obj.__func__, path)
        opaque = opaque or path
        return None

    roots = [(n, v) for n, v in bound.items() if not isinstance(v, Tensor)]
    roots.extend(_captures(fn))
    guard(("function", fn, _function_state(fn)))
    roots.sort(key=lambda root: not isinstance(root[1], Module))  # prefer module paths for shared weights
    settings = tuple((name, walk(value, name)) for name, value in roots)
    return cells, settings, opaque


class Kernel:
    """One traced shape-specialization of a compiled function."""

    def __init__(self, name: str, spec: Program, sources: list, sinks: list, ret, rows: int | None = None):
        self.name = name
        self.rows = rows            # the one output holds this many returned tensors, one per row
        self.lowering: str | None = None     # checked or legacy for a lowered loop
        self.lowering_claim: str | None = None
        self.lowering_certificate: str | None = None
        self.interpreter = None     # a function that keeps its loops: how it runs with no CUDA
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
        # Arguments that the function returns with one row replaced (`F.put_row`). A call takes
        # their storage for the result, whatever runs it, so that CUDA which writes the row in
        # place is never the only reason a program stops working.
        self.taken = _updated_arguments(spec, sources)

    def take(self, bound: dict) -> None:
        """After a call: the arguments whose updated copy it returned are spent."""
        for name in self.taken:
            v = bound[name]._v
            v.moved, v._data, v.device = self.name, None, None

    @property
    def key(self) -> str:
        return hashlib.sha256((self.ir or self.spec).text().encode()).hexdigest()[:12]

    def inputs(self, bound: dict) -> dict:
        """The program's inputs for a call: arguments, captured tensors and literals."""
        inputs = {}
        for inp, (how, what) in zip(self.spec.inputs, self.sources):
            inputs[inp.name] = bound[what]._v.data if how == "arg" else what._v.data if how == "cell" else what
        return inputs

    def run(self, bound: dict):
        if self.executor is None and self.interpreter is not None:
            return self.interpreter.run(bound)
        if getattr(self.executor, "resident", None) is not None and self.rows is None:
            return self._run_resident(bound)
        inputs = self.inputs(bound)
        if self.executor is not None:
            out = self.executor(inputs)
            env = {n: np.asarray(out[n], dtype=core.real_dtype()).reshape(self.spec.shape_of(n)) for n in self.spec.outputs}
        else:
            env = core.run(self.spec, inputs)
        if self.rows is not None:
            # the rows of the one output are the tensors the function returns
            data = env[self.spec.outputs[0]]
            if self.lowering == "checked" and data.ndim == 1:
                # ascontiguousarray promotes a scalar to shape (1,). Keep the proved row shape ().
                return tuple(Tensor(Value((), "real", np.asarray(v))) for v in data)
            return tuple(Tensor(Value(data.shape[1:], "real", np.ascontiguousarray(data[k]))) for k in range(self.rows))
        rets = {}
        for name, (how, what) in zip(self.spec.outputs, self.sinks):
            v = Value(env[name].shape, "real", env[name])
            if how == "cell":
                what._v = v
            else:
                rets[what] = Tensor(v)
        return self._returned(rets)

    def _returned(self, rets):
        if self.ret is None:
            return None
        if self.ret == "one":
            return rets[0]
        return tuple(rets[k] for k in range(self.ret))

    def _run_resident(self, bound: dict):
        """Run on the GPU and leave the results there. A tensor whose elements an earlier
        call left on the GPU is read in place, so state a step updates never leaves it."""
        def given(v):
            return v.device if v.device is not None else v.data
        inputs = {}
        for inp, (how, what) in zip(self.spec.inputs, self.sources):
            inputs[inp.name] = (given(bound[what]._v) if how == "arg" else
                                given(what._v) if how == "cell" else what)
        out = self.executor.resident(inputs)
        rets = {}
        for name, (how, what) in zip(self.spec.outputs, self.sinks):
            r, shape = out[name], self.spec.shape_of(name)
            if isinstance(r, np.ndarray):
                v = Value(shape, "real", np.asarray(r, dtype=core.real_dtype()).reshape(shape))
            else:
                v = Value(shape, "real", None, device=r)
            if how == "cell":
                what._v = v
            else:
                rets[what] = Tensor(v)
        return self._returned(rets)


class Compiled:
    def __init__(self, fn, *, loops=True, options):
        self.pi_options = options
        self.fn = fn
        self.loops = loops
        self.checked = types.checked(fn)
        self.sig = inspect.signature(fn)
        # Plain positional parameters bind by position; `inspect` is only needed for the rest.
        self.positional = (tuple(self.sig.parameters)
                           if all(p.kind is p.POSITIONAL_OR_KEYWORD for p in self.sig.parameters.values()) else None)
        self.kernels: dict[tuple, Kernel | ControlKernel] = {}
        self.last: Kernel | ControlKernel | None = None
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __call__(self, *args, **kwargs):
        from .tensor import _TRACE
        if _TRACE:                       # called from inside another compiled function: just part of it
            return self.checked(*args, **kwargs)
        if not kwargs and self.positional is not None and len(args) == len(self.positional):
            bound = dict(zip(self.positional, args))
        else:
            ba = self.sig.bind(*args, **kwargs)
            ba.apply_defaults()
            bound = dict(ba.arguments)
        from .nn import _refresh_list_parameters
        _refresh_list_parameters()
        cells, settings, opaque = self._discover(bound)
        tensors = [(n, v) for n, v in bound.items() if isinstance(v, Tensor)]
        # which handles hold the very same value: a trace would merge them into one input
        held = [id(v._v) for _, v in tensors] + [id(c._v) for _, c in cells]
        key = (core.real_dtype(), tuple((n, v.shape, v.kind) for n, v in tensors), settings, tuple(held.index(h) for h in held))
        for _, c in cells:
            if c.is_param and c.grad is not None:
                raise RuntimeError(
                    f"{self.fn.__name__}: a parameter enters with a gradient; gradients are local to a "
                    "compiled call, so clear them first (opt.zero_grad())")
        k = self.kernels.get(key) if opaque is None else None
        guarded = k.interpreter if isinstance(k, Kernel) and k.lowering == "checked" else k
        if isinstance(guarded, ControlKernel) and not guarded.valid(bound):
            k = None
        if k is None:
            before = {t: (t._v, t.grad) for _, t in tensors + cells}
            try:
                if opaque is None:
                    out, k = self._compile(args, kwargs, bound, cells)
                else:
                    out, k = self._trace(args, kwargs, bound, cells)
                    k.detail = f"trace depends on opaque Python value {opaque}; rerun on each call"
                    k.dir = k.first = None
            except Exception:
                for t, (value, grad) in before.items():
                    t._v, t.grad = value, grad
                raise
            if opaque is None:
                self.kernels[key] = k
            self.last = k
            if isinstance(k, Kernel):
                k.take(bound)
            return out
        self.last = k
        out = k.run(bound)
        if isinstance(k, Kernel):
            k.take(bound)
        return out

    def _discover(self, bound):
        """`discover`, reusing the last walk when every object it read is unchanged. Only
        for calls whose arguments are all tensors: other arguments are walked afresh."""
        if any(not isinstance(v, Tensor) for v in bound.values()):
            return discover(self.fn, bound)
        cached = self.__dict__.get("_walk")
        if cached is not None and _holds(cached[0]):
            return cached[1]
        guards = []
        found = discover(self.fn, bound, guards)
        self._walk = (guards, found) if found[2] is None else None
        return found

    def _compile(self, args, kwargs, bound, cells):
        from . import verify
        general = control_frontend.capture(self.fn, bound, cells) if self.loops else None
        if general is not None:
            kernel = ControlKernel(self.fn, general, self.pi_options)
            supplied = os.path.join(verify.kernel_dir(self.fn, kernel), "candidate.cu")
            explicit = os.path.isfile(supplied)
            inputs = [(_ident(n), v) for n, v in bound.items() if isinstance(v, Tensor)]
            inputs.extend((_ident(n), v) for n, v in cells)
            with self._lowering_errors(kernel):
                checked_case = lower_claim.supports_checked_lowering(general.program, bound, kernel.cells)

            def cached_flat_trace():
                try:
                    traced = self._trace(args, kwargs, bound, cells)
                except Exception:
                    # A failed speculative trace cannot match a flat cache entry.
                    # The structured lowering still gets to check this function.
                    return None
                if traced[1].ir is None:
                    return None
                path = supplied if explicit else os.path.join(verify.kernel_dir(self.fn, traced[1]), "candidate.cu")
                return (traced, path) if os.path.isfile(path) else None

            if not checked_case and (explicit or verify.has_flat_candidate(self.fn, inputs)):
                cached = cached_flat_trace()
                if cached is not None:
                    traced, path = cached
                    verify.attach(traced[1], self.fn, candidate_path=path, options=self.pi_options)
                    return traced
            with self._lowering_errors(kernel):
                k, run_loops = self._lowered(general, kernel, bound, cells, checked_case=checked_case)
            if explicit:
                verify.attach(k, self.fn, candidate_path=supplied, options=self.pi_options)
                return k.run(bound), k
            if verify.has_saved_text(self.fn, k):
                # Saved CUDA that is proved at this shape computes the call: the loops,
                # which at a longer input take far longer than the proof, are not run.
                verify.attach(k, self.fn, options=self.pi_options, ask=False)
                if k.status == "verified":
                    return k.run(bound), k
            elif checked_case:
                # A file under a flat hash may implement the checked equations or the
                # unrolled trace. Only the exact flat hash can supply CUDA for the latter.
                paths = list(verify.flat_candidates(self.fn, inputs))
                cached = None
                if len(paths) > 1:
                    cached = cached_flat_trace()
                    paths = [cached[1]] if cached else []
                if paths:
                    verify.attach(k, self.fn, candidate_path=paths[0], options=self.pi_options, ask=False)
                    if k.status == "verified":
                        return k.run(bound), k
                    cached = cached or cached_flat_trace()
                    if cached is not None:
                        traced, path = cached
                        verify.attach(traced[1], self.fn, candidate_path=path, options=self.pi_options)
                        return traced
            with self._lowering_errors(kernel):
                out = run_loops()
                if out is None:
                    raise ValueError("the loop cross-check returned no result. Expected a tuple of tensor rows.")
            verify.attach(k, self.fn, options=self.pi_options)
            return out, k
        out, k = self._trace(args, kwargs, bound, cells)
        verify.attach(k, self.fn, options=self.pi_options)
        return out, k

    @contextmanager
    def _lowering_errors(self, kernel):
        """Report failures from lowering and its cross-check on the captured specialization."""
        from . import loops, verify
        try:
            yield
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            if isinstance(exc, loops.Unsupported):
                reason = (f"unsupported loop construct: {reason}. Rewrite the loop, or try "
                          "@lm.compile(loops=False) if it can be unrolled at this input shape.")
            kernel.status = "rejected"
            kernel.detail = f"could not lower the structured function to tensor IR: {reason}"
            raise verify.Rejected(f"{self.fn.__name__}: {kernel.detail}", kernel) from exc

    def _propose_lowering(self, general, interpreter, bound, cells, *, normalize=False) -> lower_claim.LoweringCandidate | None:
        """Propose tensor equations and their bindings for this specialization."""
        from . import loops
        low = loops.lower(general.program, tuple(bound[p] for p in interpreter.params), interpreter.cells)
        arg_of = {v._v.name: n for n, v in bound.items() if isinstance(v, Tensor)}
        cell_of = {}
        for path, c in cells:
            cell_of.setdefault(c._v.name, (path, c))
        names, inputs, sources, used = {}, [], [], set()

        def unique(name):
            while name in used:
                name += "_"
            used.add(name)
            return name

        for v in low.values:
            if v.name not in low.leaves:
                continue
            if v.name in arg_of:
                names[v.name], source = unique(_ident(arg_of[v.name])), ("arg", arg_of[v.name])
            elif v.name in cell_of:
                names[v.name], source = unique(_ident(cell_of[v.name][0])), ("cell", cell_of[v.name][1])
            elif v.name in low.literals:
                names[v.name], source = unique(f"const{len(sources)}"), ("const", v.data)
            else:
                raise ValueError(f"a tensor of shape {v.shape} has no input binding. Pass it as a function argument.")
            inputs.append(Input(names[v.name], v.shape, v.kind))
            sources.append(source)
        count = 0
        for v in low.values:
            if v.name not in names:
                names[v.name] = "ret" if v is low.result else f"t{count}"
                count += v is not low.result
        defs = [core.canon(low.definition(v, names.__getitem__)) for v in low.values if v.name not in low.leaves]
        if any(_has_rand(d.body) for d in defs):
            raise ValueError("lm.rand inside a loop is unsupported. Generate the random tensor before the call "
                             "and pass it as an argument.")
        program = Program(_bounds(inputs, defs), defs, ["ret"])
        if normalize:
            program = core.normalize(core.live(program))
            by_name = {i.name: source for i, source in zip(inputs, sources, strict=True)}
            sources = [by_name[i.name] for i in program.inputs]
        return lower_claim.LoweringCandidate(program, sources, [("ret", 0)], "one", low.rows)

    def _lowered(self, general, interpreter, bound, cells, *, checked_case=None):
        from . import lower_verify

        if checked_case is None:
            checked_case = lower_claim.supports_checked_lowering(general.program, bound, interpreter.cells)
        candidate = self._propose_lowering(general, interpreter, bound, cells, normalize=checked_case)
        if candidate is None:
            raise ValueError("no lowering candidate was produced. Rewrite the loop or use @lm.compile(loops=False).")
        if checked_case:
            verdict = lower_verify.check(general.program, bound, interpreter.cells, candidate,
                                         proof=getattr(candidate, "certificate", None))
            if not verdict.ok:
                raise ValueError(f"loop-lowering validation failed: {verdict.reason}")
            if verdict.claim is None:
                raise ValueError(f"loop-lowering validation returned no proof of the C.preserves claim ({verdict.reason})")
        sources = candidate.sources
        if checked_case:
            # The claim identifies inputs by value at this specialization. Keep
            # a real captured handle for subsequent calls, even if a producer
            # supplied a temporary handle for the same value.
            captured = {id(t._v): t for t in interpreter.cells.values()}
            sources = [(how, captured[id(what._v)] if how == "cell" else what) for how, what in sources]
        k = Kernel(self.fn.__name__, candidate.program, sources, candidate.sinks, candidate.ret,
                   rows=candidate.rows)
        if k.ir is None:
            raise ValueError(k.unsupported)
        if checked_case:
            if k.ir != candidate.program:
                raise ValueError("the installed equations differ from the validated candidate. "
                                 "Please report this lowering with the function and input shapes.")
            k.lowering, k.lowering_claim, k.lowering_certificate = "checked", verdict.claim, verdict.certificate
        else:
            k.lowering = "legacy"
        k.interpreter = interpreter

        def run_loops():
            out = interpreter.run(bound)            # the rows as Python computes them
            name, = k.spec.outputs
            row = k.spec.shape_of(name)[1:]
            if type(out) is not tuple:
                raise ValueError(f"the loop must return a tuple of tensor rows, but returned {type(out).__name__}")
            if len(out) != k.rows:
                raise ValueError(f"the tensor IR expects {k.rows} rows, but the loop returned {len(out)}")
            for i, r in enumerate(out):
                if not isinstance(r, Tensor) or r.kind != "real" or r.shape != row:
                    actual = f"{r.kind} tensor of shape {r.shape}" if isinstance(r, Tensor) else type(r).__name__
                    raise ValueError(f"loop output row {i} has type {actual}, but the tensor IR expects "
                                     f"a real tensor of shape {row}")
            data = k.inputs(bound)
            rows = np.stack([r._v.data for r in out])
            if core.cost(k.spec) <= _CROSS_CHECK:
                got = core.run(k.spec, data)[name]
                if got.shape != rows.shape or not np.allclose(got, rows, rtol=1e-4, atol=1e-5, equal_nan=True):
                    raise ValueError("numerical cross-check failed: the tensor IR and the loop returned different "
                                     "results on this input. Please report this lowering with the function and input shapes.")
            k.first = data, {name: rows}
            return out

        return k, run_loops

    @property
    def spec(self) -> Program | control.Program | None:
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

        used_names = set()

        def unique(name):
            while name in used_names:
                name += "_"
            used_names.add(name)
            return name

        def output(name: str, v: Value, sink):
            name = unique(name)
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
                names[vname] = unique(_ident(arg_of[vname]))
                sources.append(("arg", arg_of[vname]))
            elif vname in cell_of:
                names[vname] = unique(_ident(cell_of[vname][0]))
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


def _updated_arguments(spec: Program, sources: list) -> tuple:
    """The arguments that an output of the program is, with one row replaced: an output
    `out[r, ...] = select(r == position[...], new, x[r, ...])` where x is an argument."""
    argument = {i.name: what for i, (how, what) in zip(spec.inputs, sources) if how == "arg" and i.kind == "real"}
    index = {i.name for i in spec.inputs if i.kind == "index"}
    by_name = {d.name: d for d in spec.defs}
    taken = []
    for name in spec.outputs:
        d, seen = by_name.get(name), set()
        # an output may be another tensor under a second name
        while (d is not None and d.name not in seen and isinstance(d.body, Read) and d.body.tensor in by_name
               and d.body.idx == tuple(core.IVar(v) for v in d.vars)):
            seen.add(d.name)
            d = by_name[d.body.tensor]
        b = d.body if d is not None else None
        if (isinstance(b, core.Select) and d.vars and b.i == core.IVar(d.vars[0])
                and isinstance(b.j, IRead) and b.j.tensor in index and isinstance(b.b, Read)
                and b.b.tensor in argument and b.b.idx == tuple(core.IVar(v) for v in d.vars)):
            taken.append(argument[b.b.tensor])
    return tuple(dict.fromkeys(taken))


def _has_rand(e) -> bool:
    found = []

    def g(x):
        if isinstance(x, core.Rand):
            found.append(x)
        for f in ("a", "b", "body", "init", "base", "step"):
            y = getattr(x, f, None)
            if isinstance(y, core.Expr):
                g(y)

    g(e)
    return bool(found)


def _bounds(inputs: list[Input], defs: list[Def]) -> list[Input]:
    """An index tensor used to look up an axis of size n holds values below n. So does one
    that names a row of such an axis (`select(row == position, ...)`), and one that says up
    to which row a sum or a maximum over it runs: the rows it counts have to exist.

    This finds the bound a program needs. Whether every read is in bounds under it is
    checked where the program is proved (`prove._wellformed`), and the bound itself is
    enforced on the values of every call."""
    shapes = {i.name: i.shape for i in inputs} | {d.name: d.shape for d in defs}
    bound: dict[str, int] = {}

    def put(tensor: str, n: int):
        bound[tensor] = min(bound.get(tensor, n), n)

    def fr(r: Read):
        for e, n in zip(r.idx, shapes[r.tensor]):
            if isinstance(e, IRead):
                put(e.tensor, n)
        return r

    def offset(e, var: str):
        """d where the index e is var + d."""
        if e == core.IVar(var):
            return 0
        if isinstance(e, core.IBin) and e.op == "+":
            for a, b in ((e.a, e.b), (e.b, e.a)):
                if a == core.IVar(var) and isinstance(b, core.IConst):
                    return b.value
        return None

    def walk(x, ranges: dict):
        if isinstance(x, core.Select):
            for var, other in ((x.i, x.j), (x.j, x.i)):
                if isinstance(var, core.IVar) and var.name in ranges and isinstance(other, IRead):
                    put(other.tensor, ranges[var.name])
            walk(x.a, ranges)
            walk(x.b, ranges)
        elif isinstance(x, core.Reduction):
            walk(x.init, ranges)
            if isinstance(x.size, int):
                walk(x.body, {**ranges, x.var: x.size})
                return
            # `position + c` terms: the term at the counter k reads row k + d of an axis of n rows
            position, c = x.size, 0
            if isinstance(position, core.IBin) and position.op == "+":
                for a, b in ((position.a, position.b), (position.b, position.a)):
                    if isinstance(a, IRead) and isinstance(b, core.IConst):
                        position, c = a, b.value
            if isinstance(position, IRead):
                def rows(r: Read):
                    for e, n in zip(r.idx, shapes[r.tensor]):
                        d = offset(e, x.var)
                        if d is not None:
                            put(position.tensor, n - c - d + 1)
                    return r
                core.map_reads(x.body, rows, lambda r: r)
            walk(x.body, ranges)
        elif isinstance(x, (core.Add, core.Mul)):
            walk(x.a, ranges)
            walk(x.b, ranges)
        elif isinstance(x, (core.Neg, core.Fn)):
            walk(x.a, ranges)

    for d in defs:
        core.map_reads(d.body, fr, lambda r: r)
        walk(d.body, dict(zip(d.vars, d.shape)))
    return [Input(i.name, i.shape, i.kind, bound.get(i.name)) for i in inputs]


def compile(fn=None, *, model: str | None = None, effort: str | None = None,
            token_budget: int | None = None, loops=True):
    """Compile a function to tensor IR. Unsupported structured lowerings raise verify.Rejected.
    Pass loops=False to trace the function with loops unrolled at the input shape.
    model and effort select the Pi model and thinking level for new proposals; give both
    to let Lemma ask pi for CUDA it has not got. Without them pi is never asked (nor looked
    for): CUDA saved by `lemma verify --save`, which any coding agent can write, is proved
    and run. A successfully lowered function can run on the reference interpreter without CUDA.
    token_budget optionally limits output tokens per session, checked between turns.
    """
    if (model is None) != (effort is None):
        raise ValueError("pass both model= and effort= to let pi write CUDA, or neither")
    if model is None and token_budget is not None:
        raise ValueError("token_budget limits pi sessions: pass it with model= and effort=")
    options = None if model is None else llm.Options(model, effort, token_budget)
    if fn is None:
        return lambda function: Compiled(function, loops=loops, options=options)
    return Compiled(fn, loops=loops, options=options)
