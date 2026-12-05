"""What a PyTorch program computes.

`lift` takes a `torch.export.ExportedProgram` decomposed to Core ATen (`export` makes one) and
returns the same computation in the core calculus, with the spec's inputs and outputs: one
definition per operation that computes numbers. It is the trusted reading of a PyTorch
function, as `stablehlo.lift` is for JAX, and it is a whitelist: an operation, an argument
that is not its default, an element type or a shape that is not read here is refused, with
the reason.

What this trusts: torch.export, which runs the function on fake tensors and records the ATen
operations it calls, then decomposes them into Core ATen (the stable set of about 180
operations that PyTorch's compilers consume); and PyTorch's ATen kernels, which compute those
operations when the program runs. The definitions below say what each operation computes,
over the reals: the proof is about the reals, as everywhere in Lemma.

Element types are FP32 for numbers, int64 or int32 for indices, and booleans. An index is read
as a natural number with an interval: an index input of the spec ranges over [0, bound), so a
lookup is read only where every index it can see is inside the table, and a comparison of
indices is decided from the intervals or is an equality of two indices (`Select`). The values,
the layouts, the reductions and the matrix products are those of the StableHLO reader
(`stablehlo._Reader`), whose code reads them here too.

    numbers    add, sub, mul, div (by a tensor or a number), neg, exp, log, sqrt, rsqrt,
               reciprocal, relu, clamp(min=0), sigmoid, tanh, gelu (approximate="tanh"), pow
               by 1, 2, 3, 0.5, -1 or -0.5, maximum, where, full, full_like, scalar_tensor,
               _to_copy
    indices    add and mul of naturals, comparisons with a number or an index (eq, ne, lt, le,
               gt, ge), logical_not, where, _to_copy
    layout     view, _unsafe_view, reshape, permute, expand, unsqueeze, squeeze, slice,
               select, cat (read only at a constant position along the joined axis), clone,
               alias
    reductions sum, mean, amax; mm, bmm, addmm
    lookups    embedding, gather, index (index tensors at adjacent axes), arange
    composites _softmax, _log_softmax, native_layer_norm, scaled_dot_product_attention (no mask,
               no dropout, not causal)

A number written in the program (`x * 0.1`) is the FP32 number PyTorch makes of it, as for
JAX. A division is by the real number (`x / 3` is x times the real 1/3), which is how
`lemma.Tensor` reads it too; the composites are read as the same definitions Lemma's own
functions make (`lemma.nn.functional.softmax` and the like), so that a PyTorch function and its
Lemma spec are compared definition for definition.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import operator

import numpy as np

from . import core, stablehlo
from .core import Const, Def, Fn, IConst, IRead, IVar, Max, Program, Read, Sum
from .core import add, mul, neg
from .stablehlo import _Bool, _Int, _Real, _bool_splat, _remap, _use

INDEX_MAX = 2**31 - 1        # an index wider than this is refused where it is used (as in StableHLO)


class Reject(stablehlo.Reject):
    """The exported program is outside what the reader can vouch for."""


def _torch():
    try:
        import torch
    except ImportError as e:            # pragma: no cover - depends on the environment
        raise Reject(f"reading PyTorch needs torch (pip install torch): {e}") from e
    return torch


# -- exporting ---------------------------------------------------------------------------------


def decompositions():
    """Core ATen's decompositions, except scaled_dot_product_attention, which is read whole:
    its decomposition guards rows that are all -inf with comparisons of numbers, which the
    calculus has not."""
    torch = _torch()
    from torch._decomp import core_aten_decompositions
    table = core_aten_decompositions()
    for op in list(table):
        if "scaled_dot_product" in str(op):
            del table[op]
    return table


def export(fn, args, kwargs=None):
    """`fn` (a function of tensors, or an `nn.Module`) exported at `args` and decomposed to
    Core ATen: the program `lift` reads."""
    torch = _torch()
    module = fn if isinstance(fn, torch.nn.Module) else _Function(fn)
    # The examples are exported as they are: a copy could change what the function sees (its
    # strides, requires_grad) and so the program recorded. But torch.export folds arguments
    # that share memory into one input, which would prove the claim only where they are equal:
    # examples that share memory, with each other or with the module's tensors, are refused.
    from torch.utils import _pytree
    args, kwargs = tuple(args), dict(kwargs or {})
    seen = {}
    leaves = [("an argument", t) for t in _pytree.tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
    leaves += [(f"the module's {n}", t) for n, t in [*module.named_parameters(), *module.named_buffers()]]
    for what, t in leaves:
        if not t.untyped_storage().nbytes():
            continue
        key = t.untyped_storage().data_ptr()
        if key in seen and "an argument" in (what, seen[key]):
            raise Reject(f"{what} shares memory with {seen[key]}: give each argument a tensor of its own "
                         "(torch.export would read them as one input)")
        seen.setdefault(key, what)
    program = torch.export.export(module, args, kwargs)
    return program.run_decompositions(decompositions())


def _Function(fn):
    """A module whose forward is `fn`, with fn's signature, so that torch.export names each
    input after fn's argument."""
    import inspect
    torch = _torch()

    class Function(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fn = fn

        def forward(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    try:
        sig = inspect.signature(fn)
        self_ = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
        Function.forward.__signature__ = sig.replace(parameters=[self_, *sig.parameters.values()])
    except (TypeError, ValueError):
        pass
    return Function()


# -- the interface ---------------------------------------------------------------------------


def _kind(dtype) -> str:
    torch = _torch()
    if dtype == torch.float32:
        return "real"
    if dtype in (torch.int64, torch.int32):
        return "int"
    if dtype == torch.bool:
        return "bool"
    raise Reject(f"a tensor of {dtype}: Lemma reads FP32 numbers (no other float width), int64 or int32 indices, and booleans")


def _shape(val) -> tuple[int, ...]:
    shape = []
    for n in val.shape:
        if not isinstance(n, int):
            raise Reject(f"a tensor of shape {tuple(val.shape)}: shapes are static (export without dynamic_shapes)")
        shape.append(int(n))
    if any(n < 1 for n in shape):
        raise Reject(f"an empty tensor, of shape {tuple(shape)}")
    return tuple(shape)


def _val(node):
    torch = _torch()
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        raise Reject(f"{node.name} is not a tensor")
    return val


def _holders(program):
    from torch.export.graph_signature import TensorArgument
    nodes = [n for n in program.graph.nodes if n.op == "placeholder"]
    specs = program.graph_signature.input_specs
    if len(nodes) != len(specs):
        raise Reject("the graph and its signature list different inputs")
    for node, s in zip(nodes, specs):
        if not isinstance(s.arg, TensorArgument):
            raise Reject(f"input {node.name} is a {type(s.arg).__name__}: only tensors are read")
    return list(zip(nodes, specs))


def state(program, target: str):
    """The value of a parameter, a buffer or a constant tensor of an exported program."""
    if target in program.state_dict:
        return program.state_dict[target]
    if target in program.constants:
        return program.constants[target]
    raise Reject(f"no value for {target}")


def constants(program) -> list[tuple[object, object]]:
    """(node, value) for each tensor the function makes from numbers written in it
    (`torch.tensor(16.0)`): torch.export lifts them to inputs, but their values are part of the
    program, and are read as such (`_constant`), never as inputs."""
    from torch.export.graph_signature import InputKind
    return [(node, state(program, s.target)) for node, s in _holders(program) if s.kind == InputKind.CONSTANT_TENSOR]


def _constant(value):
    """A constant tensor as a value: one number repeated (refused otherwise, as a table of
    different constants is refused in StableHLO)."""
    import numpy as _np
    kind, shape = _kind(value.dtype), _shape(value)
    flat = value.detach().cpu().reshape(-1)
    if not bool((flat == flat[0]).all()):
        raise Reject("a constant tensor with different elements: only one number repeated is read")
    v = flat[0].item()
    if kind == "real":
        return stablehlo._real_splat(shape, _fp32(v, "a constant tensor"))
    if kind == "bool":
        return _bool_splat(shape, bool(v))
    if not 0 <= v <= INDEX_MAX:
        raise Reject(f"a constant index {v} that is not a natural number below 2^31")
    return _Int(shape, lambda idx: IConst(int(v)), int(v), int(v))


def placeholders(program) -> list[tuple[str, str, object]]:
    """(name, role, node) for each input of the exported program, in order, constants left out
    (`constants`): a parameter or a buffer is named after its path in the module (`fc.weight`
    as `self_fc_weight`), an input of the function after the placeholder torch.export made for
    it (the argument's name)."""
    from torch.export.graph_signature import InputKind
    from . import compiler
    out, used = [], set()
    for node, s in _holders(program):
        if s.kind == InputKind.CONSTANT_TENSOR:
            continue
        if s.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            # as Lemma names a module's tensors: `self.fc.weight` is `self_fc_weight`
            name, role = compiler._ident(f"self.{s.target}"), s.kind.name.lower()
        elif s.kind == InputKind.USER_INPUT:
            name, role = compiler._ident(node.name), "input"
        else:
            raise Reject(f"input {node.name} is a {s.kind.name}: parameters, buffers and tensors are read")
        if name in used:
            raise Reject(f"two inputs are both named {name} once made identifiers (as {node.name} is): "
                         "rename one, so that each binds one input")
        used.add(name)
        out.append((name, role, node))
    return out


def module_state(program) -> dict[str, tuple[str, object]]:
    """{name: (role, value)} for each parameter and buffer of an exported program, named as
    `placeholders` names them."""
    from torch.export.graph_signature import InputKind
    specs = {node: s for node, s in _holders(program)}
    return {name: (role, state(program, specs[node].target)) for name, role, node in placeholders(program)
            if role in ("parameter", "buffer")}


def signature(program, bounds: dict[str, int] | None = None):
    """The interface of an exported program: an IR input for each of its inputs (`placeholders`),
    and the shape of each result. An index input needs its bound in `bounds` (by name, or by
    position as `arg<k>`): every value is below it."""
    from .core import Input
    bounds = dict(bounds or {})
    inputs, params = [], []
    for k, (name, role, node) in enumerate(placeholders(program)):
        val = _val(node)
        kind, shape = _kind(val.dtype), _shape(val)
        if kind == "real":
            inputs.append(Input(name, shape))
        elif kind == "int":
            # by the argument's own name first, then its position, then the identifier made of it
            bound = bounds.get(node.name, bounds.get(f"arg{k}", bounds.get(name)))
            if bound is None:
                raise Reject(f"input {k} ({name}) holds indices: give the bound every value is below, "
                             f"--bound {name}=N")
            inputs.append(Input(name, shape, "index", int(bound)))
        else:
            raise Reject(f"input {k} ({name}) holds booleans: Lemma reads FP32 and index inputs")
        params.append(name)
    shapes = []
    for node in _results(program):
        val = _val(node)
        if _kind(val.dtype) != "real":
            raise Reject("a result is not FP32: Lemma compares FP32 results only")
        shapes.append(_shape(val))
    return inputs, params, shapes


def _results(program) -> list:
    from torch.export.graph_signature import OutputKind, TensorArgument
    for s in program.graph_signature.output_specs:
        if s.kind != OutputKind.USER_OUTPUT:
            raise Reject(f"the program has a {s.kind.name} output: a function that changes its inputs or "
                         "buffers is not read")
        if not isinstance(s.arg, TensorArgument):
            raise Reject(f"a result is a {type(s.arg).__name__}: only tensors are read")
    out = [n for n in program.graph.nodes if n.op == "output"]
    if len(out) != 1:
        raise Reject("the graph has no single output")
    values = out[0].args[0]
    values = list(values) if isinstance(values, (tuple, list)) else [values]
    if any(v is None or not hasattr(v, "op") for v in values):
        raise Reject("a result that is not a tensor the graph computes")
    return values


# -- reading ---------------------------------------------------------------------------------

_OPS: dict[str, tuple] = {}


def _op(*names, reads=()):
    """The reading of the operations `names`: the arguments it reads are `reads`; every other
    argument must have its default value, or the operation is refused."""
    def put(f):
        for n in names:
            _OPS[n] = (f, frozenset(reads))
        return f
    return put


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b or (a is None and b is None)


def _fp32(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Reject(f"{what}: {value!r} is not a number")
    v = float(np.float32(value))
    if not math.isfinite(v):
        raise Reject(f"{what}: the number {value!r} is not a real FP32 number")
    return v


def _dim(d: int, rank: int, what: str) -> int:
    if isinstance(d, bool) or not isinstance(d, int) or not -max(rank, 1) <= d < max(rank, 1):
        raise Reject(f"{what}: axis {d!r} of a tensor with {rank} axes")
    return d % max(rank, 1)


def _broadcast_shape(*shapes) -> tuple[int, ...]:
    n = max(len(s) for s in shapes)
    out = []
    for k in range(n):
        sizes = {s[k - n + len(s)] for s in shapes if k - n + len(s) >= 0} - {1}
        if len(sizes) > 1:
            raise Reject(f"shapes {[tuple(s) for s in shapes]} do not broadcast")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


@dataclass(eq=False)
class _Reshaped(_Real):
    """A value that is `origin` reshaped (row-major). A reshape of it is a reshape of the
    origin, and a matrix product of it that only merged leading axes is defined over those
    axes: PyTorch computes `x @ w` for x of shape (b, t, m) as a product of x viewed as
    (b * t, m), viewed back as (b, t, n), and that round trip is read as the product over
    (b, t, n) it is, with no index divided and taken modulo to merge and split the axes."""
    origin: _Real | None = None


def _plain(x):
    """A reshaped value as an ordinary one, where the StableHLO reader compares kinds by type."""
    return _Real(x.shape, x.at, x.splat) if isinstance(x, _Reshaped) else x


class _Reader(stablehlo._Reader):
    def __init__(self, program, spec: Program, params: list[str] | None):
        self.start(spec, params)
        self.program = program

    def result(self, node, shape, at) -> _Real:
        """A definition for a node's value, named for the output it is (when it has the shape
        the node has: a reduction that keeps its axes is defined first and reshaped after)."""
        name = None
        if node is not None and not self.inline and node in self.outputs:
            if tuple(shape) == _shape(_val(node)):
                name = self.outputs.pop(node)
        return self.define(shape, at, name)

    def run(self) -> Program:
        holders = placeholders(self.program)
        if len(holders) != len(self.params):
            raise Reject(f"the program takes {len(holders)} inputs, the spec has {len(self.params)} to bind "
                         f"({', '.join(self.params)})")
        if len(set(self.params)) != len(self.params):
            raise Reject("an input is bound to two arguments")
        env = {node: _constant(value) for node, value in constants(self.program)}
        targets = {node: s.target for node, s in _holders(self.program)}
        for name, (_, role, node) in zip(self.params, holders):
            spec_input = self.inputs.get(name)
            if spec_input is None:
                raise Reject(f"input {node.name}: the spec has no input {name}")
            val = _val(node)
            kind, shape = _kind(val.dtype), _shape(val)
            if shape != tuple(spec_input.shape):
                raise Reject(f"input {name} has shape {list(shape)}, the spec's input {list(spec_input.shape)}")
            if spec_input.kind == "real":
                if kind != "real":
                    raise Reject(f"input {name} is {val.dtype}; the spec's input holds FP32 numbers")
                env[node] = _Real(shape, lambda idx, n=name: Read(n, tuple(idx)))
            else:
                if kind != "int":
                    raise Reject(f"input {name} is {val.dtype}; the spec's input holds indices")
                hi = INDEX_MAX if spec_input.bound is None else spec_input.bound - 1
                if role in ("parameter", "buffer"):
                    # its value is known: the proof holds only if every index in it is in range
                    held = state(self.program, targets[node])
                    if held.numel() and (int(held.min()) < 0 or int(held.max()) > hi):
                        raise Reject(f"{name} holds indices in [{int(held.min())}, {int(held.max())}], "
                                     f"outside [0, {hi}]: give a bound above every index it holds")
                env[node] = _Int(shape, lambda idx, n=name: IRead(n, tuple(idx)), 0, hi)
        results = _results(self.program)
        if len(results) != len(self.spec.outputs):
            raise Reject(f"the program returns {len(results)} values, the spec has {len(self.spec.outputs)} outputs")
        for node, name in zip(results, self.spec.outputs):
            val = _val(node)
            if _kind(val.dtype) != "real" or _shape(val) != tuple(self.spec.shape_of(name)):
                raise Reject(f"result for {name} is {val.dtype} of shape {list(val.shape)}; the spec's output is "
                             f"FP32 of shape {list(self.spec.shape_of(name))}")
            self.outputs.setdefault(node, name)
        for node in self.program.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node.op != "call_function":
                raise Reject(f"{node.op} {node.target}: only calls of ATen operations are read")
            env[node] = self.call(node, env)
        values = [env[n] for n in results]
        named = {d.name for d in self.defs}
        for value, name in zip(values, self.spec.outputs):
            if not isinstance(value, _Real):
                raise Reject(f"the result for {name} is not a tensor of numbers")
            if name not in named:
                # an input, a layout of something, or a value returned twice: copy it
                self.define(value.shape, value.at, name)
                named.add(name)
        return Program(list(self.spec.inputs), self.defs, list(self.spec.outputs))

    # -- one operation -----------------------------------------------------------------------

    def call(self, node, env):
        torch = _torch()
        target = node.target
        if target is operator.getitem:
            whole, k = node.args
            value = env[whole]
            if not isinstance(value, tuple) or not isinstance(k, int) or not 0 <= k < len(value):
                raise Reject(f"{node.name}: an item of something that is not a tuple of results")
            if value[k] is None:
                raise Reject(f"{node.name}: a result that is not read")
            return value[k]
        if not isinstance(target, torch._ops.OpOverload):
            raise Reject(f"a call of {target}: only ATen operations are read")
        name = str(target)
        if name not in _OPS:
            raise Reject(f"{name} is not read: the operations read are listed in lemma/aten.py")
        f, reads = _OPS[name]
        args = self.bind(node, target, reads, env)
        value = f(self, node, **args)
        if value is not _NOTHING:
            self.check(node, value)
        return value

    def bind(self, node, target, reads, env) -> dict:
        """The arguments of a call by name, defaults filled in; an argument the reading does not
        read must have its default value."""
        schema = target._schema
        given = dict(node.kwargs)
        positional = list(node.args)
        out = {}
        for k, arg in enumerate(schema.arguments):
            if k < len(positional) and not arg.kwarg_only:
                value = positional[k]
            elif arg.name in given:
                value = given.pop(arg.name)
            elif arg.has_default_value():
                value = arg.default_value
            else:
                raise Reject(f"{target}: argument {arg.name} is missing")
            if arg.name in reads:
                out[arg.name] = self.value(value, env)
            elif not (arg.has_default_value() and _same(value, arg.default_value)):
                raise Reject(f"{target} with {arg.name}={value!r}: only its default "
                             f"({arg.default_value if arg.has_default_value() else 'none'}) is read")
        if given or len(positional) > len(schema.arguments):
            raise Reject(f"{target}: arguments the schema does not have")
        return out

    def value(self, v, env):
        torch = _torch()
        if isinstance(v, torch.fx.Node):
            if v not in env:
                raise Reject(f"{v.name} is used where it is not defined")
            return env[v]
        if isinstance(v, (list, tuple)):
            return [self.value(x, env) for x in v]
        return v

    def check(self, node, value):
        """The value read has the shape and the kind of what torch.export says the node is."""
        val = node.meta.get("val")
        if isinstance(value, tuple):
            if not isinstance(val, (tuple, list)) or len(val) != len(value):
                raise Reject(f"{node.target}: results that do not fit")
            for v, x in zip(value, val):
                if v is not None:
                    self._check(node, v, x)
            return
        self._check(node, value, val)

    def _check(self, node, value, val):
        torch = _torch()
        if not isinstance(val, torch.Tensor):
            raise Reject(f"{node.target}: a result that is not a tensor")
        kind = "real" if isinstance(value, _Real) else "int" if isinstance(value, _Int) else \
            "bool" if isinstance(value, _Bool) else None
        if value is None or kind != _kind(val.dtype) or tuple(value.shape) != _shape(val):
            raise Reject(f"{node.target}: read as {kind} of shape {getattr(value, 'shape', None)}, "
                         f"where torch.export says {val.dtype} of shape {tuple(val.shape)}")

    # -- helpers -----------------------------------------------------------------------------

    def tensor(self, x, what: str, kinds=(_Real,)):
        if not isinstance(x, kinds):
            names = {_Real: "numbers", _Int: "indices", _Bool: "conditions"}
            given = next((v for k, v in names.items() if isinstance(x, k)), "a number written in the program")
            raise Reject(f"{what}: {given} where " + " or ".join(names[k] for k in kinds) + " are read")
        return x

    def operand(self, x, what: str, index: bool = False):
        """A tensor, or a number written in the program as the tensor it stands for: an
        integer (which may be negative: only comparisons read it) where `index`, else the FP32
        number."""
        if isinstance(x, (_Real, _Int, _Bool)):
            return x
        if index and isinstance(x, int) and not isinstance(x, bool):
            # a number PyTorch narrows to an int32 tensor's type wraps around: refused
            if not -INDEX_MAX - 1 <= x <= INDEX_MAX:
                raise Reject(f"{what} with the integer {x}, outside the range of a 32 bit integer")
            return _Int((), lambda idx, c=x: IConst(c), x, x)
        return stablehlo._real_splat((), _fp32(x, what))

    def expand_to(self, x, shape):
        off = len(shape) - len(x.shape)
        if off < 0:
            raise Reject(f"a tensor of shape {x.shape} broadcast to {shape}")
        return self.broadcast(x, list(range(off, len(shape))), shape)

    def elementwise(self, node, what, f, *xs):
        xs = [self.tensor(x, what) for x in xs]
        shape = _broadcast_shape(*(x.shape for x in xs))
        xs = [self.expand_to(x, shape) for x in xs]
        return self.result(node, shape, lambda idx: f(*(x.at(idx) for x in xs)))

    def binary(self, node, what, f, a, b, integer=None):
        a = self.operand(a, what, index=isinstance(b, _Int))
        b = self.operand(b, what, index=isinstance(a, _Int))
        if isinstance(a, _Int) or isinstance(b, _Int):
            if integer is None or not (isinstance(a, _Int) and isinstance(b, _Int)):
                raise Reject(f"{what} of indices: only add and mul of indices are read")
            if a.lo < 0 or b.lo < 0:
                raise Reject(f"{what} of an index and a negative number: indices are natural numbers")
            shape = _broadcast_shape(a.shape, b.shape)
            return self.integer(integer, [self.expand_to(a, shape), self.expand_to(b, shape)], shape)
        return self.elementwise(node, what, f, a, b)

    def view(self, x, shape):
        """x reshaped (row-major) to `shape`."""
        if isinstance(x, _Reshaped):
            x = x.origin                    # a reshape of a reshape is a reshape of the first
        if tuple(shape) == tuple(x.shape):
            return x
        v = self.reshape(x, tuple(shape))
        return _Reshaped(v.shape, v.at, v.splat, origin=x) if type(v) is _Real else v

    def merged(self, x, rank_after: int, inner: int):
        """The value x is a view of whose leading axes merge into x's first axis, and whose
        last `inner` axes are x's last ones; else None."""
        o = x.origin if isinstance(x, _Reshaped) else None
        if o is None or len(o.shape) <= rank_after or tuple(o.shape[len(o.shape) - inner:]) != tuple(x.shape[1:]):
            return None
        lead = o.shape[:len(o.shape) - inner]
        return o if math.prod(lead) == x.shape[0] else None

    def keep(self, x, dims, value):
        """A reduction's value with the reduced axes kept, as axes of one."""
        shape = tuple(1 if d in dims else n for d, n in enumerate(x.shape))
        return self.reshape(value, shape)

    def dims(self, dim, rank, what) -> list[int]:
        if rank == 0:
            # a scalar: dim 0 or -1 (or none) names no axis
            given = [] if dim is None else [dim] if isinstance(dim, int) else list(dim)
            if any(d not in (0, -1) for d in given):
                raise Reject(f"{what}: axis {dim!r} of a scalar")
            return []
        if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
            return list(range(rank))
        dims = [dim] if isinstance(dim, int) else list(dim)
        out = [_dim(d, rank, what) for d in dims]
        if len(set(out)) != len(out):
            raise Reject(f"{what}: an axis twice")
        return out

    def summed(self, node, x, dims, keepdim, what):
        if isinstance(x, _Bool):
            if x.known is None:
                raise Reject(f"{what} of conditions that depend on the element")
            count = math.prod(x.shape[d] for d in dims) if x.known else 0
            shape = tuple(n for d, n in enumerate(x.shape) if d not in dims)
            v = _Int(shape, lambda idx: IConst(count), count, count)
            return self.keep(x, dims, v) if keepdim else v
        x = self.tensor(x, what)
        shape = tuple(n for d, n in enumerate(x.shape) if d not in dims)
        v = self.reduction(None if keepdim else node, x, stablehlo._real_splat((), 0.0), dims,
                           "stablehlo.add", shape)
        return self.keep(x, dims, v) if keepdim else v

    def maximum_over(self, x, dims, keepdim, node=None):
        shape = tuple(n for d, n in enumerate(x.shape) if d not in dims)
        # from -inf: the maximum from the first element
        v = self.reduction(None if keepdim else node, x, stablehlo._real_splat((), -math.inf), dims,
                           "stablehlo.maximum", shape)
        return self.keep(x, dims, v) if keepdim else v

    def centered(self, x, d):
        """x minus its maximum along axis d: Lemma's `_center_logits`."""
        shift = self.maximum_over(x, [d], True)
        return self.define(x.shape, lambda idx: add(x.at(idx), neg(shift.at(idx[:d] + (IConst(0),) + idx[d + 1:]))))

    def softmax(self, node, x, d):
        c = self.centered(x, d)
        e = self.define(x.shape, lambda idx: Fn("exp", c.at(idx)))
        s = self.keep(e, [d], self.reduction(None, e, stablehlo._real_splat((), 0.0), [d], "stablehlo.add",
                                             tuple(n for k, n in enumerate(x.shape) if k != d)))
        return self.result(node, x.shape,
                           lambda idx: mul(e.at(idx), Fn("recip", s.at(idx[:d] + (IConst(0),) + idx[d + 1:]))))


# -- the operations ----------------------------------------------------------------------------

_NOTHING = object()          # what an operation that only checks returns


@_op("aten._assert_tensor_metadata.default", reads=("a", "size", "stride", "dtype", "device", "layout"))
def _assert_metadata(r, node, a, size, stride, dtype, device, layout):
    # a check that the tensor is what export saw, which stops the program if not: it computes
    # nothing, and what follows is read as if it passed. Its size, element type and layout are
    # fixed by the interface (static shapes, FP32 or index tensors, dense); its device is the
    # examples' (docs/torch.md). Strides are not in the interface: a program that checks them
    # would stop on inputs the other program takes.
    if stride is not None:
        raise Reject("a check of strides: the claim is about values, and says nothing of strides")
    return _NOTHING


_UNARY = {
    "aten.neg.default": neg,
    "aten.exp.default": lambda x: Fn("exp", x),
    "aten.log.default": lambda x: Fn("log", x),
    "aten.sqrt.default": lambda x: Fn("sqrt", x),
    "aten.rsqrt.default": lambda x: Fn("recip", Fn("sqrt", x)),
    "aten.reciprocal.default": lambda x: Fn("recip", x),
    "aten.relu.default": lambda x: Fn("relu", x),
    # 1 / (1 + exp(-x)), as Lemma's silu writes it
    "aten.sigmoid.default": lambda x: Fn("recip", add(Const(1.0), Fn("exp", neg(x)))),
    # tanh(x) = 2 / (1 + exp(-2x)) - 1, the same real
    "aten.tanh.default": lambda x: add(mul(Const(2.0), Fn("recip", add(Const(1.0), Fn("exp", mul(Const(-2.0), x))))),
                                       Const(-1.0)),
}


def _unary(name):
    f = _UNARY[name]

    @_op(name, reads=("self",))
    def read(r, node, self):
        return r.elementwise(node, name, f, self)


for _name in _UNARY:
    _unary(_name)


@_op("aten.add.Tensor", "aten.add.Scalar", reads=("self", "other"))
def _add(r, node, self, other):
    return r.binary(node, "add", add, self, other, integer="stablehlo.add")


@_op("aten.sub.Tensor", "aten.sub.Scalar", reads=("self", "other"))
def _sub(r, node, self, other):
    return r.binary(node, "sub", lambda x, y: add(x, neg(y)), self, other)


@_op("aten.mul.Tensor", "aten.mul.Scalar", reads=("self", "other"))
def _mul(r, node, self, other):
    return r.binary(node, "mul", mul, self, other, integer="stablehlo.multiply")


@_op("aten.div.Tensor", "aten.div.Scalar", reads=("self", "other"))
def _div(r, node, self, other):
    # by the real number: x / 3 is x times the real 1/3 (and x / 4 the product by 0.25)
    return r.binary(node, "div", lambda x, y: mul(x, Fn("recip", y)), self, other)


@_op("aten.maximum.default", reads=("self", "other"))
def _maximum(r, node, self, other):
    a, b = r.tensor(self, "maximum"), r.tensor(other, "maximum")
    return r.elementwise(node, "maximum", lambda x, y: Max(r.var(), 1, y, x), a, b)


@_op("aten.clamp_min.default", "aten.clamp.default", reads=("self", "min"))
def _clamp_min(r, node, self, min):
    # clamp(x, min=0) is relu(x); max must be its default, None
    if min is None or _fp32(min, "clamp") != 0.0:
        raise Reject(f"clamp from {min!r}: only clamp(min=0), which is relu, is read")
    return r.elementwise(node, "clamp", lambda x: Fn("relu", x), self)


@_op("aten.pow.Tensor_Scalar", reads=("self", "exponent"))
def _pow(r, node, self, exponent):
    powers = {
        1: lambda x: x, 2: lambda x: mul(x, x), 3: lambda x: mul(mul(x, x), x),
        0.5: lambda x: Fn("sqrt", x), -1: lambda x: Fn("recip", x), -0.5: lambda x: Fn("recip", Fn("sqrt", x)),
    }
    if isinstance(exponent, bool) or exponent not in powers:
        raise Reject(f"pow by {exponent!r}: the powers read are 1, 2, 3, 0.5, -1 and -0.5")
    return r.elementwise(node, "pow", powers[exponent], self)


@_op("aten.gelu.default", reads=("self", "approximate"))
def _gelu(r, node, self, approximate):
    if approximate != "tanh":
        raise Reject("gelu without approximate='tanh': the calculus has no erf")
    # 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), with PyTorch's FP32 constants
    beta, kappa = _fp32(math.sqrt(2.0 / math.pi), "gelu"), _fp32(0.044715, "gelu")
    tanh = _UNARY["aten.tanh.default"]
    return r.elementwise(node, "gelu", lambda x: mul(mul(Const(0.5), x), add(Const(1.0), tanh(
        mul(Const(beta), add(x, mul(Const(kappa), mul(mul(x, x), x))))))), self)


# -- indices and conditions

_DIRECTIONS = {"eq": "EQ", "ne": "NE", "lt": "LT", "le": "LE", "gt": "GT", "ge": "GE"}


def _comparison(op):
    @_op(f"aten.{op}.Scalar", f"aten.{op}.Tensor", reads=("self", "other"))
    def read(r, node, self, other):
        a, b = r.operand(self, op, index=True), r.operand(other, op, index=True)
        if not isinstance(a, _Int) or not isinstance(b, _Int):
            raise Reject(f"{op} of numbers: only comparisons of indices are read")
        shape = _broadcast_shape(a.shape, b.shape)
        return r.compare_indices(_DIRECTIONS[op], r.expand_to(a, shape), r.expand_to(b, shape), shape)


for _name in _DIRECTIONS:
    _comparison(_name)


@_op("aten.logical_not.default", reads=("self",))
def _not(r, node, self):
    return r.logic("stablehlo.not", [r.tensor(self, "logical_not", (_Bool,))], self.shape)


@_op("aten.where.self", reads=("condition", "self", "other"))
def _where(r, node, condition, self, other):
    cond = r.tensor(condition, "where", (_Bool,))
    a = r.operand(self, "where", index=isinstance(other, _Int))
    b = r.operand(other, "where", index=isinstance(a, _Int))
    a, b = _plain(a), _plain(b)
    shape = _broadcast_shape(cond.shape, a.shape, b.shape)
    return r.select(r.expand_to(cond, shape), r.expand_to(a, shape), r.expand_to(b, shape), shape)


def _filled(r, node, shape, value, dtype, what):
    # the element type torch.export gives the result (the default dtype where none is given)
    kind = _kind(dtype if dtype is not None else _val(node).dtype)
    if kind == "real":
        return stablehlo._real_splat(tuple(shape), _fp32(value, what))
    if kind == "bool":
        return _bool_splat(tuple(shape), bool(value))
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= INDEX_MAX:
        raise Reject(f"{what}: the integer {value!r} is not a natural number below 2^31")
    return _Int(tuple(shape), lambda idx: IConst(value), value, value)


@_op("aten.scalar_tensor.default", reads=("s", "dtype", "layout", "device", "pin_memory"))
def _scalar_tensor(r, node, s, dtype, layout, device, pin_memory):
    return _filled(r, node, (), s, dtype, "scalar_tensor")


@_op("aten.full.default", reads=("size", "fill_value", "dtype", "layout", "device", "pin_memory"))
def _full(r, node, size, fill_value, dtype, layout, device, pin_memory):
    return _filled(r, node, size, fill_value, dtype, "full")


@_op("aten.full_like.default", reads=("self", "fill_value", "dtype", "layout", "device", "pin_memory",
                                      "memory_format"))
def _full_like(r, node, self, fill_value, dtype, layout, device, pin_memory, memory_format):
    return _filled(r, node, self.shape, fill_value, dtype, "full_like")


@_op("aten._to_copy.default", reads=("self", "dtype", "layout", "device", "pin_memory", "memory_format"))
def _to_copy(r, node, self, dtype, layout, device, pin_memory, memory_format):
    # a copy, on any device, in any memory layout; of another element type: converted
    if dtype is None:
        return self
    kind = _kind(dtype)
    if isinstance(self, _Int) and kind == "int":
        _use(self)
        if self.hi > INDEX_MAX:
            raise Reject("an index converted to a narrower integer, which it may not fit")
        return self
    return r.convert_to(self, kind, self.shape, str(dtype))


@_op("aten.clone.default", "aten.alias.default", "aten.lift_fresh_copy.default", "aten.detach.default",
     reads=("self", "memory_format"))
def _copy(r, node, self, memory_format=None):
    return self


# -- layout


@_op("aten.reshape.default", reads=("self", "shape"))
def _reshape(r, node, self, shape):
    return _view(r, node, self, shape)


@_op("aten.view.default", "aten._unsafe_view.default", reads=("self", "size"))
def _view(r, node, self, size):
    n = math.prod(self.shape)
    size = list(size)
    if size.count(-1) > 1 or any(not isinstance(s, int) or s < -1 for s in size):
        raise Reject(f"view as {size}")
    if -1 in size:
        rest = math.prod(s for s in size if s != -1)
        if rest == 0 or n % rest:
            raise Reject(f"view of {self.shape} as {size}")
        size[size.index(-1)] = n // rest
    return r.view(self, tuple(size))


@_op("aten.permute.default", reads=("self", "dims"))
def _permute(r, node, self, dims):
    perm = [_dim(d, len(self.shape), "permute") for d in dims]
    if sorted(perm) != list(range(len(self.shape))):
        raise Reject(f"permute by {dims}: not a permutation")
    return r.transpose(self, perm, tuple(self.shape[p] for p in perm))


@_op("aten.expand.default", reads=("self", "size"))
def _expand(r, node, self, size):
    off = len(size) - len(self.shape)
    if off < 0:
        raise Reject(f"expand of {self.shape} to {size}")
    shape = tuple(self.shape[k - off] if s == -1 and k >= off else s for k, s in enumerate(size))
    if any(not isinstance(s, int) or s < 1 for s in shape):
        raise Reject(f"expand to {size}")
    return r.broadcast(self, list(range(off, len(shape))), shape)


@_op("aten.unsqueeze.default", reads=("self", "dim"))
def _unsqueeze(r, node, self, dim):
    d = _dim(dim, len(self.shape) + 1, "unsqueeze")
    return r.view(self, self.shape[:d] + (1,) + self.shape[d:])


@_op("aten.squeeze.dims", "aten.squeeze.dim", "aten.squeeze.default", reads=("self", "dim"))
def _squeeze(r, node, self, dim=None):
    # no dims: every axis of one; an empty list of dims: none
    dims = range(len(self.shape)) if dim is None else [] if isinstance(dim, (list, tuple)) and not dim \
        else r.dims(dim, len(self.shape), "squeeze")
    return r.view(self, tuple(n for d, n in enumerate(self.shape) if not (d in dims and n == 1)))


@_op("aten.slice.Tensor", reads=("self", "dim", "start", "end", "step"))
def _slice(r, node, self, dim, start, end, step):
    d = _dim(dim, len(self.shape), "slice")
    n = self.shape[d]
    if not isinstance(step, int) or step < 1:
        raise Reject(f"slice with step {step!r}")
    s, e, _ = slice(start, end, step).indices(n)
    length = max(0, -(-(e - s) // step))
    if length < 1:
        raise Reject("slice: an empty tensor")
    shape = self.shape[:d] + (length,) + self.shape[d + 1:]
    return _remap(self, shape, lambda idx: idx[:d] + (core.iadd(core.imul(idx[d], IConst(step)), IConst(s)),)
                  + idx[d + 1:])


@_op("aten.select.int", reads=("self", "dim", "index"))
def _select(r, node, self, dim, index):
    d = _dim(dim, len(self.shape), "select")
    if isinstance(index, bool) or not isinstance(index, int) or not -self.shape[d] <= index < self.shape[d]:
        raise Reject(f"select at {index!r} along an axis of {self.shape[d]}")
    k = index % self.shape[d]
    return _remap(self, self.shape[:d] + self.shape[d + 1:], lambda idx: idx[:d] + (IConst(k),) + idx[d:])


@_op("aten.cat.default", reads=("tensors", "dim"))
def _cat(r, node, tensors, dim):
    if not tensors:
        raise Reject("cat of nothing")
    tensors = [_plain(t) for t in tensors]
    d = _dim(dim, len(tensors[0].shape), "cat")
    shape = list(tensors[0].shape)
    shape[d] = sum(t.shape[d] for t in tensors)
    return r.concatenate(tensors, d, tuple(shape))


# -- reductions and products


@_op("aten.sum.dim_IntList", reads=("self", "dim", "keepdim"))
def _sum(r, node, self, dim, keepdim):
    return r.summed(node, self, r.dims(dim, len(self.shape), "sum"), keepdim, "sum")


@_op("aten.sum.default", reads=("self",))
def _sum_all(r, node, self):
    return r.summed(node, self, list(range(len(self.shape))), False, "sum")


@_op("aten.mean.dim", reads=("self", "dim", "keepdim"))
def _mean(r, node, self, dim, keepdim):
    x = r.tensor(self, "mean")
    dims = r.dims(dim, len(x.shape), "mean")
    n = math.prod(x.shape[d] for d in dims)
    s = r.summed(None, x, dims, keepdim, "mean")
    # the sum, then divided by the number of elements: Lemma's mean
    return r.result(node, s.shape, lambda idx: mul(s.at(idx), Fn("recip", Const(float(n)))))


@_op("aten.mean.default", reads=("self",))
def _mean_all(r, node, self):
    return _mean(r, node, self, None, False)


@_op("aten.amax.default", reads=("self", "dim", "keepdim"))
def _amax(r, node, self, dim, keepdim):
    x = r.tensor(self, "amax")
    return r.maximum_over(x, r.dims(dim, len(x.shape), "amax"), keepdim, node)


def _matrix_product(r, node, a, b, bias=None):
    """a @ b (+ bias): of a matrix that is a view merging the leading axes of a value, over
    those axes (see `_Reshaped`)."""
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
        raise Reject(f"a matrix product of {a.shape} and {b.shape}")
    o = a.origin if isinstance(a, _Reshaped) else None
    split = next((p for p in range(1, len(o.shape)) if math.prod(o.shape[:p]) == a.shape[0]), None) \
        if o is not None and len(o.shape) > 2 else None
    if split is None:
        product = r.contraction(node if bias is None else None, a, b, [], [], [1], [0], (a.shape[0], b.shape[1]))
        # the product, then the bias added: Lemma's linear layer
        return product if bias is None else r.elementwise(node, "addmm", add, product, bias)
    # x of shape (*lead, *inner) viewed as a matrix (prod lead, prod inner): the product over
    # (*lead, n), summed over the inner axes, the matrix's rows read as (*inner, n)
    inner = o.shape[split:]
    rows = r.view(b, inner + (b.shape[1],))
    product = r.contraction(None, o, rows, [], [], list(range(split, len(o.shape))), list(range(len(inner))),
                            o.shape[:split] + (b.shape[1],))
    if bias is not None:
        if len(bias.shape) > 1:
            raise Reject("addmm with a bias of more than one axis, over merged axes")
        product = r.elementwise(None, "addmm", add, product, bias)
    return r.view(product, (a.shape[0], b.shape[1]))


@_op("aten.mm.default", reads=("self", "mat2"))
def _mm(r, node, self, mat2):
    return _matrix_product(r, node, r.tensor(self, "mm"), r.tensor(mat2, "mm"))


@_op("aten.bmm.default", reads=("self", "mat2"))
def _bmm(r, node, self, mat2):
    a, b = r.tensor(self, "bmm"), r.tensor(mat2, "bmm")
    if len(a.shape) != 3 or len(b.shape) != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise Reject(f"bmm of {a.shape} and {b.shape}")
    oa, ob = r.merged(a, 3, 2), r.merged(b, 3, 2)
    if oa is not None and ob is not None and oa.shape[:-2] == ob.shape[:-2]:
        # batches of matrices with several batch axes, viewed as one: the product over them all
        n = len(oa.shape) - 2
        product = r.contraction(None, oa, ob, list(range(n)), list(range(n)), [n + 1], [n],
                                oa.shape[:-1] + (b.shape[2],))
        return r.view(product, (a.shape[0], a.shape[1], b.shape[2]))
    return r.contraction(node, a, b, [0], [0], [2], [1], (a.shape[0], a.shape[1], b.shape[2]))


@_op("aten.addmm.default", reads=("self", "mat1", "mat2"))
def _addmm(r, node, self, mat1, mat2):
    return _matrix_product(r, node, r.tensor(mat1, "addmm"), r.tensor(mat2, "addmm"), r.tensor(self, "addmm"))


# -- composites


@_op("aten._softmax.default", reads=("self", "dim", "half_to_float"))
def _softmax(r, node, self, dim, half_to_float):
    if half_to_float:
        raise Reject("softmax with half_to_float")
    x = r.tensor(self, "softmax")
    if not x.shape:                          # of a scalar: the same over one element
        _dim(dim, 0, "softmax")
        return r.view(r.softmax(None, r.view(x, (1,)), 0), ())
    return r.softmax(node, x, _dim(dim, len(x.shape), "softmax"))


@_op("aten._log_softmax.default", reads=("self", "dim", "half_to_float"))
def _log_softmax(r, node, self, dim, half_to_float):
    if half_to_float:
        raise Reject("log_softmax with half_to_float")
    x = r.tensor(self, "log_softmax")
    if not x.shape:                          # of a scalar: the same over one element
        _dim(dim, 0, "log_softmax")
        return r.view(_log_softmax(r, None, r.view(x, (1,)), 0, False), ())
    d = _dim(dim, len(x.shape), "log_softmax")
    c = r.centered(x, d)
    e = r.define(x.shape, lambda idx: Fn("exp", c.at(idx)))
    s = r.keep(e, [d], r.reduction(None, e, stablehlo._real_splat((), 0.0), [d], "stablehlo.add",
                                   tuple(n for k, n in enumerate(x.shape) if k != d)))
    lg = r.define(s.shape, lambda idx: Fn("log", s.at(idx)))
    # centered - log(sum(exp(centered))): Lemma's log_softmax
    return r.result(node, x.shape, lambda idx: add(c.at(idx), neg(lg.at(idx[:d] + (IConst(0),) + idx[d + 1:]))))


@_op("aten.native_layer_norm.default", reads=("input", "normalized_shape", "weight", "bias", "eps"))
def _layer_norm(r, node, input, normalized_shape, weight, bias, eps):
    x = r.tensor(input, "layer_norm")
    k = len(normalized_shape)
    if k < 1 or tuple(x.shape[len(x.shape) - k:]) != tuple(normalized_shape):
        raise Reject(f"layer_norm over {normalized_shape} of a tensor of shape {x.shape}")
    dims = list(range(len(x.shape) - k, len(x.shape)))
    n = math.prod(normalized_shape)
    kept = tuple(1 if d in dims else s for d, s in enumerate(x.shape))

    def row(idx):
        return tuple(IConst(0) if d in dims else i for d, i in enumerate(idx))

    def mean_of(v):
        s = r.summed(None, v, dims, True, "layer_norm")
        return r.define(kept, lambda idx: mul(s.at(idx), Fn("recip", Const(float(n)))))

    mean = mean_of(x)
    xc = r.define(x.shape, lambda idx: add(x.at(idx), neg(mean.at(row(idx)))))
    sq = r.define(x.shape, lambda idx: mul(xc.at(idx), xc.at(idx)))
    var = mean_of(sq)
    e = Const(_fp32(eps, "layer_norm"))
    rstd = r.define(kept, lambda idx: Fn("recip", Fn("sqrt", add(var.at(idx), e))))
    terms = [lambda idx: xc.at(idx), lambda idx: rstd.at(row(idx))]
    tail = list(range(len(x.shape) - k, len(x.shape)))
    for p in (weight, bias):
        if p is not None:
            p = r.tensor(p, "layer_norm")
            if tuple(p.shape) != tuple(normalized_shape):
                raise Reject("layer_norm: a weight or bias not of the normalized shape")
    w = (lambda idx: weight.at(tuple(idx[d] for d in tail))) if weight is not None else None
    b = (lambda idx: bias.at(tuple(idx[d] for d in tail))) if bias is not None else None

    def out(idx):
        v = mul(xc.at(idx), rstd.at(row(idx)))
        if w is not None:
            v = mul(v, w(idx))
        if b is not None:
            v = add(v, b(idx))
        return v

    # torch returns the mean and 1/std too
    return r.define(x.shape, out), mean, rstd


@_op("aten.embedding.default", reads=("weight", "indices", "padding_idx"))
def _embedding(r, node, weight, indices, padding_idx):
    # padding_idx changes only the gradient
    w = r.tensor(weight, "embedding")
    y = r.tensor(indices, "embedding", (_Int,))
    _use(y)
    if len(w.shape) < 1 or y.lo < 0 or y.hi >= w.shape[0]:
        raise Reject(f"embedding at indices in [{y.lo}, {y.hi}] of a table of {w.shape[0] if w.shape else 0} rows: "
                     "give the index input a bound no larger than the table")
    n = len(y.shape)
    return r.result(node, y.shape + w.shape[1:], lambda idx: w.at((y.at(idx[:n]),) + tuple(idx[n:])))


@_op("aten.index.Tensor", reads=("self", "indices"))
def _index(r, node, self, indices):
    """x[..., y, z, ...]: index tensors at a run of adjacent axes (None at the others), which
    broadcast together; their shape takes the place of the axes they index."""
    x = r.tensor(self, "index")
    given = [k for k, t in enumerate(indices) if t is not None]
    if not given or given != list(range(given[0], given[-1] + 1)) or len(indices) > len(x.shape):
        raise Reject("index with index tensors at axes that are not adjacent (or none)")
    ys = [r.tensor(indices[k], "index", (_Int,)) for k in given]
    for k, y in zip(given, ys):
        _use(y)
        if y.lo < 0 or y.hi >= x.shape[k]:
            raise Reject(f"index at indices in [{y.lo}, {y.hi}] along an axis of {x.shape[k]}: give the index "
                         "input a bound no larger than the axis")
    b = _broadcast_shape(*(y.shape for y in ys))
    ys = [r.expand_to(y, b) for y in ys]
    first, last = given[0], given[-1] + 1
    shape = x.shape[:first] + b + x.shape[last:]
    n = len(b)
    return r.result(node, shape, lambda idx: x.at(idx[:first] + tuple(y.at(idx[first:first + n]) for y in ys)
                                                  + idx[first + n:]))


@_op("aten.arange.start_step", reads=("start", "end", "step", "dtype", "layout", "device", "pin_memory"))
def _arange(r, node, start, end, step, dtype, layout, device, pin_memory):
    torch = _torch()
    if dtype not in (None, torch.int64, torch.int32) or any(isinstance(v, bool) or not isinstance(v, int)
                                                             for v in (start, end, step)):
        raise Reject("arange of numbers: only an arange of indices is read")
    if start < 0 or step < 1 or end <= start:
        raise Reject(f"arange({start}, {end}, {step})")
    n = -(-(end - start) // step)
    if start + (n - 1) * step > INDEX_MAX:
        raise Reject(f"arange({start}, {end}, {step}) passes 2^31 - 1, where a 32 bit integer wraps around")
    return _Int((n,), lambda idx: core.iadd(core.imul(idx[0], IConst(step)), IConst(start)), start,
                start + (n - 1) * step)


@_op("aten.gather.default", reads=("self", "dim", "index"))
def _gather(r, node, self, dim, index):
    x = r.tensor(self, "gather")
    y = r.tensor(index, "gather", (_Int,))
    _use(y)
    d = _dim(dim, len(x.shape), "gather")
    if len(y.shape) != len(x.shape) or any(y.shape[k] > x.shape[k] for k in range(len(x.shape)) if k != d):
        raise Reject(f"gather of {y.shape} indices from {x.shape}")
    if y.lo < 0 or y.hi >= x.shape[d]:
        raise Reject(f"gather at indices in [{y.lo}, {y.hi}] along an axis of {x.shape[d]}: give a bound")
    return r.result(node, y.shape, lambda idx: x.at(idx[:d] + (y.at(idx),) + idx[d + 1:]))


@_op("aten.scaled_dot_product_attention.default", reads=("query", "key", "value", "scale"))
def _attention(r, node, query, key, value, scale):
    q, k, v = (r.tensor(t, "scaled_dot_product_attention") for t in (query, key, value))
    if len(q.shape) < 2 or not (len(q.shape) == len(k.shape) == len(v.shape)) \
            or q.shape[:-2] != k.shape[:-2] or k.shape[:-1] != v.shape[:-1] or q.shape[-1] != k.shape[-1]:
        raise Reject(f"scaled_dot_product_attention of {q.shape}, {k.shape}, {v.shape}")
    b, (L, E), S, Ev = len(q.shape) - 2, q.shape[-2:], k.shape[-2], v.shape[-1]
    scores = r.contraction(None, q, k, list(range(b)), list(range(b)), [b + 1], [b + 1], q.shape[:-1] + (S,))
    if scale is None:
        root = math.isqrt(E)
        # 1/sqrt(E), the real; for E a square the reciprocal of an integer
        factor = Fn("recip", Const(float(root))) if root * root == E else Fn("recip", Fn("sqrt", Const(float(E))))
    else:
        factor = Const(_fp32(scale, "scaled_dot_product_attention"))
    scaled = r.define(scores.shape, lambda idx: mul(scores.at(idx), factor))
    p = r.softmax(None, scaled, len(scaled.shape) - 1)
    return r.contraction(node, p, v, list(range(b)), list(range(b)), [b + 1], [b], q.shape[:-1] + (Ev,))


# -- entry points ------------------------------------------------------------------------------


def lift(program, spec: Program, params: list[str] | None = None) -> Program:
    """An exported program (`export`) as a program with the spec's inputs and outputs.

    `params` names the spec input that each input of the program is, in order (by default the
    spec's inputs in their order). The results are the spec's outputs, in order."""
    try:
        out = _Reader(program, spec, params).run()
    except Reject:
        raise
    except stablehlo.Reject as e:
        raise Reject(str(e)) from e
    except Exception as e:
        # Whatever the reader did not foresee is a refusal, never a reading.
        raise Reject(f"the reader failed on this program ({type(e).__name__}: {e})") from e
    return core.normalize(out)


def read_reference(program, bounds: dict[str, int] | None = None) -> tuple[Program, list[str]]:
    """An exported program read as a program of its own: inputs named after its placeholders
    (`signature`), outputs `out` (or `out0`, `out1`, ...)."""
    inputs, params, shapes = signature(program, bounds)
    names = ["out"] if len(shapes) == 1 else [f"out{k}" for k in range(len(shapes))]
    # Placeholders that give the reader each result's shape; the program read replaces them.
    holders = [Def(n, tuple(f"v{j}" for j in range(len(sh))), sh, Const(0.0)) for n, sh in zip(names, shapes)]
    return lift(program, Program(inputs, holders, names), params), params
