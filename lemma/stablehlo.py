"""What a StableHLO program computes.

`lift` takes StableHLO, the program XLA compiles (`jax.jit(f).lower(...).as_text()`), and
returns the same computation in the core calculus, with the spec's inputs and outputs: one
definition per operation that computes numbers. It is the trusted reading of the candidate,
as `kernels.lift` is for CUDA, and it is a whitelist: an operation, attribute, element type
or index pattern that is not read here is refused, with the reason.

What this trusts: MLIR's parser (from jaxlib), which turns the text into the operations XLA
compiles, and XLA, which compiles them. The proof is about this StableHLO. XLA's own passes
(fusion, layout, algebraic rewrites) run after it and are outside the proof.

Numbers are reals, as everywhere in Lemma. Every floating element type (f32, f16, bf16, the
FP8 types, ...) holds reals, the same to the reader: a convert from one to another is the
identity, and a product's precision (TF32 or not) is a rounding the proof does not look
at. Integers of any width are indices, and i1 are booleans. An integer is read as a natural number with an interval
that holds every element: an index input of the spec ranges over [0, bound), so the
negative-index fix-up JAX writes before a lookup (`x < 0 ? x + n : x`) is decided here, and
a lookup or a slice is read only where its start is in range, so that XLA's clamping never
moves it. A comparison of integers is decided from the intervals, or is an equality between
two indices (`one_hot`), which the calculus has (`Select`).

    reals      constant (one number repeated), add, subtract, multiply, divide, negate,
               exponential, log, sqrt, rsqrt, logistic, log_plus_one, exponential_minus_one,
               maximum, select, convert (between floating types, boolean to real, an integer
               constant to real)
    indices    constant, iota, add, multiply, maximum, minimum, compare, select, clamp, and, or,
               not, convert, divide and remainder by a positive constant (maximum, minimum,
               compare and clamp only where the intervals decide them)
    layout     broadcast_in_dim, reshape, transpose, slice, dynamic_slice, concatenate (read
               only at a constant position along the joined axis)
    reductions reduce (add, or maximum), dot_general, convolution (VALID, one group),
               reduce_window (add, or maximum; VALID)
    lookups    gather, dynamic_update_slice, scatter (add, or one overwrite)
    control    func.call (inlined), while (a counted loop: see `_Reader.loop`)
    devices    sdy.mesh, sdy.sharding_constraint (the identity), sdy.manual_computation
               (shard_map, over every axis of its mesh or some: see `_Reader.manual`), and
               inside a shard_map only: all_reduce (add, or maximum), all_gather,
               reduce_scatter (add), all_to_all, over mesh axes; collective_permute as a
               cyclic shift along one axis (ppermute); partition_id (axis_index), this
               device's number over the mesh

Sharding annotations (`sdy.sharding` on arguments and results, `sdy.sharding_constraint`)
say where XLA's partitioner is to put each block of a value, and nothing about its value:
they are passed over, and what is read is the program on one device. XLA's partitioner,
which adds the collectives afterwards, is trusted with XLA's other passes. A shard_map is
different: its body is the code each device runs, with its collectives written out, and it
is read as that, for a device that stands for all of them (its coordinates are leading axes
of every definition the body makes).

`maximum(x, 0)` is `relu(x)`, the calculus' name for it, and a maximum or a max-reduction
that starts from -inf starts from an element instead, the same number.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from . import core
from .clang import Reject as _Reject
from .core import Const, Def, Expr, Fn, IBin, IConst, IExpr, IRead, IVar, Input, Max, Prev, Program, Read, Scan, Select, Sum
from .core import add, iadd, imul, mul, neg

INT_MAX = 2**31 - 1
_DEPTH = 32                  # how deep calls may nest


class Reject(_Reject):
    """The StableHLO is outside what the reader can vouch for."""


# -- values -----------------------------------------------------------------------------------
#
# Every SSA value is read as a function from an index tuple to an element. A value that an
# operation computes is a definition, read by name; a layout operation only maps indices, so
# it stays a function and costs no definition.


@dataclass(eq=False)
class _Real:
    shape: tuple[int, ...]
    at: Callable[[tuple], Expr]
    splat: float | None = None          # every element is this number (it may be -inf or nan)


@dataclass(eq=False)
class _Int:
    shape: tuple[int, ...]
    at: Callable[[tuple], IExpr]
    lo: int                             # every element is in [lo, hi]
    hi: int
    wraps: bool = False                 # it may pass its type's top: refused wherever it is used
    per: tuple | None = None            # (axis, [(lo, hi), ...]): the interval at each position of an axis


@dataclass(eq=False)
class _Bool:
    shape: tuple[int, ...]
    at: Callable[[tuple], "bool | tuple"]   # a constant, or (i, j, same): i == j, or i != j
    known: bool | None = None               # every element is this


def _remap(v, shape, f):
    """The same kind of value, read at the indices f gives."""
    if isinstance(v, _Real):
        return _Real(shape, lambda idx: v.at(f(idx)), v.splat)
    if isinstance(v, _Int):
        return _Int(shape, lambda idx: v.at(f(idx)), v.lo, v.hi, v.wraps)
    return _Bool(shape, lambda idx: v.at(f(idx)), v.known)


def _use(*values):
    """Refuse an index that may have wrapped around, where its value matters."""
    for v in values:
        if isinstance(v, _Int) and v.wraps:
            raise Reject("arithmetic on indices that may pass the largest number their integer type holds, "
                         "where it wraps around")


def _interval(v: "_Int", axis: int, k: int) -> tuple[int, int]:
    """The interval of the elements at position k of an axis."""
    if v.per is not None and v.per[0] == axis:
        return v.per[1][k]
    return v.lo, v.hi


def _real_splat(shape, value: float) -> _Real:
    def at(idx):
        if not math.isfinite(value):
            raise Reject(f"the number {value} is used where a real is needed")
        return Const(value)
    return _Real(shape, at, value)


def _int_splat(shape, value: int) -> _Int:
    if not 0 <= value <= INT_MAX:
        raise Reject(f"the integer {value} is not a natural number below 2^31")
    return _Int(shape, lambda idx: IConst(value), value, value)


def _bool_splat(shape, value: bool) -> _Bool:
    return _Bool(shape, lambda idx: value, value)


# -- MLIR -------------------------------------------------------------------------------------


def _mlir():
    try:
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import chlo, sdy, stablehlo
        from jaxlib.mlir._mlir_libs import _jax_mlir_ext
    except ImportError as e:            # pragma: no cover - depends on the environment
        raise Reject(f"reading StableHLO needs jaxlib (pip install 'lemma-ml[xla]'): {e}") from e
    return ir, stablehlo, chlo, _jax_mlir_ext, sdy


def parse(text: str):
    """The module, parsed by MLIR as XLA parses it. Refuses text MLIR refuses."""
    ir, stablehlo, chlo, ext, sdy = _mlir()
    context = ir.Context()
    registry = ir.DialectRegistry()
    ext.register_dialects(registry)
    context.append_dialect_registry(registry)
    context.load_all_available_dialects()
    stablehlo.register_dialect(context)
    chlo.register_dialect(context)
    sdy.register_dialect(context)
    try:
        with context:
            module = ir.Module.parse(text)
    except ir.MLIRError as e:
        raise Reject(f"MLIR does not parse the text: {e}") from e
    return module, context


def _type(t) -> tuple[str, tuple[int, ...]]:
    """("real" | "int" | "bool", shape) of a tensor type."""
    ir = _mlir()[0]
    if not isinstance(t, ir.RankedTensorType) or not t.has_static_shape:
        raise Reject(f"type {t}: a value is a tensor of static shape")
    if t.encoding is not None:
        raise Reject(f"type {t}: a tensor with an encoding (sparse, or a layout)")
    e = t.element_type
    if isinstance(e, ir.FloatType):
        kind = "real"                   # any floating type: a real
    elif isinstance(e, ir.IntegerType) and e.width == 1:
        kind = "bool"
    elif isinstance(e, ir.IntegerType) and e.width >= 2:
        kind = "int"                    # of any width (unsigned: the device number, partition_id)
    else:
        raise Reject(f"type {t}: Lemma reads floating numbers, integers and booleans only")
    if any(n < 1 for n in t.shape):
        raise Reject(f"type {t}: an empty tensor")
    return kind, tuple(int(n) for n in t.shape)


def _limit(t) -> int:
    """The largest number an integer tensor type holds. An index is a natural number, so only
    the top of the range matters: an index that may pass it wraps around (to another element,
    not to a nearby number), and is refused wherever it is used. Narrower types are read the
    same way as int32, with their own top."""
    e = t.element_type
    return 2 ** e.width - 1 if e.is_unsigned else 2 ** (e.width - 1) - 1


# Where numbers are used as indices: say how an integer input becomes indices.
_BOUND_HINT = (" (an integer input given no bound holds numbers; give it one, --bound NAME=N, to read "
               "it as indices)")


def _ints(attr) -> list[int]:
    ir = _mlir()[0]
    return [int(x) for x in ir.DenseI64ArrayAttr(attr)]


def _flag(attr) -> bool:
    ir = _mlir()[0]
    if not isinstance(attr, ir.BoolAttr):
        raise Reject(f"attribute {attr} is not true or false")
    return bool(attr.value)


# -- reading ----------------------------------------------------------------------------------

_UNARY = {
    "stablehlo.negate": neg,
    "stablehlo.exponential": lambda x: Fn("exp", x),
    "stablehlo.log": lambda x: Fn("log", x),
    "stablehlo.sqrt": lambda x: Fn("sqrt", x),
    "stablehlo.rsqrt": lambda x: Fn("recip", Fn("sqrt", x)),
    # 1 / (1 + exp(-x)), log(1 + x), exp(x) - 1: the same reals
    "stablehlo.logistic": lambda x: Fn("recip", add(Const(1.0), Fn("exp", neg(x)))),
    "stablehlo.log_plus_one": lambda x: Fn("log", add(Const(1.0), x)),
    "stablehlo.exponential_minus_one": lambda x: add(Fn("exp", x), neg(Const(1.0))),
}

# The attributes each operation may carry. Anything else is refused, so that nothing that
# changes what an operation computes is passed over.
_ATTRS = {
    "stablehlo.constant": {"value"},
    "stablehlo.iota": {"iota_dimension"},
    "stablehlo.broadcast_in_dim": {"broadcast_dimensions"},
    "stablehlo.reshape": set(),
    "stablehlo.transpose": {"permutation"},
    "stablehlo.slice": {"start_indices", "limit_indices", "strides"},
    "stablehlo.dynamic_slice": {"slice_sizes"},
    "stablehlo.dynamic_update_slice": set(),
    "stablehlo.concatenate": {"dimension"},
    "stablehlo.convert": set(),
    "stablehlo.add": set(), "stablehlo.subtract": set(), "stablehlo.multiply": set(),
    "stablehlo.divide": set(), "stablehlo.maximum": set(), "stablehlo.minimum": set(), "stablehlo.select": set(),
    "stablehlo.clamp": set(), "stablehlo.and": set(), "stablehlo.or": set(), "stablehlo.not": set(),
    "stablehlo.compare": {"comparison_direction", "compare_type"},
    "stablehlo.reduce": {"dimensions"},
    "stablehlo.dot_general": {"dot_dimension_numbers", "precision_config"},
    "stablehlo.convolution": {"dimension_numbers", "window_strides", "padding", "lhs_dilation", "rhs_dilation",
                              "window_reversal", "feature_group_count", "batch_group_count", "precision_config"},
    "stablehlo.reduce_window": {"window_dimensions", "window_strides", "base_dilations", "window_dilations",
                                "padding"},
    "stablehlo.gather": {"dimension_numbers", "slice_sizes", "indices_are_sorted"},
    "stablehlo.scatter": {"scatter_dimension_numbers", "indices_are_sorted", "unique_indices"},
    "stablehlo.while": set(),
    "func.call": {"callee"},
    # sharding: an annotation for XLA's partitioner, the identity on the value
    "sdy.sharding_constraint": {"sharding"},
    # shard_map: a body run on every device of a mesh, and the collectives it may call
    "sdy.manual_computation": {"in_shardings", "out_shardings", "manual_axes"},
    "stablehlo.all_reduce": {"replica_groups", "channel_handle", "use_global_device_ids"},
    "stablehlo.all_gather": {"all_gather_dim", "replica_groups", "channel_handle", "use_global_device_ids"},
    "stablehlo.reduce_scatter": {"scatter_dimension", "replica_groups", "channel_handle", "use_global_device_ids"},
    "stablehlo.all_to_all": {"split_dimension", "concat_dimension", "split_count", "replica_groups", "channel_handle",
                             "use_global_device_ids"},
    "stablehlo.collective_permute": {"source_target_pairs", "channel_handle"},
    "stablehlo.partition_id": set(),
    "stablehlo.remainder": set(),
} | {name: set() for name in _UNARY}


class _Reader:
    def __init__(self, module, spec: Program, params: list[str] | None):
        self.spec = spec
        self.funcs = {}
        self.meshes = {}         # sdy.mesh name -> ((axis, size), ...)
        ir = _mlir()[0]
        attrs = module.operation.attributes
        if "mhlo.num_replicas" in attrs and ir.IntegerAttr(attrs["mhlo.num_replicas"]).value != 1:
            raise Reject("a module for several replicas: Lemma reads one replica, its partitions a mesh")
        for op in module.body.operations:
            name = _mlir()[0].StringAttr(op.attributes["sym_name"]).value
            if op.operation.name == "sdy.mesh":
                self.meshes[name] = _mesh(op.attributes["mesh"])
                continue
            if op.operation.name != "func.func":
                raise Reject(f"{op.operation.name} at the top of the module: only functions and meshes are read")
            self.funcs[name] = op
        if "main" not in self.funcs:
            raise Reject("no function @main")
        self.params = [i.name for i in spec.inputs] if params is None else list(params)
        self.inputs = {i.name: i for i in spec.inputs}
        self.taken = set(self.inputs) | set(spec.outputs) | {d.name for d in spec.defs}
        self.defs: list[Def] = []
        self.counter = 0
        self.inline = 0          # inside a loop body: values are expressions, not definitions
        self.depth = 0
        self.outputs: dict = {}  # MLIR value -> the output name its definition takes
        # Inside a shard_map body (sdy.manual_computation): the mesh, ((axis, size), ...). The
        # body is read once, for the device whose coordinate along the k-th mesh axis is the
        # index variable u<k>; a value there is an expression in those variables, and the
        # value on another device is that expression with other coordinates put in (`on`).
        self.mesh: tuple | None = None
        self.whole: tuple | None = None          # the mesh the shard_map is on, every axis
        self.extras: list[str] = []              # outputs over the devices (`assemble`)

    # -- names and definitions --------------------------------------------------------------

    def fresh(self, base="h") -> str:
        while True:
            self.counter += 1
            name = f"{base}{self.counter}"
            if name not in self.taken:
                self.taken.add(name)
                return name

    def var(self) -> str:
        return self.fresh("r")

    def define(self, shape, at, name=None) -> _Real:
        """A definition `name[v0, ...] = at(v0, ...)`, read by name from here on. Inside a
        loop body the expression itself is the value."""
        if self.inline:
            return _Real(shape, at)
        vars_ = tuple(f"v{k}" for k in range(len(shape)))
        if self.mesh is not None:
            return self.define_on_devices(shape, at, vars_, name)
        body = at(tuple(IVar(v) for v in vars_))
        name = name or self.fresh()
        self.defs.append(Def(name, vars_, shape, body))
        return _Real(shape, lambda idx: Read(name, tuple(idx)))

    def define_on_devices(self, shape, at, vars_, name) -> _Real:
        """A definition inside a shard_map body: its leading axes are the coordinates of the
        device, `name[u0, ..., v0, ...]`, for each mesh axis the value varies along (the
        others are left out: the value is the same on every device along them)."""
        body = at(tuple(IVar(v) for v in vars_))
        kept = tuple(f"u{k}" for k in range(len(self.mesh)) if _mentions(body, f"u{k}"))
        name = name or self.fresh()
        self.defs.append(Def(name, kept + vars_, tuple(self.mesh[int(u[1:])][1] for u in kept) + tuple(shape), body))
        return _Real(shape, lambda idx: Read(name, tuple(IVar(u) for u in kept) + tuple(idx)))

    def on(self, v: _Real, idx, coords: dict, mesh) -> Expr:
        """Element idx of v on the device whose coordinates along some mesh axes are `coords`
        ({axis: index}) and along the others are this device's. The index may itself depend
        on this device, so v is read at fresh variables first, its coordinates replaced, and
        then the index put in."""
        ps = [self.var() for _ in idx]
        e = v.at(tuple(IVar(p) for p in ps))
        e = core.subst(e, {_u(mesh, a): c for a, c in coords.items()})
        return core.subst(e, dict(zip(ps, idx)))

    # -- the program ------------------------------------------------------------------------

    def run(self) -> Program:
        main = self.funcs["main"]
        ir = _mlir()[0]
        if "sym_visibility" in main.attributes and ir.StringAttr(main.attributes["sym_visibility"]).value != "public":
            raise Reject("@main is not public")
        block = main.regions[0].blocks[0]
        if len(block.arguments) != len(self.params):
            raise Reject(f"@main takes {len(block.arguments)} arguments, the spec has {len(self.params)} inputs "
                         f"to bind ({', '.join(self.params)})")
        if len(set(self.params)) != len(self.params):
            raise Reject("an input is bound to two arguments")
        args = []
        for name, a in zip(self.params, block.arguments):
            spec_input = self.inputs.get(name)
            if spec_input is None:
                raise Reject(f"argument {name}: the spec has no input of that name")
            kind, shape = _type(a.type)
            if shape != tuple(spec_input.shape):
                raise Reject(f"argument {name} has shape {list(shape)}, the spec's input {list(spec_input.shape)}")
            if spec_input.kind == "real":
                # floating, or integers that hold numbers (quantized weights): reals either way
                if kind not in ("real", "int"):
                    raise Reject(f"argument {name} is {a.type}; the spec's input holds real numbers")
                args.append(_Real(shape, lambda idx, n=name: Read(n, tuple(idx))))
            else:
                if kind != "int":
                    raise Reject(f"argument {name} is {a.type}; the spec's input holds indices")
                top = _limit(a.type)
                hi = min(INT_MAX, top) if spec_input.bound is None else spec_input.bound - 1
                if hi > top:
                    raise Reject(f"argument {name} is {a.type}, which does not hold every index below "
                                 f"{spec_input.bound}")
                args.append(_Int(shape, lambda idx, n=name: IRead(n, tuple(idx)), 0, hi))
        ret = block.operations[len(block.operations) - 1]
        if ret.operation.name != "func.return":
            raise Reject("@main does not end with a return")
        # The shardings of @main's arguments and results say where their blocks are, except an
        # unreduced axis, which says a value is held as partial sums: refused.
        for key, values in (("arg_attrs", list(block.arguments)), ("res_attrs", list(ret.operands))):
            if key in main.attributes:
                for value, attrs in zip(values, ir.ArrayAttr(main.attributes[key]), strict=True):
                    attrs = ir.DictAttr(attrs)
                    if "sdy.sharding" in attrs:
                        _sharding(attrs["sdy.sharding"], self.meshes, len(_type(value.type)[1]))
        if len(ret.operands) != len(self.spec.outputs):
            raise Reject(f"@main returns {len(ret.operands)} values, the spec has {len(self.spec.outputs)} outputs")
        for value, name in zip(ret.operands, self.spec.outputs):
            kind, shape = _type(value.type)
            if kind not in ("real", "int") or shape != tuple(self.spec.shape_of(name)):
                raise Reject(f"result for {name} is {value.type}; the spec's output is real numbers of shape "
                             f"{list(self.spec.shape_of(name))}")
            self.outputs.setdefault(_key(value), name)
        results = self.block(block, args, {})
        if any(not isinstance(v, _Real) for v in results):
            raise Reject("a result is indices or conditions, where the spec's output is real numbers")
        named = {d.name for d in self.defs}
        for value, name in zip(results, self.spec.outputs):
            if name not in named:
                # an argument, a layout of something, or a value returned twice: copy it
                self.define(value.shape, value.at, name)
                named.add(name)
        return Program(list(self.spec.inputs), self.defs, list(self.spec.outputs) + self.extras)

    def block(self, block, args, outer: dict, scope=False):
        """The values a block returns, given its arguments (and with `scope`, every value the
        block defines). A block may use the values of the blocks around it."""
        env = dict(outer)
        for a, v in zip(block.arguments, args, strict=True):
            env[_key(a)] = v
        ops = [o.operation for o in block.operations]
        for op in ops[:-1]:
            results = self.op(op, env)
            if len(results) != len(op.results):
                raise Reject(f"{op.name}: {len(op.results)} results")
            for r, v in zip(op.results, results):
                if v.shape != _type(r.type)[1]:
                    raise Reject(f"{op.name}: a result of shape {list(v.shape)} where the type says {r.type}")
                env[_key(r)] = v
        last = ops[-1]
        if last.name not in ("func.return", "stablehlo.return", "sdy.return"):
            raise Reject(f"a block ends with {last.name}, not a return")
        values = [self.get(env, v) for v in last.operands]
        return (values, env) if scope else values

    def get(self, env, value):
        try:
            return env[_key(value)]
        except KeyError:
            raise Reject("a value is used where it is not defined") from None

    # -- operations -------------------------------------------------------------------------

    def op(self, op, env) -> list:
        name = op.name
        if name not in _ATTRS:
            raise Reject(f"{name} is not read: the operations read are listed in lemma/stablehlo.py")
        for attr in op.attributes:
            key = attr.name if hasattr(attr, "name") else attr
            if key not in _ATTRS[name]:
                raise Reject(f"{name} with attribute {key}")
        args = [self.get(env, v) for v in op.operands]
        kinds = [_type(r.type) for r in op.results]
        shape = kinds[0][1] if kinds else ()
        kind = kinds[0][0] if kinds else None
        if name == "func.call":
            return self.call(op, args)
        if name == "sdy.sharding_constraint":
            _sharding(op.attributes["sharding"], self.meshes, len(shape))
            return [args[0]]
        if name == "sdy.manual_computation":
            return self.manual(op, args, env)
        if name in ("stablehlo.all_reduce", "stablehlo.all_gather", "stablehlo.reduce_scatter",
                    "stablehlo.all_to_all"):
            return self.collective(op, name, args)
        if name == "stablehlo.collective_permute":
            return [self.permute(op, args[0], shape)]
        if name == "stablehlo.partition_id":
            if self.mesh is None or self.mesh != self.whole:
                raise Reject("partition_id outside a shard_map body over every axis of its mesh")
            sizes = dict(self.mesh)
            n = math.prod(sizes.values())
            mesh, axes = self.mesh, tuple(a for a, _ in self.mesh)
            return [_Int((), lambda idx: _linear(axes, _coords(mesh), sizes), 0, n - 1)]
        if name == "stablehlo.while":
            return self.loop(op, args, env)
        if name == "stablehlo.constant":
            return [self.constant(op, kind, shape)]
        if name == "stablehlo.iota":
            if kind != "int":
                raise Reject("iota of numbers: only an iota of indices is read")
            d = _mlir()[0].IntegerAttr(op.attributes["iota_dimension"]).value
            return [_Int(shape, lambda idx: idx[d], 0, max(shape[d] - 1, 0))]
        if name == "stablehlo.broadcast_in_dim":
            return [self.broadcast(args[0], _ints(op.attributes["broadcast_dimensions"]), shape)]
        if name == "stablehlo.reshape":
            return [self.reshape(args[0], shape)]
        if name == "stablehlo.transpose":
            return [self.transpose(args[0], _ints(op.attributes["permutation"]), shape)]
        if name == "stablehlo.slice":
            return [self.slice(args[0], op, shape)]
        if name == "stablehlo.concatenate":
            d = _mlir()[0].IntegerAttr(op.attributes["dimension"]).value
            return [self.concatenate(args, d, shape)]
        if name == "stablehlo.dynamic_slice":
            return [self.dynamic_slice(args[0], args[1:], _ints(op.attributes["slice_sizes"]), shape)]
        if name == "stablehlo.dynamic_update_slice":
            return [self.dynamic_update_slice(args[0], args[1], args[2:], shape)]
        if name == "stablehlo.convert":
            return [self.convert(args[0], kind, shape, op)]
        if name == "stablehlo.compare":
            return [self.compare(op, args[0], args[1], shape)]
        if name == "stablehlo.select":
            return [self.select(args[0], args[1], args[2], shape)]
        if name in ("stablehlo.and", "stablehlo.or", "stablehlo.not"):
            return [self.logic(name, args, shape)]
        if name == "stablehlo.clamp":
            return [self.clamp(args, shape)]
        if name == "stablehlo.reduce":
            return [self.reduce(op, args, shape)]
        if name == "stablehlo.dot_general":
            return [self.dot(op, args[0], args[1], shape)]
        if name == "stablehlo.convolution":
            return [self.convolution(op, args[0], args[1], shape)]
        if name == "stablehlo.reduce_window":
            return [self.reduce_window(op, args, shape)]
        if name == "stablehlo.gather":
            return [self.gather(op, args[0], args[1], shape)]
        if name == "stablehlo.scatter":
            return [self.scatter(op, args, shape)]
        if kind == "int" and any(isinstance(a, _Real) for a in args):
            return [self.numbers(op, name, args, shape)]
        if kind == "int":
            return [self.integer(name, args, shape, _limit(op.results[0].type))]
        if kind != "real" or any(not isinstance(a, _Real) for a in args):
            raise Reject(f"{name} on {op.results[0].type}: only floating numbers are read there")
        return [self.arithmetic(op, name, args, shape)]

    def result(self, op, shape, at) -> _Real:
        """A definition for the operation's one result, named for the output it is."""
        name = self.outputs.pop(_key(op.results[0]), None) if not self.inline else None
        return self.define(shape, at, name)

    def call(self, op, args):
        callee = _mlir()[0].FlatSymbolRefAttr(op.attributes["callee"]).value
        fn = self.funcs.get(callee)
        if fn is None:
            raise Reject(f"call of @{callee}: no such function")
        if self.depth >= _DEPTH:
            raise Reject(f"calls nest deeper than {_DEPTH}")
        self.depth += 1
        try:
            results = self.block(fn.regions[0].blocks[0], args, {})
        finally:
            self.depth -= 1
        for r, v in zip(op.results, results, strict=True):
            if _type(r.type)[1] != v.shape:
                raise Reject(f"call of @{callee}: a result of the wrong shape")
        if not self.inline:
            # A returned value takes the output's name when a definition computes it here.
            for k, r in enumerate(op.results):
                if _key(r) in self.outputs and isinstance(results[k], _Real):
                    results[k] = self.result_copy(r, results[k])
        return results

    def result_copy(self, r, v: _Real) -> _Real:
        name = self.outputs.pop(_key(r))
        return self.define(v.shape, v.at, name)

    # -- shard_map --------------------------------------------------------------------------

    def manual(self, op, args, env):
        """`sdy.manual_computation`, what `jax.shard_map` lowers to: the body runs on every
        device of the mesh, on the block of each argument its sharding gives that device.

        A dimension sharded over mesh axes (a, b) is cut into size(a) * size(b) equal blocks,
        and the device at (a = i, b = j) gets block i * size(b) + j. A result is put
        together the same way. A result whose sharding leaves out a mesh axis is claimed to be
        the same on every device along that axis (shard_map's check_vma checks it, and can be
        turned off): it is read only where the value does not depend on that axis."""
        ir, stablehlo, _, _, sdy = _mlir()
        if self.mesh is not None:
            raise Reject("a shard_map inside a shard_map")
        ins = list(sdy.TensorShardingPerValueAttr(op.attributes["in_shardings"]).shardings)
        outs = list(sdy.TensorShardingPerValueAttr(op.attributes["out_shardings"]).shardings)
        manual = [str(a) for a in sdy.ManualAxesAttr(op.attributes["manual_axes"])]
        body = op.regions[0].blocks[0]
        if len(ins) != len(args) or len(body.arguments) != len(args) or len(outs) != len(op.results) or not outs:
            raise Reject("sdy.manual_computation: a sharding for each argument and each result")
        meshes, inner = set(), []
        for x, s, b in zip(args, ins, body.arguments):
            mesh, dims = _sharding(s, self.meshes, len(x.shape), manual=manual)
            meshes.add(mesh)
            if isinstance(x, _Bool):
                raise Reject("shard_map of a tensor of conditions")
            local = _block_shape(x.shape, dims, dict(mesh))
            if local != _type(b.type)[1]:
                raise Reject(f"shard_map: a block of {list(local)} where the body takes {b.type}")
            # this device's coordinates as the body names them: along the manual axes only
            here = _coords(tuple((a, n) for a, n in mesh if a in manual))
            inner.append(_remap(x, local, lambda idx, dims=dims, local=local, here=here, sizes=dict(mesh): tuple(
                iadd(imul(_linear(axes, here, sizes), IConst(n)), i) if axes else i
                for i, axes, n in zip(idx, dims, local))))
        out_dims = []
        for r, s in zip(op.results, outs):
            mesh, dims = _sharding(s, self.meshes, len(_type(r.type)[1]), manual=manual)
            meshes.add(mesh)
            out_dims.append(dims)
        if len(meshes) != 1:
            raise Reject("shard_map: shardings on different meshes")
        whole = meshes.pop()
        if not manual or any(a not in dict(whole) for a in manual):
            raise Reject("a shard_map whose manual axes are not axes of its mesh")
        # The axes that are not manual are left to XLA's partitioner: the body sees every
        # element along them, and only the manual ones are devices here.
        mesh = tuple((a, n) for a, n in whole if a in manual)
        self.mesh, self.whole = mesh, whole
        try:
            values = self.block(body, inner, {})
        finally:
            self.mesh = self.whole = None
        sizes = dict(mesh)
        results = []
        for r, v, dims in zip(op.results, values, out_dims):
            kind, shape = _type(r.type)
            if kind != "real" or not isinstance(v, _Real):
                raise Reject("a shard_map result that is not floating numbers")
            if _block_shape(shape, dims, sizes) != v.shape:
                raise Reject(f"shard_map: the body returns {list(v.shape)}, a block of {r.type} is not that")
            name = self.outputs.pop(_key(r), None)
            results.append(self.define(shape, lambda idx, v=v, dims=dims, name=name:
                                       self.assemble(v, dims, mesh, idx, name), name))
        return results

    def all_to_all(self, op, v: _Real, shape, axes, sizes) -> _Real:
        """all_to_all over a group of n devices: each cuts its value into n blocks along
        split_dimension and sends block k to device k of the group, which joins the blocks
        it gets along concat_dimension, in the order of the devices that sent them."""
        ir = _mlir()[0]
        split, concat, count = (ir.IntegerAttr(op.attributes[k]).value
                                for k in ("split_dimension", "concat_dimension", "split_count"))
        n = math.prod(sizes[a] for a in axes)
        rank = len(v.shape)
        if count != n or not (0 <= split < rank and 0 <= concat < rank) or v.shape[split] % n:
            raise Reject("all_to_all: split_count, dimensions or sizes that do not fit its group")
        block = v.shape[split] // n
        want = list(v.shape)
        want[split] = block
        width = want[concat]                 # the size along concat_dimension of one block
        want[concat] *= n
        if tuple(want) != tuple(shape):
            raise Reject("all_to_all: result shape")

        mesh = self.mesh            # values may be read after the shard_map (in a loop): keep it

        def at(idx):
            sender = _digits(IBin("//", idx[concat], IConst(width)), axes, sizes)
            inner = list(idx)
            inner[concat] = IBin("%", idx[concat], IConst(width))
            # this device's block of the sender's value
            inner[split] = iadd(imul(_linear(axes, _coords(mesh), sizes), IConst(block)), inner[split])
            return self.on(v, tuple(inner), sender, mesh)

        return _Real(tuple(shape), at)

    def permute(self, op, v, shape) -> _Real:
        """collective_permute, as ppermute writes a shift along one mesh axis: every device
        gets the value of the device k places before it along that axis, cyclically: its
        coordinate there is (u + n - k) % n. Other permutations, and pairs that leave a device
        without a source (it would get zeros), are refused. Shifts that undo each other are
        left to the prover (`normal.simplify_index`)."""
        if self.mesh is None or self.mesh != self.whole:
            raise Reject("collective_permute outside a shard_map body over every axis of its mesh")
        if not _channel(op):
            raise Reject("collective_permute without a channel: it permutes replicas, not partitions")
        if not isinstance(v, _Real) or v.shape != shape:
            raise Reject("collective_permute of indices, or to another shape")
        pairs = np.array(_mlir()[0].DenseIntElementsAttr(op.attributes["source_target_pairs"])).reshape(-1, 2)
        names, sizes = [a for a, _ in self.mesh], [n for _, n in self.mesh]
        devices = math.prod(sizes)
        source = {}
        for s, t in pairs.tolist():
            if not (0 <= s < devices and 0 <= t < devices) or t in source:
                raise Reject("collective_permute: a device number outside the mesh, or a device with two sources")
            source[t] = s
        if sorted(source) != list(range(devices)):
            raise Reject("collective_permute that leaves a device without a source (it gets zeros)")
        coords = [tuple(int(c) for c in np.unravel_index(d, sizes)) for d in range(devices)]
        for k, axis in enumerate(names):
            for shift in range(sizes[k]):
                if all(coords[source[t]] == tuple((c - shift) % sizes[k] if j == k else c
                                                  for j, c in enumerate(coords[t])) for t in range(devices)):
                    if shift == 0:
                        return v
                    here = _coords(self.mesh)[axis]
                    back = IBin("%", iadd(here, IConst(sizes[k] - shift)), IConst(sizes[k]))
                    mesh = self.mesh
                    return self.define(shape, lambda idx: self.on(v, idx, {axis: back}, mesh))
        raise Reject("collective_permute that is not a cyclic shift along one mesh axis")

    def assemble(self, v: _Real, dims, mesh, idx, output=None) -> Expr:
        """Element idx of a shard_map result: element idx % block of the block on the
        device idx // block gives, for the device coordinates the result's sharding fixes.

        Along the other axes the result is declared the same on every device. Where the
        element does not mention those coordinates, it is. Where it does, and the result is
        an output of @main, the element is read on device 0, and the value on every device
        is one more output, `<output>__on_devices[coordinates, idx]`, which the claim says
        equals the spec's output at idx (`widen`): Bend proves it does not depend on the
        device. Anywhere else it is refused."""
        sizes, coords, local = dict(mesh), {}, []
        for i, axes, n in zip(idx, dims, v.shape):
            if math.prod(sizes[a] for a in axes) == 1:       # not split (axes of one device)
                local.append(i)
                continue
            coords.update(_digits(IBin("//", i, IConst(n)), axes, sizes))
            local.append(IBin("%", i, IConst(n)))
        coords.update({a: IConst(0) for a, n in sizes.items() if n == 1 and a not in coords})
        unknown = {a: self.var() for a in sizes if a not in coords}
        coords.update({a: IVar(u) for a, u in unknown.items()})
        # read at fresh variables, put this result's device coordinates in, then the index: an
        # index may hold coordinates of a shard_map around this one's use (in a loop)
        ps = [self.var() for _ in local]
        e = core.subst(v.at(tuple(IVar(p) for p in ps)), {_u(mesh, a): c for a, c in coords.items()})
        e = core.subst(e, dict(zip(ps, local)))
        varying = [(a, u) for a, u in unknown.items() if _mentions(e, u)]
        if not varying:
            return e
        a = varying[0][0]
        if output is None or self.inline or not all(isinstance(i, IVar) for i in idx):
            raise Reject(f"a shard_map result is declared the same on every device along mesh axis "
                         f"{a!r}, and it depends on the device along {a!r} (a psum or all_gather over "
                         f"{a!r} is missing, or the out_specs should name it)")
        extra = f"{output}{ON_DEVICES}"
        if extra in self.taken:
            raise Reject(f"a definition named {extra}")
        self.taken.add(extra)
        self.defs.append(Def(extra, tuple(u for _, u in varying) + tuple(i.name for i in idx),
                             tuple(sizes[a] for a, _ in varying) + tuple(self.spec.shape_of(output)),
                             e))
        self.extras.append(extra)
        return core.subst(e, {u: IConst(0) for _, u in varying})

    def collective(self, op, name, args):
        """all_reduce, all_gather and reduce_scatter over mesh axes, inside a shard_map body:
        the devices that differ only along those axes form a group, numbered along the axes in
        the order given (the first one slowest).

            all_reduce      every device gets the sum (or maximum) over its group
            all_gather      every device gets its group's blocks, joined along a dimension
            reduce_scatter  the sum over the group, cut into blocks along a dimension: device k
                            of the group gets block k"""
        ir, stablehlo = _mlir()[:2]
        if self.mesh is None:
            raise Reject(f"{name} outside a shard_map body")
        # Across partitions, numbered by the mesh: a channel, and for the ops that take it,
        # global device ids. Without them a collective may run across replicas instead.
        if not _channel(op) or (name != "stablehlo.all_to_all" and "use_global_device_ids" not in op.attributes):
            raise Reject(f"{name} without a channel or without global device ids: it may run across replicas")
        try:
            groups = stablehlo.ReplicaGroupMeshAxesAttr(op.attributes["replica_groups"])
        except (ValueError, TypeError):
            raise Reject(f"{name} with replica groups given as device numbers: only mesh axes are read") from None
        if self.meshes.get(ir.FlatSymbolRefAttr(groups.mesh).value) != self.whole:
            raise Reject(f"{name} on a mesh that is not the shard_map's")
        axes = []
        for a in ir.ArrayAttr(groups.axes):
            a = stablehlo.AxisRefAttr(a)
            if a.sub_axis_info is not None:
                raise Reject(f"{name} over part of a mesh axis")
            axes.append(a.name)
        mesh = self.mesh            # values may be read after the shard_map (in a loop): keep it
        sizes = dict(mesh)
        if not axes or len(set(axes)) != len(axes) or any(a not in sizes for a in axes):
            raise Reject(f"{name} over mesh axes {axes}, which are not all manual axes of the shard_map")
        if len(args) != 1 or not isinstance(args[0], _Real):
            raise Reject(f"{name} of several tensors at once, or of indices or conditions: one tensor of "
                         "floating numbers is read")
        shapes = [_type(r.type)[1] for r in op.results]
        n = math.prod(sizes[a] for a in axes)
        combiner = None if name in ("stablehlo.all_gather", "stablehlo.all_to_all") else _combiner(op.regions[0])
        if combiner not in (None, "stablehlo.add", "stablehlo.maximum") or (
                name == "stablehlo.reduce_scatter" and combiner != "stablehlo.add"):
            raise Reject(f"{name} with {combiner}: all_reduce sums or takes maxima, reduce_scatter sums")

        def over_group(v, idx):
            """v at idx on every device of this one's group, summed (or the maximum)."""
            rs = {a: self.var() for a in axes if sizes[a] > 1}     # one device: the value itself
            e = self.on(v, idx, {a: IVar(r) for a, r in rs.items()}, mesh)
            for a in reversed(list(rs)):
                if combiner == "stablehlo.add":
                    e = Sum(rs[a], sizes[a], e)
                else:
                    e = Max(rs[a], sizes[a], e, core.subst(e, {rs[a]: IConst(0)}))
            return e

        if name == "stablehlo.all_reduce":
            if shapes != [v.shape for v in args]:
                raise Reject("all_reduce: result shapes")
            return [self.define(v.shape, lambda idx, v=v: over_group(v, idx)) for v in args]
        if name == "stablehlo.all_to_all":
            return [self.all_to_all(op, args[0], shapes[0], axes, sizes)]
        attr = "all_gather_dim" if name == "stablehlo.all_gather" else "scatter_dimension"
        d = ir.IntegerAttr(op.attributes[attr]).value
        out = []
        for v, shape in zip(args, shapes, strict=True):
            if not 0 <= d < len(v.shape) or len(shape) != len(v.shape) or any(
                    shape[k] != v.shape[k] for k in range(len(shape)) if k != d):
                raise Reject(f"{name}: result shape")
            if name == "stablehlo.all_gather":
                if shape[d] != n * v.shape[d]:
                    raise Reject("all_gather: result shape")

                def at(idx, v=v):
                    m = v.shape[d]
                    return self.on(v, tuple(IBin("%", i, IConst(m)) if k == d else i for k, i in enumerate(idx)),
                                   _digits(IBin("//", idx[d], IConst(m)), axes, sizes), mesh)
                out.append(_Real(shape, at))
            else:
                if v.shape[d] != n * shape[d]:
                    raise Reject("reduce_scatter: result shape")

                def at(idx, v=v, m=shape[d]):
                    start = imul(_linear(axes, _coords(mesh), sizes), IConst(m))
                    return over_group(v, tuple(iadd(start, i) if k == d else i for k, i in enumerate(idx)))
                out.append(self.define(shape, at))
        return out

    # -- leaves -----------------------------------------------------------------------------

    def constant(self, op, kind, shape):
        ir = _mlir()[0]
        attr = op.attributes["value"]
        if not isinstance(attr, ir.DenseElementsAttr):
            raise Reject("a constant that is not a dense tensor")
        if not attr.is_splat:
            raise Reject("a constant tensor with different elements: only one number repeated is read")
        v = attr.get_splat_value()
        if kind == "real":
            if not isinstance(v, ir.FloatAttr):
                raise Reject("a constant of numbers that is not a float")
            value = float(v.value)
            # the number it stores, exactly (`core.real_literal`)
            return _real_splat(shape, core.real_literal(value) if math.isfinite(value) else value)
        if kind == "bool":
            if isinstance(v, ir.BoolAttr):
                return _bool_splat(shape, bool(v.value))
            raise Reject("a boolean constant that is neither true nor false")
        if not isinstance(v, ir.IntegerAttr):
            raise Reject("an integer constant that is not an integer")
        if int(v.value) < 0:
            # not an index (indices are natural numbers): a number, as a zero point is
            return _real_splat(shape, core.real_literal(int(v.value)))
        return _int_splat(shape, int(v.value))

    # -- layout -----------------------------------------------------------------------------

    def broadcast(self, x, dims, shape):
        if len(dims) != len(x.shape):
            raise Reject("broadcast_in_dim: a dimension for every axis")
        for k, d in enumerate(dims):
            if not 0 <= d < len(shape) or x.shape[k] not in (1, shape[d]):
                raise Reject("broadcast_in_dim: an axis that does not fit")
        if len(set(dims)) != len(dims):
            raise Reject("broadcast_in_dim: an axis used twice")
        return _remap(x, shape, lambda idx: tuple(IConst(0) if x.shape[k] == 1 else idx[d]
                                                  for k, d in enumerate(dims)))

    def reshape(self, x, shape):
        src = x.shape
        if core._size(src) != core._size(shape):
            raise Reject("reshape: a different number of elements")
        a = [d for d in range(len(src)) if src[d] != 1]
        b = [d for d in range(len(shape)) if shape[d] != 1]
        groups = []                     # (source axes, result axes) with equal products
        i = j = 0
        while i < len(a):
            gi, gj = [a[i]], [b[j]]
            pi, pj = src[a[i]], shape[b[j]]
            i, j = i + 1, j + 1
            while pi != pj:
                if pi < pj:
                    gi.append(a[i])
                    pi *= src[a[i]]
                    i += 1
                else:
                    gj.append(b[j])
                    pj *= shape[b[j]]
                    j += 1
            groups.append((gi, gj))

        def f(idx):
            out = [IConst(0)] * len(src)
            for gi, gj in groups:
                flat = core.flat_index(tuple(idx[d] for d in gj), tuple(shape[d] for d in gj))
                for d, e in zip(gi, core.unflat_index(flat, tuple(src[d] for d in gi))):
                    out[d] = e
            return tuple(out)

        return _remap(x, shape, f)

    def transpose(self, x, perm, shape):
        if sorted(perm) != list(range(len(x.shape))):
            raise Reject("transpose: not a permutation")

        def f(idx):
            out = [None] * len(perm)
            for d, p in enumerate(perm):
                out[p] = idx[d]
            return tuple(out)

        return _remap(x, shape, f)

    def slice(self, x, op, shape):
        start, limit, strides = (_ints(op.attributes[k]) for k in ("start_indices", "limit_indices", "strides"))
        for d, (s, l, st) in enumerate(zip(start, limit, strides)):
            if not 0 <= s <= l <= x.shape[d] or st < 1:
                raise Reject("slice: out of range")
        return _remap(x, shape, lambda idx: tuple(iadd(imul(i, IConst(st)), IConst(s))
                                                  for i, s, st in zip(idx, start, strides)))

    def concatenate(self, parts, d, shape):
        """Parts joined along axis d, read only at a constant position along it: the index
        vectors of a lookup at several indices (`w[y, z]`) are joined this way."""
        if len({type(p) for p in parts}) != 1 or isinstance(parts[0], _Bool) or not 0 <= d < len(shape):
            raise Reject("concatenate of conditions, or of different kinds of values")
        offsets, at_ = [], 0
        for p in parts:
            if len(p.shape) != len(shape) or any(p.shape[k] != shape[k] for k in range(len(shape)) if k != d):
                raise Reject("concatenate: parts that do not fit")
            offsets.append(at_)
            at_ += p.shape[d]
        if at_ != shape[d]:
            raise Reject("concatenate: parts that do not fit")

        def at(idx):
            k = idx[d]
            if not isinstance(k, IConst):
                raise Reject("concatenate is read only where the position along the joined axis is a constant "
                             "(as in the index vectors of a lookup)")
            for p, off in zip(parts, offsets):
                if off <= k.value < off + p.shape[d]:
                    return p.at(idx[:d] + (IConst(k.value - off),) + idx[d + 1:])
            raise Reject("concatenate: a position past the parts")

        if isinstance(parts[0], _Int):
            per = (d, tuple((p.lo, p.hi) for p in parts)) if all(p.shape[d] == 1 for p in parts) else None
            return _Int(shape, at, min(p.lo for p in parts), max(p.hi for p in parts),
                        any(p.wraps for p in parts), per)
        return _Real(shape, at)

    def starts(self, starts, sizes, operand_shape, what):
        """The start of a window along each axis, as indices that need no clamping."""
        out = []
        for d, (s, n) in enumerate(zip(starts, sizes)):
            if not isinstance(s, _Int) or s.shape != ():
                raise Reject(f"{what}: a start that is not a scalar index")
            _use(s)
            if n == operand_shape[d]:
                out.append(IConst(0))       # XLA clamps the start to 0: the whole axis
                continue
            if not 0 <= s.lo <= s.hi <= operand_shape[d] - n:
                raise Reject(f"{what}: the start along axis {d} ranges over [{s.lo}, {s.hi}], so XLA would "
                             f"clamp it into [0, {operand_shape[d] - n}]; give the index input a bound")
            out.append(s.at(()))
        return out

    def dynamic_slice(self, x, starts, sizes, shape):
        if tuple(sizes) != shape or len(starts) != len(x.shape):
            raise Reject("dynamic_slice: sizes and result do not agree")
        first = self.starts(starts, sizes, x.shape, "dynamic_slice")
        return _remap(x, shape, lambda idx: tuple(iadd(s, i) for s, i in zip(first, idx)))

    def dynamic_update_slice(self, x, update, starts, shape):
        if not isinstance(x, _Real) or not isinstance(update, _Real):
            raise Reject("dynamic_update_slice of indices")
        if len(starts) != len(shape):
            raise Reject("dynamic_update_slice: a start for every axis")
        first = self.starts(starts, update.shape, shape, "dynamic_update_slice")
        rows = [d for d in range(len(shape)) if update.shape[d] != shape[d]]
        if any(update.shape[d] != 1 for d in rows):
            raise Reject("dynamic_update_slice: an update that is neither a whole axis nor one row of it")

        def at(idx):
            inner = tuple(IConst(0) if d in rows else i for d, i in enumerate(idx))
            e = update.at(inner)
            for d in reversed(rows):
                e = Select(idx[d], first[d], e, x.at(idx))
            return e

        value = self.define(shape, at)
        if isinstance(x, _Slot):
            # A row written into a value the loop carries: a stack, if the loop returns it and
            # reads nothing else of it; otherwise this ordinary reading, as a recurrence.
            return _StackWrite(shape, value.at, slot=x.slot, update=update, starts=tuple(first))
        return value

    # -- arithmetic -------------------------------------------------------------------------

    def convert(self, x, kind, shape, op):
        if isinstance(x, _Real) and kind == "real":
            return x                        # from any floating or integer type that holds numbers
        if isinstance(x, _Real) and kind == "int":
            ir = _mlir()[0]
            if isinstance(op.operands[0].type.element_type, ir.IntegerType):
                return x                    # numbers in an integer type of another width
            raise Reject(f"convert to {op.results[0].type}: a number rounded to an integer is not the same real; "
                         "only integers that hold numbers are read in an integer type")
        if isinstance(x, _Int) and kind == "int":
            # integers to integers of another width: the same numbers, unless the new type's
            # top is below the largest; then the value may have wrapped
            limit = _limit(op.results[0].type)
            if x.hi > limit:
                return _Int(shape, _wrapped, x.lo, x.hi, True)
            return x
        if isinstance(x, _Bool) and kind == "real":
            if x.known is not None:
                return _real_splat(shape, 1.0 if x.known else 0.0)

            def at(idx):
                c = x.at(idx)
                if isinstance(c, bool):
                    return Const(1.0 if c else 0.0)
                i, j, same = c
                return Select(i, j, Const(1.0), Const(0.0)) if same else Select(i, j, Const(0.0), Const(1.0))

            return self.define(shape, at)
        if isinstance(x, _Int) and kind == "real" and x.lo == x.hi and not x.wraps:
            # one integer, the same everywhere (pmean divides by the number of devices so): that
            # number
            return _real_splat(shape, float(x.lo))
        raise Reject(f"convert to {op.results[0].type}: the calculus does not turn indices into numbers "
                     "or numbers into indices")

    def numbers(self, op, name, args, shape) -> _Real:
        """Integer arithmetic on integers that hold numbers (an integer input the spec reads as
        reals, as quantized weights are): the same arithmetic on reals, where the integer type
        only bounds the precision. Division, remainder and bit operations on integers round or
        look at bits, so they are not read."""
        if name not in ("stablehlo.add", "stablehlo.subtract", "stablehlo.multiply", "stablehlo.negate"):
            raise Reject(f"{name} of integers that hold numbers: only add, subtract, multiply and negate "
                         "are read on them")
        reals = []
        for a in args:
            if isinstance(a, _Int):
                if a.lo != a.hi or a.wraps:
                    raise Reject(f"{name}: a position or an index turned into a number")
                a = _real_splat(a.shape, float(a.lo))
            elif not isinstance(a, _Real):
                raise Reject(f"{name}: a condition used as a number")
            reals.append(a)
        return self.arithmetic(op, name, reals, shape)

    def arithmetic(self, op, name, args, shape) -> _Real:
        if name in _UNARY:
            (x,) = args
            f = _UNARY[name]
            return self.result(op, shape, lambda idx: f(x.at(idx)))
        a, b = args
        if name == "stablehlo.add":
            return self.result(op, shape, lambda idx: add(a.at(idx), b.at(idx)))
        if name == "stablehlo.subtract":
            return self.result(op, shape, lambda idx: add(a.at(idx), neg(b.at(idx))))
        if name == "stablehlo.multiply":
            return self.result(op, shape, lambda idx: mul(a.at(idx), b.at(idx)))
        if name == "stablehlo.divide":
            # core.normalize makes a division by a power of two the product it is (x / 4 is x * 0.25)
            return self.result(op, shape, lambda idx: mul(a.at(idx), Fn("recip", b.at(idx))))
        if name == "stablehlo.maximum":
            # max(-inf, y) is y; max(x, 0) is relu(x)
            if a.splat == -math.inf:
                return b
            if b.splat == -math.inf:
                return a
            if b.splat == 0.0:
                return self.result(op, shape, lambda idx: Fn("relu", a.at(idx)))
            if a.splat == 0.0:
                return self.result(op, shape, lambda idx: Fn("relu", b.at(idx)))
            return self.result(op, shape, lambda idx: Max(self.var(), 1, b.at(idx), a.at(idx)))
        raise Reject(f"{name} is not read")

    def integer(self, name, args, shape, limit: int = INT_MAX) -> _Int:
        if any(not isinstance(a, _Int) for a in args):
            raise Reject(f"{name}: indices mixed with other values")
        a, b = args
        if name in ("stablehlo.maximum", "stablehlo.minimum"):
            _use(a, b)
            larger, smaller = (a, b) if a.lo >= b.hi else (b, a) if b.lo >= a.hi else (None, None)
            if larger is None:
                raise Reject(f"{name} of indices whose ranges overlap: [{a.lo}, {a.hi}] and [{b.lo}, {b.hi}]")
            return larger if name == "stablehlo.maximum" else smaller
        if name == "stablehlo.add":
            lo, hi, f = a.lo + b.lo, a.hi + b.hi, iadd
        elif name == "stablehlo.multiply":
            lo, hi, f = a.lo * b.lo, a.hi * b.hi, imul
        elif name in ("stablehlo.divide", "stablehlo.remainder") and b.lo == b.hi and b.lo > 0 and not b.wraps:
            # of a natural number by a positive constant: the quotient, rounded down, and the
            # remainder (the device's coordinate along a mesh axis, from partition_id)
            _use(a)
            c = b.lo
            if name == "stablehlo.divide":
                return _Int(shape, lambda idx: IBin("//", a.at(idx), IConst(c)), a.lo // c, a.hi // c)
            lo, hi = (a.lo % c, a.hi % c) if a.hi // c == a.lo // c else (0, c - 1)
            return _Int(shape, lambda idx: IBin("%", a.at(idx), IConst(c)), lo, hi)
        else:
            raise Reject(f"{name} of indices: only add and multiply keep them natural numbers, and a division "
                         "or remainder by a positive constant")
        wraps = a.wraps or b.wraps or hi > limit
        return _Int(shape, _wrapped if wraps else (lambda idx: f(a.at(idx), b.at(idx))), lo, hi, wraps)

    def compare(self, op, a, b, shape) -> _Bool:
        ir, stablehlo = _mlir()[:2]
        direction = stablehlo.ComparisonDirectionAttr(op.attributes["comparison_direction"]).value
        if not isinstance(a, _Int) or not isinstance(b, _Int):
            raise Reject(f"compare {direction} of numbers: only comparisons of indices are read" + _BOUND_HINT)
        _use(a, b)
        if "compare_type" in op.attributes:
            ctype = stablehlo.ComparisonTypeAttr(op.attributes["compare_type"]).value
            if ctype not in ("SIGNED", "UNSIGNED", "NOTYPE"):
                raise Reject(f"compare of type {ctype}")
        if direction in ("GT", "GE"):
            a, b, direction = b, a, {"GT": "LT", "GE": "LE"}[direction]
        known = None
        if direction == "LT":
            known = True if a.hi < b.lo else False if a.lo >= b.hi else None
        elif direction == "LE":
            known = True if a.hi <= b.lo else False if a.lo > b.hi else None
        elif direction in ("EQ", "NE"):
            if a.hi < b.lo or b.hi < a.lo:
                known = direction == "NE"
            elif a.lo == a.hi == b.lo == b.hi:
                known = direction == "EQ"
            else:
                same = direction == "EQ"
                return _Bool(shape, lambda idx: (a.at(idx), b.at(idx), same))
        else:
            raise Reject(f"compare {direction}")
        if known is None:
            raise Reject(f"compare {direction} of indices whose ranges overlap: [{a.lo}, {a.hi}] and [{b.lo}, {b.hi}]")
        return _bool_splat(shape, known)

    def logic(self, name, args, shape) -> _Bool:
        if any(not isinstance(a, _Bool) for a in args):
            raise Reject(f"{name} of integers: only booleans are read there")
        if name == "stablehlo.not":
            (a,) = args
            if a.known is not None:
                return _bool_splat(shape, not a.known)

            def at(idx):
                c = a.at(idx)
                return (not c) if isinstance(c, bool) else (c[0], c[1], not c[2])

            return _Bool(shape, at)
        a, b = args
        absorbing = name == "stablehlo.or"      # or with True is True, and with False is False
        for x, y in ((a, b), (b, a)):
            if x.known is not None:
                return _bool_splat(shape, absorbing) if x.known == absorbing else y
        raise Reject(f"{name} of two conditions that depend on the element")

    def select(self, pred, a, b, shape):
        if not isinstance(pred, _Bool):
            raise Reject("select: the condition is not boolean")
        if pred.known is not None:
            return a if pred.known else b
        if type(a) is not type(b) or not isinstance(a, _Real):
            raise Reject("select between indices on a condition that depends on the element")

        def at(idx):
            c = pred.at(idx)
            if isinstance(c, bool):
                return a.at(idx) if c else b.at(idx)
            i, j, same = c
            return Select(i, j, a.at(idx), b.at(idx)) if same else Select(i, j, b.at(idx), a.at(idx))

        return self.define(shape, at)

    def clamp(self, args, shape):
        lo, x, hi = args
        if not all(isinstance(v, _Int) for v in args):
            raise Reject("clamp of numbers")
        _use(*args)
        if lo.hi <= x.lo and x.hi <= hi.lo:
            return x                        # never moves an element
        raise Reject(f"clamp that may move an index: [{x.lo}, {x.hi}] into [{lo.hi}, {hi.lo}]")

    # -- reductions -------------------------------------------------------------------------

    def reduce(self, op, args, shape):
        if len(args) != 2:
            raise Reject("reduce of several tensors at once (argmax and the like)")
        x, init = args
        dims = _ints(op.attributes["dimensions"])
        if sorted(set(dims)) != sorted(dims) or any(not 0 <= d < len(x.shape) for d in dims):
            raise Reject("reduce: bad dimensions")
        combiner = _combiner(op.regions[0])
        if isinstance(x, _Bool):
            if combiner not in ("stablehlo.and", "stablehlo.or") or x.known is None or init.known is None:
                raise Reject("reduce of conditions that depend on the element")
            v = x.known and init.known if combiner == "stablehlo.and" else x.known or init.known
            return _bool_splat(shape, v)
        if not isinstance(x, _Real) or combiner not in ("stablehlo.add", "stablehlo.maximum"):
            raise Reject(f"reduce with {combiner}: only sums and maxima of numbers are read")
        if init.splat is None:
            raise Reject("reduce from an initial value that is not a constant")
        _identity(combiner, init, "reduce")
        kept = [d for d in range(len(x.shape)) if d not in dims]
        if combiner == "stablehlo.add" and not math.isfinite(init.splat):
            raise Reject("a sum from a number that is not real")
        if combiner == "stablehlo.maximum" and init.splat != -math.inf and not math.isfinite(init.splat):
            raise Reject("a maximum from a number that is not real")
        if combiner == "stablehlo.maximum" and init.splat == -math.inf and any(x.shape[d] == 0 for d in dims):
            raise Reject("a maximum of nothing is -inf")

        def at(idx):
            full = [None] * len(x.shape)
            for d, i in zip(kept, idx):
                full[d] = i
            ks = {d: self.var() for d in dims}
            for d in dims:
                full[d] = IVar(ks[d])
            e = x.at(tuple(full))
            for n, d in enumerate(reversed(dims)):
                outer = n == len(dims) - 1
                if combiner == "stablehlo.add":
                    e = Sum(ks[d], x.shape[d], e, init.at(()) if outer else Const(0.0))
                else:
                    # max over an axis from -inf is the max from its first element
                    first = core.subst(e, {ks[d]: IConst(0)})
                    start = init.at(()) if outer and init.splat != -math.inf else first
                    e = Max(ks[d], x.shape[d], e, start)
            return e

        return self.result(op, shape, at)

    def dot(self, op, lhs, rhs, shape):
        ir, stablehlo = _mlir()[:2]
        if not isinstance(lhs, _Real) or not isinstance(rhs, _Real):
            raise Reject("dot_general of indices")
        dn = stablehlo.DotDimensionNumbers(op.attributes["dot_dimension_numbers"])
        lb, rb = list(dn.lhs_batching_dimensions), list(dn.rhs_batching_dimensions)
        lc, rc = list(dn.lhs_contracting_dimensions), list(dn.rhs_contracting_dimensions)
        if len(lb) != len(rb) or len(lc) != len(rc):
            raise Reject("dot_general: unpaired dimensions")
        lfree = [d for d in range(len(lhs.shape)) if d not in lb and d not in lc]
        rfree = [d for d in range(len(rhs.shape)) if d not in rb and d not in rc]
        if any(lhs.shape[a] != rhs.shape[b] for a, b in zip(lb + lc, rb + rc)):
            raise Reject("dot_general: paired dimensions of different sizes")
        want = tuple(lhs.shape[d] for d in lb) + tuple(lhs.shape[d] for d in lfree) + tuple(rhs.shape[d] for d in rfree)
        if want != shape:
            raise Reject("dot_general: result shape")

        def at(idx):
            li, ri = [None] * len(lhs.shape), [None] * len(rhs.shape)
            it = iter(idx)
            for a, b in zip(lb, rb):
                li[a] = ri[b] = next(it)
            for a in lfree:
                li[a] = next(it)
            for b in rfree:
                ri[b] = next(it)
            ks = [self.var() for _ in lc]
            for k, a, b in zip(ks, lc, rc):
                li[a] = ri[b] = IVar(k)
            e = mul(lhs.at(tuple(li)), rhs.at(tuple(ri)))
            for k, a in reversed(list(zip(ks, lc))):
                e = Sum(k, lhs.shape[a], e)
            return e

        return self.result(op, shape, at)

    def convolution(self, op, lhs, rhs, shape):
        """A convolution layer's cross-correlation,

            out[b, o, y...] = sum over i, k... of lhs[b, i, y * stride + k * dilation...] * rhs[o, i, k...]

        at any layout of the axes, with no padding, no dilation of the input, no reversed
        window and one group: what `lax.conv_general_dilated(..., "VALID")` lowers to."""
        ir, stablehlo = _mlir()[:2]
        if not isinstance(lhs, _Real) or not isinstance(rhs, _Real):
            raise Reject("convolution of indices")
        dn = stablehlo.ConvDimensionNumbers(op.attributes["dimension_numbers"])
        ib, ifeat, isp = dn.input_batch_dimension, dn.input_feature_dimension, list(dn.input_spatial_dimensions)
        ki, ko, ksp = dn.kernel_input_feature_dimension, dn.kernel_output_feature_dimension, list(dn.kernel_spatial_dimensions)
        ob, ofeat, osp = dn.output_batch_dimension, dn.output_feature_dimension, list(dn.output_spatial_dimensions)
        n = len(isp)
        strides = _window(op, "window_strides", n, 1)
        dilation = _window(op, "rhs_dilation", n, 1)
        if _window(op, "lhs_dilation", n, 1) != [1] * n:
            raise Reject("convolution that dilates its input (a transposed convolution)")
        if "window_reversal" in op.attributes and any(bool(v) for v in op.attributes["window_reversal"]):
            raise Reject("convolution with a reversed window")
        _no_padding(op, "convolution")
        for attr in ("feature_group_count", "batch_group_count"):
            if attr in op.attributes and ir.IntegerAttr(op.attributes[attr]).value != 1:
                raise Reject(f"convolution with {attr} > 1 (grouped or depthwise)")
        if (len(ksp) != n or len(osp) != n or len(lhs.shape) != n + 2 or len(rhs.shape) != n + 2
                or lhs.shape[ifeat] != rhs.shape[ki] or shape[ob] != lhs.shape[ib] or shape[ofeat] != rhs.shape[ko]):
            raise Reject("convolution: dimension numbers that do not fit the shapes")
        for d in range(n):
            span = (rhs.shape[ksp[d]] - 1) * dilation[d] + 1
            if strides[d] < 1 or dilation[d] < 1 or shape[osp[d]] != (lhs.shape[isp[d]] - span) // strides[d] + 1 \
                    or lhs.shape[isp[d]] < span:
                raise Reject("convolution: result shape")

        def at(idx):
            c, ks = self.var(), [self.var() for _ in range(n)]
            li, ri = [None] * (n + 2), [None] * (n + 2)
            li[ib], li[ifeat] = idx[ob], IVar(c)
            ri[ko], ri[ki] = idx[ofeat], IVar(c)
            for d in range(n):
                li[isp[d]] = iadd(imul(idx[osp[d]], IConst(strides[d])), imul(IVar(ks[d]), IConst(dilation[d])))
                ri[ksp[d]] = IVar(ks[d])
            e = mul(lhs.at(tuple(li)), rhs.at(tuple(ri)))
            for d in reversed(range(n)):
                e = Sum(ks[d], rhs.shape[ksp[d]], e)
            return Sum(c, lhs.shape[ifeat], e)

        return self.result(op, shape, at)

    def reduce_window(self, op, args, shape):
        """A sum or a maximum over a window at each position, as pooling layers compute,

            out[y...] = init (+ or max) over k... of x[y * stride + k * dilation...]

        with no padding and no dilation of the input."""
        if len(args) != 2:
            raise Reject("reduce_window of several tensors at once")
        x, init = args
        combiner = _combiner(op.regions[0])
        if not isinstance(x, _Real) or combiner not in ("stablehlo.add", "stablehlo.maximum"):
            raise Reject(f"reduce_window with {combiner}: only sums and maxima of numbers are read")
        if init.splat is None or (not math.isfinite(init.splat) and not (combiner == "stablehlo.maximum"
                                                                          and init.splat == -math.inf)):
            raise Reject("reduce_window from an initial value that is not a real constant")
        _identity(combiner, init, "reduce_window")
        rank = len(x.shape)
        sizes = _window(op, "window_dimensions", rank, None)
        strides = _window(op, "window_strides", rank, 1)
        dilation = _window(op, "window_dilations", rank, 1)
        if _window(op, "base_dilations", rank, 1) != [1] * rank:
            raise Reject("reduce_window that dilates its input")
        _no_padding(op, "reduce_window")
        for d in range(rank):
            span = (sizes[d] - 1) * dilation[d] + 1
            if sizes[d] < 1 or strides[d] < 1 or dilation[d] < 1 or x.shape[d] < span \
                    or shape[d] != (x.shape[d] - span) // strides[d] + 1:
                raise Reject("reduce_window: result shape")
        summed = [d for d in range(rank) if sizes[d] > 1]

        def at(idx):
            ks = {d: self.var() for d in summed}
            e = x.at(tuple(iadd(imul(idx[d], IConst(strides[d])), imul(IVar(ks[d]), IConst(dilation[d])))
                           if d in ks else imul(idx[d], IConst(strides[d])) for d in range(rank)))
            if not summed:
                if combiner == "stablehlo.add":
                    return add(init.at(()), e)
                return e if init.splat == -math.inf else Max(self.var(), 1, e, init.at(()))
            for n_, d in enumerate(reversed(summed)):
                outer = n_ == len(summed) - 1
                if combiner == "stablehlo.add":
                    e = Sum(ks[d], sizes[d], e, init.at(()) if outer else Const(0.0))
                else:
                    first = core.subst(e, {ks[d]: IConst(0)})
                    e = Max(ks[d], sizes[d], e, init.at(()) if outer and init.splat != -math.inf else first)
            return e

        return self.result(op, shape, at)

    # -- lookups ----------------------------------------------------------------------------

    def gather(self, op, x, start, shape):
        ir, stablehlo = _mlir()[:2]
        if not isinstance(x, _Real) or not isinstance(start, _Int):
            raise Reject("gather: numbers looked up at indices are read" + _BOUND_HINT)
        dn = stablehlo.GatherDimensionNumbers(op.attributes["dimension_numbers"])
        offset, collapsed = list(dn.offset_dims), list(dn.collapsed_slice_dims)
        obatch, sbatch = list(dn.operand_batching_dims), list(dn.start_indices_batching_dims)
        index_map, ivd = list(dn.start_index_map), int(dn.index_vector_dim)
        sizes = _ints(op.attributes["slice_sizes"])
        rank, srank = len(x.shape), len(start.shape)
        batch = [d for d in range(len(shape)) if d not in offset]
        sdims = [d for d in range(srank) if d != ivd]
        window = [d for d in range(rank) if d not in collapsed and d not in obatch]
        vector = 1 if ivd == srank else start.shape[ivd]
        if (len(sdims) != len(batch) or len(window) != len(offset) or len(index_map) != vector
                or len(sizes) != rank or len(obatch) != len(sbatch)):
            raise Reject("gather: dimension numbers that do not fit the shapes")
        if any(sizes[d] != 1 for d in collapsed + obatch):
            raise Reject("gather: a collapsed axis wider than one")
        if any(shape[o] != sizes[d] for d, o in zip(window, offset)):
            raise Reject("gather: result shape")
        if any(shape[b] != start.shape[s] for b, s in zip(batch, sdims)):
            raise Reject("gather: result shape")
        if "indices_are_sorted" in op.attributes and _flag(op.attributes["indices_are_sorted"]) \
                and core._size(start.shape) > vector:
            raise Reject("gather that promises sorted indices: Lemma cannot check the promise")
        _use(start)
        for k, d in enumerate(index_map):
            lo, hi = _interval(start, ivd, k)
            if not 0 <= lo <= hi <= x.shape[d] - sizes[d]:
                raise Reject(f"gather: the indices range over [{lo}, {hi}], so XLA would clamp them "
                             f"into [0, {x.shape[d] - sizes[d]}]; give the index input a bound")

        def at(idx):
            pos = dict(zip(sdims, (idx[b] for b in batch)))

            def element(k):
                return start.at(tuple(IConst(k) if d == ivd else pos[d] for d in range(srank)))

            full: list[IExpr] = [IConst(0)] * rank
            for k, d in enumerate(index_map):
                full[d] = element(k)
            for o, s in zip(obatch, sbatch):
                full[o] = pos[s]
            for d, o in zip(window, offset):
                full[d] = iadd(full[d], idx[o])
            return x.at(tuple(full))

        return self.define(shape, at)

    def scatter(self, op, args, shape):
        ir, stablehlo = _mlir()[:2]
        if len(args) != 3:
            raise Reject("scatter into several tensors at once")
        x, start, update = args
        if not isinstance(x, _Real) or not isinstance(start, _Int) or not isinstance(update, _Real):
            raise Reject("scatter: numbers written at indices are read")
        combiner = _combiner(op.regions[0], overwrite=True)
        if combiner not in ("overwrite", "stablehlo.add"):
            raise Reject(f"scatter with {combiner}: only adding and overwriting are read")
        dn = stablehlo.ScatterDimensionNumbers(op.attributes["scatter_dimension_numbers"])
        window, inserted = list(dn.update_window_dims), list(dn.inserted_window_dims)
        ibatch, sbatch = list(dn.input_batching_dims), list(dn.scatter_indices_batching_dims)
        index_map, ivd = list(dn.scattered_dims_to_operand_dims), int(dn.index_vector_dim)
        rank, srank, urank = len(shape), len(start.shape), len(update.shape)
        scatter_dims = [d for d in range(urank) if d not in window]
        sdims = [d for d in range(srank) if d != ivd]
        operand_window = [d for d in range(rank) if d not in inserted and d not in ibatch]
        vector = 1 if ivd == srank else start.shape[ivd]
        if (len(sdims) != len(scatter_dims) or len(operand_window) != len(window) or len(index_map) != vector
                or len(ibatch) != len(sbatch)):
            raise Reject("scatter: dimension numbers that do not fit the shapes")
        # where each update element lands, per axis of the result
        for d, w in zip(operand_window, window):
            if d in index_map:
                if update.shape[w] != 1:
                    raise Reject("scatter: a window that starts at an index and is wider than one")
            elif update.shape[w] != shape[d]:
                raise Reject("scatter: a window that covers part of an axis")
        _use(start)
        if any(d not in index_map for d in inserted):
            # StableHLO writes such an axis at position 0 only; read only axes an index places
            raise Reject("scatter: an inserted axis that no index places")
        for k, d in enumerate(index_map):
            if d not in inserted and d not in operand_window:
                raise Reject("scatter: dimension numbers")
            lo, hi = _interval(start, ivd, k)
            if not 0 <= lo <= hi <= shape[d] - 1:
                raise Reject(f"scatter: the indices range over [{lo}, {hi}], outside the axis of "
                             f"{shape[d]}; give the index input a bound")
        many = core._size(start.shape) // max(vector, 1)
        for flag in ("indices_are_sorted", "unique_indices"):
            if flag in op.attributes and _flag(op.attributes[flag]) and many > 1:
                raise Reject(f"scatter that promises {flag.replace('_', ' ')}: Lemma cannot check the promise")
        if combiner == "overwrite" and many > 1:
            raise Reject("scatter that overwrites at several indices: which one wins is not defined")
        batch_of = {sb: ib for ib, sb in zip(ibatch, sbatch)}      # scatter-index axis -> result axis
        summed = [s for s in sdims if s not in batch_of]

        def at(idx):
            ks = {s: IVar(self.var()) for s in summed}
            pos = {s: (idx[batch_of[s]] if s in batch_of else ks[s]) for s in sdims}
            u: list[IExpr] = [IConst(0)] * urank
            for s, ud in zip(sdims, scatter_dims):
                u[ud] = pos[s]
            for d, w in zip(operand_window, window):
                u[w] = IConst(0) if d in index_map else idx[d]
            e = update.at(tuple(u))
            other = x.at(idx) if combiner == "overwrite" else Const(0.0)
            for k, d in reversed(list(enumerate(index_map))):
                target = start.at(tuple(IConst(k) if a == ivd else pos[a] for a in range(srank)))
                e = Select(idx[d], target, e, other)
            for s in reversed(summed):
                e = Sum(ks[s].name, start.shape[s], e)
            return e if combiner == "overwrite" else add(x.at(idx), e)

        return self.result(op, shape, at)

    # -- loops ------------------------------------------------------------------------------

    def loop(self, op, args, env):
        """A counted loop, as `jax.lax.fori_loop` and `jax.lax.scan` write it.

        The condition is `counter < N` for a constant N, and the counter starts at a constant c
        and goes up by one, so the body runs n = N - c times. Every other value the loop
        carries is one of:

        * passed through unchanged: it is its initial value throughout;
        * another counter (one more each time): c' + t in iteration t;
        * a tensor of numbers that the body computes anew: a recurrence (`core.Scan`) with a
          row for every iteration and one more, row t the value on entry to iteration t;
        * a stack that the body writes one row of, row t in iteration t, and never reads
          (`dynamic_update_slice`, as `scan` stacks what each iteration returns): a definition
          whose row t is what iteration t wrote. There are n rows and each is written once,
          so the stack's initial value is never seen.

        A recurrence may read another of the same loop at its own row t, one way only: a
        running sum that reads the running maximum, as attention over tiles of keys keeps
        them. The one it reads is defined first; two that read each other are refused.

        The body is read once, for an iteration t that stands for all of them: definition
        variable v0 is t in every definition the loop makes. A loop that runs once is its
        body, read once with the counter at its first value."""
        if self.inline:
            raise Reject("a loop inside a loop")
        cond, body = op.regions[0].blocks[0], op.regions[1].blocks[0]
        ret = list(body.operations)[-1].operation
        roles = []
        for p, a in enumerate(args):
            r, arg = ret.operands[p], body.arguments[p]
            if r == arg:
                roles.append("same")
            elif isinstance(a, _Int) and _is_increment(r, arg):
                _use(a)
                if a.shape != () or a.lo != a.hi:
                    raise Reject("a loop counter that does not start at a constant")
                roles.append("counter")
            elif isinstance(a, _Real):
                roles.append("numbers")          # a recurrence or a stack: the body says which
            else:
                raise Reject("a loop carries an index or a condition that is neither a counter nor constant")
        # the condition: counter < N, N a constant
        cops = [o.operation for o in cond.operations]
        test = cops[-1].operands[0] if cops[-1].name == "stablehlo.return" and len(cops[-1].operands) == 1 else None
        if test is None or _owner_name(test) != "stablehlo.compare":
            raise Reject("a loop condition that is not `counter < N`")
        cmp = _owner(test)
        if any(o.name != "stablehlo.constant" and o != cmp for o in cops[:-1]):
            raise Reject("a loop condition that is not `counter < N`")
        if set(cmp.attributes) - _ATTRS["stablehlo.compare"]:
            raise Reject("a loop condition with attributes that are not read")
        direction = _mlir()[1].ComparisonDirectionAttr(cmp.attributes["comparison_direction"]).value
        lhs, rhs = cmp.operands[0], cmp.operands[1]
        which = [p for p in range(len(args)) if lhs == cond.arguments[p]]
        if direction != "LT" or len(which) != 1 or roles[which[0]] != "counter":
            raise Reject("a loop condition that is not `counter < N`")
        if _owner_name(rhs) != "stablehlo.constant":
            raise Reject("a loop bound that is not a constant")
        bound = self.constant(_owner(rhs), *_type(rhs.type))
        if not isinstance(bound, _Int) or bound.shape != ():
            raise Reject("a loop bound that is not a constant index")
        _use(bound)
        n = max(bound.lo - args[which[0]].lo, 0)
        if n == 0:
            return list(args)
        if n == 1:
            # One iteration carries nothing from one to the next: the body read once, with
            # the counter at its first value and every other value as the loop starts with it
            first = [_int_splat((), a.lo) if role == "counter" else a for a, role in zip(args, roles)]
            out = self.block(body, first, env)
            results = []
            for p, (a, role) in enumerate(zip(args, roles)):
                if role == "counter":
                    results.append(_int_splat((), a.lo + 1))
                elif role == "same":
                    results.append(a)
                elif op.results[p] in self.outputs:
                    results.append(self.result_copy(op.results[p], out[p]))
                else:
                    results.append(out[p])
            return results
        t = IVar("v0")
        # In a shard_map body every device runs the loop on its own values: a recurrence has
        # this device's coordinates as axes after the iteration, as a definition there does
        # before its own (`define_on_devices`).
        here = [] if self.mesh is None else [(f"u{k}", n_) for k, (_, n_) in enumerate(self.mesh) if n_ > 1]
        names = {p: self.fresh("s") for p, role in enumerate(roles) if role == "numbers"}
        if here:
            # read once with every coordinate, to see which ones the recurrences vary along
            # (their own rows aside); then again with those
            steps = self.loop_body(op, args, roles, names, body, env, n, t, tuple(IVar(u) for u, _ in here))[1]
            used = set()
            for p, e in steps.items():
                own = core.map_reads(e, lambda r: Const(0.0) if r.tensor == names[p] else r, lambda i: i)
                rest = tuple(IVar(f"v{k}") for k in range(1, len(args[p].shape) + 1))
                used |= {u for u, _ in here if _mentions(own, u) or _mentions(args[p].at(rest), u)}
            here = [(u, n_) for u, n_ in here if u in used]
        dev = tuple(IVar(u) for u, _ in here)
        rows, steps, stacks = self.loop_body(op, args, roles, names, body, env, n, t, dev)
        stack_names = {names[p] for p in stacks}
        # A recurrence may read another of the same loop at its own row t, one way only: the
        # one it reads is defined first. Two that read each other are refused.
        reads = {p: _reads(e) & {names[q] for q in steps if q != p} for p, e in steps.items()}
        if here and any(reads.values()):
            raise Reject("a loop in a shard_map body whose carried values read each other")
        order = _one_way(reads, names)
        results = [None] * len(args)
        for p in sorted(range(len(args)), key=lambda p: (order.index(p) if p in order else -1, p)):
            a, role = args[p], roles[p]
            if role == "same":
                results[p] = a
            elif role == "counter":
                results[p] = _int_splat((), a.lo + n)
            elif p in steps:
                s = names[p]
                vars_ = tuple(f"v{k}" for k in range(len(a.shape) + 1))
                rest = tuple(IVar(v) for v in vars_[1:])
                before = {names[q] for q in order[:order.index(p)]}
                step = _previous(steps[p], s, {q: names[q] for q in steps if names[q] not in before}, stack_names,
                                 before)
                base = a.at(rest)
                if any(_mentions(e, f"u{k}") and f"u{k}" not in {u for u, _ in here}
                       for e in (base, step) for k in range(len(self.mesh or ()))):
                    raise Reject("a loop in a shard_map body whose recurrence depends on the device in a way "
                                 "that is not read")
                self.defs.append(Def(s, (vars_[0], *(u for u, _ in here), *vars_[1:]),
                                     (n + 1, *(m for _, m in here), *a.shape), Scan(base, step)))
                results[p] = _Real(a.shape, lambda idx, s=s: Read(s, (IConst(n), *dev, *idx)))
        for p in stacks:
            name = self.outputs.pop(op.results[p], None)
            results[p] = self.define(args[p].shape, rows[p], name)
        for p in steps:
            if op.results[p] in self.outputs:
                results[p] = self.result_copy(op.results[p], results[p])
        return results

    def loop_body(self, op, args, roles, names, body, env, n, t, dev):
        """The loop's body read for iteration t: (the row each stack gets, the step of each
        recurrence, the stacks)."""
        inner = []
        for p, (a, role) in enumerate(zip(args, roles)):
            if role == "same":
                inner.append(a)
            elif role == "counter":
                inner.append(_Int((), lambda idx, c=a.lo: iadd(t, IConst(c)), a.lo, a.lo + n - 1))
            else:
                # row t of the recurrence, the value on entry to this iteration
                inner.append(_Slot(a.shape, lambda idx, s=names[p]: Read(s, (t, *dev, *idx)), slot=(id(op), p)))
        self.inline += 1
        try:
            out = self.block(body, inner, env)
            # A stack: the loop returns a row written into what it carries (the row of its
            # iteration, every row once), and nothing the loop computes reads that value.
            # Every other value of numbers it carries is a recurrence.
            rows = {p: self.stack_row(args[p], out[p], n) for p in names
                    if isinstance(out[p], _StackWrite) and out[p].slot == (id(op), p)}
            stacks = {p for p, row in rows.items() if row is not None}
            while True:
                written = {p: rows[p](tuple(IVar(f"v{k}") for k in range(len(args[p].shape)))) for p in stacks}
                steps = {p: out[p].at(tuple(IVar(f"v{k}") for k in range(1, len(args[p].shape) + 1)))
                         for p in names if p not in stacks}
                read = set().union(*(_reads(e) for e in list(written.values()) + list(steps.values())))
                demoted = {p for p in stacks if names[p] in read}
                if not demoted:
                    break
                stacks -= demoted
        finally:
            self.inline -= 1
        return rows, steps, stacks

    def stack_row(self, stack, write, n):
        """What iteration v0 writes into row v0 of a stack, as a function of the stack's index,
        or None where the write is not one whole row at the row of the iteration."""
        update, starts = write.update, write.starts
        if (not stack.shape or len(starts) != len(stack.shape) or stack.shape[0] != n
                or update.shape[0] != 1 or update.shape[1:] != stack.shape[1:] or starts[0] != IVar("v0")):
            return None
        return lambda idx: update.at((IConst(0), *idx[1:]))


@dataclass(eq=False)
class _Slot(_Real):
    """A value a loop carries, inside its body: a recurrence, or a stack it writes."""
    slot: tuple = ()


@dataclass(eq=False)
class _StackWrite(_Real):
    """One row written into a stack the loop carries; read only by the loop."""
    slot: tuple = ()
    update: _Real | None = None
    starts: tuple = ()


def _reads(e: Expr) -> set:
    """The tensors an expression reads."""
    found = set()

    def fr(r):
        found.add(r.tensor)
        return r
    core.map_reads(e, fr, lambda i: i)
    return found


def _mesh(attr) -> tuple:
    """((axis, size), ...) of an sdy.mesh."""
    sdy = _mlir()[4]
    mesh = sdy.MeshAttr(attr)
    if list(mesh.device_ids):
        raise Reject("a mesh with its own order of devices")
    axes = tuple((sdy.MeshAxisAttr(a).name, int(sdy.MeshAxisAttr(a).size)) for a in mesh.axes)
    if not axes or len({a for a, _ in axes}) != len(axes) or any(n < 1 for _, n in axes):
        raise Reject("a mesh with no axes, or two axes of one name")
    return axes


def _sharding(attr, meshes: dict, rank: int, manual=None) -> tuple:
    """(mesh, [the mesh axes each dimension is split over, the first one slowest]) of an
    sdy sharding. Partial sums (unreduced axes) and parts of an axis are refused. A
    shard_map's sharding (`manual`: its manual axes) names manual axes only, and has no
    priorities; it may be open, for the other axes, which XLA's partitioner chooses."""
    ir, sdy = _mlir()[0], _mlir()[4]
    t = sdy.TensorShardingAttr(attr)
    if list(t.unreduced_axes):
        raise Reject("a sharding with unreduced axes: a value held as partial sums")
    ref = t.mesh_or_ref
    if not isinstance(ref, ir.FlatSymbolRefAttr) or ref.value not in meshes:
        raise Reject("a sharding whose mesh is not an sdy.mesh of the module")
    mesh = meshes[ref.value]
    dims = []
    for d in t.dimension_shardings:
        d = sdy.DimensionShardingAttr(d)
        if manual is not None and d.priority is not None:
            raise Reject("a shard_map sharding with a priority")
        axes = []
        for a in d.axes:
            a = sdy.AxisRefAttr(a)
            if a.sub_axis_info is not None:
                raise Reject("a sharding over part of a mesh axis")
            axes.append(a.name)
        dims.append(axes)
    named = [a for axes in dims for a in axes]
    if len(dims) != rank or len(set(named)) != len(named) or any(a not in dict(mesh) for a in named):
        raise Reject("a sharding that does not fit its tensor and mesh")
    if manual is not None and any(a not in manual for a in named):
        raise Reject("a shard_map sharding over an axis that is not manual")
    return mesh, dims


def _block_shape(shape, dims, sizes: dict) -> tuple:
    """The block of a tensor each device holds."""
    out = []
    for n, axes in zip(shape, dims, strict=True):
        k = math.prod(sizes[a] for a in axes)
        if n % k:
            raise Reject(f"a dimension of {n} split over {k} devices")
        out.append(n // k)
    return tuple(out)


def _channel(op) -> bool:
    """The op has a channel, a positive handle (0 is no channel: across replicas)."""
    if "channel_handle" not in op.attributes:
        return False
    return _mlir()[1].ChannelHandle(op.attributes["channel_handle"]).handle > 0


def _u(mesh, axis) -> str:
    """The index variable that is a device's coordinate along a mesh axis, in a shard_map body."""
    return f"u{[a for a, _ in mesh].index(axis)}"


def _coords(mesh) -> dict:
    """This device's coordinates: {axis: its variable}, or 0 along an axis of one device."""
    return {a: IVar(_u(mesh, a)) if n > 1 else IConst(0) for a, n in mesh}


def _linear(axes, device: dict, sizes: dict) -> IExpr:
    """The number of a device among those that differ along `axes`, the first axis slowest."""
    axes = [a for a in axes if sizes[a] > 1]          # an axis of one device adds nothing
    if not axes:
        return IConst(0)
    e = device[axes[0]]
    for a in axes[1:]:
        e = iadd(imul(e, IConst(sizes[a])), device[a])
    return e


def _digits(k: IExpr, axes, sizes: dict) -> dict:
    """The coordinates along `axes` of device number k (the inverse of `_linear`)."""
    coords, stride = {a: IConst(0) for a in axes if sizes[a] == 1}, 1
    axes = [a for a in axes if sizes[a] > 1]
    for a in reversed(axes):
        coords[a] = IBin("//", k, IConst(stride)) if a == axes[0] else IBin("%", IBin("//", k, IConst(stride)), IConst(sizes[a]))
        stride *= sizes[a]
    return coords


def _mentions(e: Expr, var: str) -> bool:
    """`var` occurs in e."""
    return core.subst(e, {var: IConst(0)}) != e


def _wrapped(idx):
    raise Reject("arithmetic on indices that may pass the largest number their integer type holds, "
                 "where it wraps around")


def _key(value):
    """A hashable identity for an MLIR value: the bindings compare and hash values by what
    they point to."""
    return value


def _owner(value):
    """The operation that defines a value, or None for a block argument."""
    ir = _mlir()[0]
    if not isinstance(value, ir.OpResult):
        return None
    owner = value.owner
    return getattr(owner, "operation", owner)


def _owner_name(value):
    owner = _owner(value)
    return owner.name if owner is not None else None


def _is_increment(value, arg) -> bool:
    """value is `arg + 1`, in either order."""
    if _owner_name(value) != "stablehlo.add":
        return False
    ir = _mlir()[0]
    a, b = _owner(value).operands
    for x, y in ((a, b), (b, a)):
        if x == arg and _owner_name(y) == "stablehlo.constant":
            dense = _owner(y).attributes["value"]
            if isinstance(dense, ir.DenseElementsAttr) and dense.is_splat \
                    and isinstance(dense.get_splat_value(), ir.IntegerAttr) and dense.get_splat_value().value == 1:
                return True
    return False


def _combiner(region, overwrite=False) -> str:
    """The one operation a reduce or scatter body applies to its two arguments."""
    block = region.blocks[0]
    ops = list(block.operations)
    a, b = block.arguments
    if overwrite and len(ops) == 1 and _key(ops[0].operands[0]) == _key(b):
        return "overwrite"
    if len(ops) != 2 or ops[1].operation.name != "stablehlo.return" or len(ops[0].operands) != 2:
        raise Reject("a reduction body that is not one operation")
    x, y = ops[0].operands
    if {_key(x), _key(y)} != {_key(a), _key(b)} or _key(ops[1].operands[0]) != _key(ops[0].results[0]):
        raise Reject("a reduction body that is not one operation of its two arguments")
    if ops[0].operation.attributes and len(ops[0].operation.attributes):
        raise Reject("a reduction body with attributes")
    return ops[0].operation.name


def _identity(combiner: str, init, what: str) -> None:
    """StableHLO leaves a reduction from any other start than the combiner's identity to the
    implementation (XLA on a GPU adds it once per block it splits the work into)."""
    if init.splat != {"stablehlo.add": 0.0, "stablehlo.maximum": -math.inf}.get(combiner):
        raise Reject(f"{what} from {init.splat}, not from the identity of {combiner}: what it gives is "
                     "left to the implementation")


def _window(op, attr: str, n: int, default) -> list[int]:
    """A per-axis window attribute, or its default when absent."""
    if attr not in op.attributes:
        if default is None:
            raise Reject(f"{op.name} without {attr}")
        return [default] * n
    values = _ints(op.attributes[attr])
    if len(values) != n:
        raise Reject(f"{op.name}: {attr} for {len(values)} axes, not {n}")
    return values


def _no_padding(op, what: str) -> None:
    if "padding" not in op.attributes:
        return
    pad = op.attributes["padding"]
    if not (pad.is_splat and pad.get_splat_value().value == 0):
        raise Reject(f"{what} with padding: only VALID windows are read")


def _one_way(reads: dict, names: dict) -> list:
    """The recurrences of a loop in an order where each comes after those its step reads;
    refused when two read each other."""
    order, left = [], dict(reads)
    while left:
        ready = sorted(p for p, r in left.items() if not (r - {names[q] for q in order}))
        if not ready:
            raise Reject("two values a loop carries depend on each other")
        order += ready
        for p in ready:
            del left[p]
    return order


def _previous(e: Expr, name: str, carried: dict, stacks: set, before: set = frozenset()) -> Expr:
    """The step of a recurrence: reads of its own row t are `prev`. It may read a recurrence
    of the same loop defined before it (`before`), at the same row t and nowhere else; it
    reads no other recurrence of the loop and no stack the loop writes."""
    def fr(r):
        if r.tensor == name:
            if not r.idx or r.idx[0] != IVar("v0"):
                raise Reject("a loop reads its own value at another iteration")
            return Prev(r.idx[1:])
        if r.tensor in before:
            if not r.idx or r.idx[0] != IVar("v0"):
                raise Reject("a loop reads another value it carries at another iteration")
            return r
        if r.tensor in carried.values():
            raise Reject("two values a loop carries depend on each other")
        if r.tensor in stacks:
            raise Reject("a loop reads the stack it writes one row of at a time")
        return r
    return core.map_reads(e, fr, lambda i: i)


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


def reference(program: Program) -> Program:
    """A program read to be the reference side, which nothing is proved against: a result
    that a shard_map declares the same on every device must not mention the device."""
    extra = [o for o in program.outputs if o.endswith(ON_DEVICES)]
    if extra:
        raise Reject(f"a shard_map result is declared the same on every device ({extra[0]}), and its value "
                     "mentions the device: on the reference side that is not proved")
    return program


def lift(text: str, spec: Program, params: list[str] | None = None) -> Program:
    """StableHLO text as a program with the spec's inputs and outputs.

    `params` names the spec input that each argument of @main is, in order (by default the
    spec's inputs in their order). The results of @main are the spec's outputs, in order."""
    module, context = parse(text)
    try:
        with context:
            program = _Reader(module, spec, params).run()
    except Reject:
        raise
    except Exception as e:
        # Whatever the reader did not foresee is a refusal, never a reading.
        raise Reject(f"the reader failed on this text ({type(e).__name__}: {e})") from e
    # the clean-up every program gets before it is compared: sums over one value and the like
    return core.normalize(program)
