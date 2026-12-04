"""Reify a restricted live Python expression for the Bend tensor compiler.

The trusted reader resolves names to arguments and earlier bindings. Pointwise
programs retain their expression trees. Dense programs record each arithmetic
operation in evaluation order and refer to its result by position.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
from types import FunctionType

from . import core
from .source import Unsupported, source
from .tensor import Tensor, Value


@dataclass(frozen=True)
class Argument:
    slot: int


@dataclass(frozen=True)
class Local:
    back: int  # number of bindings between this read and its assignment


@dataclass(frozen=True)
class Binary:
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Negative:
    value: Expr


@dataclass(frozen=True)
class Relu:
    value: Expr


type Expr = Argument | Local | Binary | Negative | Relu


@dataclass(frozen=True)
class SourceProgram:
    parameters: tuple[str, ...]
    inputs: tuple[core.Input, ...]
    expr: Expr
    shape: tuple[int, int]
    bindings: tuple[Expr, ...] = ()

    def materialize(self) -> core.Program:
        """Host IR for execution. Bend checks it against its own lowering."""
        axes = tuple(core.IConst(0) if n == 1 else core.IVar(f"v{i}")
                     for i, n in enumerate(self.shape))

        locals_ = []

        def lower(expr):
            # Share the host objects, but count their size after expansion.
            # The downstream IR printer serializes a tree and repeated uses of
            # a local can double its output at every assignment.
            match expr:
                case Argument(slot):
                    inp = self.inputs[slot]
                    return core.Read(inp.name, axes[-len(inp.shape):]), 1
                case Local(back) if 0 <= back < len(locals_):
                    return locals_[-1 - back]
                case Binary(op, left, right) if op in ("+", "*"):
                    a, n = lower(left)
                    b, m = lower(right)
                    body = core.Add(a, b) if op == "+" else core.Mul(a, b)
                    size = n + m + 1
                case Negative(value):
                    a, n = lower(value)
                    body, size = core.Neg(a), n + 1
                case _:
                    raise Unsupported("malformed source expression or unbound local")
            if size > 4096:
                raise Unsupported("verified source expression exceeds 4096 expanded IR nodes")
            return body, size

        for value in self.bindings:
            locals_.append(lower(value))
        body, _ = lower(self.expr)
        result = core.Def("ret", ("v0", "v1"), self.shape, body)
        return core.Program(list(self.inputs), [result], ["ret"])


@dataclass(frozen=True)
class DenseRef:
    """Absolute position of an input or of an earlier operation in source order."""
    slot: int
    local: bool


@dataclass(frozen=True)
class DenseStep:
    op: str
    operands: tuple[DenseRef, ...]
    shape: tuple[int, ...]


@dataclass(frozen=True)
class DenseProgram:
    parameters: tuple[str, ...]
    inputs: tuple[core.Input, ...]
    steps: tuple[DenseStep, ...]

    @property
    def shape(self):
        return self.steps[-1].shape

    def materialize(self) -> core.Program:
        """Keep each operation as a shared tensor definition, including each contraction."""
        defs = []
        for i, step in enumerate(self.steps):
            args = [defs[r.slot] if r.local else self.inputs[r.slot] for r in step.operands]
            axes = tuple(f"v{d}" for d in range(len(step.shape)))
            at = tuple(core.IVar(v) for v in axes)
            if step.op == "@":
                x, w = args
                row, col = at
                k = core.IVar("k")
                term = core.Mul(core.Read(x.name, (row, k)), core.Read(w.name, (k, col)))
                body = core.Sum("k", x.shape[1], term)
            else:
                reads = [core.Read(arg.name, at[-len(arg.shape):]) for arg in args]
                match step.op:
                    case "+": body = core.Add(*reads)
                    case "*": body = core.Mul(*reads)
                    case "-": body = core.Neg(*reads)
                    case "relu": body = core.Fn("relu", reads[0])
                    case _: raise Unsupported("malformed dense source operation")
            name = "ret" if i == len(self.steps) - 1 else f"tmp{i}"
            defs.append(core.Def(name, axes, step.shape, body))
        return core.Program(list(self.inputs), defs, ["ret"])


# Capture the public operator bindings when Lemma initializes. The built-in
# implementations of these primitives, like CPython itself, are trusted.
# A Tensor subclass can override reflected dispatch even when it is on the RHS.
_METHODS = {name: vars(Tensor)[name] for name in
            ("__add__", "__mul__", "__neg__", "__matmul__", "relu", "_unary", "_binary", "_real")}
_CODES = {name: fn.__code__ for name, fn in _METHODS.items()}


@dataclass(frozen=True)
class _Value:
    expr: Expr
    ref: DenseRef
    shape: tuple[int, ...]


class _Reader:
    def __init__(self, parameters, inputs):
        self.names = {name: _Value(Argument(i), DenseRef(i, False), inputs[i].shape)
                      for i, name in enumerate(parameters)}
        self.locals = {}
        self.bindings = []
        self.steps = []

    def op(self, expr, symbol, shape, *args):
        ref = DenseRef(len(self.steps), True)
        self.steps.append(DenseStep(symbol, tuple(a.ref for a in args), shape))
        return _Value(expr, ref, shape)

    def read(self, node):
        match node:
            case ast.Name(id=name) if name in self.locals:
                index = self.locals[name]
                value = self.bindings[index]
                return _Value(Local(len(self.bindings) - 1 - index), value.ref, value.shape)
            case ast.Name(id=name) if name in self.names:
                return self.names[name]
            case ast.BinOp(left=left, op=(ast.Add() | ast.Mult() | ast.MatMult()) as op, right=right):
                a, b = self.read(left), self.read(right)
                if isinstance(op, ast.MatMult):
                    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
                        raise Unsupported("verified @ requires two matrices with matching inner dimensions")
                    shape = (a.shape[0], b.shape[1])
                    symbol = "@"
                else:
                    # Only equality and trailing-vector broadcast are in the source language.
                    if a.shape[-1] != b.shape[-1] or (len(a.shape) == len(b.shape) and a.shape != b.shape):
                        raise Unsupported("verified pointwise operands require matching shapes or a matching row vector")
                    shape = a.shape if len(a.shape) >= len(b.shape) else b.shape
                    symbol = "+" if isinstance(op, ast.Add) else "*"
                return self.op(Binary(symbol, a.expr, b.expr), symbol, shape, a, b)
            case ast.UnaryOp(op=ast.USub(), operand=value):
                a = self.read(value)
                return self.op(Negative(a.expr), "-", a.shape, a)
            case ast.Call(func=ast.Attribute(value=value, attr="relu"), args=[], keywords=[]):
                a = self.read(value)
                return self.op(Relu(a.expr), "relu", a.shape, a)
        raise Unsupported("verified source accepts only bound names, +, *, @, unary -, and .relu()")


def _function_code(fn):
    if (type(fn) is not FunctionType
            or any(hasattr(fn, name) for name in ("__signature__", "__text_signature__", "__wrapped__"))):
        raise Unsupported("verified source requires a plain Python function")
    # Accessing __annotations__ invokes a deferred annotator on Python 3.14.
    if (getattr(fn, "__annotate__", None) is not None or fn.__annotations__
            or fn.__defaults__ or fn.__kwdefaults__):
        raise Unsupported("verified source requires unannotated parameters without defaults")
    code = fn.__code__
    if code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS | inspect.CO_GENERATOR |
                        inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR) or code.co_kwonlyargcount:
        raise Unsupported("verified source requires ordinary positional parameters")
    return code


def signature(fn) -> inspect.Signature:
    """Build the callable's positional signature directly from its executing code."""
    code = _function_code(fn)
    return inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_ONLY if i < code.co_posonlyargcount
                          else inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for i, name in enumerate(code.co_varnames[:code.co_argcount])
    ])


def capture(fn, bound: dict) -> SourceProgram | DenseProgram:
    """Recover the expression and validate dispatch and shape at this call."""
    code = _function_code(fn)
    parameters = code.co_varnames[:code.co_argcount]
    if set(parameters) != bound.keys():
        raise Unsupported("bound arguments differ from the loaded function's parameters")
    if any(inspect.getattr_static(Tensor, name, None) is not method or method.__code__ is not _CODES[name]
           for name, method in _METHODS.items()):
        raise Unsupported("verified source requires Lemma's built-in tensor operators")

    inputs = []
    for i, name in enumerate(parameters):
        t = bound[name]
        if type(t) is not Tensor or type(t._v) is not Value or t.kind != "real" or t.axes is not None:
            raise Unsupported("verified source requires plain real Lemma tensors without named axes")
        if len(t.shape) not in (1, 2) or any(type(n) is not int or n <= 0 for n in t.shape):
            raise Unsupported("verified source requires positive matrix or vector dimensions")
        inputs.append(core.Input(f"arg{i}", t.shape))
    body = source(code)
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and type(body[0].value.value) is str):
        body = body[1:]  # function docstring
    if not body or not isinstance(body[-1], ast.Return):
        raise Unsupported("verified source requires a final return expression")
    reader = _Reader(parameters, inputs)
    for stmt in body[:-1]:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                # Read the RHS in the old environment, including on rebinding.
                value = reader.read(value)
                reader.locals[name] = len(reader.bindings)
                reader.bindings.append(value)
            case _:
                raise Unsupported("verified source requires single-name assignments and a final return")
    result = reader.read(body[-1].value)
    if not result.ref.local:
        raise Unsupported("verified source must return a computed tensor")
    if len(result.shape) != 2:
        raise Unsupported("the verified source result must be a matrix")

    if any(step.op in ("@", "relu") for step in reader.steps):
        return DenseProgram(parameters, tuple(inputs), tuple(reader.steps[:result.ref.slot + 1]))

    if any(inp.shape not in (result.shape, result.shape[1:]) for inp in inputs):
        raise Unsupported("verified pointwise source requires a common matrix shape and matching vector lengths")
    return SourceProgram(parameters, tuple(inputs), result.expr, result.shape,
                         tuple(b.expr for b in reader.bindings))
