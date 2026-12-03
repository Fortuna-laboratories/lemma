"""Reify a restricted live Python expression for the Bend tensor compiler.

The trusted reader resolves names to argument positions and selects tensor ranks.
It preserves the expression tree, including the order of every operand.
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


type Expr = Argument | Local | Binary | Negative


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


# Capture the public operator bindings when Lemma initializes. The built-in
# implementations of these primitives, like CPython itself, are trusted.
# A Tensor subclass can override reflected dispatch even when it is on the RHS.
_METHODS = {name: vars(Tensor)[name] for name in
            ("__add__", "__mul__", "__neg__", "_unary", "_binary", "_real")}
_CODES = {name: fn.__code__ for name, fn in _METHODS.items()}


@dataclass(frozen=True)
class _Value:
    expr: Expr
    matrix: bool
    aliases_input: bool


def _expression(node, slots, locals_, bindings):
    match node:
        case ast.Name(id=name) if name in locals_:
            index = locals_[name]
            value = bindings[index]
            return _Value(Local(len(bindings) - 1 - index), value.matrix, value.aliases_input)
        case ast.Name(id=name) if name in slots:
            slot, matrix = slots[name]
            return _Value(Argument(slot), matrix, True)
        case ast.BinOp(left=left, op=(ast.Add() | ast.Mult()) as op, right=right):
            symbol = "+" if isinstance(op, ast.Add) else "*"
            a = _expression(left, slots, locals_, bindings)
            b = _expression(right, slots, locals_, bindings)
            return _Value(Binary(symbol, a.expr, b.expr), a.matrix or b.matrix, False)
        case ast.UnaryOp(op=ast.USub(), operand=value):
            x = _expression(value, slots, locals_, bindings)
            return _Value(Negative(x.expr), x.matrix, False)
    raise Unsupported("verified source accepts only bound names, +, *, and unary -")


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


def capture(fn, bound: dict) -> SourceProgram:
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
    matrices = {inp.shape for inp in inputs if len(inp.shape) == 2}
    if len(matrices) != 1:
        raise Unsupported("verified source requires at least one matrix and a common matrix shape")
    shape, = matrices
    if any(inp.shape[-1] != shape[-1] for inp in inputs):
        raise Unsupported("verified source vector lengths must match the matrix column count")

    body = source(code)
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and type(body[0].value.value) is str):
        body = body[1:]  # function docstring
    if not body or not isinstance(body[-1], ast.Return):
        raise Unsupported("verified source requires a final return expression")
    slots = {name: (i, len(inputs[i].shape) == 2) for i, name in enumerate(parameters)}
    locals_ = {}
    bindings = []
    for stmt in body[:-1]:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                # Read the RHS in the old environment, including on rebinding.
                value = _expression(value, slots, locals_, bindings)
                locals_[name] = len(bindings)
                bindings.append(value)
            case _:
                raise Unsupported("verified source requires single-name assignments and a final return")
    result = _expression(body[-1].value, slots, locals_, bindings)
    if result.aliases_input:
        raise Unsupported("verified source must return a computed tensor")
    if not result.matrix:
        raise Unsupported("the verified source result must be a matrix")
    return SourceProgram(parameters, tuple(inputs), result.expr, shape, tuple(b.expr for b in bindings))
