"""Reify the single-store fragment of clang's typed CUDA tree.

Bind parameters and check that the launch has as many lanes as each bound
vector has elements. Preserve the whole clang body for the Bend compiler.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import clang, core
from .clang import Node


class Unsupported(clang.Reject):
    """The unit or launch interface is outside the verified fragment."""


@dataclass(frozen=True)
class Pointwise:
    kernel: str
    grid: int
    block: int
    args: tuple[str, ...]  # launch buffer names in CUDA parameter order
    params: tuple[Node, ...]
    body: Node


def read(unit: clang.Unit, spec: core.Program) -> Pointwise:
    """Bind the complete typed tree to the same interface used by the launcher."""
    if len(unit.launches) != 1 or unit.sizes or unit.shapes or unit.updates:
        raise Unsupported("the verified kernel needs one launch and no size, shape or update directives")
    kernel, grid, block = unit.launches[0]
    if any(not value.isascii() or not value.isdecimal() or len(value.lstrip("0")) > 10
           for value in (grid, block)):
        raise Unsupported("the verified launch requires literal grid and block dimensions")
    grid, block = (int(value.lstrip("0") or "0") for value in (grid, block))
    if len(spec.outputs) != 1:
        raise Unsupported("the verified launch writes one vector output")
    output = spec.outputs[0]
    out_defs = [d for d in spec.defs if d.name == output]
    if len(out_defs) != 1 or len(out_defs[0].shape) != 1:
        raise Unsupported("the verified launch writes a defined rank-one output")
    width, = out_defs[0].shape
    if not (1 <= block <= 1024 and grid >= 1 and grid * block == width < 2**31):
        raise Unsupported("the grid must launch exactly one thread per output and fit in a signed int")
    inputs = {i.name: i for i in spec.inputs}
    if len(inputs) != len(spec.inputs) or output in inputs:
        raise Unsupported("the launch interface requires distinct input and output buffers")
    if set(unit.functions) != {kernel}:
        raise Unsupported("the verified unit consists of the launched function")
    fn = unit.functions[kernel]
    if (fn.op, fn.type, fn.value) != ("function", "void", ("global", kernel)):
        raise Unsupported("the launched function must be a void global kernel")
    *params, body = fn.kids
    args = []
    for param in params:
        name = param.value
        # The existing launch ABI binds a parameter spelled 'out' to the buffer
        # named by the kernel, even when the specification has a buffer called 'out'.
        target = kernel if name == "out" else name
        if param.op != "param" or target in args:
            raise Unsupported("each parameter must bind a distinct buffer")
        if param.type == "const float*" and target in inputs:
            i = inputs[target]
            if i.kind != "real" or i.shape != (width,):
                raise Unsupported("each bound input must be a real vector of the output length")
        elif param.type != "float*" or target != output:
            raise Unsupported("parameters must be the output or read-only real inputs")
        args.append(target)
    if output not in args or body.op != "block":
        raise Unsupported("the launch must have a writable output and a kernel body")

    return Pointwise(kernel, grid, block, tuple(args), tuple(params), body)


def syntax(kernel: Pointwise) -> str:
    """Encode the complete typed body. Bend checks access permissions and addresses."""
    params = {node.value: n for n, node in enumerate(kernel.params)}
    # Clang has already resolved each reference to its declaration. Number the
    # optional local after all the parameters, so the two cannot be confused.
    locals_ = {}

    def index(node: Node) -> str:
        match node:
            case Node("thread", "uint", ("threadIdx", "x"), ()):
                return "G.Thread{}"
            case Node("thread", "uint", ("blockIdx", "x"), ()):
                return "G.Block{}"
            case Node("thread", "uint", ("blockDim", "x"), ()):
                return "G.Dim{}"
            case Node("binary", "int" | "uint", "+" | "*" as op, (left, right)):
                tag = "Add" if op == "+" else "Mul"
                return f"G.{tag}{{{index(left)}, {index(right)}}}"
            case Node("var", "int" | "uint", name, ()) if name in locals_:
                return f"G.Local{{{locals_[name]}n}}"
            case Node("int", "int" | "uint", value, ()) if 0 <= value <= 2**31 - 1:
                return f"G.Number{{{value}n}}"
            case Node("convert", "int" | "uint", None, (inner,)) if inner.type in ("int", "uint"):
                return f"G.Cast{{{index(inner)}}}"
        raise Unsupported("unsupported integer expression in the verified kernel")

    def access(node: Node) -> tuple[int, str]:
        match node:
            case Node("index", "float", _, (Node("var", pointer, name, ()), at)) if name in params:
                slot = params[name]
                if pointer == kernel.params[slot].type:
                    return slot, index(at)
        raise Unsupported("a verified memory access must subscript a buffer parameter")

    def expression(node: Node) -> str:
        match node:
            case Node("index", "float"):
                slot, at = access(node)
                return f"H.Read{{{slot}n, {at}}}"
            case Node("binary", "float", "+" | "-" | "*" as op, (left, right)):
                tag = {"+": "Plus", "-": "Minus", "*": "Times"}[op]
                return f"H.{tag}{{{expression(left)}, {expression(right)}}}"
            case Node("unary", "float", "-", (inner,)):
                return f"H.Negative{{{expression(inner)}}}"
        raise Unsupported("the verified expression accepts buffer reads and float +, -, or *")

    match kernel.body.kids:
        case (statement,):
            tag, fields = "Direct", []
        case (Node("decl", "int" | "uint", (name, False), (initial,)), statement):
            init = index(initial)
            local = len(params)
            locals_[name] = local
            tag, fields = "Declare", [f"{local}n", init]
        case _:
            raise Unsupported("the verified kernel contains one store and an optional lane declaration")
    match statement:
        case Node("assign", _, "=", (dest, rhs)):
            slot, at = access(dest)
            if kernel.params[slot].type == "float*":
                fields.extend((f"{slot}n", at, expression(rhs)))
                return f"H.{tag}{{{', '.join(fields)}}}"
    raise Unsupported("the verified kernel must assign to a writable buffer")
