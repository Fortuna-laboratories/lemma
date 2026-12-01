"""Axis types: optional, and checked.

Annotations are ordinary Python types (`Tensor[B, In]`, `Index[Cls, B]`,
`Mul[C, H, W]`, `Any`, `Scalar`).  A static checker reads which axes a tensor
has; this module is the part the compiler does: it binds each axis name to a
size at the call, checks every size equation (`784 == 1 * 28 * 28`), and tags
tensors with their axis names so the typed `einsum[...]` / `rearrange[...]`
forms know what they are looking at.
"""
from __future__ import annotations

import ast
import functools
import inspect
import textwrap
import typing
from typing import Any, TypeVar, TypeVarTuple

from .tensor import Tensor, contract, regroup


class Mul[*Axes]:
    """`Mul[H, W]`: the single axis you get by merging H and W (row-major)."""


class Index[N, *Axes]:
    """`Index[Cls, B]`: natural numbers in [0, Cls) with shape [B]."""


Scalar = Tensor[()]


class ShapeError(TypeError):
    pass


def _is_unpack(a) -> bool:
    return typing.get_origin(a) is typing.Unpack or getattr(a, "__typing_is_unpacked_typevartuple__", False)


def _unpacked(a) -> TypeVarTuple:
    args = typing.get_args(a)
    return args[0] if args else a


def _name(a) -> str:
    if a is Any:
        return "Any"
    if isinstance(a, (TypeVar, TypeVarTuple)):
        return a.__name__
    if isinstance(a, tuple):
        return f"{a[0].__name__}[{a[1]}]"
    if typing.get_origin(a) is Mul:
        return "Mul[" + ", ".join(_name(x) for x in typing.get_args(a)) + "]"
    return repr(a)


class Scope:
    """The axis sizes known inside one call."""

    def __init__(self, sizes=None):
        self.sizes: dict[Any, int] = dict(sizes or {})
        self.packs: dict[TypeVarTuple, tuple[int, ...]] = {}
        self.pending: list[tuple[Any, int, str]] = []
        self.ranges: list[tuple[Any, Tensor, str]] = []

    # -- one axis -----------------------------------------------------------
    def size(self, a) -> int | None:
        if isinstance(a, TypeVar):
            return self.sizes.get(a)
        if typing.get_origin(a) is Mul:
            n = 1
            for x in typing.get_args(a):
                s = self.size(x)
                if s is None:
                    return None
                n *= s
            return n
        return None

    def axis(self, a, n: int, where: str, final: bool = False) -> None:
        if a is Any:
            return
        if isinstance(a, TypeVar):
            if self.sizes.setdefault(a, n) != n:
                raise ShapeError(f"{where}: axis {a.__name__} is {self.sizes[a]} elsewhere, but {n} here")
            return
        if typing.get_origin(a) is Mul:
            parts = typing.get_args(a)
            known = [self.size(x) for x in parts]
            missing = [x for x, s in zip(parts, known) if s is None]
            prod = 1
            for s in known:
                prod *= s or 1
            eq = " * ".join(str(s) if s is not None else _name(x) for x, s in zip(parts, known))
            if not missing:
                if prod != n:
                    raise ShapeError(f"{where}: {_name(a)} = {eq} = {prod}, but the axis has size {n}")
            elif len(missing) == 1:
                if n % prod:
                    raise ShapeError(f"{where}: {_name(a)} = {eq} cannot equal {n}")
                self.axis(missing[0], n // prod, where)
            elif not final:
                self.pending.append((a, n, where))   # retry once the other arguments are bound
            return
        raise ShapeError(f"{where}: {a!r} is not an axis")

    # -- one value ----------------------------------------------------------
    def shape(self, anns: tuple, shape: tuple[int, ...], where: str) -> tuple:
        """Unify annotated axes with a shape; returns one label per axis."""
        stars = [k for k, a in enumerate(anns) if _is_unpack(a)]
        if len(stars) > 1:
            raise ShapeError(f"{where}: more than one variadic axis group")
        if not stars:
            if len(anns) != len(shape):
                raise ShapeError(f"{where}: expected {len(anns)} axes, got shape {list(shape)}")
            for a, n in zip(anns, shape):
                self.axis(a, n, where)
            return tuple(None if a is Any else a for a in anns)
        k = stars[0]
        pack = _unpacked(anns[k])
        nfix = len(anns) - 1
        if len(shape) < nfix:
            raise ShapeError(f"{where}: expected at least {nfix} axes, got shape {list(shape)}")
        mid = tuple(shape[k:len(shape) - (nfix - k)])
        if self.packs.setdefault(pack, mid) != mid:
            raise ShapeError(f"{where}: *{pack.__name__} is {list(self.packs[pack])} elsewhere, but {list(mid)} here")
        labels = []
        for a, n in zip(anns[:k], shape[:k]):
            self.axis(a, n, where)
            labels.append(None if a is Any else a)
        labels += [(pack, j) for j in range(len(mid))]
        tail = anns[k + 1:]
        for a, n in zip(tail, shape[len(shape) - len(tail):]):
            self.axis(a, n, where)
            labels.append(None if a is Any else a)
        return tuple(labels)

    def bind(self, ann, value, where: str):
        """Check `value` against its annotation; returns it tagged with axis names."""
        origin = typing.get_origin(ann)
        if ann is Tensor or origin is Tensor:
            if not isinstance(value, Tensor):
                raise ShapeError(f"{where}: expected a tensor, got {type(value).__name__}")
            if ann is Tensor:
                return value
            if value.kind != "real":
                raise ShapeError(f"{where}: expected a real tensor, got an index tensor")
            return value._with_axes(self.shape(typing.get_args(ann), value.shape, where))
        if origin is Index:
            if not isinstance(value, Tensor) or value.kind != "index":
                raise ShapeError(f"{where}: expected an index tensor")
            n, *axes = typing.get_args(ann)
            labels = self.shape(tuple(axes), value.shape, where)
            self.ranges.append((n, value, where))
            return value._with_axes(labels)
        if isinstance(origin, type) and hasattr(origin, "__type_params__") and hasattr(value, "_axis_sizes"):
            if not isinstance(value, origin):
                raise ShapeError(f"{where}: expected {origin.__name__}, got {type(value).__name__}")
            have = value._axis_sizes()
            for param, arg in zip(origin.__type_params__, typing.get_args(ann)):
                if param in have:
                    self.axis(arg, have[param], f"{where}.{param.__name__}")
            return value
        return value

    def finish(self) -> None:
        pending, self.pending = self.pending, []
        for a, n, where in pending:
            self.axis(a, n, where, final=True)
        for n, value, where in self.ranges:
            bound = self.size(n)
            if bound is not None and value._v.data.size and int(value._v.data.max()) >= bound:
                raise ShapeError(f"{where}: values must be below {_name(n)} = {bound}")


# -- class-level annotations ------------------------------------------------


@functools.cache
def attr_annotations(cls) -> dict[str, Any]:
    """`self.x: T = ...` annotations in __init__.  Python never evaluates
    these, so read them from the source."""
    init = cls.__dict__.get("__init__")
    if init is None:
        return {}
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    except (OSError, TypeError, SyntaxError):
        return {}
    ns = dict(vars(inspect.getmodule(cls) or typing))
    ns.update({p.__name__: p for p in getattr(cls, "__type_params__", ())})
    out = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name) and node.target.value.id == "self"):
            try:
                out[node.target.attr] = eval(compile(ast.Expression(node.annotation), "<annotation>", "eval"), ns)
            except Exception:
                pass
    return out


def instance_sizes(obj) -> dict[Any, int]:
    """Sizes of a module's class-level axes, read off its annotated attributes."""
    scope = Scope()
    for name, ann in attr_annotations(type(obj)).items():
        if hasattr(obj, name):
            scope.bind(ann, getattr(obj, name), f"{type(obj).__name__}.{name}")
    scope.finish()
    return scope.sizes


def attr_labels(obj, name: str, value):
    """The axis names an annotated attribute carries, or None."""
    ann = attr_annotations(type(obj)).get(name)
    if ann is None or typing.get_origin(ann) is not Tensor or not isinstance(value, Tensor):
        return None
    try:
        return Scope().shape(typing.get_args(ann), value.shape, f"{type(obj).__name__}.{name}")
    except ShapeError:
        raise


# -- functions ----------------------------------------------------------------


def checked(fn, self_sizes=None, *, implementation=None):
    """Wrap `fn` so that its annotations are checked and its tensor arguments
    arrive tagged with their axis names.  Unannotated functions are untouched."""
    call = fn if implementation is None else implementation
    try:
        sig = inspect.signature(fn, eval_str=True)
    except Exception:
        return call
    anns = {n: p.annotation for n, p in sig.parameters.items() if p.annotation is not inspect.Parameter.empty}
    ret = sig.return_annotation
    if not anns and ret is inspect.Signature.empty:
        return call

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        scope = Scope(self_sizes(args[0]) if self_sizes and args else None)
        where = fn.__qualname__
        for n, ann in anns.items():
            if n in bound.arguments:
                bound.arguments[n] = scope.bind(ann, bound.arguments[n], f"{where}({n})")
        scope.finish()
        out = call(*bound.args, **bound.kwargs)
        if ret is not inspect.Signature.empty and isinstance(out, Tensor):
            scope.bind(ret, out, f"{where} -> return")
            scope.finish()
            out = out._with_axes(None)   # axis names are local to the callee
        return out

    wrapper.__wrapped__ = fn
    return wrapper


# -- einops, with types -------------------------------------------------------


def _parse_side(s: str) -> list[list[str]]:
    out, group = [], None
    for tok in s.replace("(", " ( ").replace(")", " ) ").split():
        if tok == "(":
            group = []
        elif tok == ")":
            out.append(group)
            group = None
        elif group is not None:
            group.append(tok)
        else:
            out.append([tok])
    return out


def _labels(t: Tensor, what: str) -> tuple:
    if t.axes is None or any(a is None for a in t.axes):
        raise ShapeError(f"typed {what} needs inputs whose axes are all named: annotate the function signature")
    return t.axes


def _expand(spec: tuple, inputs: list[Tensor]) -> list:
    out = []
    for a in spec:
        if _is_unpack(a):
            pack = _unpacked(a)
            found = sorted({l for t in inputs for l in t.axes if isinstance(l, tuple) and l[0] is pack},
                           key=lambda l: l[1])
            out.extend(found)
        else:
            out.append(a)
    return out


class _Einsum:
    """`einsum('b t d, b s d -> b t s', q, k)` or, with named axes, `einsum[B, T, S](q, k)`."""

    def __call__(self, pattern: str, *inputs: Tensor) -> Tensor:
        lhs, rhs = pattern.split("->")
        ins = [side.split() for side in lhs.split(",")]
        if len(ins) != len(inputs):
            raise ValueError(f"einsum: pattern names {len(ins)} inputs, got {len(inputs)}")
        return contract(list(inputs), ins, rhs.split())

    def __getitem__(self, spec):
        spec = spec if isinstance(spec, tuple) else (spec,)

        def typed(*inputs: Tensor) -> Tensor:
            labs = [list(_labels(t, "einsum")) for t in inputs]
            out = _expand(spec, list(inputs))
            return contract(list(inputs), labs, out, axes=tuple(out))

        return typed


class _Rearrange:
    """`rearrange(x, 'b h w c -> b (h w) c')` or `rearrange[B, Mul[H, W], C](x)`."""

    def __call__(self, x: Tensor, pattern: str) -> Tensor:
        lhs, rhs = pattern.split("->")
        src = [g[0] for g in _parse_side(lhs)]
        if len(src) != x.ndim or any(len(g) != 1 for g in _parse_side(lhs)):
            raise ValueError("rearrange: the left side must name each axis once (splitting is not supported yet)")
        try:
            groups = [[src.index(n) for n in g] for g in _parse_side(rhs)]
        except ValueError as e:
            raise ValueError(f"rearrange: {e}") from None
        return regroup(x, groups)

    def __getitem__(self, spec):
        spec = spec if isinstance(spec, tuple) else (spec,)

        def typed(x: Tensor) -> Tensor:
            labs = list(_labels(x, "rearrange"))
            out = _expand(spec, [x])
            groups = []
            for a in out:
                if a in labs:
                    groups.append([labs.index(a)])
                elif typing.get_origin(a) is Mul:
                    parts = typing.get_args(a)
                    missing = [p for p in parts if p not in labs]
                    if missing:
                        raise ShapeError(f"rearrange: {_name(a)} merges {_name(missing[0])}, which is not an axis of the input")
                    groups.append([labs.index(p) for p in parts])
                else:
                    raise ShapeError(f"rearrange: {_name(a)} is not an axis of the input")
            used = sorted(d for g in groups for d in g)
            if used != list(range(x.ndim)):
                lost = [_name(l) for d, l in enumerate(labs) if d not in used]
                raise ShapeError(f"rearrange never drops or repeats an axis (check {', '.join(lost) or 'the output'})")
            return regroup(x, groups, axes=tuple(out))

        return typed


einsum = _Einsum()
rearrange = _Rearrange()
