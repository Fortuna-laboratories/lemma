"""Read scoped sequence expressions and nonrecursive calls for the lowering claim.

Each value has a lexical address and a specialization type. Counter bounds
are affine forms in lexical binders. Only the types are substituted at a
call site. The executable claim retains a call to a closed function body.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

from . import control, prove
from .lower_claim import TensorExpr, _bool, _exp, _fail, _int, _size, _SourceReader
from .tensor import Tensor


@dataclass(frozen=True)
class Aff:
    c: int
    vs: tuple[int, ...] = ()

    def __add__(self, other):
        return Aff(self.c + other.c, tuple(sorted(self.vs + other.vs)))

    def sub(self, other):
        vs = list(self.vs)
        for v in other.vs:
            if v not in vs:
                _fail("range length is not a natural affine bound")
            vs.remove(v)
        return Aff(self.c - other.c, tuple(vs))

    def put(self, var, value):
        out = Aff(self.c)
        for v in self.vs:
            out += value if v == var else Aff(0, (v,))
        return out


@dataclass(frozen=True)
class Type:
    kind: str
    data: object = None

    def put(self, var, value):
        def sub(x):
            if isinstance(x, Aff):
                return x.put(var, value)
            if isinstance(x, Type):
                return x.put(var, value)
            if isinstance(x, tuple):
                return tuple(map(sub, x))
            return x

        return Type(self.kind, sub(self.data))

    def reusable(self):
        if self.kind == "tuple":
            return all(item.reusable() for item in self.data)
        if self.kind == "seq":
            return self.data[3] not in ("zip", "map") and self.data[2].reusable()
        return True


@dataclass(frozen=True)
class Code:
    op: str
    args: tuple = ()
    data: object = None


@dataclass(frozen=True)
class Value:
    t: Type
    e: Code


NONE = Code("none")
EMPTY = Code("emptytuple")
ZERO = Aff(0)
ONE = Aff(1)


def pack(es):
    tail = EMPTY
    for e in reversed(tuple(es)):
        tail = Code("pack", (e, tail))
    return tail


def nat_size(d, sid, literals):
    return f"Lw.SLit{{{d}n}}" if d in literals else _size(d, sid)


def _dims(ds, sid, literals):
    tail = "Lw.DNil{}"
    for d in reversed(ds):
        if type(d) is int:
            tail = f"Lw.DFixed{{{nat_size(d, sid, literals)}, {tail}}}"
        else:
            right, axis = d
            tail = f"Lw.DAxis{{{_bool(right)}, {axis}n, {tail}}}"
    return tail


def prim(e, cid, sid, literals):
    if e.op == "tensor":
        dims, term = e.data
        return f"Lw.TensorOp{{{_dims(dims, sid, literals)}, {_exp(term, cid, sid)}}}"
    if e.op == "reduce":
        return f"Lw.Reduce{{{_bool(e.data[0])}, {_bool(e.data[1])}}}"
    name = "FromEnd" if e.op == "fromend" else e.op.capitalize()
    return f"Lw.{name}{{{'' if e.data is None else str(e.data) + 'n'}}}"


@dataclass
class Structured:
    functions: list
    args: Code
    length: int
    row_shape: tuple
    input_ids: dict
    sizes: set
    constants: set
    literals: set
    spans: set
    reversed_max: bool
    index_ops: set

    def emit(self, cid, sid):
        """Name syntax nodes so certificates can refer to an actual subexpression."""
        out, nodes = [], {}

        def emit(e, owner):
            key = (owner, e)
            if key in nodes:
                return nodes[key]
            args = [emit(a, owner) + "()" for a in e.args]
            match e.op:
                case "none":
                    rhs = "Lw.NoneVal{}"
                case "emptytuple":
                    rhs = "Lw.EmptyTuple{}"
                case "emptyseq":
                    rhs = "Lw.EmptySeq{}"
                case "int":
                    rhs = f"Lw.IntVal{{{nat_size(e.data, sid, self.literals)}}}"
                case "slot":
                    rhs = f"Lw.IntVal{{Lw.SLit{{{e.data}n}}}}"
                case "real":
                    rhs = f"Lw.RealVal{{{cid[e.data]}n}}"
                case "input":
                    rhs = f"Lw.InputVal{{{e.data[0]}n, {_dims(e.data[1], sid, self.literals)}}}"
                case "var":
                    rhs = f"Lw.Var{{{e.data}n}}"
                case "call":
                    rhs = f"Lw.SCall{{{owner - e.data - 1}n, {args[0]}}}"
                case "let" | "map" | "appendfold" | "carryfold":
                    tag = {"let": "Let", "map": "Map", "appendfold": "AppendFold", "carryfold": "CarryFold"}[e.op]
                    rhs = f"Lw.{tag}{{{', '.join(args)}}}"
                case _:
                    rhs = f"Lw.Apply{{{prim(e, cid, sid, self.literals)}, {', '.join(args)}}}"
            name = nodes[key] = f"code_{len(nodes)}"
            out.extend((f"def {name}() -> Lw.Code:", "  " + rhs, ""))
            return name

        out += ["def fns_0() -> Lw.Fns:", "  Lw.FEnd{}", ""]
        for i, body in enumerate(self.functions):
            name = emit(body, i)
            out += [f"def fns_{i + 1}() -> Lw.Fns:", f"  Lw.FDef{{{name}(), fns_{i}()}}", ""]
        args = emit(self.args, -1)
        out += ["def source() -> Lw.SProg:", f"  Lw.Structured{{fns_{len(self.functions)}(), {args}()}}", ""]
        return out, nodes


class Reader:
    constant = _SourceReader.constant
    input = _SourceReader.input

    def __init__(self, program, bound, cells):
        self.program, self.bound, self.cells = program, bound, cells
        self.inputs, self.sizes, self.constants = {}, {1}, set()
        self.bounds, self.functions, self.visiting, self.visited = {}, [], set(), set()
        self.specialized = {}
        self.calls = {}
        self.iterators, self.consumed = {}, set()
        self.next_var = 0
        self.literals = {0, 1, 2, 3}
        self.spans = set()
        self.reversed_max = False
        self.index_ops = set()

    def literal(self, v):
        if type(v) is int:
            if not -prove.MAX_LITERAL < v < prove.MAX_LITERAL:
                _fail("integer outside the specialization range")
            self.sizes.add(abs(v))
            return Value(Type("int", Aff(v)), Code("int", data=v) if v >= 0 else NONE)
        if type(v) not in (float, bool, type(None)):
            _fail("unsupported literal")
        return Value(Type(type(v).__name__, v), NONE)

    def external(self, v):
        if isinstance(v, Tensor):
            t = self.input(v)
            return Value(Type("ten", tuple(map(Aff, t.shape))), Code("input", data=(t.data, t.shape)))
        if type(v) in (float, int, bool, type(None)):
            return self.literal(v)
        if type(v) is tuple:
            parts = [self.external(item) for item in v]
            return Value(Type("tuple", tuple(item.t for item in parts)), pack(item.e for item in parts))
        # Module parameters have no data value. The frontend captures every
        # tensor member by name and removes the module from helper signatures.
        return Value(Type("module"), NONE)

    def fits(self, a, b):
        # Minimize b-a over the integer interval of each binder, inside out.
        if not a.vs and not b.vs:
            self.span(a.c, b.c - a.c, b.c)
        c = b.c - a.c
        ks = {v: b.vs.count(v) - a.vs.count(v) for v in set(b.vs + a.vs)}
        for v, n in reversed(self.bounds.items()):
            k = ks.pop(v, 0)
            if k < 0:
                c += k * (n.c - 1)
                for w in n.vs:
                    ks[w] = ks.get(w, 0) + k
        return not any(ks.values()) and c >= 0

    def binder(self, n):
        v = self.next_var
        self.next_var += 1
        self.bounds[v] = n
        return v

    def nat(self, x):
        if x.t.kind != "int":
            _fail("expected an integer")
        return x.t.data

    def plain(self, x):
        if x.t.kind == "int" and not x.t.data.vs:
            return x.t.data.c
        if x.t.kind in ("float", "NoneType", "bool"):
            return x.t.data
        _fail("expected a static scalar")

    def span(self, a, b, total):
        if a > 0 and b > 0 and a + b == total:
            self.sizes.update((a, b, total))
            self.spans.add((*sorted((a, b)), total))

    def arithmetic(self, op, a, b):
        if a.t.kind == b.t.kind == "int" and op in ("add", "sub"):
            x, y = self.nat(a), self.nat(b)
            z = x + y if op == "add" else x.sub(y)
            if not z.vs:
                if not x.vs and not y.vs:
                    if op == "add":
                        self.span(x.c, y.c, z.c)
                    else:
                        self.span(y.c, z.c, x.c)
                return self.literal(z.c)
            self.literals.update(c for v in set(z.vs) if (c := z.vs.count(v)) <= prove.SMALL)
            if x.c < 0 or y.c < 0 or z.c < 0:
                _fail("negative affine offset")
            if y == ZERO:
                return a
            return Value(Type("int", z), Code("plus" if op == "add" else "minus", (a.e, b.e)))
        x, y = self.plain(a), self.plain(b)
        if type(x) not in (int, float) or type(y) not in (int, float):
            _fail("expected plain numbers")
        return self.literal(
            {
                "add": operator.add,
                "sub": operator.sub,
                "mul": operator.mul,
                "div": operator.truediv,
                "pow": operator.pow,
                "floordiv": operator.floordiv,
                "mod": operator.mod,
            }[op](x, y)
        )

    def as_tensor(self, x):
        if x.t.kind == "ten":
            return x
        c = self.constant(self.plain(x))
        return Value(Type("ten", ()), Code("real", data=c.data))

    def tensor_op(self, op, shape, a, b=None, data=None):
        dims = []
        args = [a] if b is None else [a, b]
        operands = []
        for i, x in enumerate(args):
            if x.t.kind == "ten":
                e = TensorExpr("get", (), data=i)
                if op in ("add", "sub", "mul", "div", "max") and x.t.data != shape:
                    mask = tuple(d != ONE for d in x.t.data)
                    e = TensorExpr("broadcast", (), (e,), (len(shape) - len(mask), mask))
                operands.append(e)
        for d in shape:
            if not d.vs:
                self.sizes.add(d.c)
                dims.append(d.c)
            else:
                i, j = next(
                    (i, j)
                    for i, x in enumerate(args)
                    if x.t.kind == "ten"
                    for j, v in enumerate(x.t.data)
                    if v == d
                )
                dims.append((bool(i), j))
        term = TensorExpr(op, (), tuple(operands), data)
        return Value(Type("ten", shape), Code("tensor", (a.e, NONE if b is None else b.e), (tuple(dims), term)))

    def sequence(self, x):
        if x.t.kind == "seq":
            self.consume(x)
            return x
        if x.t.kind == "ten" and x.t.data:
            n = self.axis(x, 0)
            rng = self.range(self.literal(0), n)
            # Map target is a fresh lexical binding. Lift the outer value under it.
            v = self.binder(self.nat(n))
            index = Value(Type("int", Aff(0, (v,))), Code("var", data=0))
            row = self.index(Value(x.t, _lift(x.e)), index)
            del self.bounds[v]
            return Value(Type("seq", (self.nat(n), v, row.t, "rows")), Code("map", (rng.e, row.e)))
        _fail("expected an iterable")

    def consume(self, x):
        if x.t.data[3] in ("map", "zip"):
            var = x.t.data[1]
            scopes = self.iterators[var]
            if var in self.consumed or any(self.bounds[k] != ONE for k in self.bounds.keys() - scopes):
                _fail("a Python iterator can be consumed only once")
            self.consumed.add(var)

    def axis(self, x, i):
        n = x.t.data[i]
        return Value(Type("int", n), Code("axis", (x.e, NONE), i)) if n.vs else self.literal(n.c)

    def range(self, a, b):
        start, stop = self.nat(a), self.nat(b)
        if not self.fits(ZERO, start) or not self.fits(start, stop):
            _fail("range bounds are not ordered")
        count = self.arithmetic("sub", b, a)
        v = self.binder(self.nat(count))
        del self.bounds[v]
        return Value(
            Type("seq", (self.nat(count), v, Type("int", start + Aff(0, (v,))), "range")),
            Code("range", (a.e, count.e)),
        )

    def index(self, x, key):
        if x.t.kind == "tuple":
            i = _int(self.plain(key))
            if not -len(x.t.data) <= i < len(x.t.data):
                _fail("tuple index out of bounds")
            j = i % len(x.t.data)
            return Value(x.t.data[j], Code("nth", (x.e, Code("slot", data=j))))
        if x.t.kind == "seq":
            n, v, t, kind = x.t.data
            if kind in ("map", "zip"):
                _fail("index into a Python iterator")
            length = Value(Type("int", n), Code("len", (x.e, NONE)))
            if key.t.kind == "slice":
                lo, hi, step = key.t.data
                if step.t.kind != "NoneType":
                    _fail("sequence slice with a step")
                lo = self.literal(0) if lo.t.kind == "NoneType" else lo
                hi = length if hi.t.kind == "NoneType" else hi
                a, b = self.nat(lo), self.nat(hi)
                if a.vs or a.c < 0 or not self.fits(a, b) or not self.fits(b, n):
                    _fail("clipped sequence slice")
                count = self.arithmetic("sub", hi, lo)
                return Value(
                    Type("seq", (self.nat(count), v, t.put(v, Aff(0, (v,)) + a), kind)),
                    Code("slice", (x.e, pack([lo.e, count.e]))),
                )
            k = self.nat(key)
            neg = not k.vs and k.c < 0
            pos = n + k if neg else k
            if neg and not n.vs:
                self.span(-k.c, pos.c, n.c)
            if not self.fits(ZERO, pos) or not self.fits(pos + ONE, n):
                _fail("sequence index out of bounds")
            return Value(
                t.put(v, pos), Code("fromend" if neg else "nth", (x.e, self.literal(-k.c).e if neg else key.e))
            )
        if x.t.kind != "ten":
            _fail("index into a non-tensor")
        keys = key.t.data if key.t.kind == "keys" else (key,)
        if len(keys) > len(x.t.data):
            _fail("too many tensor indices")
        axis = 0
        for k in keys:
            sh = x.t.data
            d = sh[axis]
            if k.t.kind == "slice":
                lo, hi, step = k.t.data
                if all(q.t.kind == "NoneType" for q in (lo, hi, step)):
                    axis += 1
                    continue
                if hi.t.kind == "int" and self.nat(hi).vs:
                    end = self.nat(hi)
                    if (
                        lo.t.kind != "NoneType"
                        or step.t.kind != "NoneType"
                        or d.vs
                        or not self.fits(ZERO, end)
                        or not self.fits(end, d)
                    ):
                        _fail("invalid or clipped tensor prefix")
                    x = Value(Type("ten", (*sh[:axis], end, *sh[axis + 1 :])), Code("prefix", (x.e, hi.e), axis))
                else:
                    if d.vs:
                        _fail("static slice along a prefix")
                    a, b, st = map(self.plain, (lo, hi, step))
                    if (
                        st is not None
                        and _int(st) != 1
                        or any(v is not None and not -d.c <= _int(v) <= d.c for v in (a, b))
                    ):
                        _fail("clipped tensor slice")
                    l, r, _ = slice(a, b, st).indices(d.c)
                    if r <= l:
                        _fail("empty tensor slice")
                    self.sizes.add(l)
                    x = self.tensor_op("slice", (*sh[:axis], Aff(r - l), *sh[axis + 1 :]), x, data=(axis, l))
                axis += 1
            else:
                pos = self.nat(k)
                if not pos.vs and pos.c < 0:
                    k = self.arithmetic("sub", self.axis(x, axis), self.literal(-pos.c))
                    pos = self.nat(k)
                if not self.fits(ZERO, pos) or not self.fits(pos + ONE, d):
                    _fail("tensor index out of bounds")
                x = self.tensor_op("idx", sh[:axis] + sh[axis + 1 :], x, k, (axis, ("counter", 0)))
        return x

    def tensors(self, op, vs, kw):
        x = vs[0]
        if op == "flatten" and x.t.kind == "ten" and not any(d.vs for d in x.t.data):
            names = ("start_dim", "end_dim")
            kw = kw or ()
            keys = names[: len(vs) - 1 - len(kw)] + kw
            if len(keys) != len(vs) - 1 or len(set(keys)) != len(keys) or set(keys) - set(names):
                _fail("invalid flatten arguments")
            opts = dict(zip(keys, (_int(self.plain(v)) for v in vs[1:]), strict=True))
            first, last = opts.get("start_dim", 0), opts.get("end_dim", -1)
            rank = len(x.t.data)
            if not (-rank <= first < rank and -rank <= last < rank and first % rank <= last % rank):
                _fail("invalid flatten axes")
            first, last = first % rank, last % rank
            group = tuple(d.c for d in x.t.data[first : last + 1])
            axes = [(i, 0, 0) for i in range(first)]
            seen = False
            for i, size in enumerate(group):
                stride = math.prod(group[i + 1 :])
                div = stride if size > 1 and stride > 1 else 0
                mod = size if size > 1 and seen else 0
                self.sizes.update((div, mod))
                if div:
                    self.index_ops.add("div")
                if mod:
                    self.index_ops.add("mod")
                axes.append((first if size > 1 else None, div, mod))
                seen |= size > 1
            axes.extend((i - last + first, 0, 0) for i in range(last + 1, rank))
            shape = x.t.data[:first] + (Aff(math.prod(group)),) + x.t.data[last + 1 :]
            return self.tensor_op("view", shape, x, data=tuple(axes))
        if op == "matmul" and len(vs) == 2 and kw is None:
            a, b = vs
            if any(v.t.kind != "ten" or len(v.t.data) not in (1, 2) or any(d.vs for d in v.t.data) for v in vs):
                _fail("matmul requires whole vectors or matrices")
            depth = a.t.data[-1]
            if depth != b.t.data[0]:
                _fail("incompatible contraction axes")
            shape = a.t.data[:-1] + b.t.data[1:]
            k = len(shape)
            left = ([0] if len(a.t.data) == 2 else []) + [k]
            right = [k] + ([k - 1] if len(b.t.data) == 2 else [])
            cols = [
                self.tensor_op("view", (*shape, depth), v, data=tuple((axis, 0, 0) for axis in coords))
                for v, coords in ((a, left), (b, right))
            ]
            product = self.tensor_op("mul", (*shape, depth), *cols)
            return self.tensor_op("sum", shape, product, data=(k, depth.c, False))
        if op in ("select", "narrow") and x.t.kind == "ten" and not any(d.vs for d in x.t.data):
            names = ("dim", "index") if op == "select" else ("dim", "start", "length")
            kw = kw or ()
            keys = names[: len(vs) - 1 - len(kw)] + kw
            if len(keys) != len(names) or set(keys) != set(names):
                _fail("invalid arguments to tensor indexing")
            opts = dict(zip(keys, (_int(self.plain(v)) for v in vs[1:]), strict=True))
            dim = opts["dim"]
            if not -len(x.t.data) <= dim < len(x.t.data):
                _fail("invalid tensor axis")
            axis = dim % len(x.t.data)
            size = x.t.data[axis].c
            if op == "select":
                index = opts["index"]
                if not -size <= index < size:
                    _fail("tensor index out of bounds")
                return self.tensor_op(
                    "idx",
                    x.t.data[:axis] + x.t.data[axis + 1 :],
                    x,
                    self.literal(index % size),
                    (axis, ("counter", 0)),
                )
            start, length = opts["start"], opts["length"]
            start += size if start < 0 else 0
            if min(start, length) < 0 or start + length > size or not length:
                _fail("invalid narrow range")
            self.sizes.add(start)
            return self.tensor_op(
                "slice", x.t.data[:axis] + (Aff(length),) + x.t.data[axis + 1 :], x, data=(axis, start)
            )
        if op in ("sum", "mean"):
            kw = () if kw is None else kw
            if not isinstance(kw, tuple) or len(kw) >= len(vs) or x.t.kind != "ten":
                _fail("invalid reduction")
            names = ("dim", "keepdim")[: len(vs) - 1 - len(kw)] + kw
            if len(set(names)) != len(vs) - 1 or set(names) - {"dim", "keepdim"}:
                _fail("invalid reduction arguments")
            opts = dict(zip(names, map(self.plain, vs[1:]), strict=True))
            dim, keep = opts.get("dim"), opts.get("keepdim", False)
            sh = x.t.data
            if type(keep) is not bool:
                _fail("keepdim must be boolean")
            if dim is None:
                if any(d.vs for d in sh):
                    _fail("reduction along a prefix")
                dims = tuple(d.c for d in sh)
                total = self.tensor_op("sumall", (ONE,) * len(sh) if keep else (), x, data=dims)
                count = math.prod(dims)
            else:
                if not -len(sh) <= _int(dim) < len(sh):
                    _fail("invalid reduction axis")
                axis = dim % len(sh)
                if sh[axis].vs:
                    _fail("reduction along a prefix")
                count = sh[axis].c
                total = self.tensor_op(
                    "sum", sh[:axis] + ((ONE,) if keep else ()) + sh[axis + 1 :], x, data=(axis, count, keep)
                )
            return total if op == "sum" else self.tensors("div", [total, self.literal(count)], None)
        if kw not in (None, ()):
            _fail("unexpected keyword arguments")
        if op in ("pos", "neg", "exp", "sqrt", "relu", "step", "log") and len(vs) == 1 and x.t.kind == "ten":
            if op == "pos":
                return x
            return self.tensor_op("neg" if op == "neg" else "fn", x.t.data, x, data=prove.FN_CODE.get(op))
        if len(vs) in {"linear": (2,), "affine": (3,), "functional_linear": (2, 3)}.get(op, ()):
            w = vs[1]
            if (
                x.t.kind != "ten"
                or w.t.kind != "ten"
                or len(w.t.data) != 2
                or not x.t.data
                or any(d.vs for d in w.t.data)
                or x.t.data[-1] != w.t.data[1]
            ):
                _fail("invalid linear operand or reduction along a prefix")
            value = self.tensor_op("linear", x.t.data[:-1] + w.t.data[:1], x, w, w.t.data[1].c)
            if len(vs) == 2 or op == "functional_linear" and vs[2].t.kind == "NoneType":
                return value
            if vs[2].t != Type("ten", w.t.data[:1]):
                _fail("invalid linear bias")
            return self.tensors("add", [value, vs[2]], None)
        if op in ("add", "mul", "sub", "div", "maximum") and len(vs) == 2:
            if op == "maximum" and any(v.t.kind != "ten" for v in vs):
                _fail("maximum expects tensors")
            emptyable = next((i for i, v in enumerate(vs) if v.t.kind == "sum0"), None)
            if emptyable is not None:
                # Python sum([]) is the integer zero. Its tensor consumer
                # must have the same shape even on the empty iteration.
                other = vs[1 - emptyable]
                if other.t.kind != "ten":
                    _fail("possibly empty sum requires a tensor operand")
                vs = [Value(Type("ten", v.t.data), v.e) if v.t.kind == "sum0" else v for v in vs]
            a, b = map(self.as_tensor, vs)
            n = max(len(a.t.data), len(b.t.data))
            dims = []
            for l, r in zip((ONE,) * (n - len(a.t.data)) + a.t.data, (ONE,) * (n - len(b.t.data)) + b.t.data):
                if l != r and ONE not in (l, r):
                    _fail("incompatible broadcast or prefix lengths")
                dims.append(r if l == ONE else l)
            if emptyable is not None and tuple(dims) != other.t.data:
                _fail("empty sum would change the row shape")
            return self.tensor_op("max" if op == "maximum" else op, tuple(dims), a, b)
        _fail(f"unsupported tensor operation {op}")

    def reduce(self, seq, seed=None, maximum=False, swapped=False):
        if seq.t.kind != "seq":
            _fail("expected a sequence of tensors")
        if seed is None:
            self.consume(seq)
        n, _, row, _ = seq.t.data
        if row.kind != "ten" or any(d.vs for d in row.data):
            _fail("reduction of a prefix or a non-tensor")
        result = row
        if seed is None:
            if not self.fits(ONE, n):
                result = Type("sum0", row.data)
            dims = tuple(d.c for d in row.data)
            seed = Value(row, Code("tensor", (NONE, NONE), (dims, TensorExpr("const", (), data=0.0))))
        if seed.t != row:
            _fail("reduction changes shape")
        self.reversed_max |= maximum and swapped
        return Value(result, Code("reduce", (seed.e, seq.e), (maximum, swapped)))

    def bind_target(self, target, value, env):
        if type(target) is str:
            env[target] = value
        elif isinstance(target, (tuple, list)) and value.t.kind == "tuple" and len(target) == len(value.t.data):
            for i, t in enumerate(target):
                self.bind_target(t, self.index(value, self.literal(i)), env)
        else:
            _fail("invalid tuple unpacking")

    def scoped(self, seq, target, body, env, append=False):
        seq = self.sequence(seq)
        n, var, row, _ = seq.t.data
        j = self.binder(n)
        inner = {k: Value(x.t, _lift(x.e)) for k, x in env.items()}
        self.bind_target(target, Value(row.put(var, Aff(0, (j,))), Code("var", data=0)), inner)
        out = body(inner)
        del self.bounds[j]
        if not append:
            self.iterators[j] = set(self.bounds)
        return Value(
            Type("seq", (n, j, out.t, "list" if append else "map")),
            Code("appendfold" if append else "map", (seq.e, out.e)),
        )

    def expr(self, e, env):
        if not isinstance(e, control.Expr) or not isinstance(e.args, (tuple, list)):
            _fail("invalid control expression")
        op, args, kw = e.op, e.args, e.arg
        if op == "local":
            if args or type(kw) is not str or kw not in env or env[kw].t.kind == "fresh":
                _fail("unbound local or read of an unfinished list")
            return env[kw]
        if op == "literal" and not args:
            if type(kw) is int and abs(kw) <= prove.SMALL:
                self.literals.add(abs(kw))
            return self.literal(kw)
        if op == "capture" and not args and kw in self.cells:
            return self.external(self.cells[kw])
        if op == "map" and len(args) == 2:
            return self.scoped(self.expr(args[0], env), kw, lambda inner: self.expr(args[1], inner), env)
        if op == "index" and len(args) == 2:
            x = self.expr(args[0], env)
            key = args[1]
            if key.op == "pack" and key.arg is None and x.t.kind == "ten":
                return self.index(x, Value(Type("keys", tuple(self.expr(k, env) for k in key.args)), NONE))
            return self.index(x, self.expr(key, env))
        vs = [self.expr(a, env) for a in args]
        if op == "call":
            return self.call(kw, vs)
        if op in ("sum", "mean", "select", "narrow", "flatten") or kw == () and op in prove.FN_CODE:
            return self.tensors(op, vs, kw)
        if kw is not None:
            _fail(f"invalid arguments to {op}")
        if op == "pack":
            return Value(Type("tuple", tuple(v.t for v in vs)), pack(v.e for v in vs))
        if op == "shape" and len(vs) == 1 and vs[0].t.kind == "ten":
            dims = [self.axis(vs[0], i) for i in range(len(vs[0].t.data))]
            return Value(Type("tuple", tuple(d.t for d in dims)), pack(d.e for d in dims))
        if op == "ndim" and len(vs) == 1 and vs[0].t.kind == "ten":
            return self.literal(len(vs[0].t.data))
        if op == "slice" and len(vs) == 3:
            return Value(Type("slice", tuple(vs)), NONE)
        if op in ("tuple", "list") and len(vs) == 1:
            x = vs[0]
            if x.t.kind == "seq":
                self.consume(x)
                return Value(Type("seq", (*x.t.data[:3], op)), x.e)
            if x.t.kind == "tuple":
                if op == "list" and not x.t.data:
                    return Value(Type("fresh"), Code("emptyseq"))
                return x
        if op == "range" and len(vs) in (1, 2):
            return self.range(*([self.literal(0), *vs] if len(vs) == 1 else vs))
        if op == "len" and len(vs) == 1:
            x = vs[0]
            if x.t.kind == "tuple":
                return self.literal(len(x.t.data))
            if x.t.kind == "seq" and x.t.data[3] not in ("zip", "map"):
                return Value(Type("int", x.t.data[0]), Code("len", (x.e, NONE)))
        if op == "zip_strict" and len(vs) >= 2 and self.plain(vs[-1]) is True:
            rows = vs[:-1]
            if any(x.t.kind != "seq" for x in rows) or any(x.t.data[0] != rows[0].t.data[0] for x in rows):
                _fail("strict zip of unequal sequences")
            for x in rows:
                self.consume(x)
            n = rows[0].t.data[0]
            v = self.binder(n)
            del self.bounds[v]
            self.iterators[v] = set(self.bounds)
            tys = tuple(x.t.data[2].put(x.t.data[1], Aff(0, (v,))) for x in rows)
            tail = Code("singleton", (rows[-1].e, NONE))
            for x in reversed(rows[:-1]):
                tail = Code("zip", (x.e, tail))
            return Value(Type("seq", (n, v, Type("tuple", tys), "zip")), tail)
        if op == "builtin_sum" and len(vs) == 1:
            return self.reduce(vs[0])
        if any(x.t.kind in ("ten", "sum0") for x in vs):
            return self.tensors(op.removeprefix("i") if op in ("iadd", "imul", "isub", "idiv") else op, vs, kw)
        if op in ("neg", "pos") and len(vs) == 1:
            x = self.plain(vs[0])
            if type(x) in (int, float):
                return self.literal(-x if op == "neg" else x)
        if op in ("add", "sub", "mul", "div", "pow", "floordiv", "mod") and len(vs) == 2:
            return self.arithmetic(op, *vs)
        _fail(f"unsupported structured operation {op}")

    def fold(self, s, env):
        if s.otherwise != () or type(s.target) is not str or not isinstance(s.body, (tuple, list)):
            _fail("unsupported fold")
        rows = self.sequence(self.expr(s.iterable, env))
        match s.body:
            case [control.Bind(str() as acc, control.Expr("maximum" | "add" as op, [a, b], None))] if acc in env:
                if {a, b} == {
                    control.Expr("local", arg=acc),
                    control.Expr("local", arg=s.target),
                } and acc != s.target:
                    return acc, self.reduce(rows, env[acc], op == "maximum", a.arg == s.target)
        if not all(isinstance(b, control.Bind) and type(b.target) is str for b in s.body):
            _fail("unsupported statements in an append fold")
        pushes = [b for b in s.body if b.value.op == "append"]
        if len(pushes) != 1:
            _fail("expected one append per iteration")
        (b,) = pushes
        name = b.target
        assigned = [t.target for t in s.body]
        if (
            env.get(name) is None
            or env[name].t.kind != "fresh"
            or assigned.count(name) != 1
            or b.value.arg is not None
            or len(b.value.args) != 2
            or b.value.args[0] != control.Expr("local", arg=name)
            or s.target in assigned
        ):
            _fail("append requires its own fresh list and independent iterations")
        # Freeze the appended value at the statement that produced it.
        mark = object()
        stmts = tuple(control.Bind(mark, b.value.args[1]) if t is b else t for t in s.body)
        carried = list(dict.fromkeys(t for t in assigned if t != name and t in env and env[t].t.kind == "ten"))
        if carried:
            n, var, row_type, _ = rows.t.data
            if self.bounds or n.vs or n.c <= 0 or any(any(d.vs for d in env[t].t.data) for t in carried):
                _fail("carried tensors require a fixed outer loop")
            # A carried tensor may use only its own previous value. Non-tensor
            # locals assigned in an iteration must be initialized there.
            dependencies = {t: {t} for t in carried}

            def reads(e):
                if e.op == "local":
                    return dependencies.get(e.arg, set())
                return set().union(*(reads(x) for x in e.args))

            for stmt in stmts:
                dependencies[stmt.target] = reads(stmt.value)
            if n.c > 1 and any(dependencies[t] - {t} for t in carried):
                _fail("one carried update depends on another")
            types = Type("tuple", tuple(env[t].t for t in carried))
            seed = pack(env[t].e for t in carried)
            j = self.binder(n)
            inner = {k: Value(x.t, _lift(_lift(x.e))) for k, x in env.items() if k not in assigned}
            self.bind_target(tuple(carried), Value(types, Code("var", data=0)), inner)
            self.bind_target(s.target, Value(row_type.put(var, Aff(0, (j,))), Code("var", data=1)), inner)
            after = self.block(stmts, inner, mark, tuple(carried))
            del self.bounds[j]
            if after.t.data[0] != types:
                _fail("a carried tensor changes shape or becomes a prefix")
            result = Type("tuple", (types, Type("seq", (n, j, after.t.data[1], "list"))))
            return (tuple(carried), name), Value(result, Code("carryfold", (rows.e, seed, after.e)))
        # The iterable has already been consumed at fold entry.
        rows = Value(Type("seq", (*rows.t.data[:3], "rows")), rows.e)
        entry = {k: x for k, x in env.items() if k not in assigned}
        return name, self.scoped(rows, s.target, lambda inner: self.block(stmts, inner, mark), entry, append=True)

    def block(self, stmts, env, output=None, carried=()):
        if not stmts:
            if carried:
                state = Type("tuple", tuple(env[t].t for t in carried))
                return Value(
                    Type("tuple", (state, env[output].t)), pack([pack(env[t].e for t in carried), env[output].e])
                )
            if output is not None:
                return env[output]
            return self.literal(None)
        s, *rest = stmts
        match s:
            case control.Return(e):
                result = self.expr(e, env)
                if result.t.kind == "seq" and result.t.data[3] == "map":
                    _fail("a generator escapes its comprehension")
                return result
            case control.Bind(target, e):
                value = self.expr(e, env)
                if value.t.kind == "seq" and value.t.data[3] == "map":
                    _fail("a generator escapes its comprehension")
                if value.t.kind == "fresh" and target in env:
                    _fail("reinitialization of a history")
            case control.Fold():
                target, value = self.fold(s, env)
                env = {k: x for k, x in env.items() if k != s.target and k not in [b.target for b in s.body]}
            case _:
                _fail("unsupported control statement")
        inner = {k: Value(x.t, _lift(x.e)) for k, x in env.items()}
        ref = Value(value.t, Code("var", data=0))
        if output is not None and target is output:
            inner[target] = ref
        else:
            self.bind_target(target, ref, inner)
        after = self.block(rest, inner, output, carried)
        return Value(after.t, Code("let", (value.e, after.e)))

    def call(self, i, vs):
        if type(i) is not int or not 0 <= i < len(self.program.functions) or i in self.visiting:
            _fail("invalid or recursive helper call")
        fn = self.program.functions[i]
        if (
            not isinstance(fn, control.Function)
            or not isinstance(fn.params, (tuple, list))
            or not isinstance(fn.body, (tuple, list))
            or len(vs) != len(fn.params)
            or any(type(p) is not str for p in fn.params)
            or len(set(fn.params)) != len(vs)
        ):
            _fail("invalid helper parameters")
        key = (i, tuple(x.t for x in vs), tuple(self.bounds.items()))
        args = pack(v.e for v in vs)
        if key in self.calls:
            ty, target = self.calls[key]
            return Value(ty, Code("call", (args,), target))
        self.visiting.add(i)
        env = {p: Value(x.t, Code("var", data=k)) for k, (p, x) in enumerate(zip(fn.params, vs))}
        out = self.block(fn.body, env)
        self.visiting.remove(i)
        self.visited.add(i)
        body = (i, out.e)
        if body not in self.specialized:
            self.specialized[body] = len(self.functions)
            self.functions.append(out.e)
        target = self.specialized[body]
        if out.t.reusable() and all(v.t.reusable() for v in vs):
            self.calls[key] = out.t, target
        return Value(out.t, Code("call", (args,), target))

    def read(self):
        f = self.program.functions[0]
        args = [self.external(self.bound[p]) for p in f.params]
        out = self.call(0, args)
        if len(self.visited) != len(self.program.functions):
            _fail("unreachable helper")
        if out.t.kind != "seq" or out.t.data[3] != "tuple":
            _fail("expected a tuple of result rows")
        n, _, row, _ = out.t.data
        if n.vs or n.c <= 0 or row.kind != "ten" or any(d.vs for d in row.data):
            _fail("expected a fixed nonempty history of whole tensors")
        self.sizes.add(n.c)
        return Structured(
            self.functions,
            out.e.args[0],
            n.c,
            tuple(d.c for d in row.data),
            self.inputs,
            self.sizes,
            self.constants,
            self.literals,
            self.spans,
            self.reversed_max,
            self.index_ops,
        )


def _lift(e, cut=0):
    """Move a lexical reference under a new binding (including tuple projections)."""
    if e.op == "var":
        return Code("var", data=e.data + (e.data >= cut))
    return Code(
        e.op,
        tuple(
            _lift(
                a,
                cut
                + int(i == 1 and e.op in ("let", "map", "appendfold"))
                + 2 * int(i == 2 and e.op == "carryfold"),
            )
            for i, a in enumerate(e.args)
        ),
        e.data,
    )
