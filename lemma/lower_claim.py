"""The trusted statement for lowering a structured row loop to tensor equations.

Read the control program at this specialization, assigning one input number to
each distinct tensor value. Reify the proposed equations with those same numbers.
The claim equates the entire returned history at every coordinate of a row.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import control, core, prove
from .control import Bind, Expr, Fold, Return
from .source import Unsupported
from .tensor import Tensor, _broadcast as _tensor_broadcast

if TYPE_CHECKING:
    from .lower_structured import Structured


@dataclass(frozen=True)
class LoweringCandidate:
    program: core.Program
    sources: list[tuple]
    sinks: list[tuple]
    ret: str | int | None
    rows: int
    hints: dict | None = None
    certificate: str | None = None


@dataclass(frozen=True)
class TensorExpr:
    op: str
    shape: tuple[int, ...]
    args: tuple[TensorExpr, ...] = ()
    data: object = None


@dataclass
class SourceLoop:
    pre: list
    count: int
    body: list
    carried: set[int]
    independent: bool
    entry_shapes: dict[int, tuple[int, ...]]


@dataclass
class SourceProgram:
    loops: list[SourceLoop]
    tail: list
    out: int
    length: int
    row_shape: tuple[int, ...]
    input_ids: dict[int, int]
    sizes: set[int]
    constants: set[float]


def _fail(why):
    raise Unsupported(f"outside the loop-lowering fragment: {why}")


def _local(e):
    if isinstance(e, Expr) and e.op == "local" and e.args == () and type(e.arg) is str:
        return e.arg
    return None


_DYNAMIC = object()


def _int(v):
    if type(v) is not int:
        _fail("expected an integer")
    return v


def _gets(e):
    if e.op == "get":
        yield e.data
    for a in e.args:
        yield from _gets(a)


def _broadcast(e, shape):
    if e.shape == shape:
        return e
    return TensorExpr("broadcast", shape, (e,), (len(shape) - len(e.shape), tuple(d != 1 for d in e.shape)))


class _SourceReader:
    """Read the control syntax without tracing tensor operations or consulting the producer."""

    def __init__(self, program, bound, cells):
        match program:
            case control.Program([control.Function() as fn]): pass
            case _: _fail("expected one structured function")
        if (not isinstance(fn.params, (list, tuple)) or any(type(p) is not str or p not in bound for p in fn.params)
                or len(set(fn.params)) != len(fn.params)):
            _fail("expected distinct, bound parameters")
        self.fn, self.cells = fn, cells
        self.inputs, self.sizes, self.constants = {}, set(), set()
        self.env, self.histories, self.outputs = {}, {}, {}
        self.scalars = {p: bound[p] for p in fn.params if type(bound[p]) in (int, float, bool, type(None))}
        self.pre, self.loops = [], []
        self.next_slot = 0
        self.target = self.counter = None
        for p in fn.params:
            if isinstance(bound[p], Tensor):
                self.pre.append(self.let(p, self.input(bound[p])))

    def fresh(self):
        slot = self.next_slot
        self.next_slot += 1
        return slot

    def input(self, tensor):
        if (type(tensor) is not Tensor or tensor.kind != "real"
                or any(type(d) is not int or not 1 <= d < prove.MAX_LITERAL for d in tensor.shape)):
            _fail("expected a real tensor with positive axes")
        tid = self.inputs.setdefault(id(tensor._v), len(self.inputs))
        self.sizes.update(tensor.shape)
        return TensorExpr("input", tensor.shape, data=tid)

    def constant(self, v):
        """Use the same float32 literal as core.normalize in either execution dtype."""
        if type(v) not in (int, float):
            _fail("expected a real scalar operand")
        try:
            rounded = core.float32_literal(v)
        except (OverflowError, ValueError):
            _fail("scalar outside the real literal range")
        self.constants.add(rounded)
        return TensorExpr("const", (), data=rounded)

    def let(self, name, value):
        old = self.env.get(name)
        slot = self.fresh() if old is None else old.data
        self.env[name] = TensorExpr("get", value.shape, data=slot)
        return ("let", slot, value)

    def scalar(self, e):
        """Only specialize computations on Python numbers and static tensor shapes."""
        match e:
            case Expr("literal", (), v) if type(v) in (type(None), bool, int, float):
                return v
            case Expr("local") if _local(e) in self.scalars:
                return self.scalars[e.arg]
            case Expr("neg" | "pos" as op, [a], None):
                v = self.scalar(a)
                if type(v) in (int, float):
                    return -v if op == "neg" else v
            case Expr("index", [Expr("shape", [a], None), axis], None):
                shape = self.expr(a).shape
                i = self.integer(axis)
                if not -len(shape) <= i < len(shape):
                    _fail("shape axis out of bounds")
                return shape[i]
            case Expr("add" | "sub" as op, [a, b], None):
                x, y = self.scalar(a), self.scalar(b)
                if type(x) in (int, float) and type(y) in (int, float):
                    return x + y if op == "add" else x - y
        return _DYNAMIC

    def integer(self, e):
        return _int(self.scalar(e))

    def index(self, x, key):
        keys = key.args if isinstance(key, Expr) and key.op == "pack" and key.arg is None else (key,)
        if not isinstance(keys, (list, tuple)) or len(keys) > len(x.shape):
            _fail("too many tensor indices")
        axis = 0
        for k in keys:
            d = x.shape[axis]
            match k:
                case Expr("slice", [lo, hi, step], None):
                    lo, hi, step = (self.scalar(a) for a in (lo, hi, step))
                    if (step is not None and _int(step) != 1
                            or any(i is not None and not -d <= _int(i) <= d for i in (lo, hi))):
                        _fail("unsupported slice or endpoint outside its axis")
                    start, stop, _ = slice(lo, hi, step).indices(d)
                    if start >= stop:
                        _fail("an empty tensor slice")
                    if start or stop != d:
                        shape = (*x.shape[:axis], stop - start, *x.shape[axis+1:])
                        self.sizes.update((start, stop - start))
                        x = TensorExpr("slice", shape, (x,), (axis, start))
                    axis += 1
                    continue
            offset = None
            if self.counter is not None:
                if _local(k) == self.counter:
                    offset = 0
                elif isinstance(k, Expr) and k.op in ("add", "sub") and k.arg is None and len(k.args) == 2:
                    left, right = k.args
                    if _local(left) == self.counter:
                        offset = self.integer(right) * (1 if k.op == "add" else -1)
                    elif k.op == "add" and _local(right) == self.counter:
                        offset = self.integer(left)
            if offset is not None:
                pos = self.start + offset
                if pos < 0 or pos + self.count > d:
                    _fail("counter can index outside its axis")
                idx = ("offset" if pos else "counter", pos)
            else:
                pos = self.integer(k)
                if not -d <= pos < d:
                    _fail("constant index out of bounds")
                idx = ("const", pos % d)
            self.sizes.add(idx[1])
            x = TensorExpr("idx", x.shape[:axis] + x.shape[axis+1:], (x,), (axis, idx))
        return x

    def reduction(self, op, args, keywords):
        if keywords is None:
            keywords = ()
        if (not isinstance(keywords, tuple) or not args or len(keywords) >= len(args)
                or any(type(k) is not str or k not in ("dim", "keepdim") for k in keywords)):
            _fail("invalid reduction arguments")
        positional = len(args) - 1 - len(keywords)
        names = ("dim", "keepdim")[:positional] + keywords
        if len(set(names)) != len(args) - 1:
            _fail("extra or duplicate reduction argument")
        opts = dict(zip(names, map(self.scalar, args[1:]), strict=True))
        x = self.expr(args[0])
        dim, keep = opts.get("dim"), opts.get("keepdim", False)
        if type(keep) is not bool:
            _fail("keepdim must be boolean")
        if dim is None:
            count = math.prod(x.shape)
            shape = (1,) * len(x.shape) if keep else ()
            total = TensorExpr("sumall", shape, (x,), x.shape)
        else:
            if not -len(x.shape) <= _int(dim) < len(x.shape):
                _fail("reduction axis out of bounds")
            axis = dim % len(x.shape)
            count = x.shape[axis]
            shape = x.shape[:axis] + ((1,) if keep else ()) + x.shape[axis+1:]
            total = TensorExpr("sum", shape, (x,), (axis, count, keep))
        self.sizes.update((*x.shape, *shape))
        return total if op == "sum" else TensorExpr("div", shape, (total, self.constant(count)))

    def operand(self, e):
        v = self.scalar(e)
        return self.expr(e) if v is _DYNAMIC else self.constant(v)

    def expr(self, e):
        if not isinstance(e, Expr) or type(e.op) is not str or not isinstance(e.args, (tuple, list)):
            _fail("invalid expression")
        op, args = e.op, e.args
        if op in ("sum", "mean"):
            return self.reduction(op, args, e.arg)
        if op == "local" and _local(e) in self.env:
            return self.env[e.arg]
        if op == "capture" and not args and type(e.arg) is str and e.arg in self.cells:
            return self.input(self.cells[e.arg])
        if e.arg is not None and not (op in prove.FN_CODE and e.arg == ()):
            _fail(f"invalid arguments to {op}")
        if op == "index" and len(args) == 2:
            return self.index(self.expr(args[0]), args[1])
        if op in ("neg", "pos", "exp", "log", "sqrt", "relu", "step") and len(args) == 1:
            x = self.expr(args[0])
            if op == "pos":
                return x
            return TensorExpr("neg" if op == "neg" else "fn", x.shape, (x,), prove.FN_CODE.get(op))
        if (op in ("add", "iadd", "mul", "imul", "sub", "isub", "div", "idiv", "maximum")
                and len(args) == 2):
            a, b = map(self.operand, args)
            if a.op == b.op == "const":
                _fail("scalar-only arithmetic")
            if op == "maximum" and "const" in (a.op, b.op):
                _fail("maximum requires two tensor operands")
            try:
                shape = _tensor_broadcast(a.shape, b.shape)
            except ValueError:
                _fail("incompatible broadcast dimensions")
            return TensorExpr("max" if op == "maximum" else op.removeprefix("i"), shape,
                              (_broadcast(a, shape), _broadcast(b, shape)))
        if op == "functional_linear" and len(args) in (2, 3):
            if len(args) == 3 and self.scalar(args[2]) is None:
                args = args[:2]
            op = "linear" if len(args) == 2 else "affine"
        if op in ("linear", "affine") and len(args) == (2 if op == "linear" else 3):
            x, w, *bias = map(self.expr, args)
            if not x.shape or len(w.shape) != 2 or x.shape[-1] != w.shape[1]:
                _fail("linear weight and input shapes disagree")
            shape = (*x.shape[:-1], w.shape[0])
            dot = TensorExpr("linear", shape, (x, w), w.shape[1])
            if not bias:
                return dot
            if bias[0].shape != (w.shape[0],):
                _fail("affine bias has the wrong shape")
            return TensorExpr("add", shape, (dot, _broadcast(bias[0], shape)))
        _fail(f"unsupported tensor expression {op}")

    def bind(self, stmt):
        if not isinstance(stmt, Bind) or type(stmt.target) is not str or stmt.target == self.target:
            _fail("expected a plain assignment")
        name, e = stmt.target, stmt.value
        if self.target is None and e == Expr("list", (Expr("pack"),)):
            if name in self.histories or name in self.env or name in self.scalars or name in self.fn.params:
                _fail("a history needs its own fresh name")
            slot = self.histories[name] = len(self.histories)
            return ("new", slot)
        if name in self.histories:
            match e:
                case Expr("append", [h, a], None) if self.target is not None and _local(h) == name:
                    return ("push", self.histories[name], self.expr(a))
            _fail("a history can only be updated by its own append")
        scalar = self.scalar(e)
        if self.target is not None and (name in self.outer_scalars or scalar is not _DYNAMIC and name in self.env):
            _fail("a loop can carry only tensors of a fixed shape")
        if scalar is not _DYNAMIC:
            self.env.pop(name, None)
            self.scalars[name] = scalar
            return None
        value = self.expr(e)
        self.scalars.pop(name, None)
        return self.let(name, value)

    def fold(self, stmt):
        if (type(stmt.target) is not str or stmt.target in self.fn.params or stmt.target in self.histories
                or stmt.target in self.env or stmt.target in self.scalars or not isinstance(stmt.body, (list, tuple))
                or not isinstance(stmt.otherwise, (list, tuple)) or stmt.otherwise):
            _fail("expected a fresh iteration variable and a loop without else")
        pre, body = self.pre, []
        self.pre = []
        self.start = 0
        match stmt.iterable:
            case Expr("range", [stop], None):
                self.count = self.integer(stop)
                self.counter = stmt.target
            case Expr("range", [start, stop], None):
                self.start = self.integer(start)
                self.count = self.integer(stop) - self.start
                self.counter = stmt.target
            case it:
                x = self.expr(it)
                if not x.shape:
                    _fail("iteration over a scalar")
                self.count = x.shape[0]
                snapshot = self.fresh()
                pre.append(("let", snapshot, x))
                saved = TensorExpr("get", x.shape, data=snapshot)
                row = TensorExpr("idx", x.shape[1:], (saved,), (0, ("counter", 0)))
                body.append(self.let(stmt.target, row))
        if self.start < 0 or not 1 <= self.count < prove.MAX_LITERAL:
            _fail("expected a nonempty fixed-length range")
        self.sizes.add(self.count)
        self.target = stmt.target
        self.outer_scalars = self.scalars.copy()
        before = {name: v for name, v in self.env.items() if name != self.target}
        shapes = {v.data: v.shape for v in before.values()}
        if self.counter is None:
            shapes[snapshot] = x.shape
        body.extend(s for b in stmt.body if (s := self.bind(b)) is not None)
        assigned = {s for op, s, _ in body if op == "let"}
        carried = assigned.intersection(shapes)
        deps = {}
        for op, slot, expr in body:
            if op == "let":
                deps[slot] = set().union(*(deps.get(i, {i}) for i in _gets(expr)))
            elif op == "push":
                count, shape = self.outputs.get(slot, (0, expr.shape))
                if shape != expr.shape:
                    _fail("history rows have different shapes")
                self.outputs[slot] = (count + self.count, shape)
        for name, old in before.items():
            if old.shape != self.env[name].shape:
                _fail("a carried tensor changes shape")
        independent = all(not (deps[s] & (carried - {s})) for s in carried)
        self.loops.append(SourceLoop(pre, self.count, body, carried, independent, shapes))
        self.env = before
        self.scalars = self.outer_scalars
        self.target = self.counter = None

    def read(self):
        match self.fn.body:
            case [*stmts, Return(Expr("tuple", [h], None))]: pass
            case _: _fail("expected return tuple(history)")
        for stmt in stmts:
            if isinstance(stmt, Fold):
                self.fold(stmt)
            elif (s := self.bind(stmt)) is not None:
                self.pre.append(s)
        out = self.histories.get(_local(h))
        if out not in self.outputs or not self.loops:
            _fail("expected a nonempty returned history")
        length, shape = self.outputs[out]
        self.sizes.update((length, *shape))
        return SourceProgram(self.loops, self.pre, out, length, shape, self.inputs, self.sizes, self.constants)


def _per_iteration_history(src):
    seen = set()
    for loop in src.loops:
        pushes = [s for op, s, _ in loop.body if op == "push"]
        if len(pushes) != 1 or pushes[0] in seen:
            return False
        seen.add(pushes[0])
    return True


def read_source(program: control.Program, bound: dict, cells: dict) -> SourceProgram | Structured:
    from .lower_structured import Reader

    try:
        try:
            src = _SourceReader(program, bound, cells).read()
        except Unsupported as tensor_error:
            try:
                return Reader(program, bound, cells).read()
            except Unsupported as structured_error:
                raise Unsupported(f"{tensor_error}. {structured_error}") from structured_error
        if any(not loop.independent for loop in src.loops):
            _fail("one carried update depends on another")
        if not _per_iteration_history(src):
            # A reduction before an emitting loop uses the eager Fold rule.
            try:
                return Reader(program, bound, cells).read()
            except Unsupported:
                pass
        return src
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError, RecursionError, StopIteration) as e:
        _fail(f"invalid structured program: {e}")


def supports_checked_lowering(program: control.Program, bound: dict, cells: dict) -> bool:
    try:
        src = read_source(program, bound, cells)
    except Unsupported:
        return False
    return not isinstance(src, SourceProgram) or _per_iteration_history(src)


MODEL = "~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~n"


def _size(d, sid):
    return f"Lw.SSize{{{sid[d]}n}}" if d else "Lw.SZero{}"


def _bool(b):
    return "True{}" if b else "False{}"


def _layout(axes, sid):
    tail = "K.INil{}"
    for axis, stride, modulus in reversed(axes):
        i = "K.IZero{}" if axis is None else f"K.IVar{{{axis}n}}"
        for op, size in enumerate((stride, modulus)):
            if size:
                i = f"K.IOp{{{op}n, {i}, K.ISize{{{sid[size]}n}}}}"
        tail = f"K.ICons{{{i}, {tail}}}"
    return tail


def _exp(e, cid, sid):
    parts = [_exp(a, cid, sid) for a in e.args]
    op, data = e.op, e.data
    name = op.capitalize()
    if op in ("get", "input", "const"):
        parts = [f"{cid[data] if op == 'const' else data}n"]
    elif op == "fn":
        parts.insert(0, f"{data}n")
    elif op == "broadcast":
        pad, mask = data
        parts += [f"{pad}n", "[" + ", ".join(map(_bool, mask)) + "]"]
    elif op == "view":
        parts.append(_layout(data, sid))
    elif op == "idx":
        axis, (kind, v) = data
        idx = {"const": "IConst", "offset": "IAddConst", "counter": "ICounter"}[kind]
        name = "IdxAt"
        parts += [f"{axis}n", f"Lw.{idx}{{{'' if kind == 'counter' else _size(v, sid)}}}"]
    elif op == "slice":
        name = "SliceAt"
        parts += [f"{data[0]}n", _size(data[1], sid)]
    elif op == "sum":
        axis, d, keep = data
        parts += [f"{axis}n", _size(d, sid), _bool(keep)]
    elif op == "sumall":
        name = "SumAll"
        parts += ["[" + ", ".join(_size(d, sid) for d in data) + "]"]
    elif op == "linear":
        parts += [_size(data, sid)]
    return f"Lw.S{name}{{{', '.join(parts)}}}"


def _block(stmts, cid, sid, rest="Lw.SStop{}"):
    for kind, slot, *args in reversed(stmts):
        value = f"{_exp(args[0], cid, sid)}, " if args else ""
        rest = f"Lw.S{kind.capitalize()}{{{slot}n, {value}{rest}}}"
    return rest


@dataclass
class LowerClaim:
    text: str
    src: SourceProgram | Structured
    candidate: LoweringCandidate
    tid: dict[str, int]
    cid: dict[float, int]
    sid: dict[int, int]
    hyps: list[tuple[str, str]]
    axes: list[str]
    ret_place: int
    law: str = "preserves"


def claim(program: control.Program, bound: dict, cells: dict, candidate: LoweringCandidate) -> LowerClaim:
    src = read_source(program, bound, cells)
    if not isinstance(candidate, LoweringCandidate) or not isinstance(candidate.program, core.Program):
        raise Unsupported("expected a lowering candidate with tensor equations")
    p = candidate.program
    if any(not isinstance(items, (list, tuple)) for items in (p.inputs, p.defs, p.outputs)):
        raise Unsupported("expected a list of candidate inputs, definitions, and outputs")
    try:
        prove._validate_names(p, "candidate")
        prove._wellformed(p, "candidate")
    except (AttributeError, KeyError, TypeError) as e:
        raise Unsupported(f"malformed candidate program: {e}") from e
    sinks = candidate.sinks
    if not (isinstance(sinks, list) and len(sinks) == 1 and isinstance(sinks[0], tuple)
            and tuple(map(type, sinks[0])) == (str, int) and sinks[0] == ("ret", 0)):
        raise Unsupported("the candidate must bind its output to the returned history")
    if (len(p.outputs) != 1 or type(candidate.ret) is not str or candidate.ret != "one"
            or type(candidate.rows) is not int or candidate.rows != src.length
            or p.shape_of(p.outputs[0]) != (src.length, *src.row_shape)):
        raise Unsupported("the candidate must return the history with its exact shape")
    if not isinstance(candidate.sources, list) or len(candidate.sources) != len(p.inputs):
        raise Unsupported("expected one binding for each candidate input")
    shared, tid = dict(src.input_ids), {}
    cell_ids = {id(v._v) for v in cells.values() if type(v) is Tensor}
    for inp, binding in zip(p.inputs, candidate.sources, strict=True):
        if not isinstance(binding, tuple) or len(binding) != 2 or type(binding[0]) is not str:
            raise Unsupported(f"invalid input binding for {inp.name}")
        how, what = binding
        if how == "arg" and type(what) is str and what in bound:
            tensor = bound[what]
        elif how == "cell" and type(what) is Tensor and id(what._v) in cell_ids:
            tensor = what
        else:
            raise Unsupported(f"unknown source for {inp.name}")
        if type(tensor) is not Tensor or inp.kind != "real" or tensor.kind != "real" or tensor.shape != inp.shape:
            raise Unsupported(f"{inp.name} must bind a real tensor of its declared shape")
        tid[inp.name] = shared.setdefault(id(tensor._v), len(shared))

    consts, sizes = set(src.constants), set(src.sizes)
    for inp in p.inputs:
        sizes.update(inp.shape)
    for d in p.defs:
        sizes.update(d.shape)
        sizes.update(core.ints_of(d.body))
        consts.update(core.consts_of(d.body))
    cid = {0.0: 0, 1.0: 1}
    for value in sorted(consts - {0.0, 1.0}):
        cid[value] = len(cid)
    sid = {v: i for i, v in enumerate(sorted(sizes - {0}))}
    # The prover's emitter, over this claim's own tables: its laws state facts about
    # the one program p, which stands as both programs of _hypotheses.
    em = object.__new__(prove._Emitter)
    vars(em).update(tid=tid, xid={}, cid=cid, sid=sid, spec=p, cand=p, bounded=True)
    reifier = prove._Reifier(em, p, 0)
    bodies = reifier.defs()
    ret_place = len(bodies) - 1 - reifier.at[p.outputs[0]]
    hyps = prove._hypotheses(em, p, block_widths=prove._candidate_block_widths(em))
    if not isinstance(src, SourceProgram):
        # Exact arithmetic of this specialization's shape table. Keep large
        # dimensions abstract, even when a fixed slice takes their difference.
        for a, b, total in sorted(src.spans):
            if a + b != total:
                raise Unsupported("invalid specialized shape sum")
            i, j, k = sid[a], sid[b], sid[total]
            hyps.append((f"span_{i}_{j}", f"{{Nat.add(n({i}n), n({j}n)) == n({k}n) : Nat}}"))
        if src.reversed_max:
            # The source calls maximum(item, acc) and the candidate folds
            # maximum(acc, item). Both denote the ordinary real maximum.
            hyps.append(("max_comm", "@a: R -> @b: R -> {add(b, fn(4n, add(a, neg(b)))) == "
                         "add(a, fn(4n, add(b, neg(a)))) : R}"))
        for code, op in enumerate(("div", "mod")):
            if op in src.index_ops:
                hyps.append((f"index_{op}", f"@a: Nat -> @b: Nat -> {{io({code}n,a,b) == Nat.{op}(a,b) : Nat}}"))
    for v, i in cid.items():
        if v > 0 and -v in cid:
            hyps.append((f"neg_const_{i}", f"{{neg(c({i}n)) == c({cid[-v]}n) : R}}"))
        # A proposed Const can be a Python integer. Rounding one to a power
        # of two before this test would introduce a false real hypothesis.
        try:
            f = float(v)
        except OverflowError as e:
            raise Unsupported("candidate constant outside the real literal range") from e
        r = core.exact_reciprocal(f) if f == v else None
        if r is not None and r in cid:
            hyps.append((f"recip_const_{i}", f"{{fn(2n, c({i}n)) == c({cid[r]}n) : R}}"))
    axes = [f"v{i}" for i in range(1, len(src.row_shape) + 1)]
    at = "[" + ", ".join(axes) + "]"
    count = f"n({sid[src.length]}n)"

    out = ["import Base", "import ./Kernel.bend as K", "import ./Loop.bend as L", "import ./Lower.bend as Lw", ""]
    if isinstance(src, SourceProgram):
        for i, loop in enumerate(src.loops):
            out += [f"def pre_{i}(rest: Lw.SBlock) -> Lw.SBlock:", "  " + _block(loop.pre, cid, sid, "rest"), "",
                    f"def body_{i}() -> Lw.SBlock:", "  " + _block(loop.body, cid, sid), ""]
        rest = _block(src.tail, cid, sid)
        for i, loop in reversed(list(enumerate(src.loops))):
            rest = f"pre_{i}(Lw.SLoop{{{_size(loop.count, sid)}, body_{i}(), {rest}}})"
        out += ["def source() -> Lw.SProg:", f"  Lw.SProg{{{rest}, {src.out}n}}", ""]

    else:
        out.extend(src.emit(cid, sid)[0])
    out += ["def cand() -> K.Defs:", *(f"  {b}," for b in reversed(bodies)), "  K.End{}" + "}" * len(bodies), "",
            "law preserves:"]
    out += [f"  for ~{a}: {ty}" for a, ty in prove.PRE + hyps]
    out += [f"  for +{v}: Nat" for v in axes]
    out += [f"  for +in_{v}: {{Nat.is_lt({v}, n({sid[d]}n)) == True{{}} : Bool}}" for v, d in zip(axes, src.row_shape)]
    row = f"~(+k => K.value({prove.PRE_ARGS}, cand(), {ret_place}n, k <> {at}))"
    out += [f"  {{Lw.srun({MODEL}, source(), {at}) ==",
            f"   Lw.collect(~R, {row}, {count}) : L.Hist<R>}}"]
    return LowerClaim("\n".join(out) + "\n", src, candidate, tid, cid, sid, hyps, axes, ret_place)
