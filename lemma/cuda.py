"""CUDA, both directions.

`emit`  The naive lowering.  One `__global__` kernel per tensor; thread `i`
        computes element `i` of a flat row-major buffer; every sum is a plain
        accumulator loop.  Deliberately dumb: this text is what the spec
        *means* as CUDA, and it is the fallback a faster kernel has to beat.

`lift`  The front-end.  Reads CUDA written by an LLM and lifts each kernel
        back into the core calculus, as one definition "element [i...] of
        the output equals ...".  It is the trusted reading of what the CUDA
        computes over the reals, so it is small and strict: it accepts the
        subset below and rejects everything else.

The accepted subset:

    // lemma: shape 4 128          (optional layout for a private buffer)
    __global__ void NAME(float* out, const float* a, const int* y, ...) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= N) return;
        int j = <index expr>;                    // + * / % over naturals
        float s = <expr>;                        // + - * /, expf logf sqrtf,
        s = <expr>;  s += <expr>;  s -= <expr>;  //   fmaxf(e, 0.0f),
        for (int k = 0; k < N; k++) { ... }      //   (e > 0.0f ? 1.0f : 0.0f),
        out[i] = <expr>;                         //   (ia == ib ? e1 : e2)
    }

The kernel is named after the buffer it writes, and its parameters after the
buffers it reads.  What makes the lift sound:

* One store, `out[i]`, guarded by `i < N`: every element is written by exactly
  one thread, so there are no races and no ordering between threads.
* A kernel never reads the buffer it writes, and buffers never alias.
* Every read is proven in bounds, axis by axis, by interval arithmetic on the
  literal sizes.  That is what lets `a[b * 128 + j]` be read as `a[b, j]`.
* Every load is in bounds and no index arithmetic overflows, including in
  statements whose result is never used.
* Text is cut into tokens the way C cuts it; comments are removed the way C
  removes them; backslashes, trigraphs, the preprocessor, non-ASCII bytes and
  float literals without an `f` suffix are refused.
* A sum loop may only accumulate (`s += e`) into variables declared outside it,
  and `e` may not read an accumulator of that loop.  Such a loop is a sum; no
  other loop-carried state is accepted.  (Nested accumulation is read as a
  nested sum, which uses associativity of real addition.) A max loop has the
  single update `s = fmaxf(s, e)`, with the same restriction on e.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import core
from .core import (Add, Const, Def, Expr, Fn, IBin, IConst, IExpr, IRead, IVar, Input, Mul, Neg,
                   Program, Read, Select, Sum)


class Reject(Exception):
    """The CUDA is outside the subset the front-end can vouch for."""


# Names a buffer may not have: they mean something else inside a kernel.
RESERVED = {"i", "out", "blockIdx", "blockDim", "threadIdx", "gridDim", "int", "float", "const", "void",
            "for", "if", "return", "expf", "logf", "sqrtf", "fmaxf"}
_LOCAL = re.compile(r"[ask][0-9]+\Z")      # locals of the naive lowering


# --------------------------------------------------------------------------
# emit
# --------------------------------------------------------------------------


def _cfloat(v: float) -> str:
    if not np.isfinite(np.float32(v)):
        raise Reject(f"constant {v!r} has no float32 literal")
    s = f"{float(np.float32(v)):.9g}"
    if not any(c in s for c in ".en"):
        s += ".0"
    return s + "f"


def _ci(e: IExpr, names: dict[str, str], shapes) -> str:
    if isinstance(e, IVar):
        return names[e.name]
    if isinstance(e, IConst):
        return str(e.value)
    if isinstance(e, IBin):
        op = "/" if e.op == "//" else e.op
        return f"({_ci(e.a, names, shapes)} {op} {_ci(e.b, names, shapes)})"
    if isinstance(e, IRead):
        return f"{e.tensor}[{_ci(core.flat_index(e.idx, shapes[e.tensor]), names, shapes)}]"
    raise TypeError(e)


def element(d: Def, shapes: dict[str, tuple[int, ...]], *, fp64=False, native=False) -> tuple[list[str], str]:
    """Emit the calculation of one flat element with index i."""
    d = core.canon(d)
    scalar = 'double' if fp64 else 'float'
    suffix = '' if fp64 else 'f'
    maximum = 'lemma_max' if fp64 or native else 'fmaxf'
    body: list[str] = []
    counter = [0]
    names: dict[str, str] = {}
    live = [k for k, s in enumerate(d.shape) if s != 1]
    if len(live) == 1:
        names[d.vars[live[0]]] = "i"
    else:
        for k, u in zip(range(len(d.shape)), core.unflat_index(IVar("i"), d.shape)):
            if d.shape[k] != 1:
                names[d.vars[k]] = f"a{k}"
                body.append(f"    int a{k} = {_ci(u, {'i': 'i'}, shapes)};")
    for v, s in zip(d.vars, d.shape):
        if s == 1:
            names[v] = "0"

    def g(e: Expr, ind: str, out: list[str]) -> str:
        if isinstance(e, Const):
            value = repr(float(e.value)) if fp64 else _cfloat(e.value)
            return f"({value})" if value.startswith("-") else value
        if isinstance(e, Read):
            return f"{e.tensor}[{_ci(core.flat_index(e.idx, shapes[e.tensor]), names, shapes)}]"
        if isinstance(e, Add):
            if isinstance(e.b, Neg):
                return f"({g(e.a, ind, out)} - {g(e.b.a, ind, out)})"
            return f"({g(e.a, ind, out)} + {g(e.b, ind, out)})"
        if isinstance(e, Mul):
            if not (fp64 or native) and isinstance(e.b, Fn) and e.b.name == "recip":
                return f"({g(e.a, ind, out)} / {g(e.b.a, ind, out)})"
            return f"({g(e.a, ind, out)} * {g(e.b, ind, out)})"
        if isinstance(e, Neg):
            return f"(-{g(e.a, ind, out)})"
        if isinstance(e, Fn):
            a = g(e.a, ind, out)
            if e.name == "relu":
                return f"{maximum}({a}, 0.0{suffix})"
            if e.name == "step":
                return f"({a} > 0.0{suffix} ? 1.0{suffix} : 0.0{suffix})"
            if e.name == "recip":
                return f"(1.0{suffix} / {a})"
            return f"{e.name}{suffix}({a})"
        if isinstance(e, core.Reduction):
            k = counter[0]
            counter[0] += 1
            names[e.var] = f"k{k}"
            out.append(f"{ind}{scalar} s{k} = {g(e.init, ind, out)};")
            out.append(f"{ind}for (int k{k} = 0; k{k} < {e.size}; k{k}++) {{")
            inner: list[str] = []
            term = g(e.body, ind + "    ", inner)
            out.extend(inner)
            if isinstance(e, core.Max):
                out.append(f"{ind}    s{k} = {maximum}(s{k}, {term});")
            else:
                out.append(f"{ind}    s{k} += {term};")
            out.append(f"{ind}}}")
            return f"s{k}"
        if isinstance(e, Select):
            return f"({_ci(e.i, names, shapes)} == {_ci(e.j, names, shapes)} ? {g(e.a, ind, out)} : {g(e.b, ind, out)})"
        raise Reject(f"{d.name}: {type(e).__name__} has no CUDA lowering")

    result = g(d.body, "    ", body)
    return body, result


def emit_kernel(d: Def, shapes: dict[str, tuple[int, ...]], kinds: dict[str, str]) -> str:
    for name in [d.name, *core.reads_of(d.body)]:
        if name in RESERVED or _LOCAL.match(name):
            raise Reject(f"buffer name {name!r} clashes with a name the lowering uses")
    body, result = element(d, shapes)
    n = core._size(d.shape)
    params = ["float* out"]
    for name in dict.fromkeys(core.reads_of(d.body)):
        params.append(f"const {'int' if kinds[name] == 'index' else 'float'}* {name}")
    head = [f"__global__ void {d.name}({', '.join(params)}) {{",
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
            f"    if (i >= {n}) return;"]
    return "\n".join(head + body + [f"    out[i] = {result};", "}"]) + "\n"


def emit(p: Program) -> str:
    """The naive lowering of a whole program, kernels in dependency order."""
    shapes = {i.name: i.shape for i in p.inputs} | {d.name: d.shape for d in p.defs}
    kinds = {i.name: i.kind for i in p.inputs} | {d.name: "real" for d in p.defs}
    return "\n".join(emit_kernel(d, shapes, kinds) for d in p.defs)


# --------------------------------------------------------------------------
# lift: tokens and syntax
# --------------------------------------------------------------------------

# Tokens are cut the way a C compiler cuts them (longest match), so that
# nothing here reads `--s`, `010` or `1.0` differently from nvcc.  Every C
# punctuator is a token; the parser then accepts only the few it knows.
_TOKEN = re.compile(r"""
    (?P<float>(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fF]|[0-9]+[eE][+-]?[0-9]+[fF])
  | (?P<int>0|[1-9][0-9]*)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\.\.\.|<<=|>>=|\+\+|--|->|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|::
          |[-+*/%=<>?:;,.(){}\[\]!~&|^])
  | (?P<ws>[ \t\n]+)
""", re.X)
_INT_MAX = 2 ** 31 - 1

_DIRECTIVE = re.compile(r"//\s*lemma:\s*shape((?:\s+\d+)*)\s*$", re.M)


def _tokens(src: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            raise Reject(f"unexpected character {src[pos]!r}")
        pos = m.end()
        kind, text = m.lastgroup, m.group()
        if kind in ("float", "int"):
            # a number runs on into letters, digits or dots in C (`010`, `1.0`, `5f`, `0x1p3`)
            if pos < len(src) and (src[pos].isalnum() or src[pos] in "._"):
                raise Reject(f"number {src[m.start():pos + 1]!r}: write ints as 12 and floats as 1.5f or 1e-3f")
            if kind == "int" and int(text) > _INT_MAX:
                raise Reject(f"integer literal {text} does not fit in int")
            if kind == "float":
                exact = float(text.rstrip("fF"))
                v = float(np.float32(exact))
                if not np.isfinite(v) or (v == 0.0) != (exact == 0.0):
                    raise Reject(f"float literal {text} is outside the float32 range")
        if kind != "ws":
            out.append((kind, text))
    return out


class _Parser:
    def __init__(self, toks):
        self.t = toks
        self.p = 0

    def peek(self, k=0):
        return self.t[self.p + k][1] if self.p + k < len(self.t) else None

    def kind(self):
        return self.t[self.p][0] if self.p < len(self.t) else None

    def take(self, value=None):
        if self.p >= len(self.t):
            raise Reject("unexpected end of input")
        tok = self.t[self.p]
        if value is not None and tok[1] != value:
            raise Reject(f"expected {value!r}, found {tok[1]!r}")
        self.p += 1
        return tok[1]

    def take_kind(self, kind):
        if self.kind() != kind:
            raise Reject(f"expected {kind}, found {self.peek()!r}")
        return self.take()

    # expressions: an untyped tree, typed later
    def expr(self):
        c = self.cmp()
        if self.peek() == "?":
            self.take()
            a = self.expr()
            self.take(":")
            return ("?", c, a, self.expr())
        return c

    def cmp(self):
        a = self.addsub()
        if self.peek() in ("==", ">"):
            op = self.take()
            return (op, a, self.addsub())
        return a

    def addsub(self):
        a = self.muldiv()
        while self.peek() in ("+", "-"):
            op = self.take()
            a = (op, a, self.muldiv())
        return a

    def muldiv(self):
        a = self.unary()
        while self.peek() in ("*", "/", "%"):
            op = self.take()
            a = (op, a, self.unary())
        return a

    def unary(self):
        if self.peek() == "-":
            self.take()
            if self.kind() == "float":
                return ("float", -_fval(self.take()))
            return ("neg", self.unary())
        return self.atom()

    def atom(self):
        k = self.kind()
        if k == "float":
            return ("float", _fval(self.take()))
        if k == "int":
            return ("int", int(self.take()))
        if k == "id":
            name = self.take()
            if self.peek() == "(":
                self.take()
                args = [self.expr()]
                while self.peek() == ",":
                    self.take()
                    args.append(self.expr())
                self.take(")")
                return ("call", name, args)
            if self.peek() == "[":
                self.take()
                e = self.expr()
                self.take("]")
                return ("load", name, e)
            return ("var", name)
        if self.peek() == "(":
            self.take()
            e = self.expr()
            self.take(")")
            return e
        raise Reject(f"unexpected {self.peek()!r}")

    # statements
    def block(self):
        self.take("{")
        out = []
        while self.peek() != "}":
            out.append(self.stmt())
        self.take("}")
        return out

    def stmt(self):
        t = self.peek()
        if t in ("int", "float"):
            self.take()
            name = self.take_kind("id")
            self.take("=")
            e = self.expr()
            self.take(";")
            return ("decl", t, name, e)
        if t == "for":
            self.take()
            self.take("(")
            self.take("int")
            v = self.take_kind("id")
            self.take("=")
            self.take("0")
            self.take(";")
            self.take(v)
            self.take("<")
            n = int(self.take_kind("int"))
            self.take(";")
            if self.peek() == "++":
                self.take()
                self.take(v)
            else:
                self.take(v)
                self.take("++")
            self.take(")")
            return ("for", v, n, self.block())
        if self.kind() == "id":
            name = self.take()
            if self.peek() == "[":
                self.take()
                idx = self.expr()
                self.take("]")
                self.take("=")
                e = self.expr()
                self.take(";")
                return ("store", name, idx, e)
            op = self.take()
            if op not in ("=", "+=", "-="):
                raise Reject(f"unsupported statement at {name!r} {op!r}")
            e = self.expr()
            self.take(";")
            return ("assign", name, op, e)
        raise Reject(f"unsupported statement starting with {t!r}")

    def kernel(self):
        self.take("__global__")
        self.take("void")
        name = self.take_kind("id")
        self.take("(")
        params = []
        while True:
            const = self.peek() == "const"
            if const:
                self.take()
            ty = self.take()
            if ty not in ("float", "int"):
                raise Reject(f"{name}: parameters are float* or int* buffers")
            self.take("*")
            pname = self.take_kind("id")
            params.append((const, ty, pname))
            if self.peek() != ",":
                break
            self.take()
        self.take(")")
        self.take("{")
        # the fixed prologue: which element this thread computes
        for tok in ["int", "i", "=", "blockIdx", ".", "x", "*", "blockDim", ".", "x", "+", "threadIdx", ".", "x", ";",
                    "if", "(", "i", ">=", None, ")", "return", ";"]:
            if tok is None:
                n = int(self.take_kind("int"))
            else:
                self.take(tok)
        stmts = []
        while self.peek() != "}":
            stmts.append(self.stmt())
        self.take("}")
        return name, params, n, stmts


def _fval(tok: str) -> float:
    return float(np.float32(float(tok.rstrip("fF"))))


# --------------------------------------------------------------------------
# lift: meaning
# --------------------------------------------------------------------------

_POISON = object()


@dataclass
class _Loop:
    targets: set[str]
    deltas: dict[str, list[Expr]]


class _Lifter:
    def __init__(self, name, shapes, kinds, count, bounds):
        self.name = name
        self.shapes = shapes      # buffers this kernel may read -> shape
        self.kinds = kinds
        self.bounds = bounds
        self.ranges = {"i": count}    # every index variable in scope -> its range
        self.env: dict[str, tuple[str, object]] = {"i": ("int", IVar("i"))}
        self.declared = {"i"}
        self.n = 0

    def load(self, buf: str, idx: IExpr) -> None:
        """Every load that is executed stays inside its buffer, used or not."""
        hi, size = _hi(idx, self.ranges, self.bounds, self.name), core._size(self.shapes[buf])
        if hi >= size:
            self.fail(f"reading {buf}: index may reach {hi}, past the end of a buffer of {size}")

    def fail(self, msg):
        raise Reject(f"{self.name}: {msg}")

    def fresh(self):
        self.n += 1
        return f"k{self.n}"

    def ix(self, e) -> IExpr:
        tag = e[0]
        if tag == "int":
            return IConst(e[1])
        if tag == "var":
            kind, val = self.env.get(e[1], (None, None))
            if kind != "int":
                self.fail(f"{e[1]!r} is not an int variable")
            return val
        if tag in ("+", "*", "/", "%"):
            return IBin("//" if tag == "/" else tag, self.ix(e[1]), self.ix(e[2]))
        if tag == "load":
            if self.kinds.get(e[1]) != "index":
                self.fail(f"{e[1]!r} is not an int buffer")
            idx = self.ix(e[2])
            self.load(e[1], idx)
            return IRead(e[1], (idx,))
        self.fail("index arithmetic is + * / % over naturals (no subtraction, no floats)")

    def fx(self, e) -> Expr:
        tag = e[0]
        if tag == "float":
            return Const(e[1])
        if tag == "int":
            self.fail("write float literals as 1.0f, not 1")
        if tag == "var":
            kind, val = self.env.get(e[1], (None, None))
            if kind != "float":
                self.fail(f"{e[1]!r} is not a float variable")
            if val is _POISON:
                self.fail(f"{e[1]!r} is read inside the loop that accumulates into it")
            return val
        if tag == "load":
            if self.kinds.get(e[1]) != "real":
                self.fail(f"{e[1]!r} is not a float buffer this kernel takes")
            idx = self.ix(e[2])
            self.load(e[1], idx)
            return Read(e[1], (idx,))
        if tag == "+":
            return Add(self.fx(e[1]), self.fx(e[2]))
        if tag == "-":
            return Add(self.fx(e[1]), Neg(self.fx(e[2])))
        if tag == "*":
            return Mul(self.fx(e[1]), self.fx(e[2]))
        if tag == "/":
            if e[1] == ("float", 1.0):
                return Fn("recip", self.fx(e[2]))
            return Mul(self.fx(e[1]), Fn("recip", self.fx(e[2])))
        if tag == "neg":
            return Neg(self.fx(e[1]))
        if tag == "call":
            fn, args = e[1], e[2]
            if fn in ("expf", "logf", "sqrtf") and len(args) == 1:
                return Fn(fn[:-1], self.fx(args[0]))
            if fn == "fmaxf" and len(args) == 2 and args[1] == ("float", 0.0):
                return Fn("relu", self.fx(args[0]))
            self.fail(f"unsupported call {fn}(...)")
        if tag == "?":
            c = e[1]
            if c[0] == "==":
                return Select(self.ix(c[1]), self.ix(c[2]), self.fx(e[2]), self.fx(e[3]))
            if c[0] == ">" and c[2] == ("float", 0.0) and e[2] == ("float", 1.0) and e[3] == ("float", 0.0):
                return Fn("step", self.fx(c[1]))
            self.fail("a ternary is (ia == ib ? e1 : e2) or (e > 0.0f ? 1.0f : 0.0f)")
        self.fail(f"unsupported expression ({tag})")

    def declare(self, name, kind, val):
        if name in self.declared or name in self.shapes or name == "out":
            self.fail(f"{name!r} is declared twice")
        self.declared.add(name)
        self.env[name] = (kind, val)

    def run(self, stmts, loop: _Loop | None, local: set[str]):
        for st in stmts:
            tag = st[0]
            if tag == "decl":
                _, ty, name, e = st
                if ty == "int":
                    val = self.ix(e)
                    _hi(val, self.ranges, self.bounds, self.name)     # no overflow, no division by zero
                    self.declare(name, ty, val)
                else:
                    self.declare(name, ty, self.fx(e))
                local.add(name)
            elif tag == "assign":
                _, name, op, e = st
                kind, cur = self.env.get(name, (None, None))
                if kind != "float":
                    self.fail(f"assignment to {name!r}, which is not a float variable")
                if name in local:
                    val = self.fx(e)
                    self.env[name] = ("float", val if op == "=" else Add(cur, val if op == "+=" else Neg(val)))
                else:
                    if op == "=":
                        self.fail(f"{name!r} is overwritten inside a loop; a loop may only accumulate with += or -=")
                    val = self.fx(e)
                    loop.deltas.setdefault(name, []).append(val if op == "+=" else Neg(val))
            elif tag == "for":
                _, v, n, body = st
                if n < 1:
                    self.fail("a loop needs at least one iteration")
                targets = _assigned(body) - _declared(body)
                k = self.fresh()
                for t in targets:
                    if self.env.get(t, (None,))[0] != "float":
                        self.fail(f"loop assigns {t!r}, which is not a float variable in scope")
                saved = {t: self.env[t] for t in targets}
                for t in targets:
                    self.env[t] = ("float", _POISON)
                self.declare(v, "int", IVar(k))
                self.ranges[k] = n
                inner = _Loop(targets, {})
                # A max fold has exactly one update. Its operand is checked with
                # every accumulator poisoned, just like a sum term.
                match body:
                    case [("assign", acc, "=", ("call", "fmaxf", [("var", acc_read), term]))] if acc == acc_read:
                        if acc not in local:
                            self.fail("a max accumulator must be initialized in the enclosing scope")
                        maximum = core.Max(k, n, self.fx(term), saved[acc][1])
                    case _:
                        maximum = None
                        self.run(body, inner, {v})
                del self.ranges[k]
                for name in _declared(body) | {v}:
                    self.env.pop(name, None)     # out of scope
                    self.declared.discard(name)
                for t in targets:
                    self.env[t] = saved[t]
                    if maximum is not None:
                        self.env[t] = ("float", maximum)
                        continue
                    terms = inner.deltas.get(t, [])
                    total: Expr = terms[0]
                    for x in terms[1:]:
                        total = Add(total, x)
                    if t in local:
                        self.env[t] = ("float", Sum(k, n, total, saved[t][1]))
                    else:
                        loop.deltas.setdefault(t, []).append(Sum(k, n, total))
            elif tag == "store":
                self.fail("the only store is `out[i] = ...`, as the last statement")
            else:
                self.fail(f"unsupported statement {tag}")


def _assigned(stmts) -> set[str]:
    out = set()
    for st in stmts:
        if st[0] == "assign":
            out.add(st[1])
        elif st[0] == "for":
            out |= _assigned(st[3])
    return out


def _declared(stmts) -> set[str]:
    out = set()
    for st in stmts:
        if st[0] == "decl":
            out.add(st[2])
        elif st[0] == "for":
            out.add(st[1])
            out |= _declared(st[3])
    return out


# -- intervals and layout ---------------------------------------------------

def _hi(e: IExpr, ranges: dict[str, int], bounds: dict[str, int | None], who: str) -> int:
    """An upper bound (inclusive) of a natural-number expression."""
    if isinstance(e, IVar):
        return ranges[e.name] - 1
    if isinstance(e, IConst):
        return e.value
    if isinstance(e, IRead):
        b = bounds.get(e.tensor)
        if b is None:
            raise Reject(f"{who}: values of {e.tensor} have no known bound, so they cannot be used as an index")
        return b - 1
    if isinstance(e, IBin):
        a, b = _hi(e.a, ranges, bounds, who), _hi(e.b, ranges, bounds, who)
        if e.op == "+":
            r = a + b
        elif e.op == "*":
            r = a * b
        elif e.op in ("//", "%"):
            if not isinstance(e.b, IConst) or e.b.value < 1:
                raise Reject(f"{who}: division and remainder need a positive literal on the right")
            r = a // e.b.value if e.op == "//" else min(a, e.b.value - 1)
        else:
            raise Reject(f"{who}: bad index operator {e.op}")
        if r > _INT_MAX:
            raise Reject(f"{who}: index arithmetic may overflow int")
        return r
    raise TypeError(e)


def _split(e: IExpr, shape: tuple[int, ...], hi) -> tuple[IExpr, ...]:
    """Read a flat row-major index as one index per axis.

    `A * c + r` with c the size of a trailing block of axes and r < c splits
    into A (the leading axes) and r (that block); anything else addresses the
    whole block at once.  Every piece is checked to be in range, which is what
    makes the per-axis reading the same element as the flat one.
    """
    if not shape:
        if e != IConst(0):
            raise Reject("a scalar buffer is read at index 0")
        return ()
    head = rest = None
    if isinstance(e, IBin) and e.op == "+" and isinstance(e.a, IBin) and e.a.op == "*" and isinstance(e.a.b, IConst):
        head, c, rest = e.a.a, e.a.b.value, e.b
    elif isinstance(e, IBin) and e.op == "*" and isinstance(e.b, IConst):
        head, c, rest = e.a, e.b.value, IConst(0)
    if head is not None:
        ds = [d for d in range(1, len(shape)) if core._size(shape[d:]) == c]
        if ds and hi(rest) < c:
            d = max(ds)
            return _split(head, shape[:d], hi) + _split(rest, shape[d:], hi)
    if hi(e) >= core._size(shape):
        raise Reject(f"index may reach {hi(e)}, past the end of a buffer of {core._size(shape)}")
    return (e,) if len(shape) == 1 else core.unflat_index(e, shape)


def _layout(d: Def, shapes, bounds) -> Def:
    """Turn the flat thread index and flat reads into per-axis ones."""
    us = core.unflat_index(IVar("i"), d.shape)
    vars = tuple(f"x{k}" for k in range(len(d.shape)))
    pats = {u: IVar(v) for u, v, n in zip(us, vars, d.shape) if n != 1}
    ranges: dict[str, int] = {v: n for v, n in zip(vars, d.shape)}
    who = d.name

    def axes(e: IExpr) -> IExpr:
        if e in pats:
            return pats[e]
        if isinstance(e, IVar):
            # a bare thread index is the row-major position of the element
            return core.flat_index(tuple(IVar(v) for v in vars), d.shape) if e.name == "i" else e
        if isinstance(e, IConst):
            return e
        if isinstance(e, IBin):
            return IBin(e.op, axes(e.a), axes(e.b))
        if isinstance(e, IRead):
            return IRead(e.tensor, tuple(axes(x) for x in e.idx))
        raise TypeError(e)

    def hi(e):
        return _hi(e, ranges, bounds, who)

    def read(name, idx):
        try:
            return _split(gi(idx[0]), shapes[name], hi)
        except Reject as r:
            raise Reject(f"{who}: reading {name}: {r}") from None

    def gi(e: IExpr) -> IExpr:
        if isinstance(e, (IVar, IConst)):
            return e
        if isinstance(e, IBin):
            return IBin(e.op, gi(e.a), gi(e.b))
        if isinstance(e, IRead):
            return IRead(e.tensor, read(e.tensor, e.idx))
        raise TypeError(e)

    def g(x: Expr) -> Expr:
        if isinstance(x, Const):
            return x
        if isinstance(x, Read):
            return Read(x.tensor, read(x.tensor, x.idx))
        if isinstance(x, (Add, Mul)):
            return type(x)(g(x.a), g(x.b))
        if isinstance(x, Neg):
            return Neg(g(x.a))
        if isinstance(x, Fn):
            return Fn(x.name, g(x.a))
        if isinstance(x, core.Reduction):
            init = g(x.init)
            ranges[x.var] = x.size
            body = g(x.body)
            del ranges[x.var]
            return type(x)(x.var, x.size, body, init)
        if isinstance(x, Select):
            hi(x.i), hi(x.j)
            return Select(gi(x.i), gi(x.j), g(x.a), g(x.b))
        raise TypeError(x)

    body = core.map_reads(d.body, lambda r: Read(r.tensor, tuple(axes(x) for x in r.idx)),
                          lambda r: IRead(r.tensor, tuple(axes(x) for x in r.idx)))
    body = _map_index(body, axes)
    return Def(d.name, vars, d.shape, g(body))


def _map_index(e: Expr, f) -> Expr:
    """Apply f to the index expressions of selects (reads are handled by map_reads)."""
    if isinstance(e, (Const, Read)):
        return e
    if isinstance(e, (Add, Mul)):
        return type(e)(_map_index(e.a, f), _map_index(e.b, f))
    if isinstance(e, Neg):
        return Neg(_map_index(e.a, f))
    if isinstance(e, Fn):
        return Fn(e.name, _map_index(e.a, f))
    if isinstance(e, core.Reduction):
        return type(e)(e.var, e.size, _map_index(e.body, f), _map_index(e.init, f))
    if isinstance(e, Select):
        return Select(f(e.i), f(e.j), _map_index(e.a, f), _map_index(e.b, f))
    raise TypeError(e)


def _strip(src: str) -> str:
    """Remove comments exactly as C does: one left-to-right scan.  Anything
    that could make a C compiler see other text than we do is refused."""
    if not src.isascii():
        raise Reject("non-ASCII character")
    for bad, why in (("#", "no preprocessor"), ("\\", "no backslashes (line continuations)"),
                     ("??", "no trigraphs"), ("%:", "no digraphs"), ("<%", "no digraphs"),
                     ("%>", "no digraphs"), ("<:", "no digraphs"), (":>", "no digraphs"),
                     ("\r", "no carriage returns"), ("\f", "no form feeds"), ("\v", "no vertical tabs")):
        if bad in src:
            raise Reject(why)
    out, pos = [], 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            pos = len(src) if end < 0 else end
            out.append(" ")
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            if end < 0:
                raise Reject("unterminated comment")
            pos = end + 2
            out.append(" ")
        else:
            out.append(src[pos])
            pos += 1
    return "".join(out)


def signatures(src: str) -> list[tuple[str, list[str], int]]:
    """(kernel name, the buffers it reads in parameter order, element count)."""
    parser = _Parser(_tokens(_strip(src)))
    out = []
    while parser.peek() is not None:
        name, params, n, _ = parser.kernel()
        out.append((name, [p[2] for p in params[1:]], n))
    return out


def lift(src: str, spec: Program) -> Program:
    """Lift CUDA source into a program with the spec's inputs and outputs.

    Outputs have the declared interface shape. Private buffers may choose their layout.  Raises `Reject` if any kernel is
    outside the subset.
    """
    directives = {}
    for m in _DIRECTIVE.finditer(src):
        nxt = re.compile(r"__global__\s+void\s+(\w+)").search(src, m.end())
        if nxt:
            directives[nxt.group(1)] = tuple(int(x) for x in m.group(1).split())
    parser = _Parser(_tokens(_strip(src)))

    shapes = {i.name: i.shape for i in spec.inputs}
    kinds = {i.name: i.kind for i in spec.inputs}
    bounds = {i.name: i.bound for i in spec.inputs}
    spec_shapes = {d.name: d.shape for d in spec.defs}
    defs: list[Def] = []
    while parser.peek() is not None:
        name, params, n, stmts = parser.kernel()
        if name in shapes or name in RESERVED:
            raise Reject(f"{name}: a kernel is named after the buffer it writes; this name is taken")
        if not params or params[0] != (False, "float", "out"):
            raise Reject(f"{name}: the first parameter is `float* out`")
        mine_shapes, mine_kinds = {}, {}
        for const, ty, pname in params[1:]:
            if not const:
                raise Reject(f"{name}: input buffer {pname} must be const")
            if pname not in shapes or pname in mine_shapes or pname in RESERVED:
                raise Reject(f"{name}: {pname} is not an input or the output of an earlier kernel")
            if kinds[pname] != ("index" if ty == "int" else "real"):
                raise Reject(f"{name}: {pname} is a {kinds[pname]} buffer")
            mine_shapes[pname], mine_kinds[pname] = shapes[pname], kinds[pname]
        if name in spec.outputs:
            shape = spec_shapes[name]
            if name in directives and directives[name] != shape:
                raise Reject(f"{name}: the spec says shape {list(shape)}")
        else:
            # Older CUDA omits layout directives for same-named buffers. Use
            # that compatible layout as a hint only; the memory is flat.
            hint = spec_shapes.get(name, (n,))
            shape = directives.get(name, hint if core._size(hint) == n else (n,))
        if core._size(shape) != n or any(s < 1 for s in shape):
            raise Reject(f"{name}: guard is i >= {n}, but shape {list(shape)} has {core._size(shape)} elements")
        if not stmts or stmts[-1][0] != "store" or stmts[-1][1] != "out" or stmts[-1][2] != ("var", "i"):
            raise Reject(f"{name}: the last statement must be `out[i] = ...;`")
        lf = _Lifter(name, mine_shapes, mine_kinds, n, bounds)
        lf.run(stmts[:-1], None, {"i"})
        flat = Def(name, ("i",), (n,), lf.fx(stmts[-1][3]))
        d = _layout(Def(name, ("i",), shape, flat.body), mine_shapes, bounds)
        shapes[name], kinds[name] = shape, "real"
        defs.append(d)
    missing = [o for o in spec.outputs if o not in {d.name for d in defs}]
    if missing:
        raise Reject(f"no kernel computes {', '.join(missing)}")
    prog = Program(list(spec.inputs), defs, list(spec.outputs))
    return core.normalize(prog)
