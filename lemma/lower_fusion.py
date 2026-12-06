"""Bend certificates for eager sequence programs. This module is untrusted.

First normalize the value of each source scope: a sequence is an eager
tabulation, with a proof for each index below its length. Then project the
resulting tensor DAG and each candidate equation into shared scalar functions.
Only the final instantiation uses Kernel.value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import core, prove
from .lower_claim import MODEL, _layout, _size
from .lower_glue import IMPORTS, _congruence, _Eq, _list, _same
from .lower_structured import prim
from .source import Unsupported

VAL = "Lw.Val"
TEN = "Lw.Ten"
LIST = "+List<Lw.Val>"
REFL = "{==}"
VARS = re.compile(r"\bu\d+\b")


def call(name, *args):
    return name + "(" + ", ".join(args) + ")"


def equality(a, b, ty):
    return f"{{{a} == {b} : {ty}}}"


def lift(eq, f, a, b):
    return _congruence(f, [eq], a, b)


def offset(x):
    m = re.fullmatch(r"(\d+)n(?:\+(.+))?", x)
    return (int(m[1]), m[2] or "") if m else (0, x)


def shift(k, x):
    n, base = offset(x)
    n += k
    return (f"{n}n+" if n else "") + base if base else f"{n}n"


def subst(s, env):
    return VARS.sub(lambda m: env.get(m[0], m[0]), s)


def summands(s):
    if s.startswith("Nat.add("):
        body = s[len("Nat.add(") : -1]
        level = 0
        for i, c in enumerate(body):
            if c == "," and not level:
                return body[:i], body[i + 1 :].strip()
            level += (c == "(") - (c == ")")
    return None


@dataclass(frozen=True)
class Val:
    kind: str
    data: tuple = ()

    def put(self, var, x):
        def sub(a):
            if isinstance(a, Val):
                return a.put(var, x)
            if isinstance(a, tuple):
                return tuple(map(sub, a))
            if isinstance(a, str):
                s = subst(a, {var: x})
                while m := re.search(r"(\d+)n\+(\d+)n", s):
                    s = s[: m.start()] + str(int(m[1]) + int(m[2])) + "n" + s[m.end() :]
                return s
            return a

        return Val(self.kind, sub(self.data))

    def text(self):
        match self.kind:
            case "none":
                return "Lw.VNone{}"
            case "int":
                return f"Lw.VInt{{{self.data[0]}}}"
            case "tuple":
                return "Lw.VTup{" + _list([x.text() for x in self.data]) + "}"
            case "ten":
                return "Lw.VTen{" + _list(self.data[0]) + ", " + self.ten() + "}"
            case "seq":
                return "Lw.VSeq{" + self.tab() + "}"
        raise Unsupported(self.kind)

    def ten(self):
        _, i, args = self.data
        return call(f"ten_{i}", "~n", *args)

    def fun(self):
        _, var, row = self.data
        return f"~(+{var} => {row.text()})"

    def tab(self):
        return call("S.tab", self.fun(), self.data[0])

    def at(self, k):
        _, v, row = self.data
        return row.put(v, k)


def integer(i):
    return Val("int", (i,))


@dataclass
class Normal:
    v: Val
    raw: str
    proof: str = REFL


class Fusion:
    def __init__(self, c):
        self.c = c
        self.out = [*IMPORTS[:-1], "import ./LowerLemmas.bend as S", ""]
        self.nodes = c.src.emit(c.cid, c.sid)[1]
        self.serial = 0
        self.scope = []
        self.tensors = []
        self.scalar_defs = {}
        self.canon_tensors = {}
        self.hyps = [
            (a, t)
            for a, t in c.hyps
            if a in ("add_zero", "add_comm", "mul_one", "mul_comm", "max_comm", "index_div", "index_mod")
            or a.startswith(("recip_const_", "neg_const_", "lit_", "span_"))
        ]
        self.sparams = [("n", "Nat -> Nat")] + [(a, t) for a, t in self.hyps if a.startswith(("lit_", "span_"))]
        self.params = prove.PRE + self.hyps
        self.family = self.params + [
            ("d", prove.FAMILY),
            ("eqs", f"@+i: Nat -> K.Holds({prove.PRE_ARGS}, ~d, C.cand(), i, 0n)"),
        ]
        self.frames = {}
        self.normal = {}
        self.points = {}
        self.steps = {}
        self.state_params = []
        self.recurring = {}
        self.scan_steps = {}

    def fresh(self):
        self.serial += 1
        return f"u{self.serial}"

    def variables(self, names):
        return [("+" + k, "+List<Lw.Ten>" if k in self.state_params else "Nat") for k in names]

    def define(self, name, params, variables, ty, body):
        decl = [f"~{a}: {t}" for a, t in params] + [f"{a}: {t}" for a, t in variables]
        self.out += [f"def {name}({', '.join(decl)}) -> {ty}:", *("  " + x for x in body.splitlines()), ""]
        return call(name, *["~" + a for a, _ in params], *[a.lstrip("+") for a, _ in variables])

    def size(self, d):
        return f"{d}n" if d in self.c.src.literals else f"n({self.c.sid[d]}n)"

    def rawsize(self, d):
        return f"n({self.c.sid[d]}n)" if d else "0n"

    def size_eq(self, d):
        a, b = self.rawsize(d), self.size(d)
        return _Eq(a, b, REFL if a == b else f"lit_{d}")

    def code(self, e, owner):
        return "C." + self.nodes[owner, e] + "()"

    def frame(self, env):
        """Share persistent lexical environments between expression proofs."""
        if not env:
            return "[]"
        head, *rest = env
        if not isinstance(head, Val):
            return f"({head} <> {self.frame(rest)})"
        key = tuple(env)
        if key not in self.frames:
            tail = self.frame(rest)
            args = list(dict.fromkeys(VARS.findall(head.text() + tail)))
            # Variables bound by a tabulation in the head are local to it.
            args = [v for v in args if v in self.state_params or any(v == k for k, _ in self.scope)]
            self.frames[key] = self.define(
                f"frame_{len(self.frames)}",
                [("n", "Nat -> Nat")],
                self.variables(args),
                LIST,
                f"{head.text()} <> {tail}",
            )
        return self.frames[key]

    def execute(self, e, owner, env):
        return call("Lw.execute", "~n", f"C.fns_{max(owner, 0)}()", self.code(e, owner), self.frame(env))

    def limits(self):
        return self.variables(self.state_params + [k for k, _ in self.scope]) + [
            (f"h{k}", f"S.Le(1n+{k}, {n})") for k, n in self.scope
        ]

    def le(self, a, b):
        if a == b:
            return f"S.refl({a})"
        ac, av = offset(a)
        bc, bv = offset(b)
        common = min(ac, bc)
        if common:
            return self.le(shift(-common, a), shift(-common, b))
        if a == "0n":
            return "Unit{}"
        if av == bv and ac <= bc:
            pf = call("S.refl", a)
            for i in range(bc - ac):
                pf = call("S.weaken", a, shift(i, a), pf)
            return pf
        for k, n in reversed(self.scope):
            if av == k:
                if ac:
                    # Add the same number of successors to the binder bound.
                    mid = shift(ac - 1, n)
                    if mid == b:
                        return "h" + k
                    return call("S.trans", a, mid, b, "h" + k, self.le(mid, b))
                end = shift(1, b)
                if n == end:
                    return "h" + k
                return call("S.trans", shift(1, a), n, end, "h" + k, self.le(n, end))
        # A fixed-size comparison with one or more table entries.
        return self.nat_fact(a, b, True)

    def nat_fact(self, a, b, le=False):
        def fixed(x):
            c, base = offset(x)
            for d in self.c.sid:
                if self.size(d) == base:
                    return d + c
            return None if base else c

        def normalize(x):
            c, base = offset(x)
            val = fixed(base) if base else 0
            if c and val and val + c in self.c.sid:
                total = self.shape_sum(c, val)
                if total:
                    return _Eq(x, total.right, total.proof)
            return _same(x)

        if le and (lo := fixed(a)) is not None and (hi := fixed(b)) is not None and lo <= hi:
            left, right = normalize(a), normalize(b)
            if left.right == right.right:
                p = call("S.refl", left.right)
            elif lo > 0 and lo < hi and (total := self.shape_sum(lo, hi - lo)):
                p = call("S.le_sum", left.right, self.size(hi - lo))
                p = f"(%{total.proof} : S.Le({left.right},_); {p})"
            else:
                p = None
            if p is not None:
                if left.proof != REFL:
                    p = f"(%{left.sym('Nat').proof} : S.Le(_,{right.right}); {p})"
                if right.proof != REFL:
                    p = f"(%{right.sym('Nat').proof} : S.Le({a},_); {p})"
                return p
        ty = f"S.Le({a}, {b})" if le else equality(a, b, "Nat")
        transports = []
        for d in self.c.sid:
            n = self.rawsize(d)
            if n in ty and d <= prove.SMALL:
                before = ty
                ty = ty.replace(n, f"{d}n")
                # Build a transport back from the concrete statement.
                transports.append(f"%Equal.sym(Nat,{n},{d}n,lit_{d}) : {before.replace(n, '_')}")
        pf = "Unit{}" if le else REFL
        for transport in reversed(transports):
            pf = f"({transport}; {pf})"
        return pf

    def shape_sum(self, a, b):
        lo, hi = sorted((a, b))
        if (lo, hi, a + b) not in self.c.src.spans:
            return None
        eq = _congruence(
            lambda x, y: call("Nat.add", x, y),
            [self.size_eq(a).sym("Nat"), self.size_eq(b).sym("Nat")],
            "Nat",
            "Nat",
        )
        if a != lo:
            eq = eq.then(
                _Eq(
                    eq.right,
                    call("Nat.add", self.rawsize(lo), self.rawsize(hi)),
                    call("Lem.add_comm", self.rawsize(a), self.rawsize(b)),
                ),
                "Nat",
            )
        span = f"span_{self.c.sid[lo]}_{self.c.sid[hi]}"
        return eq.then(_Eq(eq.right, self.rawsize(a + b), span), "Nat").then(self.size_eq(a + b), "Nat")

    def upper(self, x):
        k, v = offset(x)
        if not v:
            return k
        if v.startswith("n("):
            return k + next(d for d in self.c.sid if self.rawsize(d) == v)
        for t, n in self.scope:
            if t == v:
                return k + max(0, self.upper(n) - 1)
        if parts := summands(v):
            return k + sum(self.upper(s) for s in parts)
        return prove.MAX_LITERAL

    def merge_terms(self, a, b):
        plus = lambda x, y: call("Nat.add", x, y)
        if pair := summands(a):
            x, y = pair
            start = _Eq(plus(a, b), plus(x, plus(y, b)), call("Lem.add_assoc_nat", x, y, b))
            tail = self.merge_terms(y, b)
            return start.then(lift(tail, lambda z: plus(x, z), "Nat", "Nat"), "Nat").then(
                self.merge_terms(x, tail.right), "Nat"
            )
        if pair := summands(b):
            x, y = pair
            if a > x:
                start = _Eq(plus(a, b), plus(x, plus(a, y)), call("S.add_swap", a, x, y))
                return start.then(lift(self.merge_terms(a, y), lambda z: plus(x, z), "Nat", "Nat"), "Nat")
        elif a > b:
            return _Eq(plus(a, b), plus(b, a), call("Lem.add_comm", a, b))
        return _same(plus(a, b))

    def add(self, x, y):
        lhs = call("Nat.add", x, y)
        k, v = offset(x)
        l, w = offset(y)
        if not v:
            return _Eq(lhs, shift(k, y))
        if not w:
            return _Eq(lhs, shift(l, x), call("Lem.add_comm", x, y))
        terms = self.merge_terms(v, w)
        front = _Eq(
            lhs,
            shift(k + l, call("Nat.add", v, w)),
            lift(
                _Eq(call("Nat.add", v, y), shift(l, call("Nat.add", v, w)), call("S.add_swap", v, f"{l}n", w)),
                lambda z: shift(k, z),
                "Nat",
                "Nat",
            ).proof
            if l
            else REFL,
        )
        return front.then(lift(terms, lambda z: shift(k + l, z), "Nat", "Nat"), "Nat")

    def multiple(self, x, n):
        out = _same("0n")
        for _ in range(n):
            out = lift(out, lambda v: call("Nat.add", x, v), "Nat", "Nat").then(self.add(x, out.right), "Nat")
        return out

    def sub(self, x, y):
        lhs = call("Nat.sub", x, y)
        k, v = offset(x)
        l, w = offset(y)
        if not w and k >= l:
            r = shift(-l, x)
            return _Eq(lhs, r, call("S.sub_zero", r) if v and k == l else REFL)
        if not v and not w:
            return _Eq(lhs, str(max(0, k - l)) + "n")
        for d in self.c.sid:
            if x == self.size(d):
                for a in self.c.sid:
                    if y == self.size(a) and d > a and (total := self.shape_sum(a, d - a)):
                        eq = lift(total.sym("Nat"), lambda z: call("Nat.sub", z, y), "Nat", "Nat")
                        z = self.size(d - a)
                        return eq.then(_Eq(eq.right, z, call("S.sub_sum", y, z)), "Nat")
        return _same(lhs)

    def tensor(self, op, shape, args=(), data=None):
        # A tensor definition abstracts the loop counters at its construction.
        # Instantiating one row merely substitutes those indices in the reference.
        text = repr((shape, args, data))
        vars_ = tuple(dict.fromkeys(VARS.findall(text)))
        key = (op, tuple(shape), tuple(args), data)
        if key in self.canon_tensors:
            return self.canon_tensors[key]
        i = len(self.tensors)
        self.tensors.append((op, tuple(args), data, vars_, tuple(shape)))
        if op == "param":
            prev, slot = data
            term = call("S.ten_at", prev, f"{slot}n")
        elif op == "stored":
            name, slot, k = data
            term = call("S.ten_at", call(name, "~n", k), f"{slot}n")
        elif op == "fold":
            maximum, swapped, n, var = data
            bodyarg = args[1]
            # The summation variable belongs only to its summand.
            vars_ = tuple(v for v in vars_ if v != var)
            self.tensors[i] = (op, tuple(args), data, vars_, tuple(shape))
            rows = call("S.tab", f"~(+{var} => {bodyarg.text()})", n)
            term = call("Lw.fold_vals", _boolean(maximum), _boolean(swapped), rows, args[0].ten())
        else:
            tag = {"const": "Const", "input": "Input", "idx": "Idx", "sumall": "SumAll"}.get(op, op.capitalize())
            parts = [x.ten() for x in args]
            if op in ("const", "input"):
                parts = [f"{self.c.cid[data] if op == 'const' else data}n"]
            elif op == "fn":
                parts.insert(0, f"{data}n")
            elif op == "broadcast":
                pad, mask = data
                parts += [f"{pad}n", _list(list(map(_boolean, mask)))]
            elif op == "view":
                parts.append(_layout(data, self.c.sid))
            elif op == "idx":
                axis, j = data
                parts += [f"{axis}n", j]
            elif op == "slice":
                axis, k = data
                parts += [f"{axis}n", self.rawsize(k)]
            elif op == "linear":
                parts += [_size(data, self.c.sid)]
            elif op == "sum":
                axis, n, keep = data
                parts += [f"{axis}n", _size(n, self.c.sid), _boolean(keep)]
            elif op == "sumall":
                parts += [_list([_size(n, self.c.sid) for n in data])]
            term = "Lw.T" + tag + "{" + ", ".join(parts) + "}"
        self.define(f"ten_{i}", [("n", "Nat -> Nat")], self.variables(vars_), TEN, term)
        val = Val("ten", (tuple(shape), i, vars_))
        self.canon_tensors[key] = val
        return val

    def tensor_op(self, e, a, b):
        ds, term = e.data
        shape = tuple(self.size(d) if type(d) is int else (b if d[0] else a).data[0][d[1]] for d in ds)

        def read(x):
            if x.op == "get":
                return (a, b)[x.data]
            data = x.data
            if x.op == "idx":
                axis, (kind, offset) = data
                data = (axis, b.data[0] if kind == "counter" else self.rawsize(offset))
            return self.tensor(x.op, shape, tuple(map(read, x.args)), data)

        return read(term)

    def primitive(self, e, a, b):
        op = e.op
        if op == "tensor":
            return self.tensor_op(e, a, b), REFL
        if op == "pack":
            return Val("tuple", (a, *b.data)), REFL
        if op == "prefix":
            sh, i, args = a.data
            sh = (*sh[: e.data], b.data[0], *sh[e.data + 1 :])
            return Val("ten", (sh, i, args)), REFL
        if op == "axis":
            return integer(a.data[0][e.data]), REFL
        if op == "len":
            n, _, _ = a.data
            eq = _Eq(call("Lw.length", a.tab()), n, call("S.len_tab", a.fun(), n))
            return integer(n), lift(eq, lambda x: f"Lw.VInt{{{x}}}", "Nat", VAL).proof
        if op in ("plus", "minus"):
            change = (self.add if op == "plus" else self.sub)(a.data[0], b.data[0])
            return integer(change.right), lift(change, lambda x: f"Lw.VInt{{{x}}}", "Nat", VAL).proof
        if op == "range":
            start, count = a.data[0], b.data[0]
            k = self.fresh()
            eq = self.add(k, start)
            seq = Val("seq", (count, k, integer(eq.right)))
            row = lift(eq, lambda x: f"Lw.VInt{{{x}}}", "Nat", VAL)
            pf = call("S.range_tab", seq.fun(), count, start, f"(+{k} => {row.proof})")
            return seq, self.sequence_eq(call("Lw.range", count, start), seq, pf)
        if op == "nth" and a.kind == "tuple":
            ix = int(b.data[0].removesuffix("n"))
            return a.data[ix], REFL
        n, var, row = a.data if a.kind == "seq" else (None, None, None)
        if op in ("nth", "fromend"):
            pos = b.data[0]
            movement = REFL
            if op == "fromend":
                length = _Eq(call("Lw.length", a.tab()), n, call("S.len_tab", a.fun(), n))
                eq = lift(length, lambda x: call("Nat.sub", x, pos), "Nat", "Nat").then(self.sub(n, pos), "Nat")
                movement = lift(eq, lambda x: call("Lw.nth", a.tab(), x), "Nat", VAL)
                pos = eq.right
            v = a.at(pos)
            pf = call("S.nth_tab", a.fun(), n, pos, self.le(shift(1, pos), n))
            if movement != REFL:
                pf = movement.then(_Eq(movement.right, v.text(), pf), VAL).proof
            return v, pf
        if op == "slice":
            start, count = (v.data[0] for v in b.data)
            k = self.fresh()
            pos = self.add(start, k)
            v = Val("seq", (count, k, a.at(pos.right)))
            total = self.add(start, count)
            bound = self.le(total.right, n)
            if total.proof != REFL:
                bound = f"(%{total.sym('Nat').proof} : S.Le(_, {n}); {bound})"
            pf = call("S.slice_tab", a.fun(), start, count, n, bound)
            # If this slice holds at most one element, the canonical row has
            # index zero, including in an empty tail of a varying reduction.
            before = v
            if self.upper(count) <= 1:
                v = Val("seq", (count, k, v.at("0n")))
            if pos.proof != REFL or v != before:
                f = f"~(+{k} => {a.at(pos.left).text()})"
                eq = lift(pos, lambda x: a.at(x).text(), "Nat", VAL)
                proof = eq.proof
                if before != v:
                    self.scope.append((k, count))
                    unit = call("S.unit_index", k, self.le(shift(1, k), "1n"))
                    self.scope.pop()
                    constant = _Eq(k, "0n", unit)
                    proof = eq.then(lift(constant, lambda x: before.at(x).text(), "Nat", VAL), VAL).proof
                raw = call("Lw.slice_vals", a.tab(), start, count)
                mid = call("S.tab", f, count)
                ext = call("S.tab_ext", f, v.fun(), count, f"(+{k} => h{k} => {proof})")
                pf = _Eq(raw, mid, pf).then(_Eq(mid, v.tab(), ext), LIST).proof
            return v, self.sequence_eq(call("Lw.slice_vals", a.tab(), start, count), v, pf)
        if op == "singleton":
            v = Val("seq", (n, var, Val("tuple", (row,))))
            f = "~(+v => Lw.VTup{[v]})"
            pf = call("S.map_tab", a.fun(), f, v.fun(), n, "(+i => h => {==})")
            return v, self.sequence_eq(call("Lw.map_vals", f, a.tab()), v, pf)
        if op == "zip":
            v = Val("seq", (n, var, Val("tuple", (row, *b.at(var).data))))
            pf = call("S.zip_tab", a.fun(), b.fun(), n)
            return v, self.sequence_eq(call("Lw.zip_vals", a.tab(), b.tab()), v, pf)
        if op == "reduce":
            n, k, row = b.data
            maximum, swapped = e.data
            v = self.tensor("fold", a.data[0], (a, row), (maximum, swapped, n, k))
            return v, REFL
        raise Unsupported(f"no fusion for {op}")

    def sequence_eq(self, left, v, pf):
        return call("S.sequence", "~(" + left + ")", "~(" + v.tab() + ")", pf)

    def rewrite(self, child, fn, result, proof):
        if child.proof == REFL:
            return proof
        return call(
            "S.rewrite_val",
            f"~(+z => {fn('z')})",
            "~(" + child.raw + ")",
            "~(" + child.v.text() + ")",
            "~(" + result.text() + ")",
            child.proof,
            proof,
        )

    def evaluate(self, e, owner, env):
        key = (e, owner, tuple(env), tuple(self.scope), tuple(self.state_params))
        if key not in self.normal:
            self.normal[key] = self.evaluate_node(e, owner, env)
        return self.normal[key]

    def evaluate_node(self, e, owner, env):
        raw = self.execute(e, owner, env)
        proof = REFL
        if e.op == "none":
            v = Val("none")
        elif e.op == "emptytuple":
            v = Val("tuple")
        elif e.op == "emptyseq":
            v = Val("seq", ("0n", self.fresh(), Val("none")))
        elif e.op == "var":
            v = env[e.data]
        elif e.op == "int":
            v = integer(self.size(e.data))
        elif e.op == "slot":
            v = integer(f"{e.data}n")
        elif e.op == "real":
            v = self.tensor("const", (), data=e.data)
        elif e.op == "input":
            i, sh = e.data
            v = self.tensor("input", list(map(self.size, sh)), data=i)
        elif e.op in ("let", "call"):
            arg = self.evaluate(e.args[0], owner, env)
            if e.op == "let":
                body = e.args[1]
                cont = lambda z: self.execute(body, owner, [z, *env])
                tail = self.evaluate(body, owner, [arg.v, *env])
            else:
                cont = lambda z: call("Lw.invoke", "~n", f"C.fns_{e.data + 1}()", "0n", call("Lw.items", z))
                tail = self.evaluate(self.c.src.functions[e.data], e.data, list(arg.v.data))
            v = tail.v
            proof = self.rewrite(arg, cont, v, tail.proof)
        elif e.op == "carryfold":
            v, proof = self.carryfold(e, owner, env)
        elif e.op in ("map", "appendfold"):
            arg = self.evaluate(e.args[0], owner, env)
            body = e.args[1]
            n, _, _ = arg.v.data
            k = self.fresh()
            once = self.upper(n) <= 1
            self.scope.append((k, n))
            point = self.evaluate(body, owner, [arg.v.at("0n" if once else k), *env])
            pf = point.proof
            if once:
                unit = call("S.unit_index", k, self.le(shift(1, k), "1n"))
                at = self.execute(body, owner, [arg.v.at("_").text(), *env])
                pf = f"(%Equal.sym(Nat,{k},0n,{unit}) : {equality(at, point.v.text(), VAL)}; {pf})"
            self.scope.pop()
            v = Val("seq", (n, k, point.v))
            f = f"~(+item => {self.execute(body, owner, ['item', *env])})"

            def batch(xs):
                return call(
                    "Lw.batch",
                    "~n",
                    f"C.fns_{owner}()",
                    self.code(body, owner),
                    call("Lw.frames", self.frame(env), xs),
                )

            pf = call(
                "S.batch_tab",
                f"~(+vs => {batch('vs')})",
                f,
                "~{==}",
                "~(+v => +vs => {==})",
                arg.v.fun(),
                v.fun(),
                n,
                f"(+{k} => h{k} => {pf})",
            )
            proof = self.sequence_eq(batch(arg.v.tab()), v, pf)
            proof = self.rewrite(arg, lambda z: "Lw.VSeq{" + batch(call("Lw.items", z)) + "}", v, proof)
        else:
            a, b = (self.evaluate(x, owner, env) for x in e.args)
            v, proof = self.primitive(e, a.v, b.v)
            op = prim(e, self.c.cid, self.c.sid, self.c.src.literals)
            apply = lambda x, y: call("Lw.apply", "~n", op, x, y)
            proof = self.rewrite(b, lambda z: apply(a.v.text(), z), v, proof)
            proof = self.rewrite(a, lambda z: apply(z, b.raw), v, proof)
        if proof != REFL:
            proof = self.define(
                f"source_{len(self.normal)}",
                self.sparams + [(k.lstrip("+"), t) for k, t in self.limits()],
                [],
                equality(raw, v.text(), VAL),
                proof,
            )
        return Normal(v, raw, proof)

    def carryfold(self, e, owner, env):
        source, initial, body = e.args
        seq = self.evaluate(source, owner, env)
        seed = self.evaluate(initial, owner, env)
        n = seq.v.data[0]
        k, prev = self.fresh(), self.fresh()
        name = f"state_{k}"
        self.scope.append((k, n))
        # Abstract the previous tensor tuple before defining the recurrence.
        # Its construction refers only to the smaller state and the current item.
        self.state_params.append(prev)
        params = Val(
            "tuple",
            tuple(self.tensor("param", a.data[0], data=(prev, slot)) for slot, a in enumerate(seed.v.data)),
        )
        update = self.evaluate(body, owner, [params, seq.v.at(k), *env]).v.data[0]
        self.state_params.pop()
        initial_list = _list([x.ten() for x in seed.v.data])
        next_list = _list([x.ten() for x in update.data])
        self.define(
            name,
            [("n", "Nat -> Nat")],
            [("+count", "Nat")],
            "+List<Lw.Ten>",
            f"match count:\n  case 0n: {initial_list}\n  case 1n+{k}:\n    +{prev} = {name}(~n,{k})\n    {next_list}",
        )

        states = Val(
            "tuple",
            tuple(self.tensor("stored", a.data[0], data=(name, slot, k)) for slot, a in enumerate(seed.v.data)),
        )
        after = self.evaluate(body, owner, [states, seq.v.at(k), *env])
        self.scope.pop()
        updates, row = after.v.data
        for st, a, b in zip(states.data, seed.v.data, updates.data, strict=True):
            self.recurring[st.data[1]] = (k, st, a, b)
        rows = Val("seq", (n, k, row))
        result = Val("tuple", (states.put(k, n), rows))

        def run(xs, state):
            return call(
                "Lw.run_jobs",
                "~n",
                f"C.fns_{owner}()",
                self.code(body, owner),
                call("Lw.frames", self.frame(env), xs),
                "Lw.Carry{" + state + "}",
            )

        proof = call(
            "S.scan_tab",
            f"~(+vs => +s => {run('vs', 's')})",
            f"~(+s => +v => {self.execute(body, owner, ['s', 'v', *env])})",
            "~(+s => {==})",
            "~(+v => +vs => +s => {==})",
            seq.v.fun(),
            f"~(+{k} => {states.text()})",
            rows.fun(),
            n,
            f"(+{k} => h{k} => {after.proof})",
        )
        proof = self.rewrite(seed, lambda s: run(seq.v.tab(), s), result, proof)
        proof = self.rewrite(seq, lambda v: run(call("Lw.items", v), seed.raw), result, proof)
        return result, proof

    def intern(self, text):
        """Hash-cons scalar functions modulo renaming of their free indices."""
        text = _clean(text)
        vars_ = list(dict.fromkeys(VARS.findall(text)))
        keys = [f"i{k}" for k in range(len(vars_))]
        body = subst(text, dict(zip(vars_, keys)))
        if body not in self.scalar_defs:
            name = self.scalar_defs[body] = f"scalar_{len(self.scalar_defs)}"
            model = [p for p in prove.PRE if p[0] not in ("ix", "io")]
            self.define(name, model, [("+" + k, "Nat") for k in keys], "R", body)
        return call(self.scalar_defs[body], MODEL, *vars_)

    def const(self, v):
        return "c(" + str(self.c.cid[v]) + "n)"

    def scalar_op(self, op, *es):
        fn = lambda *xs: call(op, *xs) if op in ("add", "mul", "neg") else call("fn", f"{prove.FN_CODE[op]}n", *xs)
        eq = _congruence(fn, es)
        xs = [e.right for e in es]
        zero, one = self.const(0), self.const(1)
        if op == "add" and xs[0] == zero:
            return eq.then(
                _Eq(
                    eq.right,
                    xs[1],
                    call("Lem.zero_add", "~R", "~add", "~(" + zero + ")", "~add_comm", "~add_zero", xs[1]),
                )
            )
        if op == "add" and xs[1] == zero:
            return eq.then(_Eq(eq.right, xs[0], call("add_zero", xs[0])))
        if op == "mul" and xs[1] == one:
            return eq.then(_Eq(eq.right, xs[0], call("mul_one", xs[0])))
        if op == "mul" and xs[0] == one:
            return eq.then(_Eq(eq.right, call("mul", xs[1], one), call("mul_comm", one, xs[1]))).then(
                _Eq(call("mul", xs[1], one), xs[1], call("mul_one", xs[1]))
            )
        if op in ("recip", "neg"):
            for v, i in self.c.cid.items():
                if xs[0] == self.const(v):
                    r = core.exact_reciprocal(v) if op == "recip" else -v
                    name = f"{op}_const_{i}"
                    if r in self.c.cid and any(a == name for a, _ in self.hyps):
                        return eq.then(_Eq(eq.right, self.const(r), name))
        return _Eq(eq.left, self.intern(eq.right), eq.proof)

    def reduction(self, count, init, body, maximum=False):
        k = self.fresh()
        combine = "~(+a => +b => add(b, fn(4n, add(a, neg(b)))))" if maximum else "~add"

        def total(z, f, k, m):
            return call("P.sum", "~R", combine, "~(" + z + ")", f"~(+{k} => {f})", m)

        if count.right == "0n" and count.proof == REFL:
            return init
        # The unnormalized body occurs in the transport on the size. At a
        # unit size its actual contribution is the body evaluated at zero.
        term = body(k)
        ch = lift(count, lambda m: total(init.left, term.left, k, m), "Nat", "R")
        if count.right == "0n":
            return ch.then(init)
        if count.right == "1n":
            item = body("0n")
            a, b = init, item
            step = (
                self.scalar_op("add", a, b)
                if not maximum
                else self.scalar_op(
                    "add", b, self.scalar_op("relu", self.scalar_op("add", a, self.scalar_op("neg", b)))
                )
            )
            return ch.then(step)
        right = total(init.right, term.right, k, count.right)
        pf = REFL
        if init.proof != REFL or term.proof != REFL:
            pf = call(
                "K.sum_ext",
                "~R",
                combine,
                "~(" + init.left + ")",
                "~(" + init.right + ")",
                f"~(+{k} => {term.left})",
                f"~(+{k} => {term.right})",
                "~(" + init.proof + ")",
                f"~(+{k} => {term.proof})",
                count.right,
            )
        # Each summand is already a scalar function. Its bound index is
        # local, and the same index name can be used in every closed sum.
        named = right.replace(f"+{k} =>", "+index =>")
        named = subst(named, {k: "index"})
        return ch.then(_Eq(ch.right, self.intern(named), pf))

    def point(self, v, at):
        _, i, args = v.data
        if i in self.recurring:
            var, _, seed, update = self.recurring[i]
            (k,) = args
            lhs = call("Lw.teval", MODEL, v.ten(), _list(at))
            c, _ = offset(k)
            if k == "0n":
                return _same(lhs).then(self.point(seed, at))
            if c:
                # Normalize one successor, not a specialization-sized history.
                return _same(lhs).then(self.point(update.put(var, shift(-1, k)), at))
            return _same(lhs)
        if i not in self.points:
            self.prove_point(i)
        vars_, right, name = self.points[i]
        indices = list(args) + list(at)
        lhs = call("Lw.teval", MODEL, v.ten(), _list(at))
        return _Eq(
            lhs,
            _clean(subst(right, dict(zip(vars_, indices, strict=True)))),
            call(name, *["~" + a for a, _ in self.params], *indices),
        )

    def prove_point(self, i):
        op, args, data, vs, shape = self.tensors[i]
        at = [self.fresh() for _ in shape]
        v = Val("ten", (shape, i, vs))
        lhs = call("Lw.teval", MODEL, v.ten(), _list(at))
        a = args[0] if args else None
        zero = _same(self.const(0))
        if op == "input":
            value = _same(call("t", f"{data}n", _list(at)))
        elif op == "const":
            value = _same(self.const(data))
        elif op == "broadcast":
            pad, mask = data
            value = self.point(a, [x if keep else "0n" for x, keep in zip(at[pad:], mask, strict=True)])
        elif op == "view":
            coords = []
            for axis, stride, modulus in data:
                pos = _same("0n" if axis is None else at[axis])
                for op, d in (("Nat.div", stride), ("Nat.mod", modulus)):
                    if d:
                        pos = _congruence(lambda x, y, op=op: call(op, x, y), [pos, self.size_eq(d)], "Nat", "Nat")
                coords.append(pos)
            eq = _congruence(lambda *xs: call("Lw.teval", MODEL, a.ten(), _list(xs)), coords, "Nat", "R")
            value = eq.then(self.point(a, [x.right for x in coords]))
        elif op == "idx":
            axis, k = data
            value = self.point(a, [*at[:axis], k, *at[axis:]])
        elif op == "slice":
            axis, k = data
            pos = self.add(at[axis], self.size(k))
            change = lift(self.size_eq(k), lambda x: call("Nat.add", at[axis], x), "Nat", "Nat").then(pos, "Nat")

            def picked(k):
                return self.point(a, [*at[:axis], k, *at[axis + 1 :]])

            value = lift(change, lambda x: picked(x).left, "Nat", "R").then(picked(pos.right))
        elif op == "linear":
            b = args[1]

            def item(k):
                return self.scalar_op("mul", self.point(b, [at[-1], k]), self.point(a, [*at[:-1], k]))

            value = self.reduction(self.size_eq(data), zero, item)
            law = call(
                "Lw.sum_linear", MODEL, a.ten(), b.ten(), _size(data, self.c.sid), _list(at), self.rawsize(data)
            )
            value = _Eq(lhs, value.left, law).then(value)
        elif op == "sum":
            axis, n, keep = data
            value = self.reduction(
                self.size_eq(n), zero, lambda k: self.point(a, [*at[:axis], k, *at[axis + keep :]])
            )
            law = call(
                "Lw.sum_axis",
                MODEL,
                a.ten(),
                f"{axis}n",
                _size(n, self.c.sid),
                _boolean(keep),
                _list(at),
                self.rawsize(n),
            )
            value = _Eq(lhs, value.left, law).then(value)
        elif op == "sumall":

            def grid(at):
                if len(at) == len(data):
                    return self.point(a, at)
                return self.reduction(self.size_eq(data[len(at)]), zero, lambda k: grid([*at, k]))

            value = grid([])
            dims = _list([_size(n, self.c.sid) for n in data])
            law = call("Lw.sum_grid", MODEL, a.ten(), dims, dims, call("Lw.first_size", "~n", dims), "[]")
            value = _Eq(lhs, value.left, law).then(value)
        elif op == "fold":
            maximum, swapped, n, var = data
            b = args[1]
            value = self.reduction(_same(n), self.point(a, at), lambda k: self.point(b.put(var, k), at), maximum)
            if swapped:
                combine = "~(+a => +b => add(b, fn(4n,add(a,neg(b)))))" if maximum else "~add"
                project = lambda x: call("Lw.teval", MODEL, x, _list(at))
                comm = call("max_comm" if maximum else "add_comm", project("b"), project("a"))
                law = call(
                    "S.project_rows",
                    "~R",
                    f"~(+v => Lw.teval({MODEL}, v, {_list(at)}))",
                    "~" + _boolean(maximum),
                    "~True{}",
                    combine,
                    f"~(+a => +b => {comm})",
                    "~(" + a.ten() + ")",
                    f"~(+{var} => {b.text()})",
                    n,
                )
            else:
                law = call(
                    "S.fold_max_eq_pmax" if maximum else "S.fold_sum_eq_psum",
                    MODEL,
                    "~(" + a.ten() + ")",
                    f"~(+{var} => {b.text()})",
                    _list(at),
                    n,
                )
            value = _Eq(lhs, value.left, law).then(value)
        else:
            es = [self.point(x, at) for x in args]
            if op == "sub":
                value = self.scalar_op("add", es[0], self.scalar_op("neg", es[1]))
            elif op == "div":
                value = self.scalar_op("mul", es[0], self.scalar_op("recip", es[1]))
            elif op == "max":
                x, y = es
                value = self.scalar_op(
                    "add", y, self.scalar_op("relu", self.scalar_op("add", x, self.scalar_op("neg", y)))
                )
            else:
                value = self.scalar_op(core.FNS[data] if op == "fn" else op, *es)
        name = f"point_{i}"
        vars_ = (*vs, *at)
        self.define(
            name, self.params, [("+" + k, "Nat") for k in vars_], equality(lhs, value.right, "R"), value.proof
        )
        self.points[i] = (vars_, value.right, name)

    def candidate_read(self, name, at):
        if name in self.c.tid:
            return _congruence(lambda *xs: call("t", f"{self.c.tid[name]}n", _list(xs)), at, "Nat", "R")
        place, vars_, right = self.steps[name]
        change = _congruence(lambda *xs: call("d", f"{place}n", _list(xs)), at, "Nat", "R")
        idx = [a.right for a in at]
        eq = change.then(
            _Eq(
                change.right,
                _clean(subst(right, dict(zip(vars_, idx, strict=True)))),
                call(f"step_{place}", *["~" + a for a, _ in self.family], *idx),
            )
        )
        if name in self.scan_steps:
            var, st, shape = self.scan_steps[name]
            row_at = [x if d != 1 else "0n" for x, d in zip(idx[1:], shape, strict=True)]
            return eq.then(self.point(st.put(var, idx[0]), row_at))
        return eq

    def index(self, e, env):
        match e:
            case core.IConst(v):
                return self.size_eq(v)
            case core.IVar(name):
                return _same(env[name])
            case core.IBin("+", a, b):
                a, b = self.index(a, env), self.index(b, env)
                return _congruence(lambda a, b: call("Nat.add", a, b), [a, b], "Nat", "Nat").then(
                    self.add(a.right, b.right), "Nat"
                )
            case core.IBin("*", a, core.IConst(factor) as b) if factor in self.c.src.literals:
                a, b = self.index(a, env), self.index(b, env)
                eq = _congruence(lambda a, b: call("Nat.mul", a, b), [a, b], "Nat", "Nat")
                comm = _Eq(eq.right, call("Nat.mul", b.right, a.right), call("Lem.mul_comm_nat", a.right, b.right))
                return eq.then(comm, "Nat").then(self.multiple(a.right, factor), "Nat")
            case core.IBin("//" | "%" as symbol, a, b):
                op = "div" if symbol == "//" else "mod"
                if op not in self.c.src.index_ops:
                    raise Unsupported("unexpected candidate index operation")
                a, b = self.index(a, env), self.index(b, env)
                eq = _congruence(
                    lambda x, y: call("io", "0n" if op == "div" else "1n", x, y), [a, b], "Nat", "Nat"
                )
                return eq.then(
                    _Eq(eq.right, call("Nat." + op, a.right, b.right), call("index_" + op, a.right, b.right)),
                    "Nat",
                )
            case _:
                raise Unsupported("unexpected candidate index")

    def expression(self, e, env):
        match e:
            case core.Const(v):
                return _same(self.const(v))
            case core.Read(name, idx):
                return self.candidate_read(name, [self.index(j, env) for j in idx])
            case core.Prev(indices):
                return self.previous([self.index(j, env) for j in indices])
            case core.Sum() | core.Max():
                count = self.index(core.size_expr(e.size), env)
                return self.reduction(
                    count,
                    self.expression(e.init, env),
                    lambda k: self.expression(e.body, {**env, e.var: k}),
                    isinstance(e, core.Max),
                )
            case core.Fn(name, a):
                return self.scalar_op(name, self.expression(a, env))
            case core.Neg(a):
                return self.scalar_op("neg", self.expression(a, env))
            case core.Add(a, b) | core.Mul(a, b):
                return self.scalar_op(type(e).__name__.lower(), self.expression(a, env), self.expression(b, env))
            case _:
                raise Unsupported("unexpected candidate expression")

    def scan(self, place, d, idx):
        j, *at = idx
        p = self.fresh()
        fixed = [a if dim != 1 else "0n" for a, dim in zip(at, d.shape[1:], strict=True)]
        args = ["~" + a for a, _ in self.family]

        def lhs(k, coords):
            return call("d", f"{place}n", _list([k, *coords]))

        def eqs(k):
            return f"eqs({place}n)({k})({_list(at)})"

        def env(k):
            return dict(zip(d.vars, [k, *at], strict=True))

        base = self.expression(d.body.base, env("0n"))
        for var, st, seed, update in self.recurring.values():
            if st.data[0] != tuple(map(self.size, d.shape[1:])):
                continue
            start = self.point(seed, fixed)
            if start.right != base.right:
                continue

            def previous(indices, st=st, var=var):
                eq = _congruence(lambda *xs: lhs(p, xs), indices, "Nat", "R")
                coords = [x.right for x in indices]
                projected = [x if dim != 1 else "0n" for x, dim in zip(coords, d.shape[1:], strict=True)]
                right = self.point(st.put(var, p), projected).left
                return eq.then(_Eq(eq.right, right, call("ih", *coords) if coords else "ih"))

            self.previous = previous
            step = self.expression(d.body.step, env(p))
            updated = self.point(update.put(var, p), fixed)
            if updated.right != step.right:
                continue

            def equation(k, read, source):
                return _Eq(lhs(k, at), read.left, eqs(k)).then(read).then(source.sym()).proof

            right = self.point(st.put(var, j), fixed).left
            goal = equality(lhs(j, at), right, "R")
            ih_type = "".join(f"@+{x}: Nat -> " for x in at) + subst(goal, {j: p})
            step_name = f"advance_{place}"
            self.define(
                step_name,
                self.family + [(p, "Nat"), ("ih", ih_type)],
                [("+" + k, "Nat") for k in at],
                subst(goal, {j: shift(1, p)}),
                equation(shift(1, p), step, updated),
            )
            rec = call(f"step_{place}", *args, p, *at)
            ih = "~(" + "".join(f"+{x} => " for x in at) + rec + ")"
            body = (
                f"match {j}:\n  case 0n: {equation('0n', base, start)}\n"
                f"  case 1n+{p}: {call(step_name, *args, '~' + p, ih, *at)}"
            )
            self.define(f"step_{place}", self.family, [("+" + k, "Nat") for k in idx], goal, body)
            self.steps[d.name] = (place, idx, right)
            self.scan_steps[d.name] = (var, st, d.shape[1:])
            return
        raise Unsupported("no matching source recurrence for a candidate scan")

    def derive(self):
        src = self.c.src
        args = self.evaluate(src.args, -1, [])
        result = self.evaluate(src.functions[-1], len(src.functions) - 1, list(args.v.data))
        for place, d in zip(reversed(range(len(self.c.candidate.program.defs))), self.c.candidate.program.defs):
            idx = [self.fresh() for _ in d.vars]
            if isinstance(d.body, core.Scan):
                self.scan(place, d, idx)
                continue
            value = self.expression(d.body, dict(zip(d.vars, idx)))
            lhs = call("d", f"{place}n", _list(idx))
            pf = _Eq(lhs, value.left, f"eqs({place}n)({_list(idx)})").then(value)
            self.define(
                f"step_{place}",
                self.family,
                [("+" + k, "Nat") for k in idx],
                equality(lhs, value.right, "R"),
                pf.proof,
            )
            self.steps[d.name] = (place, idx, value.right)
        axes = self.c.axes
        inside = [
            (f"in_{v}", f"{{Nat.is_lt({v}, {self.rawsize(d)}) == True{{}} : Bool}}")
            for v, d in zip(axes, src.row_shape)
        ]
        fixed = ["0n" if d == 1 else v for d, v in zip(src.row_shape, axes)]
        n, k, row = result.v.data
        rawcount = self.rawsize(src.length)

        def history(at, count):
            return call("Lw.collect", "~R", f"~(+j => d({self.c.ret_place}n, j <> {_list(at)}))", count)

        name = self.c.candidate.program.outputs[0]
        source = self.point(result.v.at("0n") if src.length == 1 else row, fixed)
        cand = self.candidate_read(name, [_same("0n" if src.length == 1 else k), *map(_same, fixed)])
        right = call("d", f"{self.c.ret_place}n", _list([k, *fixed]))
        # Bend checks the two scalar functions at this instantiation.
        point = source.then(_Eq(source.right, cand.right)).then(cand.sym()).proof
        if src.length == 1:
            eq = _Eq(k, "0n", call("S.unit_index", k, "inside"))
            arbitrary = call("Lw.teval", MODEL, result.v.at("_").ten(), _list(fixed))
            point = f"(%{eq.sym('Nat').proof} : {equality(arbitrary, call('d', f'{self.c.ret_place}n', _list(['_', *fixed])), 'R')}; {point})"
        read = f"~(+a => +v => Lw.teval({MODEL}, Lw.tensor(v), a))"
        want = f"~(+{k} => {right})"
        mid = call("Lw.observe", "~R", read, _list(fixed), result.v.tab(), "L.Empty{}")
        eq = lift(
            _Eq(result.raw, result.v.text(), result.proof),
            lambda x: call("Lw.observe", "~R", read, _list(fixed), call("Lw.items", x), "L.Empty{}"),
            VAL,
            "L.Hist<R>",
        )
        hist = call("S.history", "~R", want, n, "L.Empty{}")
        eq = eq.then(
            _Eq(
                mid,
                hist,
                call(
                    "S.observe_tab",
                    "~R",
                    read,
                    result.v.fun(),
                    want,
                    "~(" + _list(fixed) + ")",
                    n,
                    "L.Empty{}",
                    f"(+{k} => inside => {point})",
                ),
            ),
            "L.Hist<R>",
        )
        eq = eq.then(_Eq(hist, history(fixed, n), call("S.collect_history", "~R", want, n)), "L.Hist<R>")
        eq = eq.then(
            lift(self.size_eq(src.length).sym("Nat"), lambda m: history(fixed, m), "Nat", "L.Hist<R>"), "L.Hist<R>"
        )

        def goal(at):
            return equality(call("Lw.srun", MODEL, "C.source()", _list(at)), history(at, rawcount), "L.Hist<R>")

        steps = []
        at = list(axes)
        for i, (v, d) in enumerate(zip(axes, src.row_shape)):
            if d == 1:
                pf = call("Lw.lt_one_zero_n", self.rawsize(1), v, "lit_1", "in_" + v)
                at[i] = "_"
                steps.append(f"%Equal.sym(Nat, {v}, 0n, {pf}) : {goal(at)}")
                at[i] = "0n"
        self.define(
            "preserve_family",
            self.family,
            [("+" + v, "Nat") for v in axes] + inside,
            goal(axes),
            "\n".join([*steps, eq.proof]),
        )
        allp = [a for a, _ in prove.PRE + self.c.hyps]
        family = f"~(+j => +a => K.value({prove.PRE_ARGS}, C.cand(), j, a))"
        eqs = f"~(+j => K.solves({prove.PRE_ARGS}, C.cand(), j))"
        self.out += [
            "def C.preserves(" + ", ".join(allp + axes + [a for a, _ in inside]) + "):",
            "  "
            + call(
                "preserve_family", *["~" + a for a, _ in self.params], family, eqs, *axes, *[a for a, _ in inside]
            ),
            "",
        ]
        return "\n".join(self.out)


def _boolean(v):
    return "True{}" if v else "False{}"


def _clean(s):
    while m := re.search(r"(\d+)n\+(\d+)n", s):
        s = s[: m.start()] + str(int(m[1]) + int(m[2])) + "n" + s[m.end() :]
    return s
