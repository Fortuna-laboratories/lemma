"""Write a Bend derivation for whole-tensor loop lowering. Nothing here is trusted.

A loop invariant relates each live tensor slot to a candidate tensor at *every*
coordinate of its shape. Project the returned history at the coordinate of the
claim. Both an induction step and the entry to the next loop can instantiate a
slot equality several times, including under a reduction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import re

from . import algebra, core, loop_glue as group, prove
from .lower_claim import LowerClaim, MODEL, _exp, _gets, _size
from .source import Unsupported

IMPORTS = ["import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K", "import ./Loop.bend as L",
           "import ./LoopLemmas.bend as LL", "import ./Lemmas.bend as Lem", "import ./Lower.bend as Lw",
           "import ./CLAIM.bend as C", ""]
STATE = "L.State<Lw.Ten>"
GROUP = "~R, ~add, ~neg, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, ~add_neg"


def _list(items):
    return "[" + ", ".join(items) + "]"


def _value(place, at):
    return f"K.value({prove.PRE_ARGS}, C.cand(), {place}n, {_list(at)})"


def _element(slot, state, at):
    val = f"L.val(~Lw.Ten, ~(Lw.TConst{{0n}}), {state}, {slot}n)"
    return f"Lw.teval({MODEL}, {val}, {_list(at)})"


def _hist(slot, state, at):
    return f"Lw.hist_at({MODEL}, L.rows(~Lw.Ten, {state}, {slot}n), {_list(at)})"


@dataclass(frozen=True)
class _Eq:
    left: str
    right: str
    proof: str = "{==}"

    def then(self, other, ty="R"):
        if self.proof == "{==}":
            proof = other.proof
        elif other.proof == "{==}":
            proof = self.proof
        else:
            proof = f"Equal.trans({ty}, {self.left}, {self.right}, {other.right}, {self.proof}, {other.proof})"
        return _Eq(self.left, other.right, proof)

    def sym(self, ty="R"):
        proof = self.proof if self.proof == "{==}" else f"Equal.sym({ty}, {self.left}, {self.right}, {self.proof})"
        return _Eq(self.right, self.left, proof)


def _same(text):
    return _Eq(text, text)


def _congruence(f, args, domain="R", codomain="R"):
    """Lift each changed operand at its own occurrence."""
    xs = [a.left for a in args]
    eq = _same(f(*xs))
    for i, a in enumerate(args):
        xs[i] = a.right
        if a.proof != "{==}":
            ctx = f(*xs[:i], "u", *xs[i+1:])
            right = f(*xs)
            proof = f"Equal.cong({domain}, {codomain}, u => {ctx}, {a.left}, {a.right}, {a.proof})"
            eq = eq.then(_Eq(eq.right, right, proof), codomain)
    return _Eq(eq.left, f(*xs), eq.proof)


@dataclass(frozen=True)
class _Atom(core.Expr):
    text: str
    ir: core.Expr | None = field(default=None, compare=False, repr=False)


@dataclass
class _Value:
    term: core.Expr
    eq: _Eq                         # actual evaluation == render(term)

    def after(self, eq):
        return _Value(self.term, eq.then(self.eq))


class _StepEmitter(prove._Emitter):
    """Render a one-token goal in the lowering claim's tensor and size environment."""
    def __init__(self, claim):
        program = claim.candidate.program
        super().__init__(program, program, bounded=False)
        self.cid, self.sid = claim.cid, claim.sid

    def read(self, name, idx, side):
        if name.startswith("input"):
            return f"t({name.removeprefix('input')}n, {_list(idx)})"
        return _value(int(name.removeprefix("scan")), idx)


class _StepProof:
    """Keep the scalar IR behind opaque row reads and sums for the ordinary IR prover."""
    def __init__(self, claim, params):
        from . import autoprove
        emitter = _StepEmitter(claim)
        laws = prove.Laws("", [], [], [name for name, _ in params], declarations=params)
        self.prover = autoprove._Prover(emitter, laws)
        self.sizes = {f"n({i}n)": size for size, i in claim.sid.items()}

    def index(self, text):
        # Only reify indices whose binders and meaning we can preserve under substitution.
        if text == "0n":
            return core.IConst(0)
        if text in self.sizes:
            return core.IConst(self.sizes[text])
        if re.fullmatch(r"j|[akv][0-9]+", text):
            return core.IVar(text)
        return None

    def read(self, name, at):
        indices = tuple(self.index(i) for i in at)
        return core.Read(name, indices) if None not in indices else None

    def reduction(self, k, count, init, term, maximum):
        size = self.index(count)
        if size is not None:
            return (core.Max if maximum else core.Sum)(
                k, size.value if isinstance(size, core.IConst) else size, term, init)

    def expand(self, x):
        match x:
            case _Atom(_, None):
                raise Unsupported("opaque element in one-token proof")
            case _Atom(_, ir):
                return self.expand(ir)
            case core.Reduction():
                return type(x)(x.var, x.size, self.expand(x.body), self.expand(x.init))
            case core.Add(a, b) | core.Mul(a, b):
                return type(x)(self.expand(a), self.expand(b))
            case core.Fn(name, a):
                return core.Fn(name, self.expand(a))
            case core.Neg(a):
                return core.Neg(self.expand(a))
            case _:
                return x

    def equal(self, a, b):
        from . import autoprove, normal
        left, right = (normal._rename(self.expand(x), 0) for x in (a, b))
        axes = sorted(normal._free(left) | normal._free(right))
        p = self.prover
        p.remaining = autoprove.SEARCH
        checkpoint = len(p.helpers)
        try:
            proof = p.body(left, right, axes)
            if proof is not None:
                return p.named(left, right, axes, proof)
        except prove.Unsupported:
            pass  # A bounded proof search may exhaust its budget on a speculative match.
        del p.helpers[checkpoint:]
        raise Unsupported("one-token equality unproved")


class _Elements:
    """One source or IR element, together with the proof of its simplification."""
    def __init__(self, claim):
        self.c = claim
        self.step = None
        self.defs = {d.name: d for d in claim.candidate.program.defs}
        self.places = {name: i for i, name in enumerate(reversed(self.defs))}

    def render(self, x):
        match x:
            case _Atom(text): return text
            case core.Const(v): return f"c({self.c.cid[v]}n)"
            case core.Neg(a): return f"neg({self.render(a)})"
            case core.Fn(name, a): return f"fn({prove.FN_CODE[name]}n, {self.render(a)})"
            case core.Add(a, b): return f"add({self.render(a)}, {self.render(b)})"
            case core.Mul(a, b): return f"mul({self.render(a)}, {self.render(b)})"
        raise Unsupported(f"cannot render {x}")

    def plain(self, term):
        return _Value(term, _same(self.render(term)))

    def atom(self, text):
        return self.plain(_Atom(text))

    def tensor_read(self, text, name, indices):
        ir = self.step.read(name, indices) if self.step else None
        return self.plain(_Atom(text, ir))

    def ring(self, a, b):
        left, right = self.render(a), self.render(b)
        if a == b:
            return _same(left)
        proof = algebra.proof(a, b, self.render)
        if proof is not None:
            return _Eq(left, right, "(" + proof.replace("\n  ", "; ") + ")")
        # In particular, cancellation under nested negations is an abelian group law.
        def additive(x):
            match x:
                case core.Const(0): return group.ZERO
                case core.Add(y, z): return ("add", additive(y), additive(z))
                case core.Neg(y): return ("neg", additive(y))
            return ("atom", self.render(x), self.render(x))
        proof = group._equal(additive(a), additive(b)).text()
        proof = re.sub(r"\bV\b", "R", proof)
        proof = re.sub(r"\bzero\b", "c(0n)", proof.replace("~zero", "~(c(0n))"))
        return _Eq(left, right, proof)

    def equal(self, a, b):
        try:
            middle = self.ring(a.term, b.term)
        except Unsupported:
            if self.step is None:
                raise
            middle = _Eq(a.eq.right, b.eq.right, self.step.equal(a.term, b.term))
        return a.eq.then(middle).then(b.eq.sym()).proof

    def op(self, op, *args):
        terms = [v.term for v in args]
        cls = {"add": core.Add, "mul": core.Mul, "neg": core.Neg}.get(op)
        term = cls(*terms) if cls else core.Fn(op, *terms)
        def apply(*xs):
            if cls:
                return f"{op}({', '.join(xs)})"
            return f"fn({prove.FN_CODE[op]}n, {xs[0]})"
        eq = _congruence(apply, [a.eq for a in args])
        first = terms[0]
        if op == "neg" and first == core.ZERO:
            return self.plain(core.ZERO).after(eq.then(_Eq(eq.right, "c(0n)", f"LL.neg_zero({GROUP})")))
        if isinstance(first, core.Const) and op in ("neg", "recip"):
            v = first.value
            r = -v if op == "neg" else core.exact_reciprocal(v)
            if r in self.c.cid:
                result = self.plain(core.Const(r))
                key = self.c.cid[abs(v)] if op == "neg" else self.c.cid[v]
                proof = f"{op}_const_{key}"
                if op == "neg" and v < 0:
                    pos = result.eq.left
                    pair = _Eq(f"neg({pos})", self.render(first), proof)
                    flip = _congruence(lambda x: f"neg({x})", [pair.sym()])
                    proof = flip.then(_Eq(flip.right, pos, f"LL.neg_neg({GROUP}, {pos})")).proof
                return result.after(eq.then(_Eq(eq.right, result.eq.left, proof)))
        if op == "neg" and isinstance(first, core.Neg):
            result = self.plain(first.a)
            pf = f"LL.neg_neg({GROUP}, {result.eq.left})"
            return result.after(eq.then(_Eq(eq.right, result.eq.left, pf)))
        normal = algebra.normal(term, self.render)
        return _Value(normal, eq.then(self.ring(term, normal)))

    def size(self, d):
        if not d:
            return _same("0n")
        raw = f"n({self.c.sid[d]}n)"
        return _Eq(raw, "1n", "lit_1") if d == 1 else _same(raw)

    def plus(self, a, b):
        eq = _congruence(lambda x, y: f"Nat.add({x}, {y})", [a, b], "Nat", "Nat")
        x, y = a.right, b.right
        if x == "0n":
            return eq.then(_Eq(eq.right, y), "Nat")
        if x == "1n" and y != "0n":
            return eq.then(_Eq(eq.right, f"1n+{y}"), "Nat")
        if y == "0n":
            return eq.then(_Eq(eq.right, x, f"Lem.add_zero_r({x})"), "Nat")
        if y == "1n":
            return eq.then(_Eq(eq.right, f"1n+{x}", f"Lem.add_one_r({x})"), "Nat")
        return eq

    def reduction(self, count, init, body, depth, maximum=False):
        k = f"k{depth}"
        combine = "~(+a => +b => add(b, fn(4n, add(a, neg(b)))))" if maximum else "~add"
        summand = body(k)
        def total(z, f, m):
            return f"P.sum(~R, {combine}, ~({z}), ~(+{k} => {f}), {m})"
        change = _congruence(lambda m: total(init.eq.left, summand.eq.left, m), [count], "Nat")
        m = count.right
        if m == "0n":
            return init.after(change)
        before = "0n" if m == "1n" else m.removeprefix("1n+") if m.startswith("1n+") else None
        if before is not None:
            acc = init if before == "0n" else self.reduction(_same(before), init, body, depth, maximum)
            val = body(before)
            if maximum:
                step = self.op("add", val, self.op("relu", self.op("add", acc, self.op("neg", val))))
            else:
                step = self.op("add", acc, val)
            return step.after(change)
        result = total(init.eq.right, summand.eq.right, m)
        pf = "{==}"
        if init.eq.proof != "{==}" or summand.eq.proof != "{==}":
            pf = (f"K.sum_ext(~R, {combine}, ~({init.eq.left}), ~({init.eq.right}), "
                  f"~(+{k} => {summand.eq.left}), ~(+{k} => {summand.eq.right}), "
                  f"~({init.eq.proof}), ~(+{k} => {summand.eq.proof}), {m})")
        ir = self.step.reduction(k, m, init.term, summand.term, maximum) if self.step else None
        return _Value(_Atom(result, ir), change.then(_Eq(change.right, result, pf)))

    def index(self, e, env):
        match e:
            case core.IVar(name): return _same(env[name])
            case core.IConst(v): return self.size(v)
            case core.IBin("+", a, b): return self.plus(self.index(a, env), self.index(b, env))
        raise Unsupported("unexpected candidate index")

    def read(self, name, at, depth):
        def raw(*idx):
            if name in self.c.tid:
                return f"t({self.c.tid[name]}n, {_list(idx)})"
            return _value(self.places[name], idx)
        at = [i if isinstance(i, _Eq) else _same(i) for i in at]
        change = _congruence(raw, at, "Nat")
        if name in self.c.tid:
            return self.tensor_read(change.right, f"input{self.c.tid[name]}", [i.right for i in at]).after(change)
        d = self.defs[name]
        env = dict(zip(d.vars, (i.right for i in at), strict=True))
        if isinstance(d.body, core.Scan):
            j = at[0].right
            if j == "0n":
                val = self.expr(d.body.base, env, None, depth)
            elif j == "1n" or j.startswith("1n+"):
                prev = "0n" if j == "1n" else j[3:]
                env[d.vars[0]] = prev
                val = self.expr(d.body.step, env, (name, prev), depth)
            else:
                val = self.tensor_read(change.right, f"scan{self.places[name]}", [i.right for i in at])
        else:
            val = self.expr(d.body, env, None, depth)
        return val.after(change)

    def expr(self, e, env, prev, depth):
        match e:
            case core.Const(): return self.plain(e)
            case core.Read(name, idx): return self.read(name, [self.index(i, env) for i in idx], depth)
            case core.Prev(idx): return self.read(prev[0], [prev[1], *(self.index(i, env) for i in idx)], depth)
            case core.Sum() | core.Max():
                count = self.index(core.size_expr(e.size), env)
                init = self.expr(e.init, env, prev, depth)
                def body(k):
                    return self.expr(e.body, {**env, e.var: k}, prev, depth + 1)
                return self.reduction(count, init, body, depth, isinstance(e, core.Max))
            case core.Fn(name, a): return self.op(name, self.expr(a, env, prev, depth))
            case core.Neg(a): return self.op("neg", self.expr(a, env, prev, depth))
            case core.Add(a, b) | core.Mul(a, b):
                return self.op(type(e).__name__.lower(), self.expr(a, env, prev, depth), self.expr(b, env, prev, depth))
        raise Unsupported(f"unexpected candidate expression {type(e).__name__}")

    def tensor(self, e, env, j):
        """Freeze tensor operands now. The returned function can be read at many coordinates."""
        op, data = e.op, e.data
        if op == "get":
            return env[data]
        args = [self.tensor(a, env, j) for a in e.args]
        # A fold law also needs the first-order tensor it evaluates. Freeze
        # the reads here, just as a let freezes the tensors of its expression.
        reads = [(s, env[s]) for s in sorted(set(_gets(e)))]
        def ten():
            state = "L.Init{}"
            for slot, operand in reads:
                state = f"L.Val{{{slot}n, {operand.ten()}, {state}}}"
            return f"Lw.seval(~n, {_exp(e, self.c.cid, self.c.sid)}, {j}, {state})"

        def eval_at(at, depth):
            if op == "input":
                text = f"t({data}n, {_list(at)})"
                return self.tensor_read(text, f"input{data}", at)
            if op == "const":
                return self.plain(core.Const(data))
            a = args[0]
            if op == "broadcast":
                pad, mask = data
                return a([i if keep else "0n" for i, keep in zip(at[pad:], mask, strict=True)], depth)
            if op in ("slice", "idx"):
                axis, pos = data
                if op == "slice":
                    k = self.plus(_same(at[axis]), self.size(pos))
                else:
                    kind, v = pos
                    k = self.size(v) if kind == "const" else _same(j)
                    if kind == "offset":
                        k = self.plus(k, self.size(v))
                def picked(k):
                    return a([*at[:axis], k, *at[axis + (op == "slice"):]], depth)
                val = picked(k.right)
                if k.proof == "{==}":
                    return val
                change = _congruence(lambda i: picked(i).eq.left, [k], "Nat")
                return val.after(change)
            zero = self.plain(core.ZERO)
            if op == "sum":
                axis, d, keep = data
                value = self.reduction(self.size(d), zero,
                    lambda k: a([*at[:axis], k, *at[axis + keep:]], depth+1), depth)
                pf = (f"Lw.sum_axis({MODEL}, {a.ten()}, {axis}n, {_size(d, self.c.sid)}, "
                      f"{'True{}' if keep else 'False{}'}, {_list(at)}, {self.size(d).left})")
            if op == "sumall":
                def axes(prefix):
                    i = len(prefix)
                    if i == len(data):
                        return a(prefix, depth+i)
                    return self.reduction(self.size(data[i]), zero, lambda k: axes([*prefix, k]), depth+i)
                value = axes([])
                dims = _list([_size(d, self.c.sid) for d in data])
                pf = f"Lw.sum_grid({MODEL}, {a.ten()}, {dims}, {dims}, Lw.first_size(~n, {dims}), [])"
            if op == "linear":
                def term(k):
                    return self.op("mul", args[1]([at[-1], k], depth+1), a([*at[:-1], k], depth+1))
                value = self.reduction(self.size(data), zero, term, depth)
                pf = (f"Lw.sum_linear({MODEL}, {a.ten()}, {args[1].ten()}, {_size(data, self.c.sid)}, "
                      f"{_list(at)}, {self.size(data).left})")
            if op in ("sum", "sumall", "linear"):
                return value.after(_Eq(f"Lw.teval({MODEL}, {ten()}, {_list(at)})", value.eq.left, pf))
            vals = [f(at, depth) for f in args]
            if op == "sub":
                return self.op("add", vals[0], self.op("neg", vals[1]))
            if op == "div":
                return self.op("mul", vals[0], self.op("recip", vals[1]))
            if op == "max":
                x, y = vals
                return self.op("add", y, self.op("relu", self.op("add", x, self.op("neg", y))))
            return self.op(core.FNS[data] if op == "fn" else op, *vals)
        eval_at.ten = ten
        return eval_at

    def block(self, stmts, env, j, live, out):
        pushed = None
        for i, (op, slot, *args) in enumerate(stmts):
            if i not in live:
                continue
            if op == "let":
                env[slot] = self.tensor(args[0], env, j)
            if op == "push" and slot == out:
                pushed = self.tensor(args[0], env, j)
        return pushed


def _live(block, needed, out):
    """Backwards liveness in a straight-line block, retaining the observed append."""
    need, stmts = set(needed), set()
    for i in reversed(range(len(block))):
        op, slot, *args = block[i]
        if op == "let" and slot in need:
            need.remove(slot)
        elif op != "push" or slot != out:
            continue
        need.update(_gets(args[0]))
        stmts.add(i)
    return need, stmts


@dataclass
class _LiveLoop:
    after: list
    entry: list
    pre: set
    body: set


def _liveness(src):
    plan, need = [], set()
    for loop in reversed(src.loops):
        after = sorted(need)
        while True:
            before, body = _live(loop.body, need, src.out)
            more = before & loop.carried
            if more <= need:
                break
            need.update(more)
        # Each retained recurrence needs a base and a step even if only its exit is read.
        entry = sorted(before | set(after).intersection(loop.carried))
        need, pre = _live(loop.pre, entry, src.out)
        plan.append(_LiveLoop(after, entry, pre, body))
    return plan[::-1]


def _axes(shape):
    return [f"a{i}" if d != 1 else "0n" for i, d in enumerate(shape)]


def _variables(at):
    return [a for a in at if a != "0n"]


def _forall(at, ty):
    return "(" + "".join(f"@+{a}: Nat -> " for a in _variables(at)) + ty + ")"


def _lambda(at, pf):
    return "(" + "".join(f"+{a} => " for a in _variables(at)) + pf + ")"


def _pack(items, op):
    result = items[-1]
    for item in reversed(items[:-1]):
        result = f"({item}{op}{result})"
    return result


def _apply_slot(name, shape, at):
    args = [i for d, i in zip(shape, at, strict=True) if d != 1]
    return name + "(" + ", ".join(args) + ")" if args else name


class _Proof:
    def __init__(self, c, *, prove_steps=False):
        self.c, self.src, self.m = c, c.src, _Elements(c)
        self.at = [v if d != 1 else "0n" for v, d in zip(c.axes, c.src.row_shape, strict=True)]
        self.plan = _liveness(c.src)
        used = {"add_assoc", "add_comm", "add_zero", "add_neg", "mul_assoc", "mul_comm", "mul_one", "distrib", "lit_1"}
        hyps = [(a, ty) for a, ty in c.hyps if a in used or a.startswith(("neg_const_", "recip_const_"))]
        if prove_steps:
            self.m.step = _StepProof(c, prove.PRE + hyps)
        self.helpers = self.m.step.prover.helpers if prove_steps else []
        self.params = prove.PRE + hyps + [(a, "Nat") for a in _variables(self.at)]
        self.decl = ", ".join(f"~{a}: {ty}" for a, ty in self.params)
        self.args = ", ".join(f"~{a}" for a, _ in self.params)
        self.lines, self.main = [], []
        self.refs = {}
        self.exit_hyps = []
        self.hist_count = "0n"

    def history(self, at, count):
        val = _value(self.c.ret_place, ["k", *at])
        return f"Lw.collect(~R, ~(+k => {val}), {count})"

    def observed(self, state, count):
        return f"{{{_hist(self.src.out, state, self.at)} == {self.history(self.at, count)} : L.Hist<R>}}"

    def fact(self, slot, shape, state, ref):
        at = _axes(shape)
        return _forall(at, f"{{{_element(slot, state, at)} == {ref(at, 0).eq.left} : R}}")

    def assume(self, slot, shape, state, ref, hyp):
        def read(at, depth):
            lhs = _element(slot, state, at)
            # A unit reduction is unfolded at zero. Its unreduced summand, printed for
            # transport along lit_1, still has a bound variable at that position.
            if any(d == 1 and k != "0n" for d, k in zip(shape, at, strict=True)):
                return self.m.atom(lhs)
            value = ref(at, depth)
            return value.after(_Eq(lhs, value.eq.left, _apply_slot(hyp, shape, at)))
        read.ten = lambda: f"L.val(~Lw.Ten, ~(Lw.TConst{{0n}}), {state}, {slot}n)"
        return read

    def prefix(self, loop, live, start, slot, outside):
        """Try the prefix sum of the increment with this particular seed placement."""
        def ref(j, at, depth):
            seed = self.m.plain(start[slot](at, depth).term)
            zero = self.m.plain(core.ZERO)
            def item(k):
                def empty(at, depth):
                    return zero
                empty.ten = lambda: "Lw.TConst{0n}"
                env = {**start, slot: empty}
                self.m.block(loop.body, env, k, live.body, self.src.out)
                return self.m.plain(env[slot](at, depth+1).term)
            total = self.m.reduction(_same(j), zero if outside else seed, item, depth)
            return self.m.op("add", seed, total) if outside else total
        return ref

    def matches_scan(self, name, slot, loop, start):
        """Check each independent recurrence before trying joint output invariants."""
        shape = loop.entry_shapes[slot]
        at = _axes(shape)
        m = self.m
        checkpoint = len(self.helpers)
        try:
            m.equal(start[slot](at, 0), m.read(name, ["0n", *at], 0))
            ref = lambda where, depth: m.read(name, ["j", *where], depth)
            env = dict(start)
            env[slot] = self.assume(slot, shape, "s", ref, f"h{slot}")
            _, body = _live(loop.body, {slot}, None)
            m.block(loop.body, env, "j", body, None)
            m.equal(env[slot](at, 0), m.read(name, ["1n+j", *at], 0))
            return True
        except Unsupported:
            return False
        finally:
            del self.helpers[checkpoint:]  # The match is only a probe for a scan choice.

    def iteration(self, i, loop, live, start, choice):
        """Build the base, universal step hypotheses and observed row of a single loop."""
        m, out = self.m, self.src.out
        entry_state = f"entry_{i}(~n)"
        emits = any(op == "push" and s == out for op, s, _ in loop.body)
        count = m.size(loop.count).left
        step = f"~n, C.body_{i}()"
        end_state = f"end_{i}(~n, {count})"
        once = loop.count == 1
        refs = {}
        for s in live.entry:
            if s not in choice:
                refs[s] = lambda j, at, dep, s=s: m.plain(start[s](at, dep).term)
            elif isinstance(choice[s], bool):
                refs[s] = self.prefix(loop, live, start, s, choice[s])
            else:
                refs[s] = lambda j, at, dep, name=choice[s]: m.read(name, [j, *at], dep)

        def at_row(s, j):
            return lambda at, dep: refs[s](j, at, dep)

        def hcount(j):
            return j if emits else self.hist_count

        def snoc(row, j, state, h):
            val = row(self.at, 0)
            target = m.read(self.c.candidate.program.outputs[0], [j, *self.at], 0)
            return (f"LL.snoc(~R, {_hist(out, state, self.at)}, {self.history(self.at, j)}, "
                    f"{val.eq.left}, {target.eq.left}, {h}, {m.equal(val, target)})")

        def entry(slot):
            at = _axes(loop.entry_shapes[slot])
            return _lambda(at, m.equal(start[slot](at, 0), refs[slot]("0n", at, 0)))

        old_hist = "old_hist" if i and ("new", out) not in loop.pre else "{==}"
        lines = []
        if once:
            env = dict(start)
            row = m.block(loop.body, env, "0n", live.body, out)
            end_refs = {s: lambda at, depth, f=env[s]: m.plain(f(at, depth).term) for s in live.after}
            finished = [_lambda(_axes(loop.entry_shapes[s]), env[s](_axes(loop.entry_shapes[s]), 0).eq.proof)
                        for s in live.after]
            finished.append(snoc(row, "0n", entry_state, old_hist) if emits else old_hist)
        else:
            env, hyps = {}, []
            for s in live.entry:
                shape, ref = loop.entry_shapes[s], at_row(s, "j")
                env[s] = self.assume(s, shape, "s", ref, f"h{s}")
                hyps.append(f"~h{s}: {self.fact(s, shape, 's', ref)}")
            row = m.block(loop.body, env, "j", live.body, out)
            end_refs = {s: at_row(s, count) for s in live.after}
            kept = []
            for s in live.entry:
                at = _axes(loop.entry_shapes[s])
                kept.append(_lambda(at, m.equal(env[s](at, 0), refs[s]("1n+j", at, 0))))
            kept.append(snoc(row, "j", "s", "hist") if emits else "hist")
            goal = [self.fact(s, loop.entry_shapes[s], "s", at_row(s, "j")) for s in live.after]
            goal.append(self.observed("s", hcount("j")))
            lines += [f"def post_{i}({self.decl}, +j: Nat, +s: {STATE}) -> Type:", "  " + _pack(goal, " & "), ""]
            hyps += [f"~hist: {self.observed('s', hcount('j'))}"]
            binds = ", ".join(hyps)
            lines += [f"def ind_{i}({self.decl}, ~j: Nat, ~s: {STATE}, {binds}, +count: Nat) ->",
                      f"    post_{i}({self.args}, Lw.shift(count, j), Lw.sloop({step}, count, j, s)):",
                      "  match count:", "    case 0n: " + _pack([*(f"h{s}" for s in live.after), "hist"], ", "),
                      "    case 1n+p:", f"      ind_{i}({self.args}, ~(1n+j), ~(Lw.sexec(~n, C.body_{i}(), j, s)),",
                      *(f"        ~({pf})," for pf in kept), "        p)", ""]
            entries = [entry(s) for s in live.entry] + [old_hist]
            pf = (f"ind_{i}({self.args}, ~0n, ~({entry_state}), "
                  + ", ".join(f"~({e})" for e in entries) + f", {count})")
            finished = [f"Lw.run_collect(~(+j => +s => post_{i}({self.args}, j, s)), {step}, {entry_state}, {count}, {pf})"]

        def post(m_len):
            state = f"end_{i}(~n, {m_len})"
            goals = [self.fact(s, loop.entry_shapes[s], state, end_refs[s]) for s in live.after]
            goals.append(self.observed(state, hcount(m_len)))
            return _pack(goals, " & ")
        decl = "".join(f", ~{name}: {ty}" for name, ty in self.exit_hyps)
        lines += [f"def run_{i}({self.decl}{decl}) ->", f"    {post(count)}:"]
        if once:
            lines.append(f"  %Equal.sym(Nat, {count}, 1n, lit_1) : {post('_')}")
        lines += [f"  {_pack(finished, ', ')}", ""]
        if i:
            names, types = zip(*self.exit_hyps)
            lines += [f"def next_{i}({self.decl}, previous: {_pack(types, ' & ')}) ->",
                      f"    {post(count)}:", f"  {_pack(names, ', ')} = previous",
                      f"  run_{i}({self.args}, " + ", ".join(f"~{a}" for a in names) + ")", ""]
        next_hyps = [(f"old{s}", self.fact(s, loop.entry_shapes[s], end_state, ref)) for s, ref in end_refs.items()]
        next_hyps.append(("old_hist", self.observed(end_state, hcount(count))))
        env = {s: self.assume(s, loop.entry_shapes[s], end_state, ref, f"old{s}") for s, ref in end_refs.items()}
        return lines, next_hyps, env, hcount(count)

    def loop(self, i, loop, live, hints):
        m = self.m
        before = "L.Init{}" if i == 0 else f"end_{i-1}(~n, {m.size(self.src.loops[i-1].count).left})"
        self.lines += [f"def entry_{i}(~n: Nat -> Nat) -> {STATE}:",
                       f"  Lw.sexec(~n, C.pre_{i}(Lw.SStop{{}}), 0n, {before})", "",
                       f"def end_{i}(~n: Nat -> Nat, +count: Nat) -> {STATE}:",
                       f"  Lw.sloop(~n, C.body_{i}(), count, 0n, entry_{i}(~n))", ""]
        start = dict(self.refs)
        m.block(loop.pre, start, "0n", live.pre, self.src.out)
        carried = sorted(loop.carried.intersection(live.entry)) if loop.count != 1 else []
        options = []
        for s in carried:
            scans = [d.name for d in m.defs.values() if isinstance(d.body, core.Scan) and d.shape[1:] == loop.entry_shapes[s]]
            if isinstance(hints, dict) and hints.get("scan") in scans:
                scans.insert(0, scans.pop(scans.index(hints["scan"])))
            if len(carried) == 1:
                scans.extend((False, True))  # prefix with the seed inside or outside
            else:
                scans = [name for name in scans if self.matches_scan(name, s, loop, start)]
            options.append(scans)
        failure = Unsupported("no matching recurrence for a live carried tensor")
        for names in product(*options):
            checkpoint = len(self.helpers)
            try:
                lines, hyps, env, count = self.iteration(i, loop, live, start, dict(zip(carried, names, strict=True)))
                break
            except Unsupported as exc:
                del self.helpers[checkpoint:]
                failure = exc
        else:
            raise failure
        self.lines.extend(lines)
        call = f"next_{i}({self.args}, result_{i-1})" if i else f"run_0({self.args})"
        self.main.append(f"  result_{i} = {call}")
        self.refs, self.exit_hyps, self.hist_count = env, hyps, count

    def derive(self, hints):
        for i, (loop, live) in enumerate(zip(self.src.loops, self.plan, strict=True)):
            self.loop(i, loop, live, hints)
        c = self.c
        params = [a for a, _ in prove.PRE + c.hyps] + c.axes + [f"in_{v}" for v in c.axes]
        self.lines.append(f"def C.preserves({', '.join(params)}):")
        at = list(c.axes)
        for i, d in enumerate(self.src.row_shape):
            if d == 1:
                v, one = at[i], self.m.size(1).left
                at[i] = "_"
                goal = f"{{Lw.srun({MODEL}, C.source(), {_list(at)}) == {self.history(at, self.hist_count)} : L.Hist<R>}}"
                pf = f"Lw.lt_one_zero_n({one}, {v}, lit_1, in_{v})"
                self.lines.append(f"  %Equal.sym(Nat, {v}, 0n, {pf}) : {goal}")
                at[i] = "0n"
        return "\n".join(IMPORTS + self.helpers + self.lines + self.main + [f"  result_{len(self.plan)-1}", ""])


def derive(stated: LowerClaim, hints=None) -> str:
    from .lower_structured import Structured
    if isinstance(stated.src, Structured):
        from .lower_fusion import Fusion
        return Fusion(stated).derive()
    try:
        return _Proof(stated).derive(hints)
    except Unsupported as original:
        # Retry with scalar IR for the state and readout obligations of each iteration.
        if not any(isinstance(d.body, core.Scan) for d in stated.candidate.program.defs):
            raise
        try:
            return _Proof(stated, prove_steps=True).derive(hints)
        except (Unsupported, prove.Unsupported):
            raise original
