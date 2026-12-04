"""Finite-shape output laws. Enumerate coordinates, never input values.

Both programs are evaluated into one hash-consed DAG of symbolic real
expressions. Its leaves are arbitrary input elements. Local tensor names
and buffer layouts disappear. The laws name the original DAG roots; the
certificate must prove an equality for every element of every output.
"""
from itertools import product
from math import prod

from . import core, prove


MARK = "# lemma: finite output proof\n"
MAX_VISITS = 100_000
MAX_NODES = 8_192
MAX_CELLS = 1_024


class _Dag:
    def __init__(self):
        self.nodes = []
        self.ids = {}
        self.remaining = MAX_VISITS

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise prove.Unsupported("finite output proof budget exceeded")

    def node(self, op, *args):
        key = (op, *args)
        if key not in self.ids:
            if len(self.nodes) >= MAX_NODES:
                raise prove.Unsupported("finite expression DAG budget exceeded")
            self.ids[key] = len(self.nodes)
            self.nodes.append(key)
        return self.ids[key]

    def outputs(self, program):
        values = {}
        inputs = {i.name: i.shape for i in program.inputs}
        roots = []
        output_cells = {}
        for d in core.live(program).defs:
            size = prod(d.shape)
            if size > self.remaining:
                raise prove.Unsupported("finite output proof budget exceeded")
            if d.name in program.outputs:
                output_cells[d.name] = []
            if not size:
                continue
            for pos in product(*(range(n) for n in d.shape)):
                value = self.expr(d.body, dict(zip(d.vars, pos, strict=True)), inputs, values)
                values[d.name, pos] = value
                if d.name in output_cells:
                    output_cells[d.name].append(value)
        for name in program.outputs:
            roots.extend(output_cells[name])
        return roots

    def index(self, x, env):
        if isinstance(x, core.IVar):
            return env[x.name]
        if isinstance(x, core.IConst):
            return x.value
        if isinstance(x, core.IBin):
            a, b = self.index(x.a, env), self.index(x.b, env)
            if x.op == "+":
                return a + b
            if x.op == "*":
                return a * b
            if x.op == "//" and b:
                return a // b
            if x.op == "%" and b:
                return a % b
        raise prove.Unsupported("finite output proof needs static indices")

    def expr(self, x, env, inputs, values):
        self.tick()
        if isinstance(x, core.Const):
            return self.node("const", x.value)
        if isinstance(x, core.Read):
            pos = tuple(self.index(i, env) for i in x.idx)
            if x.tensor in inputs:
                shape = inputs[x.tensor]
                if len(pos) != len(shape) or any(not 0 <= i < n for i, n in zip(pos, shape)):
                    raise prove.Unsupported(f"out-of-bounds read of {x.tensor}{pos}")
                return self.node("input", x.tensor, pos)
            try:
                return values[x.tensor, pos]
            except KeyError:
                raise prove.Unsupported(f"invalid private read of {x.tensor}{pos}") from None
        if isinstance(x, core.Select):
            choice = x.a if self.index(x.i, env) == self.index(x.j, env) else x.b
            return self.expr(choice, env, inputs, values)
        if isinstance(x, core.Reduction):
            acc = self.expr(x.init, env, inputs, values)
            op = "max" if isinstance(x, core.Max) else "add"
            inner = env.copy()
            for j in range(x.size if isinstance(x.size, int) else self.index(x.size, env)):
                inner[x.var] = j
                acc = self.node(op, acc, self.expr(x.body, inner, inputs, values))
            return acc
        if not isinstance(x, (core.Add, core.Mul, core.Neg, core.Fn)):
            raise prove.Unsupported("unsupported operation in finite output proof")
        a = self.expr(x.a, env, inputs, values)
        if isinstance(x, (core.Add, core.Mul)):
            return self.node("add" if isinstance(x, core.Add) else "mul", a,
                             self.expr(x.b, env, inputs, values))
        if isinstance(x, core.Neg):
            return self.node("neg", a)
        return self.node(x.name, a)


def _op(op, args):
    if op in prove.FN_CODE:
        return f"fn({prove.FN_CODE[op]}n, {args[0]})"
    if op == "max":
        a, b = args
        return f"add({b}, fn(4n, add({a}, neg({b}))))"
    return f"{op}({', '.join(args)})"


# Scalar values use the same real operations as the symbolic tensor laws.
# Each atom stands for one structurally interned expression, on both sides.
_VALUES = [item for item in prove.PRE if item[0] in ("R", "add", "mul", "neg", "fn", "c")]
_VALUES.append(("atom", "Nat -> R"))
_VALUE_ARGS = ", ".join("~" + name for name, _ in _VALUES)
_VALUE_DECL = ", ".join(f"~{name}: {ty}" for name, ty in _VALUES)
_RULES = {"mul_one", "mul_comm", "Pos", "pos_exp", "recip_cancel"}
_DECL = _VALUES + [item for item in prove.AXIOMS if item[0] in _RULES]
_BIND = ", ".join(f"~{name}: {ty}" for name, ty in _DECL)
_ARGS = ", ".join("~" + name for name, _ in _DECL)


class Problem:
    """Regenerate output claims and a congruence proof from the two input IRs."""

    def __init__(self, spec, cand):
        if sum(prod(spec.shape_of(n)) for n in spec.outputs) > MAX_CELLS:
            raise prove.Unsupported("too many output elements for a finite proof")
        self.dag = _Dag()
        left, right = self.dag.outputs(spec), self.dag.outputs(cand)
        self.roots = list(zip(left, right, strict=True))
        self.raw_count = len(self.dag.nodes)
        self.names = [f"eq_{n}_at_{j}" for n in spec.outputs for j in range(prod(spec.shape_of(n)))]
        self.unfold = set()
        self.steps = {}
        self.norm = list(range(self.raw_count))
        if left != right:
            self._plan()
        params = [name for name, _ in _DECL]
        lines = ["import Base", "# atom(i) universally abstracts the same symbolic expression on both sides."]
        for i, node in enumerate(self.dag.nodes[:self.raw_count]):
            lines.append(f"# v{i} = {node}")
            if i in self.unfold:
                lines.append(self.definition(i))
        for name, (a, b) in zip(self.names, self.roots, strict=True):
            lines.extend([f"law {name}:", *(f"  for ~{p}: {ty}" for p, ty in _DECL),
                          f"  {{{self.ref(a)} == {self.ref(b)} : R}}", ""])
        self.laws = prove.Laws("\n".join(lines), self.names, [], params, {n[3:]: [] for n in self.names}, _DECL, proof_header=MARK)

    def _plan(self):
        # Record candidate rewrites. The original, unrewritten roots remain
        # on both sides of each law. Bend checks every rewrite used below.
        dag = self.dag
        one = dag.node("const", 1.0)
        for i in range(self.raw_count):
            op, *args = dag.nodes[i]
            if op in ("input", "const"):
                continue
            current = i
            steps = []
            for j, child in enumerate(args):
                if self.norm[child] != child:
                    args[j] = self.norm[child]
                    dest = dag.node(op, *args)
                    steps.append((current, dest, j))
                    current = dest
            if op == "mul":
                a, b = args
                if b == one:
                    steps.append((current, a, "right_unit"))
                elif a == one:
                    steps.append((current, b, "left_unit"))
                elif dag.nodes[b] == ("recip", a) and dag.nodes[a][0] == "exp":
                    steps.append((current, one, "positive_cancel"))
            if steps:
                self.steps[i] = steps
                self.norm[i] = steps[-1][1]

        pending = []
        for name, (a, b) in zip(self.names, self.roots, strict=True):
            if self.norm[a] != self.norm[b]:
                raise prove.Unsupported(f"{name}: finite output expressions did not normalize to the same value")
            if a != b:
                pending.extend((a, b))
        # Open just the operators inspected by the proof. Assuming arbitrary
        # values for all other interned nodes gives a stronger, smaller claim.
        used = {}
        while pending:
            i = pending.pop()
            if i in used or i not in self.steps:
                continue
            used[i] = self.steps[i]
            for before, after, rule in used[i]:
                self.unfold.add(before)
                if isinstance(rule, int):
                    self.unfold.add(after)
                    pending.append(dag.nodes[before][1 + rule])
                elif rule == "positive_cancel":
                    self.unfold.update(dag.nodes[before][1:])
        self.steps = used

    def ref(self, i, proof=False):
        if self.dag.nodes[i] == ("const", 1.0):
            return "c(1n)"
        if i not in self.unfold:
            return f"atom({i}n)"
        prefix = "L." if proof and i < self.raw_count else ""
        return f"{prefix}v{i}({_VALUE_ARGS})"

    def definition(self, i, proof=False):
        op, *args = self.dag.nodes[i]
        body = _op(op, [self.ref(a, proof) for a in args])
        return f"def v{i}({_VALUE_DECL}) -> R:\n  {body}\n"

    def _step(self, before, rule):
        op, *args = self.dag.nodes[before]
        terms = [self.ref(a, True) for a in args]
        if isinstance(rule, int):
            child = args[rule]
            context = terms.copy()
            context[rule] = "u"
            return (f"Equal.cong(R, R, u => {_op(op, context)}, {terms[rule]}, "
                    f"{self.ref(self.norm[child], True)}, p{child}({_ARGS}))")
        if rule == "right_unit":
            return f"mul_one({terms[0]})"
        if rule == "left_unit":
            return f"Lem.zero_add(~R, ~mul, ~(c(1n)), ~mul_comm, ~mul_one, {terms[1]})"
        exponent = self.dag.nodes[args[0]][1]
        return f"recip_cancel({terms[0]}, pos_exp({self.ref(exponent, True)}))"

    def certificate(self):
        def ref(i):
            return self.ref(i, proof=True)

        lines = [MARK.rstrip(), "import Base", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L"]
        lines.extend(self.definition(i, True) for i in sorted(self.unfold) if i >= self.raw_count)
        for i in sorted(self.steps):
            term = None
            for before, after, rule in self.steps[i]:
                eq = self._step(before, rule)
                term = eq if term is None else f"Equal.trans(R, {ref(i)}, {ref(before)}, {ref(after)}, {term}, {eq})"
            lines.append(f"def p{i}({_BIND}) -> {{{ref(i)} == {ref(self.norm[i])} : R}}:\n  {term}\n")
        for name, (a, b) in zip(self.names, self.roots, strict=True):
            term = "{==}"
            if a != b:
                pa = "{==}" if self.norm[a] == a else f"p{a}({_ARGS})"
                pb = "{==}" if self.norm[b] == b else f"p{b}({_ARGS})"
                common = ref(self.norm[a])
                term = f"Equal.trans(R, {ref(a)}, {common}, {ref(b)}, {pa}, Equal.sym(R, {ref(b)}, {common}, {pb}))"
            lines.append(f"def L.{name}({', '.join(self.laws.params)}):\n  {term}\n")
        return "\n".join(lines)
