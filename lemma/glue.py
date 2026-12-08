"""Untrusted. Derive the claim from proved obligations.

`prove.claim` states what the gate asserts: the two programs, as Kernel.bend
data, compute the same outputs. Proofs are written against friendlier
obligations (`prove.laws`): inlined private tensors, opaque cut points,
equations dropped because the candidate repeats them verbatim, and reads of a
claimed tensor where the candidate recomputes it (`prove.fold`). This module
writes the Bend proof that those obligations imply the claim. Bend checks
it, so a mistake here can only reject a candidate.

The proof is an induction along the candidate's definitions, which is a
topological order of its DAG. It is stated over any family of tensors `d`
that satisfies both programs' equations (`K.Holds`), so every tensor stays a
name and nothing is unfolded twice. `K.solves` then says that the programs'
own values are such a family.
"""
from __future__ import annotations

from . import core, prove

VALUE = f"+j => +a => K.value({prove.PRE_ARGS}, C.system(), j, a)"


def _listed(idx):
    """The indices a real tensor is read at: one for each of its axes."""
    return "[" + ", ".join(idx) + "]"


def _table(name, decl, ret, rows):
    """A function of a literal Nat `k`. Bend bounds a successor pattern, so long tables nest."""
    out = [f"def {name}({decl}) -> {ret}:"]
    indent, arg = "  ", "k"
    for start in range(0, len(rows), 128):
        chunk = rows[start:start + 128]
        out.append(f"{indent}match {arg}:")
        out.extend(f"{indent}  case {i}n: {row}" for i, row in enumerate(chunk))
        tail = f"{indent}  case {len(chunk)}n+rest:"
        if start + len(chunk) == len(rows):
            out.extend([f"{tail} {rows[0]}", ""])
        else:
            out.append(tail)
            indent, arg = indent + "    ", "rest"
    return "\n".join(out)


class _Sides(prove._Emitter):
    """One expression, rendered under different readings of its tensor reads."""

    def __init__(self, spec, cand, cuts, also=()):
        super().__init__(spec, cand, cuts, also)
        self.readers = {}
        self.rows = {}          # while a recurrence's step is rendered: reading -> the row before, at indices

    def read(self, name, idx, side):
        return self.readers[side](name, idx)

    def e(self, x, side):
        # The candidate's own reading of a folded copy is the copy it wrote.
        if isinstance(x, prove.Folded) and side == "C":
            return super().e(x.term, side)
        if isinstance(x, core.Prev):
            return self.rows[side]([self.i(y) for y in x.idx])
        return super().e(x, side)


class _Glue:
    def __init__(self, spec, cand, laws, claim, cuts):
        self.em = em = _Sides(spec, cand, cuts)     # the claim's tables: from the programs as they are
        # The obligations read each recurrence in `solved` as its closed form (`recur`), and
        # so do the steps here, except where such a recurrence is shown to be that form.
        self.solved, self.lockstep = laws.solved, laws.lockstep
        if laws.flat is not None:
            from . import recur
            self.em = em = _Sides(spec, recur.rename(cand, {old: new for new, old in laws.renamed.items()}), cuts,
                                  also=set(laws.lockstep))
            spec, cand = laws.flat
            if laws.maps:
                # a recurrence in lockstep laid out otherwise: the candidate reads it at its own
                # indices, as the claim does (the obligations read it at the spec's)
                cand = laws.laid_out
        self.spec, self.cand, self.laws, self.claim = spec, cand, laws, claim
        self.maps = laws.maps
        self.sdefs = {d.name: core.canon(d, fold=False) for d in spec.defs}
        self.cdefs = {d.name: core.canon(d, fold=False) for d in cand.defs}
        self.claimed = set(em.claimed)
        # The same folding as the obligations' right sides: there the candidate's copy of a
        # claimed tensor is a read of it, here a step proves the two equal.
        self.folded = prove.fold([d for d in self.cdefs.values() if d.name not in self.lockstep], em.claimed,
                                 list(self.sdefs.values()))
        self.todo = set(laws.vars)
        if set(laws.params) - {a for a, _ in prove.PRE + claim.hyps}:
            raise prove.Unsupported("the obligations require hypotheses absent from the claim")
        shared = set(em.tid) | set(em.xid)
        self.verbatim = set()
        for d in cand.defs:
            if (d.name in self.sdefs and self.cdefs[d.name] == self.sdefs[d.name]
                    and ("S", d.name) not in self.solved and ("C", d.name) not in self.solved
                    and d.name not in self.lockstep
                    and all(n in shared or n in self.verbatim for n in core.reads_of(d.body))):
                self.verbatim.add(d.name)

        hyps = "".join(f", ~{a}: {ty}" for a, ty in claim.hyps)
        self.decl = (f"{prove.PRE_DECL}{hyps}, ~d: {prove.FAMILY}, "
                     f"~eqs: @+k: Nat -> K.Holds({prove.PRE_ARGS}, ~d, C.system(), k, 0n)")
        self.args = prove.PRE_ARGS + "".join(f", ~{a}" for a, _ in claim.hyps) + ", ~d, ~eqs"
        # The obligations read inputs and cut tensors through one function t. Here the cut
        # tensors are the spec's own, so that function is `remap` below.
        model = {"t": "~(+k => +a => remap(~R, ~t, ~d, k, a))"}
        self.out = []
        # Older laws number only sizes used in the programs. Interpret those IDs in the
        # current claim, including in its universal n_succ premise.
        ids = [em.sid[size] for size in laws.sizes]
        if any(old != current for old, current in enumerate(ids)):
            self.out.append(_table("proof_size", "k: Nat", "Nat", [prove._nat(k) for k in ids]))
            for a in ("n", "np", "n_succ"):
                model[a] = f"~(k => {a}(proof_size(k)))"
        self.law_args = ", ".join(model.get(a, f"~{a}") for a in laws.params)
        self.def_args = ", ".join(model.get(a, f"~{a}") for a, _ in prove.PRE)

        em.readers = {
            "S": lambda n, i: self.d("S", n, i) if n in self.sdefs else self.t(n, i),
            "C": lambda n, i: self.d("C", n, i) if n in self.cdefs else self.t(n, i),
            "LS": lambda n, i: self.inlined("S", n, i),
            "LC": lambda n, i: self.inlined("C", n, i),
        }
        self.done = {}      # (kind, tensor) -> lemma name
        self.inside = {}    # tensor -> the premises its agree step takes after the indices

    # -- terms ---------------------------------------------------------------------------

    def place(self, side, name) -> int:
        """Where the claim has this tensor: the candidate's under the name it had there."""
        if side == "C":
            name = self.laws.renamed.get(name, name)
        return self.claim.place[side][name]

    def d(self, side, name, idx):
        return f"d({self.place(side, name)}n, {_listed(idx)})"

    def t(self, name, idx):
        return f"t({self.em.tid[name]}n, {_listed(idx)})"

    def mapped(self, name, idx):
        """The spec's index of a read of the candidate's recurrence `name` at idx (strings, the
        row first), where it is laid out otherwise (`recur.reshape`); else idx."""
        import re
        if name not in self.maps:
            return list(idx)
        f, _ = self.maps[name]
        rest = idx[1:]
        return [idx[0]] + [re.sub(r"\bw(\d+)\b", lambda m: rest[int(m.group(1)) - 1], self.em.i(e)) for e in f]

    def inlined(self, side, name, idx):
        """A read as the obligations' S_/C_ functions see it."""
        if name in self.claimed:
            return self.d("S", name, self.mapped(name, idx) if side == "C" else idx)
        if name not in (self.sdefs if side == "S" else self.cdefs):
            return self.t(name, idx)
        return f"L.{side}_{name}({', '.join([self.def_args] + list(idx))})"

    def call(self, lemma, idx):
        return f"{lemma}({', '.join([self.args] + list(idx))})"

    def equation(self, side, name, vars):
        return f"eqs({self.place(side, name)}n)({_listed(vars)})"

    # -- congruence ----------------------------------------------------------------------

    def cong(self, x, a, b, leaf):
        """A proof that x read as `a` equals x read as `b`, or None if the two are the same term.
        leaf(read) proves it for one tensor read."""
        em = self.em
        if isinstance(x, (core.Read, core.Prev)):
            return leaf(x)
        if isinstance(x, (core.Neg, core.Fn)):
            p = self.cong(x.a, a, b, leaf)
            if p is None:
                return None
            return f"Equal.cong(R, R, u => {em.operation(x, 'u')}, {em.e(x.a, a)}, {em.e(x.a, b)}, {p})"
        if isinstance(x, (core.Add, core.Mul, core.Select)):
            pa, pb = self.cong(x.a, a, b, leaf), self.cong(x.b, a, b, leaf)
            xa, ya, xb, yb = em.e(x.a, a), em.e(x.a, b), em.e(x.b, a), em.e(x.b, b)
            first = f"Equal.cong(R, R, u => {em.operation(x, 'u', xb)}, {xa}, {ya}, {pa})"
            second = f"Equal.cong(R, R, u => {em.operation(x, ya, 'u')}, {xb}, {yb}, {pb})"
            if pa is None or pb is None:
                return None if pa is pb else first if pb is None else second
            return (f"Equal.trans(R, {em.operation(x, xa, xb)}, {em.operation(x, ya, xb)}, "
                    f"{em.operation(x, ya, yb)}, {first}, {second})")
        if isinstance(x, core.Reduction):
            pi, pb = self.cong(x.init, a, b, leaf), self.cong(x.body, a, b, leaf)
            if pi is None and pb is None:
                return None
            return (f"K.sum_ext(~R, ~{em.combine(x)}, ~({em.e(x.init, a)}), ~({em.e(x.init, b)}), "
                    f"~(+{x.var} => {em.e(x.body, a)}), ~(+{x.var} => {em.e(x.body, b)}), "
                    f"~({pi or '{==}'}), ~(+{x.var} => {pb or '{==}'}), {em.i(core.size_expr(x.size))})")
        return None

    def upcoming(self) -> str:
        """The name the next lemma will have, for one that calls itself."""
        return f"step{len(self.done)}"

    def lemma(self, key, vars, lhs, rhs, body, premises=()):
        name = self.upcoming()
        binders = "".join(f", +{v}: Nat" for v in vars) + "".join(f", +{a}: {ty}" for a, ty in premises)
        self.out.append(f"def {name}({self.decl}{binders}) -> {{{lhs} == {rhs} : R}}:\n  {body}\n")
        self.done[key] = name

    def indices(self, read):
        return [self.em.i(i) for i in read.idx]

    # -- the three kinds of step -----------------------------------------------------------

    def reads(self, side, row=None):
        """How a read under this side's reading is turned into the obligations' reading.
        `row` is given while a recurrence is shown to be its closed form: what to do with a
        read of the row before."""
        defs = self.sdefs if side == "S" else self.cdefs

        def leaf(read):
            if isinstance(read, core.Prev):
                return row(read)
            if isinstance(read, prove.Folded):
                # The candidate's copy equals its own tensor (its equation), which agrees with the spec's.
                idx = self.indices(read)
                copy, mine, theirs = self.em.e(read.term, "C"), self.d("C", read.tensor, idx), self.d("S", read.tensor, idx)
                back = f"Equal.sym(R, {mine}, {copy}, {self.equation('C', read.tensor, idx)})"
                over = f"Equal.sym(R, {theirs}, {mine}, {self.call(self.done['agree', read.tensor], idx)})"
                return f"Equal.trans(R, {copy}, {mine}, {theirs}, {back}, {over})"
            if read.tensor in self.claimed:
                if side == "S":
                    return None
                idx = self.indices(read)
                return (f"Equal.sym(R, {self.d('S', read.tensor, self.mapped(read.tensor, idx))}, "
                        f"{self.d('C', read.tensor, idx)}, {self.call(self.done['agree', read.tensor], idx)})")
            if read.tensor in defs:
                return self.call(self.done[side, read.tensor], self.indices(read))
            return None

        return leaf

    def unfold(self, side, name):
        """This side's tensor equals the obligations' S_/C_ function for it."""
        if (side, name) in self.solved:
            return self.closed_form(side, name)
        d = (self.sdefs if side == "S" else self.cdefs)[name]
        if side == "C":
            d = core.Def(d.name, d.vars, d.shape, self.folded[name])
        leaf = self.reads(side)
        lhs, mid = self.d(side, name, d.vars), self.em.e(d.body, side)
        rhs = self.inlined_call(side, name, d.vars)
        eq, p = self.equation(side, name, d.vars), self.cong(d.body, side, "L" + side, leaf)
        self.lemma((side, name), d.vars, lhs, rhs, eq if p is None else f"Equal.trans(R, {lhs}, {mid}, {rhs}, {eq}, {p})")

    def closed_form(self, side, name):
        """A recurrence equals, at every row, the closed form the obligations read it as.

        By induction on the row. The kernel says of the tensor: row 0 is the base, and row
        p + 1 is the step over row p (`K.Row`). The laws say the same of the closed form
        (`rec<side>_<name>_base`, `_step`). So row 0 agrees, and row p + 1 agrees once row p
        does: the call of this lemma on p, inside the step, is the induction hypothesis."""
        d = core.canon(self.solved[side, name], fold=False)
        row, rest = d.vars[0], list(d.vars[1:])
        place, em, me, before = self.place(side, name), self.em, self.upcoming(), "pr"
        law_side = "L" + side
        fn = lambda first: self.inlined_call(side, name, [first] + rest)        # noqa: E731

        def part(body, first, law, leaf):
            """d at row `first` == its equation, over d == the same, over the obligations'
            functions == the closed form at that row."""
            lhs, mid, mine = self.d(side, name, [first] + rest), em.e(body, side), em.e(body, law_side)
            p = self.cong(body, side, law_side, leaf)
            back = f"Equal.sym(R, {fn(first)}, {mine}, {law})"
            rest_of = back if p is None else f"Equal.trans(R, {mid}, {mine}, {fn(first)}, {p}, {back})"
            return f"Equal.trans(R, {lhs}, {mid}, {fn(first)}, eqs({place}n)({first}, {_listed(rest)}), {rest_of})"

        base = part(core.subst(d.body.base, {row: core.IConst(0)}), "0n",
                    f"L.rec{side}_{name}_base({', '.join([self.law_args] + rest)})", self.reads(side))
        em.rows = {side: lambda idx: self.d(side, name, [before] + idx),
                   law_side: lambda idx: self.inlined_call(side, name, [before] + idx)}
        try:
            step = part(core.subst(d.body.step, {row: core.IVar(before)}), f"1n+{before}",
                        f"L.rec{side}_{name}_step({', '.join([self.law_args, before] + rest)})",
                        self.reads(side, lambda read: self.call(me, [before] + self.indices(read))))
        finally:
            em.rows = {}
        body = f"match {row}:\n    case 0n:\n      {base}\n    case 1n+{before}:\n      {step}"
        self.lemma((side, name), d.vars, self.d(side, name, d.vars), self.inlined_call(side, name, d.vars), body)

    def in_lockstep(self, name):
        """The spec's recurrence equals the candidate's at every row.

        By induction on the row. The kernel says of each: row 0 is its base, and row p + 1
        is its step over its own row p (`K.Row`). The laws say the bases are equal, and the
        steps are equal when both read the spec's row p. So row 0 agrees; and at row p + 1
        the candidate's step reads its own row p, which is the spec's by this lemma at p."""
        mine, theirs = prove.lockstep_pair(*self.lockstep[name], self.maps.get(name))
        row, rest = theirs.vars[0], list(theirs.vars[1:])
        em, me, before = self.em, self.upcoming(), "pr"
        spec_rest = self.mapped(name, ["_"] + rest)[1:]       # the spec's index, of the candidate's

        def part(first, law, pick, row_of):
            """d of the spec at row `first` == its equation over d == the same in the laws'
            reading == the candidate's in the laws' reading == over d == d of the candidate."""
            sides = []
            for side, d in (("S", mine), ("C", theirs)):
                body = pick(d)
                at = spec_rest if side == "S" else rest
                # the row before: the spec's at its index; the candidate's at its own, which the
                # laws read at the spec's (mapped)
                em.rows = {side: lambda idx, side=side: self.d(side, name, [before] + idx),
                           "L" + side: (lambda idx: self.d("S", name, [before] + idx)) if side == "S"
                           else (lambda idx: self.d("S", name, self.mapped(name, [before] + idx)))}
                try:
                    over, law_reading = em.e(body, side), em.e(body, "L" + side)
                    p = self.cong(body, side, "L" + side,
                                  self.reads(side, (lambda read: None) if side == "S" else row_of))
                finally:
                    em.rows = {}
                eq = f"eqs({self.place(side, name)}n)({first}, {_listed(at)})"
                sides.append((self.d(side, name, [first] + at), over, law_reading, p, eq))
            (ls, so, sl, sp, se), (lc, co, cl, cp, ce) = sides
            # from the candidate's reading in the laws back to the candidate's tensor
            back = f"Equal.sym(R, {lc}, {co}, {ce})"
            if cp is not None:
                back = f"Equal.trans(R, {cl}, {co}, {lc}, Equal.sym(R, {co}, {cl}, {cp}), {back})"
            across = f"Equal.trans(R, {sl}, {cl}, {lc}, {law}, {back})"
            if sp is not None:
                across = f"Equal.trans(R, {so}, {sl}, {lc}, {sp}, {across})"
            return f"Equal.trans(R, {ls}, {so}, {lc}, {se}, {across})"

        def previous(read):
            # the candidate reads its own row before: the spec's, by this lemma one row down
            idx = self.indices(read)
            return (f"Equal.sym(R, {self.d('S', name, self.mapped(name, [before] + idx))}, "
                    f"{self.d('C', name, [before] + idx)}, {self.call(me, [before] + idx)})")

        base = part("0n", f"L.eq_{name}_base({', '.join([self.law_args] + rest)})",
                    lambda d: core.subst(d.body.base, {d.vars[0]: core.IConst(0)}), None)
        step = part(f"1n+{before}", f"L.eq_{name}_step({', '.join([self.law_args, before] + rest)})",
                    lambda d: core.subst(d.body.step, {d.vars[0]: core.IVar(before)}), previous)
        body = f"match {row}:\n    case 0n:\n      {base}\n    case 1n+{before}:\n      {step}"
        self.lemma(("agree", name), theirs.vars, self.d("S", name, [row] + spec_rest), self.d("C", name, theirs.vars),
                   body)
        self.inside[name] = []

    def inlined_call(self, side, name, vars):
        return f"L.{side}_{name}({', '.join([self.def_args] + list(vars))})"

    def agree(self, name):
        """The spec's tensor equals the candidate's tensor of the same name."""
        s, c = self.sdefs[name], self.cdefs[name]
        lhs, rhs = self.d("S", name, s.vars), self.d("C", name, s.vars)
        if name in self.verbatim:
            def leaf(read):
                if read.tensor not in self.sdefs:
                    return None
                return self.call(self.done["agree", read.tensor], self.indices(read))

            a, b = self.em.e(s.body, "S"), self.em.e(s.body, "C")
            back = f"Equal.sym(R, {rhs}, {b}, {self.equation('C', name, s.vars)})"
            p = self.cong(s.body, "S", "C", leaf)
            rest = back if p is None else f"Equal.trans(R, {a}, {b}, {rhs}, {p}, {back})"
            body = f"Equal.trans(R, {lhs}, {a}, {rhs}, {self.equation('S', name, s.vars)}, {rest})"
            premises = ()
        else:
            # An output that nothing reads may have its law only inside its axes, as the claim.
            premises = self.laws.bounds.get(name, [])
            a, b = self.inlined_call("S", name, s.vars), self.inlined_call("C", name, s.vars)
            proved = f"L.eq_{name}({', '.join([self.law_args] + list(s.vars) + [p for p, _ in premises])})"
            back = f"Equal.sym(R, {rhs}, {b}, {self.call(self.done['C', name], s.vars)})"
            body = (f"Equal.trans(R, {lhs}, {a}, {rhs}, {self.call(self.done['S', name], s.vars)}, "
                    f"Equal.trans(R, {a}, {b}, {rhs}, {proved}, {back}))")
        self.lemma(("agree", name), s.vars, lhs, rhs, body, premises)
        self.inside[name] = [p for p, _ in premises]

    def text(self):
        em = self.em
        rows = [None] * len(em.tid)
        for name, k in em.tid.items():
            if name in self.claimed:    # a cut tensor: the spec's own
                rows[k] = f"d({self.claim.place['S'][name]}n, a)"
            else:
                rows[k] = f"t({k}n, a)"
        head = ["# Generated by lemma. Not trusted: Bend checks that this derives CLAIM.bend.",
                "import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K",
                "import ./LAWS.bend as L", "import ./PROOF.bend as Pf", "import ./CLAIM.bend as C", "",
                _table("remap", f"~R: Data, ~t: {prove.FAMILY}, ~d: {prove.FAMILY}, k: Nat, +a: +List<Nat>",
                       "R", rows)]
        # The obligations define S_ for every spec tensor the candidate lacks or must match by proof.
        for d in self.spec.defs:
            if d.name not in self.claimed or d.name in self.todo:
                self.unfold("S", d.name)
        for d in self.cand.defs:        # a topological order of the candidate
            if d.name in self.lockstep:
                self.in_lockstep(d.name)
            elif d.name in self.verbatim:
                self.agree(d.name)
                if d.name in em.temps:
                    self.unfold("C", d.name)
            elif d.name in self.claimed:
                self.unfold("C", d.name)
                self.agree(d.name)
            else:
                self.unfold("C", d.name)
        params = [a for a, _ in prove.PRE + self.claim.hyps]
        ground = prove.PRE_ARGS + "".join(f", ~{a}" for a, _ in self.claim.hyps)
        for law, name in zip(self.claim.names, self.claim.outputs, strict=True):
            vars = self.claim.vars[law]
            premises = [p for p, _ in self.claim.inside.get(law, [])]
            used = self.inside.get(name, [])
            if any(p not in premises for p in used):
                raise prove.Unsupported(f"the law for {name} assumes more than the claim")
            solved = f"~(+k => K.solves({prove.PRE_ARGS}, C.system(), k))"
            call = ", ".join([ground, f"~({VALUE})", solved] + vars + used)
            self.out.append(f"def C.{law}({', '.join(params + vars + premises)}):\n  {self.done['agree', name]}({call})\n")
        return "\n".join(head + self.out)


def flat(spec, cand, laws, claim, *, cuts=False) -> str:
    """GLUE.bend: the claim, from the laws of `prove._laws(spec, cand, cuts=cuts)`."""
    try:
        return _Glue(spec, cand, laws, claim, cuts).text()
    except KeyError as e:
        raise prove.Unsupported(f"no derivation of the claim: {e} is read before it is related") from e
