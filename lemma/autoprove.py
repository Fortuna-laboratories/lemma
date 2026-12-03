"""Generate Bend certificates directly from the two tensor IR programs."""
from __future__ import annotations

from dataclasses import replace
import os

from . import core, prove


# How many nodes one definition may unfold to before the proof writer gives up. Unfolding is
# how a claim is derived when the candidate names no tensor of the spec; a deep program
# unfolds to a large tree, and a larger tree only costs time. LEMMA_UNFOLD overrides it.
UNFOLD = int(os.environ.get("LEMMA_UNFOLD", 4_000_000))


class _Expander:
    """Inline private definitions, keeping inputs and shared tensors opaque as in laws()."""

    def __init__(self, program: core.Program, emitter: prove._Emitter):
        self.private = {d.name: d for d in program.defs if d.name not in emitter.tid}
        self.remaining = 0

    def expand(self, d: core.Def) -> core.Expr:
        self.remaining = UNFOLD
        env = {name: core.IVar(f"v{i}") for i, name in enumerate(d.vars)}
        return self._expr(d.body, env, 0)

    def _visit(self):
        # A small DAG of fused temporaries can unfold to an exponential tree.
        self.remaining -= 1
        if self.remaining < 0:
            raise prove.Unsupported("IR unfolding budget exceeded")

    def _index(self, x, env):
        self._visit()
        if isinstance(x, core.IVar):
            if x.name in env:
                # The replacement is already in the caller's scope. Count its
                # size, too, since substituting it several times duplicates it.
                return self._index(env[x.name], {})
            return x
        if isinstance(x, core.IBin):
            return core.IBin(x.op, self._index(x.a, env), self._index(x.b, env))
        if isinstance(x, core.IRead):
            return core.IRead(x.tensor, tuple(self._index(i, env) for i in x.idx))
        return x

    def _expr(self, x, env, depth):
        self._visit()
        if isinstance(x, core.Read):
            idx = tuple(self._index(i, env) for i in x.idx)
            d = self.private.get(x.tensor)
            if d is None:
                return core.Read(x.tensor, idx)
            return self._expr(d.body, dict(zip(d.vars, idx, strict=True)), depth)
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(self._expr(x.a, env, depth), self._expr(x.b, env, depth))
        if isinstance(x, (core.Neg, core.Fn)):
            return replace(x, a=self._expr(x.a, env, depth))
        if isinstance(x, core.Reduction):
            # Binding depth gives alpha-equivalent sums the same name even if
            # their siblings were reordered. v0, ... are reserved for free axes.
            var = f"j{depth}"
            body = self._expr(x.body, {**env, x.var: core.IVar(var)}, depth + 1)
            size = core.map_size(x.size, lambda n: self._index(n, env))
            return type(x)(var, size, body, self._expr(x.init, env, depth))
        if isinstance(x, core.Select):
            return core.Select(self._index(x.i, env), self._index(x.j, env),
                               self._expr(x.a, env, depth), self._expr(x.b, env, depth))
        if isinstance(x, core.Const):
            return x
        raise prove.Unsupported(f"cannot unfold {type(x).__name__}")


class _Prover:
    def __init__(self, emitter: prove._Emitter, laws: prove.Laws):
        self.emitter = emitter
        self.laws = laws
        self.helpers = []
        self.remaining = 0
        self.rendered: dict = {}

    def render(self, x):
        # The expanded terms only read opaque tensors, common to both sides.
        text = self.rendered.get(x)
        if text is None:
            text = self.rendered[x] = self.emitter.e(x, "S")
        return text

    def _term(self, left, right, axes):
        """Give a subproof a name if Bend rewrites need their own definition."""
        body = self.body(left, right, axes)
        if body is None or ("\n" not in body and len(body) < 1024):
            return body
        return self.named(left, right, axes, body)

    def named(self, left, right, axes, body, premise=None):
        """State `left == right` as its own definition, proved by `body`. A `premise`
        (name, type, evidence) is one more argument, for a proof that takes a fact apart."""
        name = f"subproof{len(self.helpers)}"
        binders = [f"~{p}: {ty}" for p, ty in self.laws.declarations]
        binders.extend(f"+{v}: Nat" for v in axes)
        args = [f"~{p}" for p in self.laws.params] + list(axes)
        if premise is not None:
            binders.append(f"{premise[0]}: {premise[1]}")
            args.append(premise[2])
        claim = f"{{{self.render(left)} == {self.render(right)} : R}}"
        self.helpers.append(f"def {name}({', '.join(binders)}) -> {claim}:\n  {body}\n")
        return f"{name}({', '.join(args)})"

    def spend(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise prove.Unsupported("proof search budget exceeded")

    def body(self, left, right, axes):
        from . import algebra, normal, sumproof

        self.spend()
        if left == right:
            return "{==}"
        term = sumproof.proof(left, right, self.emitter)
        if term is not None:
            return term
        if type(left) is type(right):
            # Try rewriting under the common operation first. A failed
            # decomposition may still be solved by regrouping the whole term.
            checkpoint = len(self.helpers)
            result = self._congruence(left, right, axes)
            if result is not None:
                return result
            del self.helpers[checkpoint:]
        return algebra.proof(left, right, self.render) or normal.proof(left, right, axes, self)

    def _congruence(self, left, right, axes):
        if isinstance(left, core.Reduction):
            if (left.size, left.init) != (right.size, right.init):
                return None
            var = left.var   # both sides have been alpha-renamed at this depth
            proof = self._term(left.body, right.body, axes + [var])
            if proof is None:
                return None
            size = self.emitter.i(core.size_expr(left.size))
            return (f"Lem.sum_cong(~R, ~{self.emitter.combine(left)}, ~({self.render(left.init)}), "
                    f"~(+{var} => {self.render(left.body)}), ~(+{var} => {self.render(right.body)}), "
                    f"~(+{var} => {proof}), {size})")
        if isinstance(left, core.Fn) and left.name != right.name:
            return None
        if isinstance(left, core.Select) and (left.i, left.j) != (right.i, right.j):
            return None
        if isinstance(left, (core.Neg, core.Fn)):
            children = ["a"]
        elif isinstance(left, (core.Add, core.Mul, core.Select)):
            children = ["a", "b"]
        else:
            return None

        term = None
        current = left
        args = [self.render(getattr(left, field)) for field in children]
        for i, field in enumerate(children):
            after = getattr(right, field)
            if getattr(current, field) == after:
                continue
            subproof = self._term(getattr(current, field), after, axes)
            if subproof is None:
                return None
            context = self.emitter.operation(left, *[("u" if j == i else a) for j, a in enumerate(args)])
            dest = replace(current, **{field: after})
            step = f"Equal.cong(R, R, u => {context}, {args[i]}, {self.render(after)}, {subproof})"
            if term is None:
                term = step
            else:
                term = (f"Equal.trans(R, {self.render(left)}, {self.render(current)}, "
                        f"{self.render(dest)}, {term}, {step})")
            current = dest
            args[i] = self.render(after)
        return term


def synthesize(spec: core.Program, cand: core.Program, laws: prove.Laws, *, cuts=False) -> str:
    """Construct a certificate for every outstanding IR equation, or report the open goal.

    The caller must pass the result to prove.check(), which independently
    regenerates the claims from spec and cand and asks Bend to check the proof.
    """
    em = prove._Emitter(spec, cand, cuts)
    s, c = _Expander(spec, em), _Expander(cand, em)
    prover = _Prover(em, laws)
    definitions = []
    for name in laws.names:
        tensor = name.removeprefix("eq_")
        axes = laws.vars[tensor]
        prover.remaining = 2048
        try:
            left = s.expand(spec.get(tensor))
            right = c.expand(cand.get(tensor))
            body = prover.body(left, right, axes)
        except (RecursionError, prove.Unsupported) as e:
            reason = "IR nesting too deep" if isinstance(e, RecursionError) else str(e)
            raise prove.Unsupported(f"{name}: {reason}") from e
        if body is None:
            # Substitution can expose computations (e.g. select(0 == 0))
            # that Bend reduces itself. Only the checker can accept this step.
            body = "{==}"
        definitions.append(f"def L.{name}({', '.join(laws.params + axes)}):\n  {body}\n")
    header = ["import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem",
              "import ./LAWS.bend as L", ""]
    return "\n".join(header + prover.helpers + definitions)
