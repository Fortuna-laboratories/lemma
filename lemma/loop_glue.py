"""Untrusted. Derive a row-loop claim.

`loop_claim.claim` states what the structured gate asserts: the two programs,
as Loop.bend data, return the same rows for every length. This module writes
the Bend proof. Bend checks it against the claim, so a mistake here, in the
hints, or in the mirror interpreter below can only reject a candidate.

The proof splits the length. Below a threshold T both programs are run by
the checker. From T on, n = T + m: the checker runs both prologues and the
iterations that do not pair up, and `Loop.align` covers the remaining m joint
iterations with an invariant: the two output histories are equal, and each
loop-carried tensor equals the expression its hint names. What is left are
identities in an abelian group, proved by sorting both sides.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from .loop_claim import HYPS, MODEL, MODEL_ARGS, Claim, Loop
from .source import Unsupported

DECL = ", ".join(f"~{a}: {ty}" for a, ty in MODEL + HYPS)
ARGS = ", ".join(f"~{a}" for a, _ in MODEL + HYPS)
GROUP = "~V, ~add, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg"
MODEL_DECL = ", ".join(f"~{a}: {ty}" for a, ty in MODEL)
ZERO = ("zero",)


def _need(test, why):
    if not test:
        raise Unsupported(f"no derivation of the row-loop claim: {why}")


# -- terms: ("zero",) ("atom", text, key) ("add", a, b) ("neg", a) ------------------------

def _pos(k, sym):
    """A position: the literal k, or k + t."""
    return (f"{k}n+t" if k else "t") if sym else f"{k}n"


def _row(k, sym):
    return ("atom", f"row({_pos(k, sym)})", (0, sym, k))


def _read(state, slot):
    return ("atom", f"L.val(~V, ~zero, {state}, {slot}n)", (1, state, slot))


def _interval(k, sym, width):
    out = ZERO
    for p in range(width):
        out = ("add", out, _row(k + p, sym))
    return out


def render(x, holes=()):
    if x[0] == "zero":
        return "zero"
    if x[0] == "atom":
        return "_" if x[2] in holes else x[1]
    if x[0] == "neg":
        return f"neg({render(x[1], holes)})"
    return f"add({render(x[1], holes)}, {render(x[2], holes)})"


def _atoms(x):
    if x[0] == "atom":
        yield x
    for child in x[1:] if x[0] in ("add", "neg") else ():
        yield from _atoms(child)


def _replace(x, values):
    if x[0] == "atom":
        return values.get(x[2], x)
    if x[0] == "neg":
        return ("neg", _replace(x[1], values))
    if x[0] == "add":
        return ("add", _replace(x[1], values), _replace(x[2], values))
    return x


# -- equality proofs as text ---------------------------------------------------------------

@dataclass
class Pf:
    lhs: str
    rhs: str
    term: str | None = None     # None: the two sides are the same text

    def text(self):
        return self.term or "{==}"


def _trans(p, q):
    if p.term is None:
        return q
    if q.term is None:
        return p
    assert p.rhs == q.lhs, (p.rhs, q.lhs)
    return Pf(p.lhs, q.rhs, f"Equal.trans(V, {p.lhs}, {p.rhs}, {q.rhs}, {p.term}, {q.term})")


def _sym(p):
    return p if p.term is None else Pf(p.rhs, p.lhs, f"Equal.sym(V, {p.lhs}, {p.rhs}, {p.term})")


def _cong(ctx, p):
    if p.term is None:
        return Pf(ctx(p.lhs), ctx(p.lhs))
    return Pf(ctx(p.lhs), ctx(p.rhs), f"Equal.cong(V, V, u => {ctx('u')}, {p.lhs}, {p.rhs}, {p.term})")


def _lemma(name, lhs, rhs, *args):
    return Pf(lhs, rhs, f"LL.{name}({', '.join([GROUP, *args])})")


# -- an abelian group: sort the signed atoms, cancel opposite pairs ---------------------------

def _signed(s):
    sign, atom = s
    return atom[1] if sign > 0 else f"neg({atom[1]})"


def _chain(items):
    out = "zero"
    for s in reversed(items):
        out = f"add({_signed(s)}, {out})"
    return out


def _insert(s, items):
    """add(s, chain(items)) == chain(result)"""
    if not items:
        return [s], Pf(f"add({_signed(s)}, zero)", f"add({_signed(s)}, zero)")
    head, tail = items[0], items[1:]
    here = f"add({_signed(s)}, {_chain(items)})"
    if s[1][2] == head[1][2] and s[0] != head[0]:
        name = "cancel" if s[0] > 0 else "uncancel"
        return tail, _lemma(name, here, _chain(tail), s[1][1], _chain(tail))
    if s[1][2] <= head[1][2]:
        return [s, *items], Pf(here, here)
    rest, inner = _insert(s, tail)
    swapped = _lemma("swap", here, f"add({_signed(head)}, add({_signed(s)}, {_chain(tail)}))",
                     _signed(s), _signed(head), _chain(tail))
    return [head, *rest], _trans(swapped, _cong(lambda u: f"add({_signed(head)}, {u})", inner))


def _merge(a, b):
    """add(chain(a), chain(b)) == chain(result)"""
    if not a:
        return b, _lemma("zero_add", f"add(zero, {_chain(b)})", _chain(b), _chain(b))
    s, rest = a[0], a[1:]
    merged, inner = _merge(rest, b)
    assoc = Pf(f"add({_chain(a)}, {_chain(b)})", f"add({_signed(s)}, add({_chain(rest)}, {_chain(b)}))",
               f"add_assoc({_signed(s)}, {_chain(rest)}, {_chain(b)})")
    out, last = _insert(s, merged)
    return out, _trans(_trans(assoc, _cong(lambda u: f"add({_signed(s)}, {u})", inner)), last)


def _negate(items):
    """neg(chain(items)) == chain(opposite of each)"""
    if not items:
        return [], _lemma("neg_zero", "neg(zero)", "zero")
    s, rest = items[0], items[1:]
    flipped, inner = _negate(rest)
    opposite = (-s[0], s[1])
    split = _lemma("neg_add", f"neg({_chain(items)})", f"add(neg({_signed(s)}), neg({_chain(rest)}))",
                   _signed(s), _chain(rest))
    tail = f"neg({_chain(rest)})"
    if s[0] > 0:
        first = Pf(f"add(neg({_signed(s)}), {tail})", f"add(neg({_signed(s)}), {tail})")
    else:
        first = _cong(lambda u: f"add({u}, {tail})",
                      _lemma("neg_neg", f"neg({_signed(s)})", s[1][1], s[1][1]))
    second = _cong(lambda u: f"add({_signed(opposite)}, {u})", inner)
    return [opposite, *flipped], _trans(_trans(split, first), second)


def _canon(x):
    """x == chain(result)"""
    if x[0] == "zero":
        return [], Pf("zero", "zero")
    if x[0] == "atom":
        return [(1, x)], Pf(x[1], f"add({x[1]}, zero)", f"Equal.sym(V, add({x[1]}, zero), {x[1]}, add_zero({x[1]}))")
    if x[0] == "neg":
        items, inner = _canon(x[1])
        out, last = _negate(items)
        return out, _trans(_cong(lambda u: f"neg({u})", inner), last)
    a, pa = _canon(x[1])
    b, pb = _canon(x[2])
    right = render(x[2])
    step = _trans(_cong(lambda u: f"add({u}, {right})", pa), _cong(lambda u: f"add({_chain(a)}, {u})", pb))
    out, last = _merge(a, b)
    return out, _trans(step, last)


def _equal(left, right) -> Pf:
    """left == right in every abelian group, or Unsupported."""
    a, pa = _canon(left)
    b, pb = _canon(right)
    _need([(s, x[2]) for s, x in a] == [(s, x[2]) for s, x in b],
          f"{render(left)} and {render(right)} differ as sums of rows")
    return _trans(pa, _sym(pb))


# -- hints -------------------------------------------------------------------------------------

def _value_hint(source, x):
    """`x[:, i:i+3].sum(1)` -> a function from the position i to a term."""
    tree = ast.parse(source, mode="eval").body

    def position(e, i):
        if isinstance(e, ast.Constant) and type(e.value) is int and e.value >= 0:
            return e.value, False
        if isinstance(e, ast.Name) and e.id == "i":
            return i
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
            (a, sa), (b, sb) = position(e.left, i), position(e.right, i)
            _need(not sb or (isinstance(e.op, ast.Add) and not sa), "unsupported position in a value hint")
            return (a + b if isinstance(e.op, ast.Add) else a - b), sa or sb
        raise Unsupported("unsupported position in a value hint")

    def cut(e):
        _need(isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id == x
              and isinstance(e.slice, ast.Tuple) and len(e.slice.elts) == 2
              and isinstance(e.slice.elts[0], ast.Slice)
              and not any((e.slice.elts[0].lower, e.slice.elts[0].upper, e.slice.elts[0].step)),
              "a value hint reads x[:, ...]")
        return e.slice.elts[1]

    def term(e, i):
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
            a, b = term(e.left, i), term(e.right, i)
            return ("add", a, b if isinstance(e.op, ast.Add) else ("neg", b))
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            return ("neg", term(e.operand, i))
        if (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "sum"
                and len(e.args) == 1 and not e.keywords and isinstance(e.args[0], ast.Constant)
                and e.args[0].value == 1):
            key = cut(e.func.value)
            _need(isinstance(key, ast.Slice) and key.step is None and key.upper is not None,
                  "a window in a value hint needs an end")
            (a, sa), (b, sb) = (position(key.lower, i) if key.lower else (0, False)), position(key.upper, i)
            _need(sa == sb and a >= 0, "a window in a value hint must follow i at both ends")
            return _interval(a, sa, max(0, b - a))
        key = cut(e)
        _need(not isinstance(key, ast.Slice), "unsupported value hint")
        k, sym = position(key, i)
        _need(k >= 0, "a value hint reads a negative position")
        return _row(k, sym)

    term(tree, (0, True))      # reject an unsupported hint before any proof is written
    return lambda i: term(tree, i)


# -- the mirror interpreter ----------------------------------------------------------------------

def _literals(stmts):
    """Every literal a guard or a clamp compares with N."""
    for s in stmts:
        if s[0] == "clamp":
            yield s[3]
        elif s[0] == "if":
            yield s[2] + 1
            yield from _literals(s[3])
            yield from _literals(s[4])


class _Side:
    def __init__(self, tag, loop: Loop, peel, values):
        self.tag, self.loop, self.peel = tag, loop, peel
        self.values = values                    # tensor slot -> hint
        self.least = max([loop.lo + loop.minus - loop.plus + peel, *_literals(loop.pre), *_literals(loop.body), 0])

    def settle(self, threshold):
        loop = self.loop
        self.extra = threshold + loop.plus - loop.minus - loop.lo   # iterations before the joint ones
        self.start = loop.lo + self.extra                           # the loop variable at joint time 0
        self.shift = self.extra - self.peel                         # the hints' i at joint time 0

    def position(self, idx, j):
        k, sym = j
        kind, c = idx
        return (c, False) if kind == "at" else (k + c if kind == "up" else k - c, sym)

    def eval(self, e, j, vals):
        kind = e[0]
        if kind == "get":
            _need(e[1] in vals, "a tensor is read before the mirror assigns it")
            return vals[e[1]]
        if kind == "row":
            return _row(*self.position(e[1], j))
        if kind == "win":
            return _interval(*self.position(e[1], j), e[2])
        if kind == "neg":
            return ("neg", self.eval(e[1], j, vals))
        a, b = self.eval(e[1], j, vals), self.eval(e[2], j, vals)
        return ("add", a, b if kind == "add" else ("neg", b))

    def block(self, stmts, j, vals, hists):
        for s in stmts:
            kind = s[0]
            if kind == "new":
                hists[s[1]] = []
            elif kind == "let":
                vals[s[1]] = self.eval(s[2], j, vals)
            elif kind == "clamp":       # n = T + m and T is at least every clamp bound
                vals[s[1]] = _interval(s[2], False, max(0, s[3] - s[2]))
            elif kind == "push":
                hists.setdefault(s[1], []).append(self.eval(s[2], j, vals))
            else:                       # n = T + m exceeds every guard bound
                self.block(s[3] if s[1] in (0, 1, 5) else s[4], j, vals, hists)

    def entry(self):
        """The state when the joint iterations begin, for n = T + m."""
        vals, hists = {}, {}
        self.block(self.loop.pre, (0, False), vals, hists)
        for k in range(self.extra):
            self.block(self.loop.body, (self.loop.lo + k, False), vals, hists)
        return vals, hists

    def step(self, state):
        """One joint iteration from an arbitrary state: final tensors, rows appended."""
        vals = {slot: _read(state, slot) for slot in self.loop.tensors.values()}
        hists = {}
        self.block(self.loop.body, (self.start, True), vals, hists)
        return vals, hists

    def carried(self):
        """Tensor slots an iteration reads before it writes them."""
        vals, hists = self.step("s")
        used = {x[2][2] for value in [*vals.values(), *sum(hists.values(), [])] for x in _atoms(value) if x[2][0] == 1}
        return sorted(used)

    def state(self, n):
        model = MODEL_ARGS
        return (f"L.loop({model}, C.body{self.tag}(), {n}, {self.extra}n, {self.loop.lo}n, "
                f"L.exec({model}, C.pre{self.tag}(), {n}, 0n, L.Init{{}}))")


def _hist_proof(base_a, base_b, base, rows_a, rows_b):
    """Equal histories after appending pairwise equal rows."""
    proof = base
    for a, b, eq in zip(rows_a, rows_b, [_equal(x, y) for x, y in zip(rows_a, rows_b)], strict=True):
        ta, tb = render(a), render(b)
        proof = f"LL.snoc(~V, {base_a}, {base_b}, {ta}, {tb}, {proof}, {eq.text()})"
        base_a, base_b = f"L.Snoc{{{base_a}, {ta}}}", f"L.Snoc{{{base_b}, {tb}}}"
    return proof


def _hist_type(base_a, base_b, rows_a, rows_b, holes=()):
    for a, b in zip(rows_a, rows_b, strict=True):
        base_a = f"L.Snoc{{{base_a}, {render(a, holes)}}}"
        base_b = f"L.Snoc{{{base_b}, {render(b, holes)}}}"
    return f"{{{base_a} == {base_b} : L.Hist<V>}}"


def derive(claim: Claim, hints) -> str:
    """GLUE.bend: a proof of `claim`, found with the proposal's alignment and invariant hints."""
    a, b = claim.sides
    _need(type(hints) is dict, "no hints")
    align, patterns = hints.get("align"), hints.get("invariant")
    reference = hints.get("reference_invariant") or {}
    _need(type(patterns) is dict and type(reference) is dict, "no invariant")
    peels = [0, 0]
    if type(align) is dict:
        for i, key in enumerate(("reference", "candidate")):
            peel = align.get(key, {}).get("peel", 0) if type(align.get(key)) is dict else 0
            _need(type(peel) is int and 0 <= peel <= 64, "invalid peel")
            peels[i] = peel

    def values(loop, rules):
        out = {}
        for name, rule in rules.items():
            if type(rule) is dict and set(rule) == {"value"} and type(rule["value"]) is str and name in loop.tensors:
                try:
                    out[loop.tensors[name]] = _value_hint(rule["value"], loop.x)
                except SyntaxError as e:
                    raise Unsupported(f"no derivation of the row-loop claim: {e}") from e
        return out

    sides = [_Side("A", a, peels[0], values(a, reference)), _Side("B", b, peels[1], values(b, patterns))]
    threshold = max(s.least for s in sides)
    _need(threshold <= 64, "the proof would enumerate too many short inputs")
    for s in sides:
        s.settle(threshold)
        missing = [k for k in s.carried() if k not in s.values]
        _need(not missing, f"no value hint for the loop-carried tensor in slot {missing} of side {s.tag}")
    n = f"{threshold}n+m" if threshold else "m"
    model = MODEL_ARGS

    # The invariant at joint time t: equal output histories, and every hinted tensor.
    facts = []          # (side, slot, hint)
    for s in sides:
        facts += [(s, slot, hint) for slot, hint in sorted(s.values.items())]
    state = {"A": "a", "B": "b"}
    out_a, out_b = f"L.rows(~V, a, {a.out}n)", f"L.rows(~V, b, {b.out}n)"
    parts = [f"{{{out_a} == {out_b} : L.Hist<V>}}"]
    parts += [f"{{{_read(state[s.tag], slot)[1]} == {render(hint((s.shift, True)))} : V}}" for s, slot, hint in facts]

    def nest(items):
        return items[0] if len(items) == 1 else f"{items[0]} & ({nest(items[1:])})"

    def tuple_(items):
        return items[0] if len(items) == 1 else f"({items[0]}, {tuple_(items[1:])})"

    def unpack(names):
        lines, rest = [], "h"
        for i, name in enumerate(names[:-1]):
            tail = names[-1] if i == len(names) - 2 else f"r{i}"
            lines.append(f"  ({name}, {tail}) = {rest}")
            rest = tail
        return lines

    names = [f"h{i}" for i in range(len(parts))]
    if len(parts) == 1:
        names = ["h"]
    out = ["# Generated by lemma. Not trusted: Bend checks that this derives CLAIM.bend.",
           "import Base", "import ./Loop.bend as L", "import ./LoopLemmas.bend as LL", "import ./CLAIM.bend as C", "",
           f"def Inv({MODEL_DECL}, +t: Nat, +a: L.State<V>, +b: L.State<V>) -> Type:", f"  {nest(parts)}", ""]

    # Entry: the invariant holds when the joint iterations begin.
    entries = [s.entry() for s in sides]
    rows_a, rows_b = entries[0][1].get(a.out, []), entries[1][1].get(b.out, [])
    _need(len(rows_a) == len(rows_b), "the two programs enter the joint loop with different numbers of rows")
    start = [_hist_proof("L.Empty{}", "L.Empty{}", "{==}", rows_a, rows_b)]
    for (s, slot, hint), (vals, _) in zip(facts, [entries[0 if s.tag == "A" else 1] for s, _, _ in facts]):
        _need(slot in vals, "a hinted tensor is not assigned before the joint loop")
        start.append(_equal(vals[slot], hint((s.shift, False))).text())
    sa, sb = sides[0].state(n), sides[1].state(n)
    out += [f"def entry({DECL}, +m: Nat) -> Inv({model}, 0n, {sa}, {sb}):", f"  {tuple_(start)}", ""]

    # Keep: one iteration of each body preserves it.
    steps = [s.step(state[s.tag]) for s in sides]
    pushed_a, pushed_b = steps[0][1].get(a.out, []), steps[1][1].get(b.out, [])
    _need(len(pushed_a) == len(pushed_b), "the two bodies append different numbers of rows")
    known = {_read(state[s.tag], slot)[2]: hint((s.shift, True)) for s, slot, hint in facts}
    goals = [(s, slot, steps[0 if s.tag == "A" else 1][0][slot], hint((s.shift + 1, True))) for s, slot, hint in facts]

    def goal(holes, done):
        """The goal with the reads in `done` replaced by their hinted values and `holes` marked."""
        values = {k: v for k, v in known.items() if k in done}
        items = [_hist_type(out_a, out_b, [_replace(x, values) for x in pushed_a],
                            [_replace(x, values) for x in pushed_b], holes)]
        items += [f"{{{render(_replace(final, values), holes)} == {render(target)} : V}}"
                  for _, _, final, target in goals]
        return nest(items)

    lines, done = unpack(names), set()
    present = {x[2] for term in [*pushed_a, *pushed_b, *(g[2] for g in goals)] for x in _atoms(term)}
    for name, (s, slot, hint) in zip(names[1:], facts):
        key = _read(state[s.tag], slot)[2]
        if key not in present:
            continue
        read, value = _read(state[s.tag], slot)[1], render(hint((s.shift, True)))
        lines.append(f"  %Equal.sym(V, {read}, {value}, {name}) : {goal({key}, done)}")
        done.add(key)
    clean_a = [_replace(x, known) for x in pushed_a]
    clean_b = [_replace(x, known) for x in pushed_b]
    kept = [_hist_proof(out_a, out_b, names[0], clean_a, clean_b)]
    kept += [_equal(_replace(final, known), target).text() for _, _, final, target in goals]
    lines.append(f"  {tuple_(kept)}")
    ja, jb = (f"{s.start}n+t" if s.start else "t" for s in sides)
    next_a = f"L.exec({model}, C.bodyA(), {n}, {ja}, a)"
    next_b = f"L.exec({model}, C.bodyB(), {n}, {jb}, b)"
    out += [f"def keep({DECL}, +m: Nat, +t: Nat, +a: L.State<V>, +b: L.State<V>, h: Inv({model}, t, a, b)) ->",
            f"    Inv({model}, 1n+t, {next_a}, {next_b}):", *lines, ""]

    out += [f"def exit({DECL}, +t: Nat, +a: L.State<V>, +b: L.State<V>, h: Inv({model}, t, a, b)) ->",
            f"    {{{out_a} == {out_b} : L.Hist<V>}}:", *unpack(names)[:1], f"  {names[0]}", ""]

    out += [f"def general({DECL}, +m: Nat) ->",
            f"    {{L.run({model}, C.progA(), {n}) == L.run({model}, C.progB(), {n}) : L.Hist<V>}}:",
            f"  L.align({model}, ~({n}), ~(C.bodyA()), ~(C.bodyB()), ~(+t => {ja}), ~(+t => {jb}),",
            f"          ~(+t => {{==}}), ~(+t => {{==}}), ~({a.out}n), ~({b.out}n),",
            f"          ~(+t => a => b => Inv({model}, t, a, b)),",
            f"          ~(+t => +a => +b => h => keep({ARGS}, m, t, a, b, h)),",
            f"          ~(+t => +a => +b => h => exit({ARGS}, t, a, b, h)),",
            f"          m, 0n, {sa}, {sb}, entry({ARGS}, m))", ""]

    params = ", ".join([a for a, _ in MODEL + HYPS] + ["n"])
    out.append(f"def C.{claim.law}({params}):")
    if threshold:
        out.append("  match n:")
        out += [f"    case {k}n: {{==}}" for k in range(threshold)]
        out.append(f"    case {threshold}n+m: general({ARGS}, m)")
    else:
        out.append(f"  general({ARGS}, n)")
    return "\n".join(out) + "\n"
