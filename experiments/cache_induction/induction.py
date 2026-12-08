"""Experimental equivalence check for a reference and an append-only streaming loop.

The experiment never installs an executable. A claim describes the reference rows,
the candidate's transition on arbitrary histories, and the actual order of its
returned histories. Only the separate proof uses a proposed cache invariant.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from lemma import control, prove, relational, relational_proof, sequence_certificate, symbolic_block
from lemma import relational_terms as rt
from lemma.relational_eval import Evaluator, ListValue, Range, Rows, Seq
from lemma.source import Unsupported


_LENGTH = rt.var("length")
_INDEX = rt.var("index")


def _need(condition, reason):
    if not condition:
        raise Unsupported(reason)


def _arguments(program):
    row = rt.Term("input_row", (_INDEX,), 0)
    x = Rows(rt.tabulate(_LENGTH, _INDEX, row), input_id=0)
    return (x, *(None for _ in program.functions[0].params[1:]))


def _reference(program):
    entry = program.functions[0]
    folds = [s for s in entry.body if isinstance(s, control.Fold)]
    if folds:
        # The old replay reference visits prefix lengths 1..n. Its existing
        # checker derives the initial, per-token and exit obligations from the body.
        _need(len(folds) == 1, "expected one outer reference loop")
        obs = relational._obligations(program, program, folds[0].target, None, {}, _LENGTH, _INDEX)
        witness = relational_proof.check_product(obs.base, obs.step, [(obs.output, obs.output)],
                                                counter=_INDEX, length=_LENGTH, context=repr(program))
        _need(witness.ok, "the reference's independent row histories were not proved")
        sequence_certificate.active.get().files["ReferenceRows.bend"] = witness.certificate
        seq = obs.output
    else:
        ev = Evaluator(program, canonical_indices=True)
        value = ev.call(0, _arguments(program))
        _need(isinstance(value, Seq), "the reference must return a tuple of tensor rows")
        seq = value.seq
    groups = seq.args if seq.op == "concat" else (seq,)
    _need(all(g.op == "tabulate" and g.args[0] == _LENGTH for g in groups),
          "expected one full-length row sequence per public history")
    return groups


def _returned_names(expr):
    parts = expr.args if expr.op == "concat" else (expr,)
    names = []
    for part in parts:
        match part:
            case control.Expr("tuple", (control.Expr("local", (), str() as name),), None):
                names.append(name)
            case _:
                raise Unsupported("expected a tuple built from whole histories")
    return names


@dataclass
class Loop:
    names: tuple[str, ...]
    outputs: list[str]
    update: dict[str, rt.Term]


def _candidate(program):
    entry = program.functions[0]
    _need(len(entry.body) >= 3, "missing streaming loop")
    *pre, loop, ret = entry.body
    _need(isinstance(loop, control.Fold) and not loop.otherwise and isinstance(ret, control.Return),
          "expected a final fold followed by its observable result")
    # Only independently owned, initially empty lists may survive the iteration.
    # This includes the Python idiom a, b = [], [].
    empty = control.Expr("list", (control.Expr("pack"),))
    for stmt in pre:
        _need(isinstance(stmt, control.Bind), "unsupported prologue")
        if type(stmt.target) is str:
            _need(stmt.value == empty, "expected an empty list initializer")
        else:
            _need(type(stmt.target) is tuple and stmt.value == control.Expr("pack", (empty,) * len(stmt.target)),
                  "expected simultaneous empty list initializers")
    names = tuple(k for s in pre for k in ((s.target,) if type(s.target) is str else s.target))
    _need(all(type(k) is str for k in names) and len(names) == len(set(names)) and
          not set(names).intersection(entry.params) and loop.target not in (*entry.params, *names),
          "expected fresh, distinct loop locals")
    ev = Evaluator(program, canonical_indices=True)
    # We are evaluating the body of function zero. Nested calls use the same
    # purity test and recursion guard as Evaluator.call.
    ev._active.add(0)
    env = dict(zip(entry.params, _arguments(program), strict=True))
    ev.block(pre, env)
    _need(ev.expr(loop.iterable, env) == Range(rt.lit(0), _LENGTH), "loop must visit every token in order")
    outputs = _returned_names(ret.value)
    _need(outputs and set(outputs) <= set(names), "unknown result history")
    for name in names:
        env[name] = ListValue(rt.Term("cache_slot", arg=name))
    with ev.assuming((rt.succ(_INDEX), _LENGTH)):
        update = symbolic_block.transfer(ev, loop, env, _INDEX, ())
    _need(update.keys() == set(names), "each history must append one row per iteration")
    return Loop(names, outputs, update)


def _depends_on_state(e):
    return e.op == "cache_slot" or any(map(_depends_on_state, e.args))


def _guess(reference, loop):
    """Match public streams by return position. A private row map may read the current token."""
    _need(len(loop.outputs) == len(reference), "different numbers of returned streams")
    targets = dict(zip(loop.outputs, reference, strict=True))
    for k in loop.names:
        if k not in targets:
            update = loop.update[k]
            _need(not _depends_on_state(update), "no invariant found for a private state-dependent history")
            targets[k] = rt.tabulate(_LENGTH, _INDEX, update)
    return targets


class Bend:
    """Emit the ordered row terms. Tensor and pure helper operations use shared typed symbols."""

    def __init__(self, names):
        self.slot = {k: i for i, k in enumerate(names)}
        self.tags = {}
        self.row_functions = {}

    def natural(self, e, bound):
        if e == _LENGTH:
            return "n"
        if e == _INDEX:
            return "i"
        if e.op == "bound":
            _need(0 <= e.arg < len(bound), "a row template captures an outer index")
            return bound[-1 - e.arg]
        if e.op == "succ":
            return "1n+" + self.natural(e.args[0], bound)
        if e.op == "literal" and type(e.arg) is int and e.arg >= 0:
            return f"{e.arg}n"
        raise Unsupported(f"could not emit natural index {e}")

    def row_function(self, body):
        # Bend specializes a template at the supplied function. Give identical
        # row expressions the same definition, including a key used inside attention.
        if body not in self.row_functions:
            text = self.emit(body, ("j",))
            self.row_functions[body] = (f"row_{len(self.row_functions)}", text)
        return self.row_functions[body][0]

    def emit(self, e, bound=()):
        """The candidate update uses state selectors. A tabulation uses concrete snoc semantics."""
        if e.op in ("var", "bound", "succ"):
            return f"R.Time{{{self.natural(e, bound)}}}"
        if e.op == "empty":
            return "R.Empty{}"
        if e.op == "cache_slot":
            return f"slot_{self.slot[e.arg]}(s)"
        if e.op == "tabulate":
            count, row = e.args
            return f"prefix(~{self.row_function(row)}, n, {self.natural(count, bound)})"
        if e.op == "singleton":
            return f"R.Pair{{R.Empty{{}}, {self.emit(e.args[0], bound)}}}"
        if e.op == "concat":
            result = self.emit(e.args[0], bound)
            for part in e.args[1:]:
                _need(part.op == "singleton", "only one-row cache extensions are supported inside an iteration")
                result = f"R.Pair{{{result}, {self.emit(part.args[0], bound)}}}"
            return result
        # A tensor input at literal position k and the same input at symbolic i
        # must denote the same row when i=k.
        if e.op == "input_row":
            children = [f"R.Time{{{self.natural(e.args[0], bound)}}}"]
        else:
            _need(e.op in {"linear", "affine", "capture", "literal", "add", "sub", "mul", "div",
                           "neg", "mean", "sum", "relu", "sqrt", "exp", "log", "maximum",
                           "pure_call", "iterable_value", "list_value", "tuple_value"},
                  f"unsupported row operation {e.op}")
            children = [self.emit(child, bound) for child in e.args]
        key = (e.op, type(e.arg).__name__, repr(e.arg), len(e.args))
        tag = self.tags.setdefault(key, len(self.tags))
        packed = "R.Empty{}"
        for child in reversed(children):
            packed = f"R.Pair{{{child}, {packed}}}"
        return f"R.Op{{{tag}n, {packed}}}"

    def claim(self, groups, loop):
        names = list(loop.names)
        fields = [f"h{j}" for j in range(len(names))]
        decl = ", ".join(f"{h}: R.Term" for h in fields)
        slots = ", ".join(fields)
        out = ["import Base", "import ./Relational.bend as R", "",
               "type State is Data:", f"  Slots{{{decl}}}", "",
               "def prefix(~row: @+n: Nat -> @+i: Nat -> R.Term, +n: Nat, +count: Nat) -> R.Term:",
               "  match count:", "    case 0n: R.Empty{}",
               "    case 1n+p: R.Pair{prefix(~row, n, p), row(n, p)}", ""]
        for j, field in enumerate(fields):
            out.extend([f"def slot_{j}(s: State) -> R.Term:", "  match s:",
                        f"    case Slots{{{slots}}}: {field}", ""])
        ref_rows = [self.row_function(g.args[1]) for g in groups]
        for update in loop.update.values():
            if not _depends_on_state(update):
                self.row_function(rt.tabulate(_LENGTH, _INDEX, update).args[1])
        updates = [self.emit(loop.update[k]) for k in names]
        for fn, body in self.row_functions.values():
            out.extend([f"def {fn}(+n: Nat, +j: Nat) -> R.Term:", "  " + body, ""])
        for j, update in enumerate(updates):
            out.extend([f"def append_{j}(+n: Nat, +i: Nat, +s: State) -> R.Term:", "  " + update, ""])
        base = ", ".join("R.Empty{}" for _ in fields)
        step = ", ".join(f"R.Pair{{slot_{j}(s), append_{j}(n, i, s)}}" for j in range(len(names)))
        out.extend(["def advance(+n: Nat, +i: Nat, +s: State) -> State:", f"  Slots{{{step}}}", "",
                    "def run(+n: Nat, +t: Nat) -> State:", "  match t:", f"    case 0n: Slots{{{base}}}",
                    "    case 1n+i: advance(n, i, run(n, i))", ""])
        ref = observed = "R.Empty{}"
        for j in reversed(range(len(groups))):
            ref = f"R.Pair{{prefix(~{ref_rows[j]}, n, n), {ref}}}"
            observed = f"R.Pair{{slot_{self.slot[loop.outputs[j]]}(s), {observed}}}"
        out.extend(["def observe(+s: State) -> R.Term:", "  " + observed, "",
                    "def reference(+n: Nat) -> R.Term:", "  " + ref, "",
                    "law equivalent:", "  for +n: Nat",
                    "  {observe(run(n, n)) == reference(n) : R.Term}", ""])
        return "\n".join(out)

    def proof(self, loop, targets):
        out = ["import Base", "import ./Relational.bend as R", "import ./CLAIM.bend as C", ""]
        parts = []
        for k in loop.names:
            row, _ = self.row_functions[targets[k].args[1]]
            parts.append(f"C.prefix(~C.{row}, n, t)")
        out.extend(["def predicted(+n: Nat, +t: Nat) -> C.State:",
                    f"  C.Slots{{{', '.join(parts)}}}", "",
                    "def induct(+n: Nat, +t: Nat) -> {C.run(n, t) == predicted(n, t) : C.State}:",
                    "  match t:", "    case 0n: {==}", "    case 1n+i:",
                    "      Equal.cong(C.State, C.State, s => C.advance(n, i, s),",
                    "                 C.run(n, i), predicted(n, i), induct(n, i))", "",
                    "def C.equivalent(n):",
                    "  Equal.cong(C.State, R.Term, s => C.observe(s), C.run(n, n), predicted(n, n), induct(n, n))",
                    ""])
        return "\n".join(out)


@dataclass
class Report:
    checked: bool
    stage: str
    detail: str = ""


def compare(spec, candidate, directory=None):
    """Check a certificate over the old symbolic translation. Production admission stays separate."""
    try:
        _need(spec.functions[0].params == candidate.functions[0].params, "incompatible entry arguments")
        refused = relational.screen(candidate)
        _need(refused is None, f"candidate screen: {refused}")
        with sequence_certificate.recording(rt._normalize_body, 60) as audit:
            groups = _reference(spec)
            loop = _candidate(candidate)
            emit = Bend(loop.names)
            identity = [sha256(repr(p).encode()).hexdigest() for p in (spec, candidate)]
            claim = (f"# Captured reference {identity[0]}\n# Captured candidate {identity[1]}\n"
                     + emit.claim(groups, loop))
            proof = emit.proof(loop, _guess(groups, loop))
            ok, detail = audit.check(60)
            if not ok:
                return Report(False, "translation", detail)
            deps = ((relational_proof.LIBRARY.name, relational_proof.LIBRARY.read_text()), ("CLAIM.bend", claim))
            if directory is not None:
                directory = Path(directory)
                directory.mkdir(exist_ok=True, parents=True)
                for filename, body in (*deps, ("Proof.bend", proof), *audit.files.items()):
                    (directory / filename).write_text(body)
                (directory / "symbols.txt").write_text("\n".join(f"{v}: {k!r}" for k, v in emit.tags.items()) + "\n")
            ok, detail = prove.check_generated("Proof.bend", proof, deps, prove.bend_binary(), 60)
            stage = "induction" if ok or "SOME PROOFS FAIL" in detail else "checker error"
            return Report(ok, stage, detail)
    except Unsupported as exc:
        return Report(False, "unsupported", str(exc))
