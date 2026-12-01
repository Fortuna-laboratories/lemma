"""The Bend side: state the laws, check the proof.

For flat programs, both the spec and lifted CUDA are in the core calculus.
`laws` turns the claim "they compute the same tensors" into a
`LAWS.bend` file. `check` runs Bend on it together with the certificate.

The observable contract is equality of every declared output for the same
inputs. The symbolic tactic can optionally prove extra intermediate equalities
to split a large proof. A failed intermediate correspondence is discarded.
Fixed-shape output proofs can also enumerate positions with symbolic inputs.
Structured programs use control-flow induction.

Equality is over the reals, stated abstractly.  Scalars are an opaque type R
with opaque operations, and a law may use only the hypotheses in `AXIOMS`:
the commutative ring laws, and a few facts about exp, log and 1/x that hold
in the reals (with 1/0 read as 0).  Float constants are opaque, sizes are
opaque natural numbers, sqrt has no laws at all.  Nothing here is about
floating point: a proof says nothing on rounding, overflow or NaN.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import control, core
from .core import (Add, Const, Def, Expr, Fn, IBin, IConst, IExpr, IRead, IVar, Mul, Neg, Program,
                   Read, Select, Sum)

HERE = os.path.dirname(os.path.abspath(__file__))
FN_CODE = {name: k for k, name in enumerate(core.FNS)}   # exp log recip sqrt relu step

PRE = [
    ("R", "Data"),
    ("add", "R -> R -> R"),
    ("mul", "R -> R -> R"),
    ("neg", "R -> R"),
    ("fn", "Nat -> R -> R"),                       # fn(0n..5n) = exp log recip sqrt relu step
    ("c", "Nat -> R"),                             # c(0n) = 0, c(1n) = 1, the rest: float constants
    ("t", "Nat -> Nat -> Nat -> Nat -> Nat -> R"),  # t(id, i0, i1, i2, i3): a real tensor's element
    ("ix", "Nat -> Nat -> Nat -> Nat"),            # ix(id, i0, i1): an index tensor's element
    ("io", "Nat -> Nat -> Nat -> Nat"),            # io(0n, a, b) = a / b, io(1n, a, b) = a % b
    ("n", "Nat -> Nat"),                           # n(id): a size
]
PRE_DECL = ", ".join(f"~{a}: {ty}" for a, ty in PRE)
PRE_ARGS = ", ".join(f"~{a}" for a, _ in PRE)

# The whole trusted theory.  Each line holds in the real numbers, reading
# recip(0) as 0, step(x) as [x > 0], relu(x) as max(x, 0) and Pos(x) as x > 0.
AXIOMS = [
    ("add_assoc", "@x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}"),
    ("add_comm", "@x: R -> @y: R -> {add(x, y) == add(y, x) : R}"),
    ("add_zero", "@x: R -> {add(x, c(0n)) == x : R}"),
    ("add_neg", "@x: R -> {add(x, neg(x)) == c(0n) : R}"),
    ("mul_assoc", "@x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}"),
    ("mul_comm", "@x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}"),
    ("mul_one", "@x: R -> {mul(x, c(1n)) == x : R}"),
    ("distrib", "@x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}"),
    ("exp_add", "@x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}"),
    ("log_exp", "@x: R -> {fn(1n, fn(0n, x)) == x : R}"),
    ("recip_mul", "@x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}"),
    ("recip_recip", "@x: R -> {fn(2n, fn(2n, x)) == x : R}"),
    ("relu_step", "@x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}"),
    ("Pos", "R -> Type"),
    ("pos_exp", "@x: R -> Pos(fn(0n, x))"),
    ("pos_add", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))"),
    ("pos_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))"),
    ("pos_recip", "@x: R -> Pos(x) -> Pos(fn(2n, x))"),
    ("recip_cancel", "@x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}"),
    ("log_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}"),
    # every size is at least 1
    ("np", "Nat -> Nat"),
    ("n_succ", "@i: Nat -> {n(i) == 1n+np(i) : Nat}"),
]


class Unsupported(Exception):
    pass


@dataclass
class Laws:
    text: str                       # LAWS.bend
    names: list[str]                # laws a proof must fill, as eq_<tensor>
    identical: list[str]            # claimed tensors whose kernel is the spec's equation verbatim
    params: list[str]               # the parameter list every proof def takes (before the index variables)
    vars: dict[str, list[str]] = field(default_factory=dict)
    declarations: list[tuple[str, str]] = field(default_factory=list)
    proof_header: str = ""


def _nat(k: int) -> str:
    return f"{k}n"


class _Emitter:
    def __init__(self, spec: Program, cand: Program, cuts=False):
        self.spec, self.cand = spec, cand
        spec_shapes = {d.name: d.shape for d in spec.defs}
        self.claimed = [d.name for d in cand.defs if d.name in spec.outputs or
                        (cuts and len(d.shape) <= 4 and spec_shapes.get(d.name) == d.shape)]
        self.temps = {d.name for d in cand.defs} - set(self.claimed)
        reals = [i.name for i in spec.inputs if i.kind == "real"] + self.claimed
        self.tid = {name: k for k, name in enumerate(reals)}
        self.xid = {i.name: k for k, i in enumerate(i for i in spec.inputs if i.kind == "index")}
        consts: set[float] = set()
        ints: set[int] = set()
        for d in spec.defs + cand.defs:
            consts |= core.consts_of(d.body)
            ints |= core.ints_of(d.body)
        for i in spec.inputs:
            if i.bound is not None:
                ints.add(i.bound)
        self.cid = {0.0: 0, 1.0: 1}
        for v in sorted(consts - {0.0, 1.0}):
            self.cid[v] = len(self.cid)
        self.sid = {v: k for k, v in enumerate(sorted(ints - {0}))}
        for value in [*spec.inputs, *spec.defs, *cand.defs]:
            limit = 2 if value.name in self.xid else 4
            if (value.name in self.tid or value.name in self.xid) and len(value.shape) > limit:
                raise Unsupported(f"{value.name} has {len(value.shape)} axes; laws support up to {limit}")

    def i(self, e: IExpr) -> str:
        if isinstance(e, IVar):
            return e.name
        if isinstance(e, IConst):
            return "0n" if e.value == 0 else f"n({_nat(self.sid[e.value])})"
        if isinstance(e, IBin):
            a, b = self.i(e.a), self.i(e.b)
            if e.op == "+":
                return f"Nat.add({a}, {b})"
            if e.op == "*":
                return f"Nat.mul({a}, {b})"
            return f"io({'0n' if e.op == '//' else '1n'}, {a}, {b})"
        if isinstance(e, IRead):
            idx = [self.i(x) for x in e.idx] + ["0n"] * (2 - len(e.idx))
            return f"ix({_nat(self.xid[e.tensor])}, {', '.join(idx)})"
        raise TypeError(e)

    def e(self, x: Expr, side: str) -> str:
        if isinstance(x, Const):
            return f"c({_nat(self.cid[x.value])})"
        if isinstance(x, Read):
            idx = [self.i(y) for y in x.idx]
            if x.tensor in self.tid:
                return f"t({_nat(self.tid[x.tensor])}, {', '.join(idx + ['0n'] * (4 - len(idx)))})"
            return f"{side}_{x.tensor}({', '.join([PRE_ARGS] + idx)})"
        if isinstance(x, (Add, Mul, Select)):
            return self.operation(x, self.e(x.a, side), self.e(x.b, side))
        if isinstance(x, (Neg, Fn)):
            return self.operation(x, self.e(x.a, side))
        if isinstance(x, core.Reduction):
            return (f"P.sum(~R, ~{self.combine(x)}, ~({self.e(x.init, side)}), ~(+{x.var} => {self.e(x.body, side)}), "
                    f"{self.i(IConst(x.size))})")
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    @staticmethod
    def combine(x: core.Reduction) -> str:
        # Over the reals max(a,b) = b + relu(a-b). CUDA uses fmaxf directly.
        return "(+a => +b => add(b, fn(4n, add(a, neg(b)))))" if isinstance(x, core.Max) else "add"

    def operation(self, x: Expr, a: str, b: str | None = None) -> str:
        if isinstance(x, Add):
            return f"add({a}, {b})"
        if isinstance(x, Mul):
            return f"mul({a}, {b})"
        if isinstance(x, Neg):
            return f"neg({a})"
        if isinstance(x, Fn):
            return f"fn({_nat(FN_CODE[x.name])}, {a})"
        if isinstance(x, Select):
            return f"P.sel(~R, Nat.is_eq({self.i(x.i)}, {self.i(x.j)}), {a}, {b})"
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    def define(self, d: Def, side: str) -> str:
        d = core.canon(d)
        args = "".join(f", +{v}: Nat" for v in d.vars)
        return f"def {side}_{d.name}({PRE_DECL}{args}) -> R:\n  {self.e(d.body, side)}\n"


def _validate_names(p: Program, side: str) -> None:
    available = {i.name for i in p.inputs}
    if len(available) != len(p.inputs):
        raise Unsupported(f"the {side} declares duplicate inputs")
    defined = set()
    for d in p.defs:
        if d.name in available:
            raise Unsupported(f"the {side} redefines {d.name}")
        for name in core.reads_of(d.body):
            if name not in available:
                raise Unsupported(f"the {side} reads {name} before it is defined in {d.name}")
        available.add(d.name)
        defined.add(d.name)
    if len(set(p.outputs)) != len(p.outputs):
        raise Unsupported(f"the {side} declares duplicate outputs")
    for name in p.outputs:
        if name not in defined:
            raise Unsupported(f"the {side} does not compute {name}")


def laws(spec: Program, cand: Program, *, cuts=False) -> Laws:
    """State pointwise equivalence of normalized, well-typed tensor IR.

    The tracer and CUDA lifter establish expression typing and index bounds.
    Direct IR callers must supply that same invariant. Here we also check
    the interfaces and definition order used to compose the tensor laws.
    """
    return _laws(*_proof_programs(spec, cand), cuts=cuts)


def _proof_programs(spec, cand):
    _validate_names(spec, "spec")
    _validate_names(cand, "candidate")
    if set(spec.inputs) != set(cand.inputs):
        raise Unsupported("the candidate input declarations differ from the spec")
    if spec.outputs != cand.outputs:
        raise Unsupported("the candidate outputs differ from the spec")
    # Keep the declared input interface, including unused inputs. Unreachable
    # intermediates have no bearing on the returned tensors.
    return tuple(Program(p.inputs, core.live(p).defs, p.outputs) for p in (spec, cand))


def _laws(spec, cand, *, cuts=False):
    em = _Emitter(spec, cand, cuts)
    sdefs = {d.name: d for d in spec.defs}
    cdefs = {d.name: d for d in cand.defs}
    for name in em.claimed:
        if cdefs[name].shape != sdefs[name].shape:
            raise Unsupported(f"{name} has shape {cdefs[name].shape}, the spec says {sdefs[name].shape}")

    # A same-spelled private read alone says nothing about its producer.
    shared = set(em.tid) | set(em.xid)
    verbatim = set()
    for d in cand.defs:
        if (d.name in sdefs and core.canon(d) == core.canon(sdefs[d.name])
                and all(n in shared or n in verbatim for n in core.reads_of(d.body))):
            verbatim.add(d.name)
    identical = [n for n in em.claimed if n in verbatim]
    todo = [n for n in em.claimed if n not in identical]

    out = ["# Generated by lemma.  The claim: the candidate computes what the spec computes.",
           "import Base", "import ./Prelude.bend as P", ""]
    out.append("# real tensors, as t(id, i0, i1, i2, i3):")
    out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.tid.items()]
    if em.xid:
        out.append("# index tensors, as ix(id, i0, i1):")
        out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.xid.items()]
    out.append("# constants, as c(id):   " + ",  ".join(f"{k}n = {v!r}" for v, k in em.cid.items()))
    out.append("# sizes, as n(id):       " + ",  ".join(f"{k}n = {v}" for v, k in em.sid.items()))
    out.append("# functions, as fn(id, x): " + ",  ".join(f"{k}n = {name}" for name, k in FN_CODE.items()))
    out.append("# io(0n, a, b) = a / b,  io(1n, a, b) = a % b")
    out.append("")
    out.append("# The spec's tensors that the candidate does not have (S_) and the laws' left sides.")
    for d in spec.defs:
        if d.name not in em.claimed or d.name in todo:
            out.append(em.define(d, "S"))
    out.append("# The candidate's temporaries (C_) and the laws' right sides.")
    for d in cand.defs:
        if d.name in em.temps or d.name in todo:
            out.append(em.define(d, "C"))

    hyps = list(AXIOMS)
    for i in spec.inputs:
        if i.kind == "index" and i.bound is not None:
            if i.bound <= 0:
                # ix is a total function in Bend. A global bound ix(...) < 0
                # cannot describe an empty index tensor.
                raise Unsupported(f"cannot state a nonpositive index bound for {i.name}")
            hyps.append((f"lt_{i.name}",
                         f"@i0: Nat -> @i1: Nat -> {{Nat.is_lt(ix({_nat(em.xid[i.name])}, i0, i1), "
                         f"n({_nat(em.sid[i.bound])})) == True{{}} : Bool}}"))
    sizes = sorted(em.sid)
    for a in sizes:
        for b in sizes:
            for c2 in sizes:
                if 1 < b <= c2 and a == b * c2:
                    hyps.append((f"sz_{a}_{b}_{c2}",
                                 f"{{n({_nat(em.sid[a])}) == Nat.mul(n({_nat(em.sid[b])}), n({_nat(em.sid[c2])})) : Nat}}"))
    params = [a for a, _ in PRE] + [a for a, _ in hyps]

    vars: dict[str, list[str]] = {}
    for name in todo:
        d = core.canon(sdefs[name])
        vars[name] = list(d.vars)
        out.append(f"law eq_{name}:")
        out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
        out += [f"  for +{v}: Nat" for v in d.vars]
        args = ", ".join([PRE_ARGS] + list(d.vars))
        out.append(f"  {{S_{name}({args}) == C_{name}({args}) : R}}")
        out.append("")
    return Laws("\n".join(out) + "\n", [f"eq_{n}" for n in todo], identical, params, vars, PRE + hyps,
                proof_header=_CUTS_MARK if cuts else "")


def skeleton(l: Laws) -> str:
    """A PROOF.bend with every law left open."""
    out = ["import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L", ""]
    for name in l.names:
        vs = l.vars[name[3:]]
        out.append(f"def L.{name}({', '.join(l.params + vs)}):")
        out.append("  ?TODO")
        out.append("")
    return l.proof_header + "\n".join(out)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


@dataclass
class Result:
    ok: bool
    reason: str
    laws: list[str] = field(default_factory=list)
    identical: list[str] = field(default_factory=list)
    output: str = ""
    certificate: str | None = None  # accepted, automatically generated proof
    obligations: Laws | None = field(default=None, repr=False)  # actual claims checked


def bend_binary() -> str | None:
    return os.environ.get("LEMMA_BEND") or shutil.which("bend") or (
        os.path.expanduser("~/.bend/bin/bend") if os.path.exists(os.path.expanduser("~/.bend/bin/bend")) else None)


@lru_cache(maxsize=64)
def check_generated(filename, source, dependencies, bend, timeout):
    """Check a regenerated structural certificate with its exact library sources."""
    if not bend:
        return False, "Bend is not installed"
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-proof-") as directory:
            path = Path(directory)
            (path / filename).write_text(source)
            for name, contents in dependencies:
                (path / name).write_text(contents)
            result = subprocess.run([bend, filename, "--verdict"], cwd=path, capture_output=True,
                                    text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    log = (result.stdout + result.stderr).strip()
    return result.returncode == 0 and "ALL PROOFS CHECK" in log and "SOME PROOFS FAIL" not in log, log


_ALLOWED_IMPORTS = {"import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L"}


def screen(proof: str) -> str | None:
    """Refuse a proof file that could pass without proving: open goals,
    unchecked recursion, foreign code, or imports of anything but the laws."""
    code = "\n".join(line.split("#", 1)[0] for line in proof.splitlines())
    if "?" in code:
        return "the proof has open goals or unchecked defs (`?`)"
    if "@unsafe" in code:
        return "the proof uses @unsafe"
    if '"' in code or "'" in code:
        return "the proof contains string or foreign-import syntax"
    if re.search(r"\bdef\s+[Mm]ain\b", code) or re.search(r"\bdo\s", code) or re.search(r"\bIO\b", code):
        return "the proof defines a main or uses IO; a proof only proves"
    for line in code.splitlines():
        s = " ".join(line.split())
        if s.startswith("import") and s not in _ALLOWED_IMPORTS:
            return f"the proof may not `{s}`"
        if re.match(r"\s*(law|type)\b", line):
            pass   # helper laws and types are fine: they are checked like everything else
    if "import ./LAWS.bend as L" not in {" ".join(l.split()) for l in code.splitlines()}:
        return "the proof does not import ./LAWS.bend as L"
    return None


_CUTS_MARK = "# lemma: intermediate proof steps\n"


def _symbolic(spec, cand, obligations, cuts, lemmas, timeout):
    from . import autoprove

    try:
        generated = autoprove.synthesize(spec, cand, obligations, cuts=cuts)
    except (Unsupported, RecursionError) as e:
        return Result(False, str(e), obligations.names, obligations.identical, obligations=obligations)
    generated = obligations.proof_header + generated
    result = _checked(obligations, generated, lemmas, timeout)
    if result.ok:
        result.certificate = generated
    elif result.reason == "bend rejected the proof":
        location = re.search(r"^Location: L\.(\w+)\s*$", result.output, re.M)
        if location and location[1] in result.laws:
            result.reason += f" of {location[1]}"
    return result


def check(spec: Program | control.Program | control.Graph,
          cand: Program | control.Program | control.Graph,
          proof: str | None = None, lemmas: str | None = None,
          timeout: float = 600, *, invariant=None) -> Result:
    """Prove output equivalence, or replay a certificate against regenerated laws."""
    from . import control_proof, pointwise

    if invariant is not None:
        from . import relational
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return relational.check(spec, cand, invariant, proof=proof, timeout=timeout)

    structured = (control.Program, control.Graph)
    if isinstance(spec, structured) or isinstance(cand, structured):
        if not isinstance(spec, structured) or not isinstance(cand, structured):
            return Result(False, "control flow requires two structured programs")
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return control_proof.check(spec, cand, proof, timeout)

    try:
        spec, cand = _proof_programs(spec, cand)
        public = _laws(spec, cand)
        private = {d.name for d in spec.defs} - set(spec.outputs)
        has_cuts = any(d.name in private for d in cand.defs)
        if proof is not None:
            if proof.startswith(pointwise.MARK):
                return _checked(pointwise.Problem(spec, cand).laws, proof, lemmas, timeout)
            if proof.startswith(_CUTS_MARK):
                return _checked(_laws(spec, cand, cuts=True), proof, lemmas, timeout)
            replay = _checked(public, proof, lemmas, timeout)
            if not replay.ok and has_cuts and replay.reason == "bend rejected the proof":
                # Older modular certificates predate the proof-method header.
                legacy = _checked(_laws(spec, cand, cuts=True), proof, lemmas, timeout)
                if legacy.ok:
                    return legacy
            return replay
        if not public.names:
            return _checked(public, "", lemmas, timeout)

        deadline = time.monotonic() + timeout

        def remaining():
            return max(0.0, deadline - time.monotonic())

        result = _symbolic(spec, cand, public, False, lemmas, remaining())
        if result.ok or result.reason in ("bend is not installed", "bend timed out"):
            return result
        if has_cuts:
            # Optional helper claims can split a large proof. A failed
            # correspondence never becomes a reason to reject the candidate.
            modular = _symbolic(spec, cand, _laws(spec, cand, cuts=True), True, lemmas, remaining())
            if modular.ok:
                return modular
        try:
            finite = pointwise.Problem(spec, cand)
            generated = finite.certificate()
        except (Unsupported, RecursionError) as e:
            result.output = (result.output + "\n" + str(e)).strip()
            return result
        checked = _checked(finite.laws, generated, lemmas, remaining())
        if checked.ok:
            checked.certificate = generated
        return checked
    except (Unsupported, RecursionError) as e:
        return Result(False, f"unsupported: {e}")


def _checked(l: Laws, proof: str, lemmas, timeout) -> Result:
    if not l.names:
        return Result(True, "every output is the spec's equation verbatim", [], l.identical, obligations=l)
    if not proof.strip():
        return Result(False, f"no PROOF.bend ({len(l.names)} laws to prove)", l.names, l.identical)
    bad = screen(proof)
    if bad:
        return Result(False, bad, l.names, l.identical)
    defined = set(re.findall(r"^def L\.(\w+)\(", proof, re.M))
    missing = [n for n in l.names if n not in defined]
    if missing:
        return Result(False, f"no proof of {', '.join(missing)}", l.names, l.identical)
    bend = bend_binary()
    if bend is None:
        return Result(False, "bend is not installed", l.names, l.identical)
    with tempfile.TemporaryDirectory(prefix="lemma-") as tmp:
        shutil.copy(os.path.join(HERE, "bend", "Prelude.bend"), tmp)
        if lemmas is None:
            shutil.copy(os.path.join(HERE, "bend", "Lemmas.bend"), tmp)
        else:
            with open(os.path.join(tmp, "Lemmas.bend"), "w") as f:
                f.write(lemmas)
        with open(os.path.join(tmp, "LAWS.bend"), "w") as f:
            f.write(l.text)
        with open(os.path.join(tmp, "PROOF.bend"), "w") as f:
            f.write(proof)
        try:
            # --check-only: check the file and its imports, run nothing
            r = subprocess.run([bend, "PROOF.bend", "--check-only"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return Result(False, "bend timed out", l.names, l.identical)
        except OSError as e:
            return Result(False, f"could not run Bend: {e}", l.names, l.identical)
    text = (r.stdout + r.stderr).strip()
    ok = r.returncode == 0 and "ALL PROOFS CHECK" in r.stdout and "SOME PROOFS FAIL" not in text
    return Result(ok, "ALL PROOFS CHECK" if ok else "bend rejected the proof", l.names, l.identical, text, obligations=l)
