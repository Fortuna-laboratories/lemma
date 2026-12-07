"""Lift a strict proof of a traced token step to a Bend proof for a whole scan.

The fixed feature axes are enumerated once. Time remains a free natural number.
The history contains every output element, including the state fed into the next
step. Cells and convolution caches can have different shapes and depend on each other.
"""
import itertools
import math
from pathlib import Path
import subprocess
import tempfile

from lemma import glue, prove


def declaration(params):
    return ", ".join(f"~{name}: {ty}" for name, ty in params)


def arguments(params):
    return ", ".join(f"~{name}" for name, _ in params)


def source(spec, candidate, feedback):
    stated = prove.claim(spec, candidate)
    em = prove._Emitter(spec, candidate)
    pre = prove.PRE
    model = [(name, ty) for name, ty in pre if name != "t"]
    # Keep the size interpretation symbolic, just as the flat gate does.
    # These index bounds hold by computation at the actual feature sizes.
    hyps = stated.hyps
    env = ("env", "Nat -> Nat -> +List<Nat> -> R")
    if any(inp.kind != "real" for inp in spec.inputs):
        raise ValueError("the token scan accepts real input tensors")
    shapes = {name: spec.shape_of(name) for name in spec.outputs}
    inputs = {inp.name: inp.shape for inp in spec.inputs}
    offsets = {}
    coordinates = []
    for name in spec.outputs:
        offsets[name] = len(coordinates)
        coordinates.extend((name, idx) for idx in itertools.product(*(range(s) for s in shapes[name])))
    if any(inputs[key] != shapes[val] for key, val in feedback.items()):
        raise ValueError("the fed-back output and input have different shapes")

    bounds = {(j, size) for shape in shapes.values() for size in shape for j in range(size)}
    inside = [(f"in_{j}_{size}", f"{{Nat.is_lt({j}n, n({em.sid[size]}n)) == True{{}} : Bool}}")
              for j, size in sorted(bounds)]
    out = ["import Base", "import ./Kernel.bend as K", "import ./CLAIM.bend as C",
           "import ./GLUE.bend as G", "import ./TokenScan.bend as S", "",
           f"def bind(~R: Data, ~zero: R, ~env: {env[1]}, +time: Nat, "
           "+old: List<&2,R>, +id: Nat, +at: +List<Nat>) -> R:", "  match id:"]
    for key, val in sorted(feedback.items(), key=lambda item: em.tid[item[0]]):
        pos = f"{offsets[val]}n"
        for axis, _ in enumerate(inputs[key]):
            stride = math.prod(inputs[key][axis+1:])
            idx = f"K.get(at, {axis}n)"
            pos = f"Nat.add({pos}, Nat.mul({stride}n, {idx}))"
        out.append(f"    case {em.tid[key]}n: S.get(~R, ~zero, old, {pos})")
    out += ["    case other: env(time, other, at)", ""]
    out += [f"def element({declaration(pre)}, +side: Bool, +i: Nat) -> R:", "  match i:"]
    vals = arguments(pre)
    for i, (name, idx) in enumerate(coordinates):
        left, right = (stated.place[side][name] for side in ("S", "C"))
        at = "[" + ", ".join(f"{n}n" for n in idx) + "]"
        out.append(f"    case {i}n: K.value({vals}, C.system(), S.place(side, {left}n, {right}n), {at})")
    out += [f"    case {len(coordinates)}n+rest: c(0n)", ""]
    args = arguments(pre)
    hargs = arguments(hyps)
    out += [f"def element_eq({declaration(pre + hyps + inside)}, +i: Nat) -> "
            f"{{element({args}, False{{}}, i) == element({args}, True{{}}, i) : R}}:", "  match i:"]
    for i, (name, idx) in enumerate(coordinates):
        law = stated.names[spec.outputs.index(name)]
        subs = [*(f"{n}n" for n in idx), *(f"in_{j}_{size}" for j, size in zip(idx, shapes[name], strict=True))]
        out.append(f"    case {i}n: C.{law}({', '.join([vals, hargs, *subs])})")
    out += [f"    case {len(coordinates)}n+rest: {{==}}", ""]
    count = len(coordinates)
    shared = model + [env]
    ma = arguments(shared)
    facts = arguments(hyps + inside)
    bound_args = ", ".join("~(id => +at => bind(~R, ~(c(0n)), ~env, time, old, id, at))"
                           if name == "t" else f"~{name}" for name, _ in pre)
    def elements(side):
        return f"~(i => element({bound_args}, {side}, i))"

    out += [f"def advance({declaration(shared)}, +side: Bool, +time: Nat, +old: List<&2,R>) -> List<&2,R>:",
            f"  S.pack(~R, {elements('side')}, {count}n, 0n)", "",
            f"def step_eq({declaration(shared + hyps + inside)}, +time: Nat, +old: List<&2,R>) ->",
            f"    {{advance({ma}, False{{}}, time, old) == advance({ma}, True{{}}, time, old) : List<&2,R>}}:",
            f"  S.pack_equal(~R, {elements('False{}')}, "
            f"{elements('True{}')}, ~(+i => element_eq({bound_args}, {facts}, i)), {count}n, 0n)", ""]
    ref, cand = [f"~(time => +old => advance({ma}, {side}{{}}, time, old))" for side in ("False", "True")]
    out += [f"def equivalent({declaration(shared + hyps + inside)}, +initial: List<&2,R>, +nsteps: Nat) ->",
            f"    {{S.run(~R, {ref}, initial, nsteps) == S.run(~R, {cand}, initial, nsteps) : S.Trace<R>}}:",
            f"  S.induction(~R, {ref}, {cand}, ~(+time => +old => step_eq({ma}, {facts}, time, old)), initial, nsteps)"]
    return "\n".join(out) + "\n"


def check(spec, candidate, feedback, step_proof):
    """Regenerate the programs' own claim, replay its proof, and check the induction."""
    spec, candidate = prove._proof_programs(spec, candidate)
    stated = prove.claim(spec, candidate)
    if not step_proof.ok or step_proof.claim != stated.text or not step_proof.obligations:
        return False, "the token proof does not establish this pair's claim"
    libs = Path(prove.HERE) / "bend"
    dependencies = {name: (libs / name).read_text() for name in ("Kernel.bend", "Prelude.bend", "Lemmas.bend")}
    obligations = step_proof.obligations
    dependencies.update({
        "TokenScan.bend": Path(__file__).with_name("TokenScan.bend").read_text(),
        "LAWS.bend": obligations.text, "PROOF.bend": step_proof.certificate or prove._STUB,
        "CLAIM.bend": stated.text,
        "GLUE.bend": glue.flat(spec, candidate, obligations, stated, cuts=obligations.proof_header == prove._CUTS_MARK),
    })
    # Kernel.bend and the flat gate use the Bend type checker. The generic
    # list induction in TokenScan.bend also passes the standalone --verdict.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, contents in dependencies.items():
            (root / name).write_text(contents)
        (root / "ScanProof.bend").write_text(source(spec, candidate, feedback))
        try:
            return prove._bend(directory, "ScanProof.bend", 120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc)
