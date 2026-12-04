"""Run Bend on the reified clang body, then check the materialized IR and launch."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import clang, core, cuda_pointwise, prove

_LIBRARY = Path(__file__).with_name("bend")
_MODULES = ("Prelude", "Lemmas", "Kernel", "CudaSyntax", "CudaGrid", "CudaGridCoverage", "CudaGridBody",
            "CudaGridBodySound", "CudaVectorIR", "CudaPointwise", "CudaLower", "CudaLowerSound",
            "CudaReadSafety", "CudaGridKernel",
            "CudaLaunch", "CudaPhysicalLaunch", "CudaExport")


@lru_cache(maxsize=1)
def _library_snapshot():
    """Share one copy of the exact proof library across installed kernels."""
    return tuple((name, (_LIBRARY / f"{name}.bend").read_text()) for name in _MODULES)


@dataclass(frozen=True)
class LoweringProof:
    general: str
    vector: str
    modules: tuple[tuple[str, str], ...]

    def save(self, directory: Path, src: str):
        for name, contents in self.modules:
            if name != "CudaExport":
                (directory / f"{name}.bend").write_text(contents)
        digest = hashlib.sha256(src.encode()).hexdigest()
        for name, proof in (("CUDA-LOWERING", self.general), ("CUDA-VECTOR", self.vector)):
            (directory / f"{name}.bend").write_text(f"# CUDA source SHA-256 {digest}\n" + proof)


@lru_cache(maxsize=128)
def _run(source, modules, bend, flag=None):
    if not bend:
        raise clang.Reject("verified CUDA lowering requires Bend")
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-cuda-") as directory:
            path = Path(directory)
            for name, contents in modules:
                (path / f"{name}.bend").write_text(contents)
            (path / "Lowering.bend").write_text(source)
            flags = [flag] if flag else []
            result = subprocess.run([bend, "Lowering.bend", *flags], cwd=path, text=True,
                                    capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise clang.Reject(f"could not run the Bend CUDA frontend: {exc}") from exc
    log = (result.stdout + result.stderr).strip()
    if result.returncode or "SOME PROOFS FAIL" in log or (flag and "ALL PROOFS CHECK" not in result.stdout):
        raise clang.Reject(f"Bend refused the CUDA lowering: {log[-2000:]}")
    return result.stdout.strip()


def _decode(node, names, axis):
    if type(node) is int and 0 <= node < len(names):
        return core.Read(names[node], (axis,))
    match node:
        case ["add", left, right]:
            return core.Add(_decode(left, names, axis), _decode(right, names, axis))
        case ["mul", left, right]:
            return core.Mul(_decode(left, names, axis), _decode(right, names, axis))
        case ["neg", child]:
            return core.Neg(_decode(child, names, axis))
    raise clang.Reject("Bend produced an invalid CUDA expression")


def _certificate(header, materialized, output_slot, grid, block):
    model, args = prove.PRE_DECL, prove.PRE_ARGS
    width = grid * block
    block_arg = "" if grid == 1 else "+block_id: Nat, "
    block_template = "" if grid == 1 else "~block_id: Nat, "
    block_id = "0n" if grid == 1 else "block_id"
    coords = f"{block_id},{block}n,thread"
    first = "{==}" if grid == 1 else "Unit{}"
    return header + f"""
def body() -> S.Body:
  Maybe.default(&2,S.Body,H.lower(physical(),single()),S.Direct{{0n,S.Number{{0n}},S.Read{{0n,S.Number{{0n}}}}}})

def physical_exact() -> {{H.lower(physical(),single()) == Some{{body()}} : Maybe<&2,S.Body>}}:
  {{==}}

{materialized}

def materialized_exact() -> {{D.ir(body(), params()) == Some{{materialized()}} : Maybe<&2,K.Defs>}}:
  {{==}}

def destination() -> {{H.dest(physical()) == {output_slot}n : Nat}}:
  {{==}}

# CudaGridCoverage.coverage proves unique ownership symbolically. Division
# and remainder tie its geometry to the allocation without expanding a sum
# over every thread, or depending on machine-word multiplication.
def extent() -> {{({width} / {block} : U32) == ({grid} : U32) : U32}} &
                {{({width} % {block} : U32) == (0 : U32) : U32}}:
  ({{==}},{{==}})

def reads_at_lane({block_template}~thread: Nat) ->
    {{J.reads(~params(),~{block_id},~{block}n,~thread,physical()) == True{{}} : Bool}}:
  J.reads_safe(~params(),~{block_id},~{block}n,~thread,physical(),single(),body(),physical_exact(),
               materialized(),materialized_exact(),{first})

def thread_sound({model}, ~other: Nat -> Nat -> R, {block_arg}+thread: Nat) ->
    {{H.address(physical(),{coords}) == G.flat({coords}) : Nat}} &
    {{K.value({args},materialized(),0n,[G.flat({coords})]) ==
      H.result(~R,~add,~mul,~neg,~(+p => +i => W.source_input(~R,~t,~other,params(),p,i)),
               physical(),{coords}) : R}}:
  J.sound({args},~other,physical(),single(),body(),physical_exact(),params(),materialized(),materialized_exact(),{coords},{first})

# Execute the physical stores in any complete schedule of the launched threads.
def launch_sound({model}, ~other: Nat -> Nat -> R, ~initial: Nat -> R, +order: +List<Q.Coord>,
                 issued: Q.valid(order,{grid}n,{block}n),
                 complete: @+i: Nat -> {{L.contains(Q.flatten(order,{block}n),i) == Nat.is_lt(i,{width}n) : Bool}},
                 +at: Nat, inside: {{Nat.is_lt(at,{width}n) == True{{}} : Bool}}) ->
    {{K.value({args},materialized(),0n,[at]) ==
     Q.output(~R,~add,~mul,~neg,~(+p => +i => W.source_input(~R,~t,~other,params(),p,i)),
              ~initial,physical(),order,{block}n,at) : R}}:
  seen = Equal.trans(Bool,L.contains(Q.flatten(order,{block}n),at),Nat.is_lt(at,{width}n),True{{}},complete(at),inside)
  Q.observed({args},~other,~initial,{grid}n,{block}n,physical(),body(),physical_exact(),params(),materialized(),
             materialized_exact(),order,issued,at,seen)
"""


def _vector_certificate(physical, materialized, kernel, ids, output):
    """A closed proof for the independent kernel, using the same two syntax trees."""
    cases = [f"    case {slot}n: t({ids[name]}n,[i])"
             for slot, name in enumerate(kernel.args) if name != output]
    cases.append("    case _: other(slot,i)")
    dispatch = "\n".join(cases)
    block_arg = "" if kernel.grid == 1 else "+block_id: Nat, "
    coords = ("0n" if kernel.grid == 1 else "block_id") + ",block_size,thread"
    return f"""import Base
import ./CudaVectorIR.bend as K
import ./CudaGrid.bend as G
import ./CudaGridBody.bend as H

{physical}

{materialized}

def input(~R: Data, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R, +slot: Nat, +i: Nat) -> R:
  match slot:
{dispatch}

def destination() -> {{H.dest(physical()) == {kernel.args.index(output)}n : Nat}}:
  {{==}}

def address({block_arg}+block_size: Nat, +thread: Nat) ->
    {{H.address(physical(),{coords}) == G.flat({coords}) : Nat}}:
  {{==}}

def result(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
           ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~other: Nat -> Nat -> R,
           {block_arg}+block_size: Nat, +thread: Nat) ->
    {{K.value(~R,~add,~mul,~neg,~c,~t,materialized(),0n,[G.flat({coords})]) ==
     H.result(~R,~add,~mul,~neg,~(+p => +i => input(~R,~t,~other,p,i)),physical(),{coords}) : R}}:
  {{==}}
"""


def compile_kernel(kernel: cuda_pointwise.Pointwise, spec: core.Program):
    """Compile the syntax in Bend. Return the checked host Program and its replayable proof."""
    raw = cuda_pointwise.syntax(kernel)
    output, = spec.outputs
    names = [i.name for i in spec.inputs if i.kind == "real"]
    ids = {name: n for n, name in enumerate(names)}
    bindings = ["D.Output{}" if name == output else f"D.Input{{{ids[name]}n}}" for name in kernel.args]
    physical = f"def physical() -> H.Body:\n  {raw}"
    header = f"""import Base
import ./Kernel.bend as K
import ./CudaSyntax.bend as S
import ./CudaGrid.bend as G
import ./CudaGridBody.bend as H
import ./CudaLower.bend as D

{physical}

def single() -> Bool:
  {"True{}" if kernel.grid == 1 else "False{}"}

def params() -> +List<D.Binding>:
  [{', '.join(bindings)}]
"""
    modules = _library_snapshot()
    bend = prove.bend_binary()
    driver = "import ./CudaExport.bend as E\n" + header + """
def main() -> String:
  E.program(Maybe.bind(&2,S.Body,K.Defs,H.lower(physical(),single()),b => D.ir(b,params())))
"""
    encoded = _run(driver, modules, bend)
    try:
        value = json.loads(json.loads(encoded))
    except (ValueError, TypeError) as exc:
        raise clang.Reject("invalid response from the Bend CUDA compiler") from exc
    if value is False:
        raise cuda_pointwise.Unsupported("Bend requires each lane to read immutable inputs and write its own element")
    axis = core.IVar("v0")
    body = _decode(value, names, axis)
    width = kernel.grid * kernel.block
    program = core.Program(list(spec.inputs), [core.Def(output, (axis.name,), (width,), body)], [output])
    # Both proof kernels see exactly the term produced by the serializer used
    # for the subsequent spec/candidate equality.
    definition, = prove._Reifier(prove._Emitter(program, program), program, 0).defs()
    materialized = f"def materialized() -> K.Defs:\n  {definition}, K.End{{}}}}"
    vector = _vector_certificate(physical, materialized, kernel, ids, output)
    _run(vector, modules, bend, "--verdict")
    imports = """import ./CudaGridKernel.bend as J
import ./CudaLaunch.bend as L
import ./CudaLowerSound.bend as W
import ./CudaPhysicalLaunch.bend as Q
"""
    general = _certificate(imports + header, materialized, kernel.args.index(output), kernel.grid, kernel.block)
    _run(general, modules, bend, "--check-only")
    return program, LoweringProof(general, vector, modules)
