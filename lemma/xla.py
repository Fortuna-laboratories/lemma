"""XLA as a backend: a JAX function proved equal to a Lemma function, and run as XLA compiles it.

    import jax
    import lemma.nn.functional as F
    from lemma import xla

    def mlp(x, w, b, v):                                   # the spec, in Lemma
        return F.softmax((x @ w + b).relu() @ v)

    def mlp_jax(x, w, b, v):                               # the candidate, in JAX
        return jax.nn.softmax(jax.nn.relu(x @ w + b) @ v)

    fast = xla.compile(mlp, mlp_jax)
    fast(x, w, b, v)

The first call traces `mlp` at the shapes it is given, lowers `mlp_jax` to StableHLO at the
same shapes, reads the StableHLO back into Lemma's IR (`stablehlo.lift`, the trusted reader)
and asks Bend for the claim that both compute the same reals. Only then does it compile that
same lowered module with XLA; later calls at those shapes run it. A candidate that is not
proved raises `verify.Rejected`: nothing unproved runs in its place.

The JAX function names its parameters after the spec's inputs: the arguments of the Lemma
function, and `self.w`-style captured tensors as `self_w`, each as the tracer names it (an
argument `k1` is the input `k1_`, and either name binds it). Real inputs are FP32 arrays, index
inputs int32 arrays. It returns what the Lemma function returns, in the same order.

What the proof covers is the StableHLO that JAX emits. XLA's passes run after it, and are
trusted, as nvcc is for CUDA. Matrix products are lowered at precision HIGHEST, so that XLA
does not round FP32 inputs to TF32 on NVIDIA GPUs. The reader reads any precision, and any
floating type, as the same reals: rounding is not what the proof is about.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from . import compiler, control_frontend, prove as _prove, stablehlo, verify
from .core import Program


@dataclass
class Proved:
    """A candidate Bend proved: the text that was read, the program read from it, the result
    with its claim, and XLA's executable compiled from the very module that was printed."""
    text: str
    program: Program
    result: _prove.Result
    params: list[str]
    executable: object


def lower(fn, spec: Program, params: list[str] | None = None, dtypes: dict[str, str] | None = None):
    """`fn` lowered by JAX at the shapes of the spec's inputs, and the input each argument is.
    Real inputs are float32 arrays and index inputs int32 arrays, or the type `dtypes` names
    for them: the reader reads a real input of any type, floating or integer, as reals."""
    import jax
    import jax.numpy as jnp

    params = list(inspect.signature(fn).parameters) if params is None else list(params)
    inputs = {i.name: i for i in spec.inputs}
    # A parameter named like the Lemma function's argument is that input, under the name the
    # tracer gives it (`k1` is `k1_`, as k1 looks like a name Lemma generates).
    params = [p if p in inputs else compiler._ident(p) for p in params]
    unknown = [p for p in params if p not in inputs]
    if unknown:
        raise verify.Rejected(f"{fn.__name__} takes {', '.join(unknown)}, which the spec has no input for; "
                              f"its inputs are {', '.join(inputs)}")
    dtypes = dtypes or {}
    structs = [jax.ShapeDtypeStruct(inputs[p].shape, jnp.dtype(dtypes.get(p, "float32" if inputs[p].kind == "real"
                                                                         else "int32"))) for p in params]
    with jax.default_matmul_precision("highest"):
        # keep_unused: every parameter stays an argument of @main, even one fn does not read
        return jax.jit(fn, keep_unused=True).lower(*structs), params


def _bind(spec: Program, params: list[str], who: str) -> list[str]:
    inputs = {i.name for i in spec.inputs}
    # A parameter named like the Lemma function's argument is that input, under the name the
    # tracer gives it (`k1` is `k1_`, as k1 looks like a name Lemma generates).
    params = [p if p in inputs else compiler._ident(p) for p in params]
    unknown = [p for p in params if p not in inputs]
    if unknown:
        raise verify.Rejected(f"{who} takes {', '.join(unknown)}, which the spec has no input for; "
                              f"its inputs are {', '.join(sorted(inputs))}")
    return params


def _check_text(spec: Program, text: str, params: list[str], who: str):
    """Read StableHLO text and prove it; the program read and Bend's result, or `Rejected`."""
    try:
        program = stablehlo.lift(text, spec, params)
        # a result a shard_map declares the same on every device is also an output over the
        # devices; the spec says what it is there (its own output)
        claimed = stablehlo.widen(spec, program)
    except stablehlo.Reject as e:
        raise verify.Rejected(f"the StableHLO of {who} is not read: {e}") from e
    result = _prove.check(claimed, program)
    if not result.ok:
        raise verify.Rejected(f"{who} is not proved equal to the spec: {result.reason}"
                              + (f"\n{verify._explain(spec, program, result) or ''}"))
    if result.claim is None:
        raise verify.Rejected(f"{who}: {verify.NO_CLAIM}")
    return program, result


def prove(spec: Program, fn, params: list[str] | None = None) -> Proved:
    """Prove `fn`, a JAX function, equal to the spec; raise `verify.Rejected` with the reason
    when it is not."""
    lowered, params = lower(fn, spec, params)
    text = lowered.as_text()
    program, result = _check_text(spec, text, params, fn.__name__)
    _runs_at_float32(text, fn.__name__, spec, params)
    return Proved(text, program, result, params, lowered.compile())


def _runs_at_float32(text: str, who: str, spec: Program | None = None, params: list[str] | None = None) -> None:
    """Refuse to run a proved module unless every real input and every result is float32. The
    proof reads every floating type, and integers that hold numbers, as the same reals; what
    runs is passed the spec's float32 arrays and must give back float32 arrays."""
    kinds = {} if spec is None else {i.name: i.kind for i in spec.inputs}
    module, context = stablehlo.parse(text)
    with context:
        for op in module.body.operations:
            if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == "main":
                block = op.regions[0].blocks[0]
                ret = block.operations[len(block.operations) - 1]
                names = list(params) if params is not None else [None] * len(block.arguments)
                values = [(v, kinds.get(n, "real")) for v, n in zip(block.arguments, names)]
                for v, kind in values + [(v, "real") for v in ret.operands]:
                    element = str(v.type.element_type)
                    if kind == "real" and element != "f32":
                        raise verify.Rejected(f"{who} takes or returns {v.type}: it is proved over the reals, "
                                              "but what runs takes and returns float32 arrays")



@dataclass
class Pair:
    """Two JAX functions Bend proved equal: the reference and the candidate as the reader
    read them, the StableHLO each was read from, and the result with its claim."""
    reference: Program
    candidate: Program
    reference_text: str
    candidate_text: str
    result: _prove.Result


class Unread(Exception):
    """The reference side could not be lowered or read, so there is nothing to compare with."""


def interface(inputs: dict[str, tuple]) -> list:
    """`{name: (shape, kind[, bound])}` as the IR inputs of a pair of JAX functions; kind is
    "real" (FP32) or "index" (int32, every value in [0, bound))."""
    from .core import Input
    out = []
    for name, (shape, kind, *bound) in inputs.items():
        if kind not in ("real", "index"):
            raise ValueError(f"input {name}: kind {kind!r} is neither 'real' nor 'index'")
        if kind == "index" and not bound:
            raise ValueError(f"input {name}: an index input needs a bound (every value below it)")
        out.append(Input(compiler._ident(name), tuple(int(n) for n in shape), kind,
                         int(bound[0]) if kind == "index" else None))
    return out


def prove_pair(reference, candidate, inputs: dict[str, tuple]) -> Pair:
    """Prove two JAX functions compute the same reals at the given input shapes, with no
    Lemma function on either side.

    Both are lowered by `lower` (FP32, matmuls at HIGHEST) and read by the same trusted
    reader. The reference is read first, against an interface that only gives the inputs
    and the shapes of its results; the candidate is then read against the reference's
    program, so that it takes no name the reference uses, and Bend proves the claim that
    both programs' outputs have the same value at every index. Raises `Unread` when the
    reference is not read, `verify.Rejected` when the candidate is not read or not proved."""
    import jax
    from .core import Const, Def

    given = Program(interface(inputs), [], [])
    # an input may name the type it is lowered at: (shape, "real", "bfloat16"), (shape, "real",
    # "int8") for integers that hold numbers, (shape, "index", bound, "int8")
    dtypes = {compiler._ident(n): v[2 if v[1] == "real" else 3] for n, v in inputs.items()
              if len(v) > (2 if v[1] == "real" else 3)}
    try:
        lowered, params = lower(reference, given, dtypes=dtypes)
        results = jax.tree_util.tree_leaves(lowered.out_info)
    except verify.Rejected as e:
        raise Unread(str(e)) from e
    names = ["out"] if len(results) == 1 else [f"out{k}" for k in range(len(results))]
    # Placeholders that give the reader the shape of each result; the reference's program
    # replaces them with what @main computes.
    shapes = [Def(n, tuple(f"v{j}" for j in range(len(r.shape))), tuple(r.shape), Const(0.0))
              for n, r in zip(names, results)]
    text = lowered.as_text()
    try:
        ref = stablehlo.reference(stablehlo.lift(text, Program(given.inputs, shapes, names), params))
    except stablehlo.Reject as e:
        raise Unread(f"the StableHLO of {reference.__name__} is not read: {e}") from e
    lowered_c, params_c = lower(candidate, ref, dtypes=dtypes)
    text_c = lowered_c.as_text()
    cand, result = _check_text(ref, text_c, params_c, candidate.__name__)
    return Pair(ref, cand, text, text_c, result)


def signature(text: str, bounds: dict[str, int] | None = None):
    """The interface of a lowered module, read from its @main: an IR input for each argument,
    named after the argument's location (JAX's pytree path, `params['w']` as `params_w`), and
    the shape of each result. An integer argument given a bound in `bounds` (by name, or by
    position as `arg<k>`) holds indices below it; one given none holds numbers, read as reals."""
    import re as _re
    from .core import Input
    bounds = dict(bounds or {})
    module, context = stablehlo.parse(text)
    with context:
        main = None
        for op in module.body.operations:
            if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == "main":
                main = op
        if main is None:
            raise stablehlo.Reject("no function @main")
        block = main.regions[0].blocks[0]
        inputs, params, used = [], [], set()
        for k, a in enumerate(block.arguments):
            kind, shape = stablehlo._type(a.type)
            m = _re.match(r'loc\("(.*)"\)$', str(a.location))
            path = m.group(1) if m else f"arg{k}"
            name = _re.sub(r"\W+", "_", path).strip("_") or f"arg{k}"
            if not _re.match(r"[A-Za-z_]", name):
                name = f"a_{name}"
            name = compiler._ident(name)
            while name in used:
                name += "_"
            used.add(name)
            if kind == "real":
                inputs.append(Input(name, shape))
            elif kind == "int":
                bound = bounds.get(path, bounds.get(name, bounds.get(f"arg{k}")))
                # with a bound, indices below it; without, numbers (as quantized weights are)
                inputs.append(Input(name, shape) if bound is None else Input(name, shape, "index", int(bound)))
            else:
                raise stablehlo.Reject(f"argument {k} ({path}) is {a.type}: Lemma reads floating and integer arguments")
            params.append(name)
        ret = block.operations[len(block.operations) - 1]
        results = [stablehlo._type(v.type) for v in ret.operands]
    for kind, _ in results:
        if kind not in ("real", "int"):
            raise stablehlo.Reject("a result is conditions: Lemma compares results that are numbers")
    return inputs, params, [shape for _, shape in results]


def read_reference(text: str, bounds: dict[str, int] | None = None) -> tuple[Program, list[str]]:
    """A lowered module read as a program of its own: inputs named after @main's arguments
    (`signature`), outputs `out` (or `out0`, `out1`, ...). Raises `stablehlo.Reject`."""
    from .core import Const, Def
    inputs, params, shapes = signature(text, bounds)
    names = ["out"] if len(shapes) == 1 else [f"out{k}" for k in range(len(shapes))]
    # Placeholders that give the reader each result's shape; the program read replaces them.
    holders = [Def(n, tuple(f"v{j}" for j in range(len(sh))), sh, Const(0.0)) for n, sh in zip(names, shapes)]
    return stablehlo.reference(stablehlo.lift(text, Program(inputs, holders, names), params)), params


def prove_texts(reference: str, candidate: str, bounds: dict[str, int] | None = None,
                who: tuple[str, str] = ("the reference", "the candidate")) -> Pair:
    """Prove two lowered modules (StableHLO text, as JAX hands it to XLA) compute the same
    reals. The arguments are matched by position and must have the same types; the
    reference's argument names name both. Raises `Unread` when the reference is not read,
    `verify.Rejected` when the candidate is not read or not proved."""
    try:
        ref, params = read_reference(reference, bounds)
    except stablehlo.Reject as e:
        raise Unread(f"{who[0]} is not read: {e}") from e
    inputs, shapes = ref.inputs, [ref.shape_of(n) for n in ref.outputs]
    try:
        cand_inputs, _, cand_shapes = signature(candidate, {i.name: i.bound for i in inputs if i.kind == "index"})
    except stablehlo.Reject as e:
        raise verify.Rejected(f"{who[1]} is not read: {e}") from e
    theirs = [(i.kind, i.shape) for i in cand_inputs]
    ours = [(i.kind, i.shape) for i in inputs]
    if theirs != ours:
        raise verify.Rejected(f"{who[1]} takes {len(theirs)} arguments {theirs}, {who[0]} {len(ours)} {ours}: "
                              "the arguments are matched by position")
    if cand_shapes != shapes:
        raise verify.Rejected(f"{who[1]} returns shapes {cand_shapes}, {who[0]} {shapes}")
    program, result = _check_text(ref, candidate, params, who[1])
    return Pair(ref, program, reference, candidate, result)

# The JAX an LLM writes is run in a process of its own, only to lower it: what it does there
# cannot reach the proof, which reads the text the process prints, and nothing of it runs here
# but that text, compiled by XLA.
_LOWER = r"""
from contextlib import nullcontext
import importlib.util, inspect, json, sys
class NoLemma:
    # Lemma may be installed in this Python (pip install lemma-ml): the candidate still
    # cannot import it. The proof is made in the parent process in any case.
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "lemma":
            raise ModuleNotFoundError("No module named 'lemma'", name=name)
sys.meta_path.insert(0, NoLemma())
spec = json.load(open(sys.argv[2]))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", False)
mesh = None
if len(sys.argv) > 5:
    sizes, axes, types = json.loads(sys.argv[5])
    mesh = jax.make_mesh(tuple(sizes), tuple(axes),
                         axis_types=tuple(jax.sharding.AxisType[t] for t in types))
platform = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
with jax.sharding.set_mesh(mesh) if mesh is not None else nullcontext():
    module_spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    fn = getattr(module, "candidate", None)
    if fn is None:
        raise SystemExit("candidate.py defines no function named candidate")
    params = list(inspect.signature(fn).parameters)
    shapes = {name: (shape, kind) for name, shape, kind in spec}
    names = [p if p in shapes else p + "_" for p in params]
    missing = [p for p, n in zip(params, names) if n not in shapes]
    if missing:
        raise SystemExit(f"candidate takes {missing}, which the spec has no input for; its inputs are {sorted(shapes)}")
    structs = [jax.ShapeDtypeStruct(shapes[n][0], jnp.float32 if shapes[n][1] == "real" else jnp.int32) for n in names]
    with jax.default_matmul_precision("highest"):
        traced = jax.jit(fn, keep_unused=True).trace(*structs)
        # for the target platform, on the CPU: lowering needs no device, so a busy GPU cannot fail it
        text = (traced.lower(lowering_platforms=(platform,)) if platform else traced.lower()).as_text()
json.dump({"params": params, "text": text}, open(sys.argv[3], "w"))
"""


def target_platform(device=None) -> str:
    """The platform JAX lowers for on a device (the default if omitted): cuda, rocm, cpu, tpu."""
    if device is None:
        import jax
        device = jax.devices()[0]
    if device.platform == "gpu":
        return "rocm" if "rocm" in device.client.platform_version.lower() else "cuda"
    return device.platform


def lower_source(source: str, spec: Program, timeout: float = 300,
                 platform: str | None = None, *, mesh=None) -> tuple[str, list[str]]:
    """Python source defining `candidate(...)` in JAX, lowered in a separate process at the
    spec's shapes: the StableHLO text and the spec input each argument is. The process uses
    the CPU only and lowers for `platform` on a CPU stand-in for the optional target mesh."""
    platform = platform or target_platform(mesh.devices.flat[0] if mesh is not None else None)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "candidate.py").write_text(source)
        (work / "spec.json").write_text(json.dumps([(i.name, list(i.shape), i.kind) for i in spec.inputs]))
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONPATH="", JAX_PLATFORMS="cpu")
        command = [sys.executable, "-I", "-c", _LOWER, str(work / "candidate.py"),
                   str(work / "spec.json"), str(work / "out.json"), platform]
        if mesh is not None:
            env["JAX_NUM_CPU_DEVICES"] = str(mesh.size)
            command.append(json.dumps((mesh.axis_sizes, mesh.axis_names, [t.name for t in mesh.axis_types])))
        try:
            run = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise verify.Rejected(f"lowering the candidate took more than {timeout:.0f} s") from e
        if run.returncode != 0 or not (work / "out.json").exists():
            tail = "\n".join((run.stderr or run.stdout).strip().splitlines()[-15:])
            raise verify.Rejected(f"the candidate does not lower with jax.jit:\n{tail}")
        out = json.loads((work / "out.json").read_text())
    return out["text"], _bind(spec, out["params"], "candidate")


def compile_text(text: str, numpy: bool = True):
    """XLA's executable for StableHLO text, on JAX's default device: a function of the
    arguments' arrays that returns the results' arrays (NumPy arrays, or with `numpy=False`
    JAX arrays left on the device)."""
    import jax
    from jax._src import compiler as jax_compiler, xla_bridge
    from jax._src.interpreters import mlir
    from jaxlib.mlir import ir

    device = jax.local_devices()[0]
    with mlir.make_ir_context():
        module = ir.Module.parse(text)
        executable = jax_compiler.backend_compile_and_load(
            xla_bridge.get_backend(), module, jax._src.lib.xla_client.DeviceList((device,)),
            jax_compiler.get_compile_options(num_replicas=1, num_partitions=1), [])

    def run(*args):
        arrays = [jax.device_put(a, device) for a in args]
        results = executable.execute_sharded(arrays).disassemble_into_single_device_arrays()
        return tuple(np.asarray(r[0]) if numpy else r[0] for r in results)

    return run


def compile_mesh_text(text: str, mesh):
    """Load exactly the checked StableHLO on an ordered, single-host mesh."""
    import jax
    from jax._src import compiler as jax_compiler
    from jax._src.lib import xla_client
    from jax._src.sharding_impls import GSPMDSharding
    from jaxlib.mlir import ir

    devices = tuple(mesh.devices.flat)
    backend = devices[0].client
    if mesh.is_multi_process or any(d.client != backend for d in devices):
        raise verify.Rejected("the candidate needs one fully addressable mesh on the same backend")

    module, context = stablehlo.parse(text)
    with context:
        attrs = module.operation.attributes
        if "mhlo.num_partitions" not in attrs or ir.IntegerAttr(attrs["mhlo.num_partitions"]).value != mesh.size:
            raise verify.Rejected(f"the candidate was not lowered for {mesh.size} partitions")
        declared = {stablehlo._mesh(op.attributes["mesh"]) for op in module.body.operations
                    if op.operation.name == "sdy.mesh"}
        if declared != {mesh.shape_tuple}:
            raise verify.Rejected(f"the candidate's declared mesh does not match {mesh.shape_tuple}")

        has_manual = False

        def find_manual(op):
            nonlocal has_manual
            has_manual = op.name == "sdy.manual_computation"
            return ir.WalkResult.INTERRUPT if has_manual else ir.WalkResult.ADVANCE

        module.operation.walk(find_manual)
        if not has_manual:
            raise verify.Rejected("the multi-device candidate must use shard_map")
        main = next(op for op in module.body.operations if op.operation.name == "func.func"
                    and ir.StringAttr(op.attributes["sym_name"]).value == "main")
        block = main.regions[0].blocks[0]
        argument_count = len(block.arguments)
        shapes = tuple(stablehlo._type(v.type)[1] for v in block.operations[len(block.operations) - 1].operands)
        options = jax_compiler.get_compile_options(1, mesh.size, device_assignment=[devices], backend=backend)
        try:
            executable = jax_compiler.backend_compile_and_load(
                backend, module, xla_client.DeviceList(devices), options, [])
        except jax.errors.JaxRuntimeError as e:
            raise verify.Rejected(f"XLA could not compile the candidate on this mesh: {e}") from e

    if tuple(executable.local_devices()) != devices:
        raise verify.Rejected("XLA did not keep the candidate's device order")
    inputs = executable.get_parameter_shardings() or ()
    outputs = executable.get_output_shardings() or ()
    if len(inputs) != argument_count or len(outputs) != len(shapes):
        raise verify.Rejected("XLA did not report all of the candidate's input and output shardings")

    def sharding(proto):
        return GSPMDSharding(devices, xla_client.HloSharding.from_proto(proto))

    in_shardings = tuple(map(sharding, inputs))
    out_shardings = tuple(map(sharding, outputs))

    def run(*args):
        arrays = jax.device_put(tuple(args), in_shardings)
        shards = executable.execute_sharded(arrays).disassemble_into_single_device_arrays()
        return tuple(jax.make_array_from_single_device_arrays(shape, placement, parts)
                     for shape, placement, parts in zip(shapes, out_shardings, shards, strict=True))

    return run


_ISOLATED = r"""
import pickle, resource, sys
limit = int(sys.argv[3])
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
spec, text, params, who = pickle.load(open(sys.argv[1], "rb"))
from lemma import verify, xla
try:
    _, result = xla._check_text(spec, text, params, who)
    out = ("ok", result.reason)
except verify.Rejected as e:
    out = ("refused", str(e))
except MemoryError:
    out = ("refused", f"{who}: the proof search ran out of memory ({limit >> 30} GB); try a form closer to the reference")
pickle.dump(out, open(sys.argv[2], "wb"))
"""


def check_isolated(spec: Program, text: str, params: list[str], who: str = "candidate",
                   memory_gb: float = 6, timeout: float = 600) -> str:
    """`_check_text` in a process of its own, with a memory limit and a time limit: a proof
    search that runs away is a refusal, not the end of the caller. Returns the proof's
    reason, or raises `verify.Rejected`. Lemma's checks are CPU work, so the child never
    touches the GPU."""
    import pickle
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "in.pkl").write_bytes(pickle.dumps((spec, text, params, who)))
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        try:
            run = subprocess.run([sys.executable, "-c", _ISOLATED, str(work / "in.pkl"), str(work / "out.pkl"),
                                  str(int(memory_gb * 2**30))], env=env, capture_output=True, text=True,
                                 timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise verify.Rejected(f"{who}: the proof took more than {timeout:.0f} s; try a form closer to "
                                  "the reference") from e
        if not (work / "out.pkl").exists():
            tail = "\n".join((run.stderr or run.stdout).strip().splitlines()[-5:])
            if "MemoryError" in tail or "bad_alloc" in tail or run.returncode < 0:
                raise verify.Rejected(f"{who}: the proof search ran out of memory ({memory_gb:g} GB); try a "
                                      "form closer to the reference")
            raise verify.Rejected(f"{who}: the check failed:\n{tail}")
        status, message = pickle.loads((work / "out.pkl").read_bytes())
    if status != "ok":
        raise verify.Rejected(message)
    return message


def jit_text(text: str):
    """StableHLO text as a jitted JAX function of the arguments' arrays, returning a tuple of
    the results: the module goes through `jax.export`, so calls take jax.jit's C++ dispatch
    (about 0.1 ms less per call than `compile_text` with many arguments). The jitted
    program is a call of the module's @main: the text that was read, unchanged."""
    import dataclasses
    import io
    import jax
    import jax.numpy as jnp
    from jax import export
    from jax._src.interpreters import mlir
    from jaxlib.mlir import ir

    module, context = stablehlo.parse(text)
    with context:
        main = next(op for op in module.body.operations
                    if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == "main")
        block = main.regions[0].blocks[0]
        ret = block.operations[len(block.operations) - 1]

        def aval(t):
            kind, shape = stablehlo._type(t)
            return jax.ShapeDtypeStruct(shape, {"real": jnp.float32, "int": jnp.int32, "bool": jnp.bool_}[kind])

        ins = [aval(a.type) for a in block.arguments]
        outs = [aval(v.type) for v in ret.operands]
    # An exported function of the same signature, whose module is then replaced by ours.
    shell = export.export(jax.jit(lambda *a: tuple(jnp.zeros(o.shape, o.dtype) for o in outs),
                                  keep_unused=True))(*ins)
    with mlir.make_ir_context():
        ours = ir.Module.parse(text)
        buffer = io.BytesIO()
        ours.operation.write_bytecode(buffer)
    exported = dataclasses.replace(shell, mlir_module_serialized=buffer.getvalue())
    primal = jax.jit(exported.call)

    # The shell's derivative is the zero function's, not this module's: refuse to
    # differentiate rather than return it. lemma.jax.jit installs the reference's own rule.
    @jax.custom_jvp
    def run(*args):
        return primal(*args)

    @run.defjvp
    def _no_derivative(primals, tangents):
        raise TypeError("a module run by xla.jit_text has no derivative here: differentiate the "
                        "function it was proved equal to")

    runner = jax.jit(run)
    runner.primal = primal
    return runner


def prove_source(spec: Program, source: str, numpy: bool = True, *, mesh=None) -> Proved:
    """Prove JAX source (a function named `candidate`) equal to the spec, and compile the
    StableHLO that was proved (with `numpy=False`, leaving the results on the device).
    A concrete mesh uses the eager sharded executable instead of the single-device runner."""
    text, params = lower_source(source, spec, mesh=mesh)
    program, result = _check_text(spec, text, params, "candidate")
    _runs_at_float32(text, "candidate", spec, params)
    if mesh is not None:
        executable = compile_mesh_text(text, mesh)
    else:
        executable = compile_text(text) if numpy else jit_text(text)
    return Proved(text, program, result, params, executable)


def install(kernel, candidate) -> Proved:
    """Prove a candidate (a JAX function, or JAX source defining `candidate`) against a traced
    kernel and make the kernel run it."""
    if kernel.ir is None:
        raise verify.Rejected(f"{kernel.name}: {kernel.unsupported}", kernel)
    try:
        proved = prove_source(kernel.ir, candidate) if isinstance(candidate, str) else prove(kernel.ir, candidate)
    except verify.Rejected as e:
        kernel.status, kernel.detail = "reference", str(e)
        raise verify.Rejected(str(e), kernel) from e
    executable, params, outputs = proved.executable, proved.params, kernel.ir.outputs
    given = {i.name: i for i in kernel.ir.inputs}

    def argument(name, value):
        if given[name].kind == "real":
            return np.asarray(value, dtype=np.float32)
        # The proof reads index inputs as natural numbers below their bound, where XLA's
        # clamping of lookups never acts: any other index is refused, as the CUDA path does.
        a = np.asarray(value)
        top = given[name].bound if given[name].bound is not None else 2**31
        if a.size and (a.min() < 0 or a.max() >= top):
            raise IndexError(f"input {name}: values must be in [0, {top})")
        return a.astype(np.int32)

    def executor(inputs: dict) -> dict:
        args = [argument(p, inputs[p]) for p in params]
        out = executable(*args)
        out = out if isinstance(out, (tuple, list)) else (out,)
        return {name: np.asarray(value) for name, value in zip(outputs, out, strict=True)}

    kernel.candidate, kernel.executor = proved.program, executor
    kernel.status, kernel.detail = "verified", f"StableHLO proved equal ({proved.result.reason}), run by XLA"
    return proved


PROMPT = """Write JAX for this traced specialization of a Lemma function. Lemma lowers your
function with jax.jit to StableHLO, reads that text back into its IR, and Bend proves it
computes the same real numbers as spec.lm, the correctness reference. Only proved text runs,
compiled by XLA. Make it fast on the target, but it must be proved first.

Write a module that defines `def candidate(...)`:
- its parameters are the spec's inputs, by name: {inputs}. Real inputs arrive as float32 arrays,
  index inputs as int32 arrays whose values are in [0, bound).
- it returns the spec's outputs, in order ({outputs}); a tuple when there are several. An
  output with a row for each tensor a Python function returns is those rows stacked.
- import jax, jax.numpy as jnp and jax.lax only. No other libraries, files or randomness.

What is read: float32 arithmetic (+, -, *, /, negation), exp, log, sqrt, rsqrt, log1p, expm1,
jnp.maximum (max(x, 0) is relu), sums and maxima over axes, matmul/einsum/dot_general, broadcasting,
reshape, transpose, slices with steps, indexing and jnp.take with the index inputs, one_hot,
jnp.where on an equality of indices, lax.scan and lax.fori_loop with static bounds (each step may
carry arrays and stack a row per iteration), convolutions with VALID padding, VALID pooling with
lax.reduce_window from 0 (sum) or -inf (max).
What is refused: comparisons of floats (jnp.where(x > 0, ...), abs, sign, jax.nn.sigmoid and
silu on a GPU, which branch on the sign: write 1 / (1 + jnp.exp(-x)) instead), tanh, sin, cos,
power, concatenating or padding floats, constant arrays with different elements, custom calls,
loops whose length depends on data, reductions starting from another value than 0 or -inf.
A loop may carry values that read each other one way, as online softmax over tiles of keys keeps
a running maximum m, a sum l and an output o that read m: start m at a score (s[:, 0]), not at
-inf, which is not a real; rescale by jnp.exp(m - m_new), not 1 / jnp.exp(m_new - m); use tiles
whose size divides the number of keys.
Equality is over the reals: keep every constant and every division as the spec has them
(x / n where it divides, x * c where it multiplies by c). Reassociating sums, reordering
products and fusing operations are all fine.

Python function:
{source}

spec.lm:
{spec}
"""


def propose(kernel, fn, options, refused: str | None = None) -> str:
    """Ask the LLM, through pi, for JAX source that Lemma proves; the source it submitted."""
    from . import llm

    spec = kernel.ir
    prompt = PROMPT.format(inputs=", ".join(i.name for i in spec.inputs), outputs=", ".join(spec.outputs),
                           source=llm._source(fn), spec=spec.text())
    if refused:
        prompt += f"\nThe previous candidate was refused:\n{refused}\n"
    try:
        import jax
        prompt += f"Target: {jax.devices()[0].device_kind} ({jax.default_backend()}).\n"
    except Exception:
        pass
    prompt += ("check_kernel and submit_kernel take the complete Python module as text; a check lowers "
               "and proves it and says why when it is refused.\n")

    def check(source):
        try:
            proved = prove_source(spec, source)
        except verify.Rejected as e:
            raise ValueError(str(e)) from e
        return f"PASS: proved equal ({proved.result.reason})."

    directory = verify.kernel_dir(fn, kernel)
    source, _ = llm.generate(directory, options, prompt, check)
    return source


class Compiled(compiler.Compiled):
    """`compiler.Compiled` with JAX as the candidate for every shape it is called at: a given
    function, or what the LLM writes and Lemma proves."""

    def __init__(self, fn, candidate=None, *, loops=True, options=None):
        super().__init__(fn, loops=loops, options=options)
        self.candidate = candidate

    def _install(self, k):
        if self.candidate is not None:
            install(k, self.candidate)
            return
        d = Path(verify.kernel_dir(self.fn, k))
        saved = d / "candidate.py"
        if saved.is_file():
            try:
                install(k, saved.read_text())             # proved again in this process
                return
            except verify.Rejected:
                pass
        if self.pi_options is None:
            raise verify.Rejected(f"{self.fn.__name__}: no JAX candidate, and no model to ask", k)
        source = propose(k, self.fn, self.pi_options)
        install(k, source)
        d.mkdir(parents=True, exist_ok=True)
        saved.write_text(source)
        (d / "candidate.mlir").write_text(prove_source(k.ir, source).text)

    def _compile(self, args, kwargs, bound, cells):
        general = control_frontend.capture(self.fn, bound, cells) if self.loops else None
        if general is not None:
            # A function that keeps its loops: its equations, read once for all iterations.
            from .control_compile import ControlKernel
            interpreter = ControlKernel(self.fn, general, None)
            with self._lowering_errors(interpreter):
                k, run_loops = self._lowered(general, interpreter, bound, cells)
                out = run_loops()
            self._install(k)
            return out, k
        out, k = self._trace(args, kwargs, bound, cells)
        self._install(k)
        return out, k


def compile(fn=None, candidate=None, *, model: str | None = None, effort: str = "high",
            token_budget: int | None = None, loops=True):
    """`fn` (Lemma) computed by XLA once Bend proves a JAX candidate equal to it at each shape.
    The candidate is a JAX function, JAX source defining `candidate`, or, with `model`, what
    that model writes through pi."""
    if fn is None or (candidate is None and model is None):
        raise TypeError("xla.compile(spec_function, jax_function) or xla.compile(spec_function, model=...)")
    from . import llm
    options = llm.Options(model, effort, token_budget) if model is not None else None
    return Compiled(fn, candidate, loops=loops, options=options)
