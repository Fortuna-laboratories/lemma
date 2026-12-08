"""`jax.jit`, with Lemma swapping in a faster version once Bend proves it equal.

    import lemma.jax

    @lemma.jax.jit(model="openai-codex/gpt-6.2-sol")      # or lemma.jax.jit(step, model=...)
    def step(params, x):
        ...

Every call runs `jax.jit(step)` exactly as before until something is proved. The reference
is what XLA compiles for `step`: on the first call at a signature, the function is lowered
(matrix products at precision HIGHEST, the only precision the reader reads) and that
StableHLO is read into Lemma's IR. No Lemma code is involved.

With a model, pi writes JAX for `candidate(...)` in a background thread. The candidate's
arguments are the reference's arguments flattened and named by pytree path (`params['w']`
is `params_w`), and it returns the flattened results. Each check lowers it in a process of
its own and Bend must prove it equal to the reference. Once a candidate is proved, later
calls at that signature run the proved StableHLO as XLA compiles it, and the results are
put back in the original pytree. The candidate is saved under `.lemma/jax/` and is proved
again in a later process before it runs. Without a model, such a saved candidate is used if
it is proved. Otherwise the function stays `jax.jit`'s.

Nothing unproved runs in place of the user's function. A function whose StableHLO is not
read (a comparison of floats, a custom call, an int argument with no bound in `bounds`)
just stays `jax.jit`'s, and `status(...)` says why.
"""
from __future__ import annotations

import functools
import hashlib
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import stablehlo, verify, xla
from .core import Program


@dataclass
class Specialization:
    """One signature of a jitted function: its reference, and the proved candidate once
    there is one."""
    text: str
    out_tree: object
    reference: Program | None = None
    params: list[str] = field(default_factory=list)       # reference input of each flattened argument
    directory: Path | None = None
    note: str = ""
    run: object = None                                    # the proved executable, once there is one
    order: list[str] = field(default_factory=list)        # the candidate's argument order
    thread: threading.Thread | None = None
    lowered: object = None                                # JAX's Lowered, for XLA's optimized HLO
    perm: list[int] = field(default_factory=list)
    indices: list = field(default_factory=list)
    in_tree: object = None
    mesh: object = None


PROMPT_HEAD = """The correctness reference below (spec.lm) is not Lemma code: it was read from the
StableHLO that XLA compiles for the user's JAX function, shown after it. Write a faster
JAX version. Its parameters are the reference's inputs, each a flattened argument of the
user's function named by its pytree path; it returns the reference's outputs, flattened,
in order.
"""


class Jitted:
    def __init__(self, fn, model: str | None, effort: str, token_budget: int | None,
                 bounds: dict[str, int] | None, workspace: bool | None = None):
        import jax
        from . import llm
        self.fn = fn
        self.jitted = jax.jit(fn)
        self.options = llm.Options(model, effort, token_budget) if model is not None else None
        self.bounds = dict(bounds or {})
        self.workspace = workspace
        self.specs: dict = {}
        self.lock = threading.Lock()
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        import jax
        if kwargs:
            return self.jitted(*args, **kwargs)
        leaves, tree = jax.tree.flatten(args)
        mesh = _mesh()
        # Everything a lowering depends on: the pytree, each leaf's shape, dtype and sharding,
        # the mesh in context (abstract and concrete) and the configuration JAX traces with. A
        # program proved in one context is never reused in another.
        key = (tree, tuple((x.shape, x.dtype, _placement(x, mesh)) if hasattr(x, "dtype")
                           else (np.shape(x), type(x)) for x in leaves),
               jax.sharding.get_abstract_mesh(), mesh, _config())
        s = self.specs.get(key)
        if s is None:
            with self.lock:
                s = self.specs.get(key)
                if s is None:
                    s = self.specs[key] = self._specialize(args, mesh)
        run = s.run
        if run is None:
            return self.jitted(*args)
        if s.indices and any(isinstance(x, jax.core.Tracer) for x in leaves):
            # inside a trace the index bounds cannot be checked: the user's function runs
            return self.jitted(*args)
        for k, name, bound in s.indices:
            # The proof reads indices below their bound, where XLA's clamping never acts.
            a = np.asarray(leaves[k])
            if a.size and (a.min() < 0 or a.max() >= bound):
                raise IndexError(f"argument {name}: values must be in [0, {bound})")
        return jax.tree.unflatten(s.out_tree, run(*leaves))

    def _specialize(self, args, mesh) -> Specialization:
        import jax
        leaves = jax.tree.leaves(args)
        placements = [_placement(x, mesh) for x in leaves]
        if mesh is None:
            if not jax.sharding.get_abstract_mesh().empty or any(p is not None for p in placements):
                return Specialization("", None, note="stays jax.jit's: no concrete mesh for a multi-device call")
        else:
            devices = set(mesh.devices.flat)
            if mesh.size < 2 or mesh.is_multi_process or any(
                    p is not None and p.device_set != devices for p in placements):
                return Specialization("", None, note="stays jax.jit's: the mesh must be local, with committed inputs "
                                                     "on the same devices")
        with jax.default_matmul_precision("highest"):
            lowered = jax.jit(self.fn, keep_unused=True).lower(*args)
        # with locations: each argument's is its pytree path, which names it
        text = lowered.as_text(debug_info=True)
        s = Specialization(text, lowered.out_tree, lowered=lowered, in_tree=jax.tree.structure(args), mesh=mesh)
        try:
            s.reference, s.params = xla.read_reference(text, self.bounds)
        except stablehlo.Reject as e:
            s.note = f"stays jax.jit's: its StableHLO is not read ({e})"
            warnings.warn(f"lemma.jax.jit({self.fn.__name__}): {s.note}", stacklevel=3)
            return s
        # The proof reads every floating type as reals, but a candidate is lowered, compiled
        # and run at float32 arguments and results: at other types it could not take the
        # user's arrays, or would return arrays of another type than the user's function.
        # every argument the reference reads as numbers, and every result, must be float32
        dtype = lambda x: jax.dtypes.canonicalize_dtype(x.dtype if hasattr(x, "dtype") else np.asarray(x).dtype)
        kinds = [s.reference.input(n).kind for n in s.params]
        numbers = [dtype(x) for x, k in zip(leaves, kinds, strict=True) if k == "real" or mesh is not None]
        numbers += [dtype(x) for x in jax.tree.leaves(lowered.out_info)]
        stored = sorted({str(d) for d in numbers if d != np.float32})
        if stored:
            s.note = (f"stays jax.jit's: its arguments or results are {', '.join(stored)}, and candidates run at "
                      "float32 only")
            warnings.warn(f"lemma.jax.jit({self.fn.__name__}): {s.note}", stacklevel=3)
            return s
        # named by the program read, not the text: the text carries source locations, which
        # change with every caller
        cache_key = s.reference.text() + repr(s.params)
        if mesh is not None:
            assignment = tuple((d.platform, d.id) for d in mesh.devices.flat)
            cache_key += repr((mesh.shape_tuple, mesh.axis_types, assignment, placements))
        digest = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
        s.directory = verify._cache_base(self.fn) / "jax" / f"{self.fn.__name__}-{digest}"
        saved = s.directory / "candidate.py"
        if saved.is_file():
            try:
                self._install(s, xla.prove_source(s.reference, saved.read_text(), numpy=False, mesh=mesh))
                return s
            except verify.Rejected as e:
                s.note = f"stays jax.jit's: the saved candidate was refused ({e})"
        if mesh is not None:
            s.note = s.note or f"stays jax.jit's: no saved candidate for this mesh at {saved}"
            return s
        if self.options is None:
            s.note = s.note or "stays jax.jit's: no proved candidate, and no model to ask"
            return s
        s.note = "pi is writing a candidate"
        s.thread = threading.Thread(target=self._propose, args=(s,), daemon=True,
                                    name=f"lemma.jax.jit({self.fn.__name__})")
        s.thread.start()
        return s

    def _install(self, s: Specialization, proved: xla.Proved) -> None:
        s.order = proved.params
        s.perm = [s.params.index(name) for name in proved.params]       # candidate argument -> leaf
        s.indices = [(k, i.name, i.bound) for k, i in enumerate(s.reference.input(n) for n in s.params)
                     if i.kind == "index"]
        if s.mesh is None:
            s.note = f"runs a candidate Bend proved equal ({proved.result.reason})"
            s.run = self._differentiable(s, proved.executable)
            return

        import jax
        shardings = tuple(out.sharding for out in jax.tree.leaves(s.lowered.out_info))

        def run(*leaves):
            values = proved.executable(*[leaves[k] for k in s.perm])
            return tuple(jax.device_put(value, sharding) if sharding is not None else value
                         for value, sharding in zip(values, shardings, strict=True))

        s.note = f"runs a candidate Bend proved equal on {s.mesh.size} devices ({proved.result.reason})"
        s.run = run                                 # the last step: calls switch here

    def _differentiable(self, s: Specialization, executable):
        """The proved executable over the flattened arguments, with the user's own function as
        its derivative. The proof is about values only; jax.grad, jax.jvp and jax.vjp of the
        installed function use the reference's rule, never the executable's (which has none)."""
        import jax
        fn, in_tree, perm = self.fn, s.in_tree, s.perm

        def reference(*leaves):
            return tuple(jax.tree.leaves(fn(*jax.tree.unflatten(in_tree, list(leaves)))))

        @jax.custom_jvp
        def run(*leaves):
            return tuple(executable.primal(*[leaves[k] for k in perm]))

        @run.defjvp
        def _jvp(primals, tangents):
            with jax.default_matmul_precision("highest"):
                _, out_tangents = jax.jvp(reference, primals, tangents)
            return run(*primals), out_tangents

        return jax.jit(run)

    def _propose(self, s: Specialization) -> None:
        import json
        import os
        import shlex
        import sys
        import jax
        from . import llm
        spec = s.reference
        workspace = self.workspace if self.workspace is not None else os.environ.get("LEMMA_PI_WORKSPACE") == "1"

        def check(source):
            try:
                text, params = xla.lower_source(source, spec)
                # in a process of its own: a proof search that runs away is a refusal pi hears about
                reason = xla.check_isolated(spec, text, params, "candidate", memory_gb=6, timeout=300)
                xla._runs_at_float32(text, "candidate", spec, params)
            except verify.Rejected as e:
                raise ValueError(str(e)) from e
            return f"PASS: proved equal ({reason})."

        def prepare(work: Path) -> None:
            (work / "function.py").write_text(llm._source(self.fn))
            (work / "spec.lm").write_text(spec.text())
            (work / "reference.mlir").write_text(s.text)
            (work / "inputs.json").write_text(json.dumps([(i.name, list(i.shape), i.kind, i.bound)
                                                          for i in spec.inputs]))
            (work / "run.py").write_text(_RUN.replace("LEMMA_ROOT", repr(str(Path(__file__).resolve().parents[1]))))

        # Where pi starts: XLA's own optimized program for the reference, and the user's function
        # itself as a candidate that already passes, when it can be lowered on its own.
        try:
            optimized = s.lowered.compile().as_text()
        except Exception:                                 # noqa: BLE001 (best effort context)
            optimized = None
        seed = _seed(self.fn, s, spec)
        if seed is not None:
            try:
                check(seed)
            except ValueError:
                seed = None

        def prepare_all(work: Path) -> None:
            prepare(work)
            if optimized:
                (work / "xla_optimized.hlo").write_text(optimized)
            if seed:
                (work / "candidate.py").write_text(seed)

        device = jax.devices()[0]
        prompt = PROMPT_HEAD + xla.PROMPT.format(
            inputs=", ".join(i.name for i in spec.inputs), outputs=", ".join(spec.outputs),
            source=llm._source(self.fn), spec=spec.text())
        prompt += f"\nThe StableHLO XLA compiles for it:\n{s.text}\n"
        prompt += (f"\nTarget: {device.device_kind} ({xla.target_platform()}). The reference already runs as XLA "
                   "compiles it, after XLA's own fusion and algebraic simplification: a rewrite XLA already does "
                   "(fusing elementwise work, folding constants, batching the same products) buys nothing. Look "
                   "for what XLA does not do, and measure before you submit.\n")
        if seed:
            prompt += ("\nA starting point that already passes check_kernel: the user's own function over the "
                       "flattened arguments" + (" (candidate.py in your directory)." if workspace else
                                                f":\n{seed}\n") +
                       " Improve on it; the proof must hold at every step you submit.\n")
        if optimized:
            if workspace:
                prompt += ("\nxla_optimized.hlo is what XLA makes of the reference after its own passes: its "
                           "fusions, layouts and library calls. Beat that, not the unoptimized text.\n")
            else:
                prompt += ("\nWhat XLA makes of the reference after its own passes (fusions, library calls); "
                           f"beat this, not the unoptimized text:\n{optimized[:20000]}\n")
        if workspace:
            prompt += (f"\nYour directory holds function.py, spec.lm, reference.mlir and inputs.json. Write "
                       f"candidate.py there. `{shlex.quote(sys.executable)} run.py reference N` and `... run.py "
                       "candidate N` run each version N times on the GPU, with the inputs already on it and "
                       "results waited for, as the user's calls would run them. Lemma does not time anything: "
                       "measure with a profiler (nsys or ncu, if installed) or your own timing around run.py. "
                       "The GPU is shared: run one measurement at a time.\n")
        prompt += ("check_kernel and submit_kernel take the complete Python module as text; a check lowers "
                   "and proves it and says why when it is refused.\n")
        try:
            s.directory.mkdir(parents=True, exist_ok=True)
            (s.directory / "reference.mlir").write_text(s.text)
            source, _ = llm.generate(s.directory, self.options, prompt, check,
                                     prepare_workspace=prepare_all if workspace else None)
            proved = xla.prove_source(spec, source, numpy=False)
            (s.directory / "candidate.py").write_text(source)
            (s.directory / "candidate.mlir").write_text(proved.text)
            self._install(s, proved)
        except Exception as e:                            # noqa: BLE001 (pi, or a refusal)
            s.note = f"stays jax.jit's: no candidate was proved ({type(e).__name__}: {e})"

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the candidates being written (the calls do not wait)."""
        for s in list(self.specs.values()):
            if s.thread is not None:
                s.thread.join(timeout)

    def status(self) -> list[str]:
        """What runs at each signature seen so far, and why."""
        return [s.note for s in self.specs.values()]


def _placement(x, mesh=None):
    """On a mesh, committed single-device arguments also affect eligibility."""
    try:
        sharding = x.sharding
        if mesh is not None and x.committed:
            return sharding
        return sharding if len(sharding.device_set) > 1 else None
    except Exception:                                     # noqa: BLE001 (tracers, NumPy)
        return None


def _mesh():
    """The concrete mesh in context, None for none; inside a trace only the abstract mesh is
    defined, and the key has it."""
    import jax
    from jax._src import core
    if not core.trace_state_clean():
        return None
    mesh = jax.sharding.get_mesh()
    return None if mesh.empty else mesh


def _config():
    """The JAX settings a trace reads that change the lowered program."""
    import jax
    return (jax.config.jax_enable_x64, jax.config.jax_default_matmul_precision,
            jax.config.jax_numpy_rank_promotion, jax.config.jax_default_prng_impl)


def jit(fn=None, *, model: str | None = None, effort: str = "high", token_budget: int | None = None,
        bounds: dict[str, int] | None = None, workspace: bool | None = None):
    """`jax.jit(fn)`, until a JAX candidate is proved equal to what XLA compiles for `fn`;
    then the proved candidate, compiled by XLA. `bounds` gives each int32 argument (by its
    flattened name) the bound its values are below. `workspace` (default: LEMMA_PI_WORKSPACE=1)
    gives pi a terminal, its files, and run.py to run either version on the GPU for measuring."""
    if fn is None:
        return lambda f: jit(f, model=model, effort=effort, token_budget=token_budget, bounds=bounds,
                             workspace=workspace)
    return Jitted(fn, model, effort, token_budget, bounds, workspace)


# pi's run.py in its workspace: runs the reference or its candidate.py on the GPU, as compiled
# StableHLO (the way lemma.jax.jit runs a proved candidate), for a profiler or its own timing.
_RUN = """import importlib.util, inspect, json, sys
sys.path.insert(0, LEMMA_ROOT)
import numpy as np
import jax
from lemma import xla

which = sys.argv[1] if len(sys.argv) > 1 else "candidate"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
inputs = json.load(open("inputs.json"))
rng = np.random.default_rng(0)
args = {name: jax.device_put(rng.standard_normal(shape, dtype=np.float32) if kind == "real"
                             else rng.integers(0, bound, shape).astype(np.int32))
        for name, shape, kind, bound in inputs}
if which == "reference":
    text, order = open("reference.mlir").read(), [name for name, *_ in inputs]
else:
    spec = importlib.util.spec_from_file_location("candidate", "candidate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    params = list(inspect.signature(module.candidate).parameters)
    order = [p if p in args else p + "_" for p in params]
    structs = [jax.ShapeDtypeStruct(args[o].shape, args[o].dtype) for o in order]
    with jax.default_matmul_precision("highest"):
        text = jax.jit(module.candidate, keep_unused=True).lower(*structs).as_text()
run = xla.jit_text(text)
for _ in range(n):
    jax.block_until_ready(run(*[args[o] for o in order]))
print(f"ran {which} {n} times")
"""


def _seed(fn, s: Specialization, spec: Program) -> str | None:
    """The user's whole module, with `candidate` over the flattened arguments calling the
    user's function: a first candidate that passes, when the module lowers on its own (a
    plain top-level function in a file that imports without side effects)."""
    import inspect
    import pickle
    import re
    if fn.__qualname__ != fn.__name__ or fn.__name__ == "candidate":
        return None
    try:
        source = Path(inspect.getsourcefile(fn)).read_text()
        tree = pickle.dumps(s.in_tree)
    except (OSError, TypeError, pickle.PicklingError):
        return None
    # the module as pi's process imports it: without Lemma, so without lemma.jax.jit around fn
    source = re.sub(r"(?m)^\s*@lemma\.jax\.jit.*\n", "", source)
    source = re.sub(r"(?m)^\s*(import lemma\b.*|from lemma\b.*)$", "", source)
    names = ", ".join(spec.inputs[k].name for k in range(len(spec.inputs)))
    one = len(spec.outputs) == 1
    return (source.rstrip() + f"""


# Added by Lemma: the function above over the flattened arguments, as check_kernel takes it.
import pickle as _pickle
import jax as _jax
_TREE = _pickle.loads({tree!r})


def candidate({names}):
    out = _jax.tree.leaves({fn.__name__}(*_jax.tree.unflatten(_TREE, [{names}])))
    return {"out[0]" if one else "tuple(out)"}
""")
