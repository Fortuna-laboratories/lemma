"""Opt-in admission of CUDA through the PTX NVRTC emits (`LEMMA_PTX_VERIFY=1`).

The default gate reads the CUDA text back into equations (`clang.py`, `cuda.py`) and
trusts that NVRTC compiles it the way the reader read it. Here the reader is not asked:
the text is compiled once by NVRTC, the PTX it emits is read as a jump graph
(`prototypes/ptx_cfg`: `ptx`, `lower_ptx`, `vc`, `infer_loops`), and Bend derives a claim
for every store of every launch against the spec. The PTX that is proved is the PTX the
GPU loads (`gpu.GpuProgram(..., ptx_text=, ptx_sha256=, symbols=)`), byte for byte, with
ptxas the one compiler left in between.

Fail closed: `PtxVerdict.ok` holds only when

  * NVRTC compiled the text cleanly;
  * `ptx.read_module` read the whole module and every instruction of every entry lowers;
  * the `// lemma: launch` lines (or the legacy one-kernel-per-tensor form) bind to PTX
    entries, and every buffer's element type has a typed contract;
  * `vc.verify_launches` returned, under `LEMMA_STRICT=1`, an accepted result with a
    derived Bend claim for every store of every launch, and every integer check passed.

Anything else, an exception in the prototype included, is a refusal with its reason.
Nothing here falls back to the CUDA reader. Neither the prototype nor the CUDA toolkit is
loaded until `verify_cuda` is called, so the default mode loads none of it.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
import re
import shlex
import sys
from math import prod
from pathlib import Path

from . import directives   # the `// lemma:` grammar: no CUDA reader, no clang

ENV = "LEMMA_PTX_VERIFY"
PROTOTYPE = Path(__file__).resolve().parents[1] / "prototypes" / "ptx_cfg"
DEFAULT_ARCH = "compute_120"


def enabled() -> bool:
    """Whether CUDA is admitted through its PTX. Only the exact value "1" turns it on."""
    return os.environ.get(ENV) == "1"


@dataclass
class PtxVerdict:
    """What the PTX gate says about one CUDA text against one spec, with the artifact the
    GPU must load if it is admitted."""
    ok: bool = False
    reason: str = ""
    stage: str = "compile"           # where it stopped: compile, parse, lower, bind, prove, proved
    ptx: str = ""                    # the PTX NVRTC emitted: the text that is proved and loaded
    ptx_sha256: str = ""
    nvrtc_options: tuple = ()
    arch: str = ""
    symbols: dict = field(default_factory=dict)      # source kernel name -> PTX `.entry` name
    plan: object = None              # a `kernels.Plan` for `gpu.GpuProgram`
    claims: tuple = ()               # per launch: the claim Bend derived for each of its stores
    int_checks: list = field(default_factory=list)   # (source kernel, check, passed)
    cached: bool = False             # this process proved the same key before

    @property
    def claim(self) -> str:
        return "\n\n".join(c for launch in self.claims for c in launch)

    def manifest(self, spec_text: str = "", source: str = "") -> dict:
        """What the cache entry records beside candidate.ptx."""
        out = {
            "ptx_sha256": self.ptx_sha256,
            "nvrtc_options": list(self.nvrtc_options),
            "arch": self.arch,
            "symbols": dict(self.symbols),
            "launches": [{"kernel": l.kernel, "entry": self.symbols.get(l.kernel), "grid": l.grid,
                          "block": l.block, "args": list(l.args)} for l in self.plan.launches] if self.plan else [],
            "elements": dict(self.plan.elements) if self.plan else {},
            "updates": dict(self.plan.updates) if self.plan else {},     # output -> the input it is, in place
            "claims": sum(len(c) for c in self.claims),
            "int_checks": len(self.int_checks),
            "lemma_strict": "1",
        }
        if spec_text:
            out["spec_sha256"] = hashlib.sha256(spec_text.encode()).hexdigest()
        if source:
            out["candidate_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        return out


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _prototype():
    """The PTX verifier's modules, imported from the prototype directory on first use."""
    path = str(PROTOTYPE)
    if path not in sys.path:
        sys.path.append(path)
    import run_parity, ptx, vc, ints, lower_ptx, symbolic   # noqa: E401
    import infer_loops  # noqa: F401  (vc imports it lazily; it installs prover_patch: see `_unpatch`)
    from parity_cases import ParityError
    _unpatch()
    return run_parity, ptx, vc, ints, lower_ptx, symbolic, ParityError


def _unpatch():
    """`infer_loops` installs `prover_patch` (an untrusted proof-search tweak) on
    `autoprove._Prover.peel` when it is imported. Outside a PTX proof the process keeps the
    stock search: `_patched` puts the tweak in place only while the PTX gate runs."""
    patch = sys.modules.get("prover_patch")
    if patch is None:
        return
    from . import autoprove
    if getattr(autoprove._Prover, "peel", None) is patch.peel_all:
        autoprove._Prover.peel = patch._peel


@contextmanager
def _patched():
    patch = sys.modules.get("prover_patch")
    if patch is None:
        yield
        return
    from . import autoprove
    saved = autoprove._Prover.peel
    autoprove._Prover.peel = patch.peel_all
    try:
        yield
    finally:
        autoprove._Prover.peel = saved


def default_arch() -> str:
    """`LEMMA_PTX_ARCH`, else the current device's compute capability, else compute_120."""
    from . import gpu
    return os.environ.get("LEMMA_PTX_ARCH") or gpu.device_arch() or DEFAULT_ARCH


def nvrtc_options(arch: str | None = None) -> tuple[str, ...]:
    """The options the text is compiled with. They are part of the proof's cache key: other
    options are another PTX, and another proof. `LEMMA_PTX_NVRTC_OPTIONS` appends to them."""
    arch = arch or default_arch()
    from . import gpu
    options = ["--std=c++14", f"--gpu-architecture={arch}"]
    root = gpu.cuda_path()
    if root:
        options.append("-I" + str(Path(root) / "include"))
    options.extend(shlex.split(os.environ.get("LEMMA_PTX_NVRTC_OPTIONS", "")))
    return tuple(options)


def _arch_of(options) -> str:
    for opt in options:
        for prefix in ("--gpu-architecture=", "-arch="):
            if opt.startswith(prefix):
                return opt[len(prefix):]
    return ""


# Accepted verdicts of this process. A verdict on disk (ptx_manifest.json) is a record for a
# reader, never a reason to skip Bend: only what this process proved is reused.
_PROVED: dict = {}


def _key(spec, source, verdict):
    from . import prove, prover_overlay
    return (spec.text(), source, prove.bend_binary(), os.environ.get("LEMMA_STRICT", "0"),
            verdict.ptx_sha256, verdict.nvrtc_options, verdict.arch, prover_overlay.state_key())


def verify_cuda(spec, source: str, *, arch: str | None = None, options=None, timeout: float = 600) -> PtxVerdict:
    """Compile `source` with NVRTC, prove its PTX against `spec`, and return the verdict.
    Every failure, an unexpected exception included, is a refusal (`ok` False)."""
    options = tuple(options) if options is not None else nvrtc_options(arch)
    v = PtxVerdict(nvrtc_options=options, arch=arch or _arch_of(options))
    try:
        _prototype()
        with _patched():
            _verify(spec, source, v, timeout)
    except Exception as exc:                 # noqa: BLE001: whatever the prototype raises refuses
        v.ok, v.plan, v.claims, v.int_checks = False, None, (), []
        v.reason = v.reason or f"{type(exc).__name__}: {exc}"
    return v


def _verify(spec, source, v, timeout):
    rp, ptx, vc, ints, lower_ptx, symbolic, ParityError = _prototype()
    from . import kernels              # the launch plan's types; no CUDA is read by it

    # 1. NVRTC: the PTX that is proved is the PTX that will be loaded.
    try:
        decls = dict(rp.SIGNATURE.findall(directives.strip_comments(source)))
    except directives.Reject as exc:
        v.reason = str(exc)
        return
    if not decls:
        v.reason = "no __global__ kernel in the text"
        return
    try:
        text, lowered = rp.compile_ptx(source, decls, v.nvrtc_options)
    except ParityError as exc:
        v.reason = f"NVRTC: {exc}"
        return
    v.ptx, v.ptx_sha256 = text, sha256(text)
    v.symbols = {name: entry for entry, name in lowered.items()}
    key = _key(spec, source, v)
    hit = _PROVED.get(key)
    if hit is not None:
        v.__dict__.update(replace(hit, cached=True).__dict__)
        return

    # 2. Read the whole module; every instruction of every entry must lower.
    v.stage = "parse"
    try:
        module = ptx.read_module(text)
    except ptx.Unreadable as exc:
        v.reason = f"PTX reader: {exc}"
        return
    v.stage = "lower"
    for kernel in module.values():
        for block in kernel.blocks.values():
            for ins in block.instrs:
                try:
                    rp.lower(ins)
                except (lower_ptx.Refused, ptx.Unreadable) as exc:
                    where = lowered.get(kernel.name, kernel.name)
                    v.reason = f"{where}: {block.label}: {exc}"
                    return

    # 3. Bind the launches the source states to PTX entries, and every buffer to a contract.
    v.stage = "bind"
    try:
        updates = _updates(spec, source)
        # The prototype binds no update line: it is given the text without them, and the
        # launches it binds are then renamed for the proof (`_bind_updates`).
        bound = rp.bind(directives._UPDATE.sub(lambda m: " " * len(m[0]), source) if updates else source,
                        module, lowered, decls, spec)
        launches = _bind_updates(bound, updates, lowered, decls)
        types = rp.buffer_types(launches)
        scratch = rp.scratch_shapes(launches)
        for buf, ty in types.items():
            inp = spec.input(buf)
            index = inp is not None and inp.kind == "index"
            symbolic.buffer_contract(buf, ty, index, inp.bound if index else None)
    except (ParityError, directives.Reject, ints.Unknown) as exc:
        v.reason = f"launch binding: {exc}"
        return

    # 4. Bend, under LEMMA_STRICT=1: a derived claim for every store of every launch.
    v.stage = "prove"
    strict = os.environ.get("LEMMA_STRICT")
    os.environ["LEMMA_STRICT"] = "1"
    try:
        reports = vc.verify_launches(spec, [(module[l.entry], (l.grid,), (l.block,), l.args) for l in launches],
                                     timeout=timeout, types=types, scratch=scratch)
    except (ints.Unknown, lower_ptx.Refused, ptx.Unreadable, ParityError) as exc:
        v.reason = str(exc)
        return
    finally:
        # vc leaves LEMMA_STRICT=1 behind; the default gate of this process must not see it.
        if strict is None:
            os.environ.pop("LEMMA_STRICT", None)
        else:
            os.environ["LEMMA_STRICT"] = strict
    if len(reports) != len(launches):
        v.reason = f"{len(reports)} reports for {len(launches)} launches"
        return
    claims, checks = [], []
    for launch, report in zip(launches, reports):
        name = lowered.get(launch.entry, launch.entry)
        if (not report.result or not report.stores) and not report.scratch:
            v.reason = f"{name}: no store claims"
            return
        mine = []
        for store, result, *_ in report.result or ():
            if not result.ok:
                v.reason = f"{name}: {store}: {result.reason}"
                return
            if not result.claim:
                v.reason = f"{name}: {store}: Bend returned no derived claim"
                return
            mine.append(result.claim)
        for check, _, ok in report.int_checks:
            checks.append((name, str(check), bool(ok)))
            if not ok:
                v.reason = f"{name}: failed integer check: {check}"
                return
        claims.append(tuple(mine))
    if not any(claims):
        v.reason = "no store claims"
        return

    # 5. The launch plan, as the launcher takes it: the source's names, the PTX's entries. An
    # output updated in place is no buffer of its own: the launches name the input whose
    # memory it is (`plan.updates`, output -> input), as the CUDA reader's plans do.
    buffers = {}
    for buf in types:
        if spec.input(buf) is not None or buf in updates:
            continue
        buffers[buf] = prod(scratch[buf]) if buf in scratch else prod(spec.shape_of(buf))
    v.plan = kernels.Plan(
        launches=tuple(kernels.Launch(lowered[l.entry], l.grid, l.block, tuple(l.args.values())) for l in bound),
        buffers=buffers, updates=dict(updates), elements=rp.buffer_types(bound))
    v.claims, v.int_checks = tuple(claims), checks
    v.ok, v.stage = True, "proved"
    v.reason = f"PTX proved: {sum(map(len, claims))} derived claims, {len(checks)} integer checks"
    _PROVED[_key(spec, source, v)] = replace(v)


def _updates(spec, source) -> dict:
    """The `// lemma: update OUTPUT INPUT` lines of `source`, as output -> input, each
    checked against the spec: OUTPUT is an output the spec defines, INPUT a real input of
    the same shape that is not itself an output (its memory is the output's afterwards)."""
    updates = directives.updates(source)
    if updates and not directives._LAUNCH.search(source):
        raise directives.Reject("an update line needs `// lemma: launch` lines")
    for out, inp in updates.items():
        where = f"update {out} {inp}"
        if out not in spec.outputs or spec.get(out) is None or spec.input(out) is not None:
            raise directives.Reject(f"{where}: {out} is not an output the spec defines")
        source_input = spec.input(inp)
        if source_input is None or source_input.kind == "index":
            raise directives.Reject(f"{where}: {inp} is not a real input of the spec")
        if inp in spec.outputs:
            raise directives.Reject(f"{where}: {inp} is also an output, and would show the update")
        if tuple(source_input.shape) != tuple(spec.shape_of(out)):
            raise directives.Reject(f"{where}: {inp} has shape {tuple(source_input.shape)}, "
                                    f"{out} {tuple(spec.shape_of(out))}")
    return updates


def _pointers(decl: str) -> dict:
    """A kernel's pointer parameters, by name -> whether its elements may be written (no
    `const` before the last `*`)."""
    out = {}
    for param in decl.split(","):
        m = re.search(r"(\w+)\s*$", param)
        if m and "*" in param:
            out[m[1]] = not re.search(r"\bconst\b", param[:param.rindex("*")])
    return out


def _bind_updates(launches, updates, lowered, decls):
    """The launches as the proof binds them, where an input is updated in place.

    Memory named INPUT holds the input until the first launch that takes it through a
    writable pointer stores into it; from that launch on it is OUTPUT. So the proof binds
    the name to the input in the launches before that one, and to the output from that one
    on. Which launch that is only picks the binding; the VC decides the rest, and refuses
    a store into an input, a launch that reads a buffer it writes, a buffer written by two
    launches, and an output it does not see written whole (`vc.verify_launches`). The
    output's own name is never a parameter: it would be other memory at run time."""
    if not updates:
        return launches
    renamed = {inp: out for out, inp in updates.items()}
    first = {}
    for k, launch in enumerate(launches):
        kernel = lowered.get(launch.entry, launch.entry)
        pointers = _pointers(decls[kernel])
        for name in pointers:
            if name in updates:
                raise directives.Reject(f"launch of {kernel}: {name} is {updates[name]} updated in place, "
                                        f"and is passed as {updates[name]}")
        for inp in renamed:
            if pointers.get(inp) and inp not in first:
                first[inp] = k
    missing = [inp for inp in renamed if inp not in first]
    if missing:
        raise directives.Reject(f"no launch takes {', '.join(missing)} through a writable pointer to update it in place")
    out = []
    for k, launch in enumerate(launches):
        swap = {inp: o for inp, o in renamed.items() if k >= first[inp]}
        if swap:
            launch = replace(launch, args={p: swap.get(b, b) if isinstance(b, str) else b for p, b in launch.args.items()},
                              types={swap.get(b, b): t for b, t in launch.types.items()})
        out.append(launch)
    return out


def save(directory: str, verdict: PtxVerdict, spec_text: str = "", source: str = "") -> None:
    """Record an admitted verdict in its cache entry: candidate.ptx and ptx_manifest.json."""
    Path(directory, "candidate.ptx").write_text(verdict.ptx)
    Path(directory, "ptx_manifest.json").write_text(
        json.dumps(verdict.manifest(spec_text, source), indent=2, sort_keys=True) + "\n")


def forget(directory: str) -> None:
    """Remove a cache entry's PTX record: what it recorded is no longer admitted."""
    for name in ("candidate.ptx", "ptx_manifest.json"):
        try:
            os.unlink(os.path.join(directory, name))
        except FileNotFoundError:
            pass


def gpu_arguments(verdict: PtxVerdict) -> dict:
    """The keyword arguments `gpu.GpuProgram` loads the proved PTX with. Only a verdict this
    process admitted is handed on: its digest must be one `verify_cuda` proved here, and
    `GpuProgram` then checks the text against that digest before it loads anything."""
    if not verdict.ok or verdict.plan is None:
        raise ValueError(f"PTX was not admitted: {verdict.reason}")
    if verdict.ptx_sha256 not in {key[4] for key in _PROVED}:
        raise ValueError(f"PTX {verdict.ptx_sha256[:16]} was not proved in this process")
    return {"plan": verdict.plan, "ptx_text": verdict.ptx, "ptx_sha256": verdict.ptx_sha256,
            "symbols": dict(verdict.symbols)}
