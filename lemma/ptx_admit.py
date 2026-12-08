"""Opt-in admission of CUDA through the PTX NVRTC emits (`LEMMA_PTX_VERIFY=1`).

The default gate reads the CUDA text back into equations (`clang.py`, `cuda.py`) and
trusts that NVRTC compiles it the way the reader read it. Here the reader is not asked:
the text is compiled once by NVRTC, the PTX it emits is read as a jump graph
(`lemma.ptx`: `ptx`, `lower_ptx`, `vc`, `infer_loops`), and Bend derives a claim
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
Nothing here falls back to the CUDA reader.

A verdict is reused in two ways. In one process, by its key (`_key`). Across processes,
from the cache entry an admitted verdict records (`save`: candidate.ptx, CLAIM.bend and
ptx_manifest.json, the manifest written last). A recorded verdict stands in for Bend's run
only, and only after everything else is done again: NVRTC compiles the text, the module is
read, lowered and bound, and the launch plan is built, all fresh; the record must then
match every key field (spec, candidate, PTX bytes, NVRTC options, arch, the Bend binary's
bytes, the verifier's own sources, the prover overlay), its files must match their
digests, and its HMAC must check under a key kept outside the cache entry
(`LEMMA_PTX_CACHE_KEY`, else ~/.cache/lemma/ptx_cache.key). Anything else, a missing,
extra or malformed field included, is a miss, and Bend runs. The HMAC keeps a record that
was copied, hand-edited or written by anyone without that key from being taken; it does
not keep out a process that can read the key file. Neither the prototype nor the CUDA toolkit is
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
PTX_PKG = Path(__file__).resolve().parent / "ptx"
PROTOTYPE = PTX_PKG  # backward-compat alias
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
    cached: bool = False             # Bend did not run: the same key was proved before
    cached_from: str = ""            # "process" or "disk" when cached
    key: dict = field(default_factory=dict, repr=False)   # `key_fields` as they stood when it was proved

    @property
    def claim(self) -> str:
        return "\n\n".join(c for launch in self.claims for c in launch)

    def manifest(self, spec_text: str = "", source: str = "") -> dict:
        """What the cache entry records beside candidate.ptx and CLAIM.bend: the key the
        verdict was proved under (`key_fields`), the launch plan, the claims and the
        integer checks. `save` adds the HMAC."""
        out = {
            **(dict(self.key) if self.key else
               {"ptx_sha256": self.ptx_sha256, "nvrtc_options": list(self.nvrtc_options), "arch": self.arch,
                "lemma_strict": "1"}),
            **_plan_fields(self.plan, self.symbols),
            "claims": sum(len(c) for c in self.claims),
            "claim_texts": [list(c) for c in self.claims],
            "claims_sha256": _json_sha256([list(c) for c in self.claims]),
            "claim_sha256": sha256(self.claim),
            "int_checks": len(self.int_checks),
            "int_check_list": [[name, check, bool(ok)] for name, check, ok in self.int_checks],
        }
        return out


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _json_sha256(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _plan_fields(plan, symbols) -> dict:
    """The launch plan as the manifest records it (and a hit compares it)."""
    return {
        "symbols": dict(symbols),
        "launches": [{"kernel": l.kernel, "entry": symbols.get(l.kernel), "grid": l.grid,
                      "block": l.block, "args": list(l.args)} for l in plan.launches] if plan else [],
        "buffers": dict(plan.buffers) if plan else {},
        "elements": dict(plan.elements) if plan else {},
        "updates": dict(plan.updates) if plan else {},     # output -> the input it is, in place
    }


def _prototype():
    """The PTX verifier's modules, imported from `lemma.ptx` on first use."""
    from .ptx import run_parity, ptx, vc, ints, lower_ptx, symbolic
    from .ptx import infer_loops  # noqa: F401  (vc imports it lazily; it installs prover_patch: see `_unpatch`)
    from .ptx.parity_cases import ParityError
    _unpatch()
    return run_parity, ptx, vc, ints, lower_ptx, symbolic, ParityError


def _unpatch():
    """`infer_loops` installs `prover_patch` (an untrusted proof-search tweak) on
    `autoprove._Prover.peel` when it is imported. Outside a PTX proof the process keeps the
    stock search: `_patched` puts the tweak in place only while the PTX gate runs."""
    patch = sys.modules.get("lemma.ptx.prover_patch") or sys.modules.get("prover_patch")
    if patch is None:
        return
    from . import autoprove
    if getattr(autoprove._Prover, "peel", None) is patch.peel_all:
        autoprove._Prover.peel = patch._peel


@contextmanager
def _patched():
    patch = sys.modules.get("lemma.ptx.prover_patch") or sys.modules.get("prover_patch")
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


# Accepted verdicts of this process, by `_key`. A verdict on disk is reused only through
# `_load`, which checks it against the same key and more.
_PROVED: dict = {}

CACHE_FORMAT = "lemma-ptx-cache/1"
KEY_ENV = "LEMMA_PTX_CACHE_KEY"


def _file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bend_sha256() -> str:
    """The digest of the Bend binary's bytes ("" when there is none): another Bend is
    another checker, and its verdicts are another key."""
    from . import prove
    path = prove.bend_binary()
    if not path:
        return ""
    try:
        return _file_sha256(os.path.realpath(path))
    except OSError:
        return ""


def _sources_sha256(roots) -> str:
    digest = hashlib.sha256()
    for root, patterns in roots:
        for pattern in patterns:
            for path in sorted(Path(root).glob(pattern)):
                if path.name.startswith("test_") or not path.is_file():
                    continue
                digest.update(f"{path.relative_to(root.parent)}\0".encode())
                digest.update(path.read_bytes())
                digest.update(b"\0")
    return digest.hexdigest()


def verifier_sha256() -> str:
    """The digest of the code that derives a verdict: Lemma's Python and Bend libraries and
    the `lemma.ptx` verifier package (tests aside). A change to any of them is another key."""
    lemma = Path(__file__).resolve().parent
    return _sources_sha256([(lemma, ("*.py", "bend/*.bend")), (PTX_PKG, ("*.py", "bend/*.bend"))])


def overlay_sha256():
    """The digest of the active prover overlay's files, by content (None: no overlay)."""
    from . import prover_overlay
    overlay = prover_overlay.prover_dir()
    if overlay is None:
        return None
    return sha256(str(Path(overlay).resolve())) + ":" + _sources_sha256([(Path(overlay), ("*.py", "bend/*.bend"))])


def key_fields(spec_text: str, source: str, verdict) -> dict:
    """Every field a proved verdict depends on. Two verdicts with equal fields are the same
    proof; a recorded verdict whose fields differ in any one is not this one."""
    return {
        "format": CACHE_FORMAT,
        "spec_sha256": sha256(spec_text),
        "candidate_sha256": sha256(source),
        "ptx_sha256": verdict.ptx_sha256,
        "nvrtc_options": list(verdict.nvrtc_options),
        "arch": verdict.arch,
        "bend_sha256": bend_sha256(),
        "verifier_sha256": verifier_sha256(),
        "prover_overlay": overlay_sha256(),
        "lemma_strict": "1",                    # every claim is derived under LEMMA_STRICT=1
    }


def _key(fields: dict):
    return tuple(sorted((k, json.dumps(v, sort_keys=True)) for k, v in fields.items()))


def _secret() -> bytes | None:
    """The HMAC key of recorded verdicts, kept outside every cache entry: the file
    `LEMMA_PTX_CACHE_KEY` names, else ~/.cache/lemma/ptx_cache.key, made (0600) on first
    use. None when it can be neither read nor made: then nothing recorded is reused."""
    path = Path(os.environ.get(KEY_ENV) or Path.home() / ".cache" / "lemma" / "ptx_cache.key")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(os.urandom(32))
            data = path.read_bytes()
        except OSError:
            try:
                data = path.read_bytes()          # another process made it first
            except OSError:
                return None
    except OSError:
        return None
    return data if len(data) >= 32 else None


def _sign(manifest: dict, secret: bytes) -> str:
    import hmac
    body = json.dumps({k: v for k, v in manifest.items() if k != "hmac"}, sort_keys=True, separators=(",", ":"))
    return hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()


MANIFEST_FIELDS = frozenset({
    "format", "spec_sha256", "candidate_sha256", "ptx_sha256", "nvrtc_options", "arch", "bend_sha256",
    "verifier_sha256", "prover_overlay", "lemma_strict", "symbols", "launches", "buffers", "elements", "updates",
    "claims", "claim_texts", "claims_sha256", "claim_sha256", "int_checks", "int_check_list", "hmac"})


def _load(directory, fields: dict, v, plan) -> tuple[dict | None, str]:
    """The recorded verdict in `directory` when it is this one: (its manifest, "") or
    (None, why it is a miss). `fields` and `plan` are this process's, computed fresh; `v`
    holds the PTX NVRTC just emitted. Fail closed: anything unexpected is a miss."""
    import hmac
    try:
        manifest = json.loads(Path(directory, "ptx_manifest.json").read_text())
    except FileNotFoundError:
        return None, "no record"
    except (OSError, ValueError) as exc:
        return None, f"unreadable manifest ({type(exc).__name__})"
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        return None, "manifest fields differ"
    secret = _secret()
    if secret is None:
        return None, "no cache key"
    if not isinstance(manifest["hmac"], str) or not hmac.compare_digest(manifest["hmac"], _sign(manifest, secret)):
        return None, "manifest signature does not check"
    for name, want in fields.items():
        if manifest[name] != want:
            return None, f"{name} differs"
    try:
        ptx_text = Path(directory, "candidate.ptx").read_text()
        claim_text = Path(directory, "CLAIM.bend").read_text()
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable record ({type(exc).__name__})"
    if sha256(ptx_text) != manifest["ptx_sha256"] or ptx_text != v.ptx:
        return None, "candidate.ptx differs from its digest or from the PTX NVRTC emitted"
    texts = manifest["claim_texts"]
    if (not isinstance(texts, list) or not all(isinstance(c, list) and all(isinstance(t, str) and t for t in c)
                                              for c in texts)
            or _json_sha256(texts) != manifest["claims_sha256"] or not any(texts)
            or manifest["claims"] != sum(map(len, texts))):
        return None, "claims differ from their digest"
    joined = "\n\n".join(t for c in texts for t in c)
    if sha256(claim_text) != manifest["claim_sha256"] or claim_text != joined:
        return None, "CLAIM.bend differs from its digest"
    checks = manifest["int_check_list"]
    if (not isinstance(checks, list) or len(checks) != manifest["int_checks"]
            or not all(isinstance(c, list) and len(c) == 3 and c[2] is True for c in checks)):
        return None, "integer checks are not all recorded as passed"
    fresh = json.loads(json.dumps(_plan_fields(plan, v.symbols)))
    for name, want in fresh.items():
        if manifest[name] != want:
            return None, f"{name} differs from the plan bound now"
    if len(texts) != len(plan.launches):
        return None, "claims are not one list per launch"
    return manifest, ""


def verify_cuda(spec, source: str, *, arch: str | None = None, options=None, timeout: float = 600,
                cache_dir: str | None = None) -> PtxVerdict:
    """Compile `source` with NVRTC, prove its PTX against `spec`, and return the verdict.
    Every failure, an unexpected exception included, is a refusal (`ok` False).

    `cache_dir`, a cache entry, may hold a verdict an earlier process recorded (`save`);
    it replaces Bend's run only where `_load` finds it is this very verdict."""
    options = tuple(options) if options is not None else nvrtc_options(arch)
    v = PtxVerdict(nvrtc_options=options, arch=arch or _arch_of(options))
    try:
        _prototype()
        with _patched():
            _verify(spec, source, v, timeout, cache_dir)
    except Exception as exc:                 # noqa: BLE001: whatever the prototype raises refuses
        v.ok, v.plan, v.claims, v.int_checks, v.cached, v.cached_from = False, None, (), [], False, ""
        v.reason = v.reason or f"{type(exc).__name__}: {exc}"
    return v


def _verify(spec, source, v, timeout, cache_dir=None):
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
    spec_text = spec.text()
    fields = key_fields(spec_text, source, v)
    v.key = fields
    key = _key(fields)
    hit = _PROVED.get(key)
    if hit is not None:
        v.__dict__.update(replace(hit, cached=True, cached_from="process").__dict__)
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

    # The launch plan, as the launcher takes it: the source's names, the PTX's entries. An
    # output updated in place is no buffer of its own: the launches name the input whose
    # memory it is (`plan.updates`, output -> input), as the CUDA reader's plans do.
    buffers = {}
    for buf in types:
        if spec.input(buf) is not None or buf in updates:
            continue
        buffers[buf] = prod(scratch[buf]) if buf in scratch else prod(spec.shape_of(buf))
    plan = kernels.Plan(
        launches=tuple(kernels.Launch(lowered[l.entry], l.grid, l.block, tuple(l.args.values())) for l in bound),
        buffers=buffers, updates=dict(updates), elements=rp.buffer_types(bound))

    # 4. Bend, under LEMMA_STRICT=1: a derived claim for every store of every launch. A
    # verdict an earlier process recorded for this very key, PTX and plan stands in for it.
    v.stage = "prove"
    if cache_dir:
        recorded, _why = _load(cache_dir, fields, v, plan)
        if recorded is not None:
            v.claims = tuple(tuple(c) for c in recorded["claim_texts"])
            v.int_checks = [tuple(c) for c in recorded["int_check_list"]]
            v.plan, v.ok, v.stage, v.cached, v.cached_from = plan, True, "proved", True, "disk"
            v.reason = (f"PTX proved: {sum(map(len, v.claims))} derived claims, {len(v.int_checks)} integer checks "
                        "(recorded by an earlier process for this key; checked, not re-proved)")
            _PROVED[key] = replace(v, cached=False, cached_from="")
            return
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

    v.plan = plan
    v.claims, v.int_checks = tuple(claims), checks
    v.ok, v.stage = True, "proved"
    v.reason = f"PTX proved: {sum(map(len, claims))} derived claims, {len(checks)} integer checks"
    _PROVED[key] = replace(v)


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


def _replace_file(path: Path, text: str) -> None:
    """Write `text` to `path` whole or not at all (a temporary file, then a rename)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def save(directory: str, verdict: PtxVerdict, spec_text: str = "", source: str = "") -> None:
    """Record an admitted verdict in its cache entry: candidate.ptx, CLAIM.bend and, last,
    ptx_manifest.json with its HMAC (`_load` reads it back). The old manifest goes first,
    so that a record half written is no record."""
    if not verdict.ok:
        raise ValueError(f"PTX was not admitted: {verdict.reason}")
    manifest = verdict.manifest(spec_text, source)
    # Signed only when the key it was proved under is the key now, for this spec and text: a
    # verifier source, the Bend binary or the overlay changed during the proof is another key,
    # and the record, unsigned, is then for a reader only.
    current = verdict.key and spec_text and source and key_fields(spec_text, source, verdict) == verdict.key
    secret = _secret() if current else None
    manifest["hmac"] = _sign(manifest, secret) if secret is not None else None
    try:
        os.unlink(os.path.join(directory, "ptx_manifest.json"))
    except FileNotFoundError:
        pass
    _replace_file(Path(directory, "candidate.ptx"), verdict.ptx)
    _replace_file(Path(directory, "CLAIM.bend"), verdict.claim)
    _replace_file(Path(directory, "ptx_manifest.json"), json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def forget(directory: str) -> None:
    """Remove a cache entry's PTX record, the manifest first: what it recorded is no
    longer admitted."""
    for name in ("ptx_manifest.json", "candidate.ptx", "CLAIM.bend"):
        try:
            os.unlink(os.path.join(directory, name))
        except FileNotFoundError:
            pass


def gpu_arguments(verdict: PtxVerdict) -> dict:
    """The keyword arguments `gpu.GpuProgram` loads the proved PTX with. Only a verdict this
    process admitted is handed on: its digest must be one `verify_cuda` admitted here (proved,
    or a recorded verdict `_load` checked for its key), and
    `GpuProgram` then checks the text against that digest before it loads anything."""
    if not verdict.ok or verdict.plan is None:
        raise ValueError(f"PTX was not admitted: {verdict.reason}")
    if verdict.ptx_sha256 not in {hit.ptx_sha256 for hit in _PROVED.values()}:
        raise ValueError(f"PTX {verdict.ptx_sha256[:16]} was not proved in this process")
    return {"plan": verdict.plan, "ptx_text": verdict.ptx, "ptx_sha256": verdict.ptx_sha256,
            "symbols": dict(verdict.symbols)}
