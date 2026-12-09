"""Prove a PTX module that several GPUs run, synchronized by the host between launches.

Step 1 of multi-GPU verification (MULTI_GPU_REPORT.md). Each `// lemma: launch` runs on
every rank u0 = 0 .. N - 1 (`// lemma: ranks N`), and the host waits for every rank to
finish a launch before any rank starts the next (CUDA events or a device sync). Inside a
kernel there is no flag, no fence and no wait: a read of another GPU's memory is an
ordinary `ld.global` through a pointer the host passed (`// lemma: peer`), which points at
a peer rank's block of a sharded buffer (`// lemma: sharded`).

Two proofs, both by Bend under LEMMA_STRICT=1, both required:

1. **Launches against the sharded program.** `spec` is the program each rank runs, in the
   shard_map reader's convention (docs/xla.md): a rank's own definition has the rank u0
   as its leading axis, `part[u0, i, n]`, and a sum over ranks is a sum over that axis,
   `y[u0, i, n] = sum[v:2](part[v, i, n])`. `vc.verify_launches` verifies each launch as
   one launch whose threads have one more coordinate, u0 (`vc.Devices`): a pointer to a
   sharded buffer is the base plus the rank's block, the rank symbolic, so one Bend claim
   covers every rank, and the stores of all ranks must write each element exactly once.
2. **The sharded program against the one-device reference** (`compose`): every output a
   rank holds is the reference's output (an output with a leading rank axis is compared
   with the reference's output on every rank, `stablehlo.widen`'s `__on_devices`), so a
   missing rank or a wrong pairing in the sharded program is refused here, by Bend.

Trusted, beyond what the single-GPU gate trusts: the directives (which rank each pointer
is on; that a replicated input holds the same values on every rank; that the host orders
the launches) and NVLink/PCIe peer loads returning what the peer's earlier launch stored
once the host synchronized. Nothing numeric is checked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lemma import clang, core, directives, prove
from lemma.core import Def, IVar, Program
from . import ints
from . import lower_ptx
from . import ptx
from . import run_parity as rp
from .parity_cases import ParityError
from . import vc

ARCH = "compute_90"           # H100 (sm_90): NVRTC emits PTX for it on a machine without a GPU


@dataclass
class Proof:
    claims: list = field(default_factory=list)       # per launch: Bend-derived store claims
    composition: list = field(default_factory=list)  # per output: Bend-derived (sharded = reference)
    checks: list = field(default_factory=list)       # the VC's integer checks, all passed (their names)

    @property
    def total(self):
        return sum(self.claims) + len(self.composition)


def compile_module(source, arch=ARCH, options=()):
    """NVRTC's PTX for `source`, and the PTX entries by source name."""
    decls = dict(rp.SIGNATURE.findall(clang.strip_comments(source)))
    text, symbols = rp.compile_ptx(source, decls, ["--std=c++14", f"--gpu-architecture={arch}", *options])
    return text, symbols, decls


def bind(source, kernels, symbols, decls, spec):
    """The launches, in order, each with its `vc.Devices`: every pointer parameter bound to
    a spec tensor, a sharded one's to a rank's block (the peer line's rank, else u0)."""
    found = directives.devices(source)
    if found is None:
        raise ParityError("no `// lemma: ranks N` line: not a module on several GPUs")
    n, sharded, peers = found
    flags = directives.flags(source)
    steps = directives.epoch_steps(source)
    known = {m.start() for r in (clang._LAUNCH, clang._SIZE, directives._RANKS, directives._SHARDED,
                                 directives._PEER, directives._FLAG, directives._EPOCH) for m in r.finditer(source)}
    for m in clang._DIRECTIVE.finditer(source):
        if m.start() not in known:
            raise ParityError(f"`{m[0].strip()}` is not a launch, size, ranks, sharded, peer, flag or epoch line "
                              "(a module on several GPUs has no scratch or update lines yet)")
    if clang._UPDATE.search(source):
        raise ParityError("in-place update lines are not read on several GPUs")
    names = {i.name for i in spec.inputs} | {d.name for d in spec.defs}
    for name in sorted(flags):
        if name in names:
            raise ParityError(f"flag buffer {name} is a spec tensor")
    epoch_of = {ep: name for name, (_, _, ep) in flags.items() if ep is not None}
    for name in sorted(sharded):
        if name not in names:
            raise ParityError(f"sharded {name} is not a spec tensor")
        shape = spec.shape_of(name)
        if not shape or shape[0] % n:
            raise ParityError(f"sharded {name} has shape {shape}: its leading axis does not split into {n} ranks")
    for d in spec.defs:
        # a rank's own definition: the rank is its leading axis, as the shard_map reader
        # writes it (u0 first, one block per rank)
        on_rank = bool(d.vars) and d.vars[0] == directives.DEVICE_VAR
        if on_rank != (d.name in sharded) or (on_rank and d.shape[0] != n):
            raise ParityError(f"definition {d.name}{list(d.vars)}: a definition is sharded exactly when its "
                              f"leading axis is the rank {directives.DEVICE_VAR} of extent {n}")
    sizes = {m[1]: spec.shape_of(m[2])[int(m[3])] for m in clang._SIZE.finditer(source)}
    launches = clang._LAUNCH.findall(source)
    if not launches:
        raise ParityError("a module on several GPUs states its launches with `// lemma: launch`")
    if len(launches) > rp.MAX_LAUNCHES:
        raise ParityError(f"{len(launches)} launches exceed the per-source budget of {rp.MAX_LAUNCHES}")
    entry_of = {name: entry for entry, name in symbols.items()}
    used, stepped = set(), set()
    out = []
    for name, grid, block in launches:
        grid, block = (clang.size_value(v, sizes, f"launch of {name}") for v in (grid, block))
        if name not in decls or name not in entry_of or entry_of[name] not in kernels:
            raise ParityError(f"no PTX entry for the launch of {name}")
        kernel = kernels[entry_of[name]]
        args, types, ranks = {}, {}, {}
        for (param, ty), decl in zip(kernel.params, decls[name].split(","), strict=True):
            m = re.search(r"(\w+)\s*$", decl)
            if not m:
                raise ParityError(f"cannot bind CUDA parameter {decl}")
            cname = m[1]
            elem = " ".join(re.sub(r"\b(?:const|__restrict__)\b|\*", "", decl[:m.start()]).split())
            if "*" not in decl:
                if cname in peers:
                    raise ParityError(f"peer line on {cname}, a parameter of {name} that is not a pointer")
                if cname in epoch_of:
                    # the epoch: one variable over every call (vc.Epoch), never a constant
                    if cname in sizes or elem not in ("unsigned", "unsigned int") or ty not in ("u32", "b32"):
                        raise ParityError(f"epoch {cname} of {epoch_of[cname]} is `{decl.strip()}`, not a by-value "
                                          "`unsigned` parameter")
                    # `// lemma: epoch e+C for KERNEL`: the host passes e + C to this kernel
                    step = steps[name][1] if steps.get(name, (None,))[0] == cname else 0
                    if step:
                        stepped.add(name)
                    args[param] = vc.Epoch(epoch_of[cname], step)
                    continue
                if cname in sizes and ty in ("s32", "u32", "b32"):
                    args[param] = sizes[cname]
                    continue
                raise ParityError(f"no concrete value for scalar {cname} ({ty})")
            if ty != "u64":
                raise ParityError(f"pointer {cname} has PTX type {ty}")
            buf, rank = peers.get(cname, (cname, IVar(directives.DEVICE_VAR)))
            used.add(cname)
            if buf in flags:
                # a flag buffer: split by rank (the peer line's, else its own), 32-bit
                # unsigned flags, no spec tensor (no element type of a tensor contract)
                if elem not in ("unsigned", "unsigned int") or decl.count("*") != 1:
                    raise ParityError(f"flag buffer {buf} is passed as `{decl.strip()}`, not `unsigned*`")
                ranks[param] = rank
                args[param] = buf
                continue
            if buf not in names:
                raise ParityError(f"buffer {buf} is neither a spec input nor a spec definition")
            if buf in sharded:
                ranks[param] = rank
            args[param] = buf
            if types.setdefault(buf, elem) != elem:
                raise ParityError(f"{buf} is passed as two element types")
        for flag, (_, _, ep) in flags.items():
            if flag in args.values() and ep is not None and not any(
                    isinstance(a, vc.Epoch) and a.flag == flag for a in args.values()):
                raise ParityError(f"{name} takes flag buffer {flag}, but not its epoch {ep}")
        out.append((rp.Launch(entry_of[name], grid, block, args, types), vc.Devices(n, ranks, dict(flags))))
    for kernel in sorted(set(steps) - stepped):
        raise ParityError(f"epoch line for {kernel}, which no launch takes with epoch parameter {steps[kernel][0]}")
    unused = sorted(set(peers) - used)
    if unused:
        raise ParityError(f"peer line on {', '.join(unused)}, which no launched kernel takes as a pointer")
    return n, out


def check_launches(kernels, spec, bound, timeout, checks=None):
    """Proof 1: the launches against the sharded program, by `vc` and Bend. The number of
    Bend-derived claims of each launch. `checks`, a list: the names of the VC's integer
    checks are appended to it (all passed)."""
    flagged = any(d.flags for _, d in bound)
    for kernel in kernels.values():
        for b in kernel.blocks.values():
            for ins in b.instrs:
                if flagged and ins.op not in rp.CONTROL:
                    lower_ptx.lower(ins)      # flag accesses and fences too: read by the VC (symbolic._Mem)
                else:
                    rp.lower(ins)
    launches = [l for l, _ in bound]
    types = rp.buffer_types(launches)
    for buf, ty in types.items():
        inp = spec.input(buf)
        index = inp is not None and inp.kind == "index"
        rp.symbolic.buffer_contract(buf, ty, index, inp.bound if index else None)
    reports = vc.verify_launches(spec, [(kernels[l.entry], (l.grid,), (l.block,), l.args) for l in launches],
                                 timeout=timeout, types=types, devices=[d for _, d in bound])
    counts = []
    for report in reports:
        if not report.result:
            raise ParityError("VC returned no store claims")
        for name, result, _, _ in report.result:
            if not result.ok:
                raise ParityError(f"{name}: {result.reason}")
            if not result.claim:
                raise ParityError(f"{name}: Bend returned no derived claim")
        for name, _, ok in report.int_checks:
            if not ok:
                raise ParityError(f"failed integer check: {name}")
            if checks is not None:
                checks.append(name)
        counts.append(len(report.result))
    return counts


def widen(reference: Program, spec: Program, n: int) -> Program:
    """The reference with each output that the sharded program holds on every rank (a
    leading rank axis the reference's output does not have) stated on every rank: its own
    equation with u0 in front, which it does not mention. The claim is then that every
    rank's value is the one-device value."""
    defs = [d for d in reference.defs if d.name not in spec.outputs]
    for name in spec.outputs:
        mine, own = spec.get(name), reference.get(name)
        shape = spec.shape_of(name)
        if own is None:
            raise ParityError(f"the reference does not define output {name}")
        if tuple(own.shape) == tuple(shape):
            defs.append(own)
            continue
        if mine is None or mine.vars[:1] != (directives.DEVICE_VAR,) or (n, *own.shape) != tuple(shape):
            raise ParityError(f"output {name} has shape {shape}, the reference's {own.shape}: neither the same "
                              f"nor the same on every one of {n} ranks")
        if directives.DEVICE_VAR in own.vars or directives.DEVICE_VAR in _bound(own.body):
            raise ParityError(f"the reference's {name} uses the name of the device variable")
        defs.append(Def(name, (directives.DEVICE_VAR, *own.vars), tuple(shape), own.body))
    return Program(list(reference.inputs), defs, list(spec.outputs))


def _bound(e) -> set:
    found = set()

    def walk(x):
        if isinstance(x, core.Reduction):
            found.add(x.var)
        for child in (getattr(x, "a", None), getattr(x, "b", None), getattr(x, "body", None),
                      getattr(x, "init", None)):
            if isinstance(child, core.Expr):
                walk(child)
    walk(e)
    return found


def compose(spec: Program, reference: Program, n: int, timeout):
    """Proof 2: the sharded program against the one-device reference, by Bend: the names
    of the outputs it derived."""
    if {i.name: i for i in spec.inputs} != {i.name: i for i in reference.inputs}:
        raise ParityError("the sharded program and the reference read different inputs")
    wide = widen(reference, spec, n)
    result = prove.check(wide, spec, timeout=timeout)
    if not result.ok:
        raise ParityError(f"sharded program against the reference: {result.reason}")
    if not result.claim:
        raise ParityError("sharded program against the reference: Bend returned no derived claim")
    return list(spec.outputs)


def canonical_program(p: Program) -> Program:
    """The program with every index in `ints`' normal form (`ints.canonical`), the form the
    VC writes its PTX side in: Bend's prover does not reorder an index sum, so the spec
    side must already be in that order. Both Bend proofs use this program, so the chain
    PTX = canonical program = reference has no step outside Bend."""
    defs = []
    for d in p.defs:
        R = ints.Ranges({v: (0, n - 1) for v, n in zip(d.vars, d.shape)})
        defs.append(Def(d.name, d.vars, d.shape, ints.canonical(d.body, R)))
    return Program(list(p.inputs), defs, list(p.outputs))


def prove_module(source, spec, reference, *, timeout=120, arch=ARCH, text=None):
    """Both proofs of a module on several GPUs; ParityError (or a VC refusal) if either
    fails. `text` replaces NVRTC's PTX (tests of a hand-edited module)."""
    if os.environ.get("LEMMA_STRICT") != "1":
        raise ParityError("multi-GPU proofs run under LEMMA_STRICT=1 only")
    if text is None:
        text, symbols, decls = compile_module(source, arch)
    else:
        decls = dict(rp.SIGNATURE.findall(clang.strip_comments(source)))
        symbols = {e: e for e in decls}
    spec = canonical_program(spec)
    kernels = ptx.read_module(text)
    n, bound = bind(source, kernels, symbols, decls, spec)
    proof = Proof()
    # the PTX gate's proof search (`prover_patch`, untrusted: Bend checks what it finds),
    # in place whatever ran before in this process (`ptx_admit._unpatch` takes it out)
    from lemma import ptx_admit
    from . import infer_loops  # noqa: F401  (installs prover_patch when first imported)
    with ptx_admit._patched():
        proof.claims = check_launches(kernels, spec, bound, timeout, proof.checks)
        proof.composition = compose(spec, reference, n, timeout)
    return proof


REFUSALS = (ParityError, ints.Unknown, lower_ptx.Refused, ptx.Unreadable, prove.Unsupported, directives.Reject)
