"""Scacchi's binned backup kernel (scacchi/native_binned/backup.cu + backup_lane.cuh) in PTX.

  run_backup.py --inventory      opcode / CFG / collective inventory of the three entries,
                                 and what parses, lowers and executes in each domain
  run_backup.py                  the float-comparison kernels (k/select.cu) through vc.verify,
                                 then the stage-2 fragment of backup_kernel<9> through Bend
  run_backup.py --nv 100 --A 128 the fragment at another number of legal actions

Positive results print PROVED; a run exits 1 if any positive case is refused.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import sys
import time

os.environ["LEMMA_LLM"] = "0"

import ptx
import sem
import symbolic
import vc
import prover_patch  # noqa: F401  (untrusted proof-writer patch the other drivers use)
from ints import Unknown, const
from lemma.core import Def, IConst, Input, Program, Read
from symbolic import F, I
from uop import Op, Refused
import backup_cases as bc
import fragment

SELECT_PTX = "k/select.ptx"


def read(path):
    with open(path) as f:
        return f.read()


# --- inventory ---------------------------------------------------------------------------

def _back_edges(kernel):
    """Retreating edges of a depth-first walk from the entry: one per loop head reached."""
    seen, on_stack, back = set(), set(), []

    def go(label):
        seen.add(label)
        on_stack.add(label)
        for s in kernel.blocks[label].succ:
            if s in on_stack:
                back.append((label, s))
            elif s not in seen:
                go(s)
        on_stack.discard(label)

    sys.setrecursionlimit(10_000)
    go(kernel.entry)
    return back


def inventory(kernel):
    ops = collections.Counter(".".join(i.op) for b in kernel.blocks.values() for i in b.instrs)
    lowered = collections.Counter()
    kinds = collections.Counter()
    refused = collections.Counter()
    for b in kernel.blocks.values():
        for ins in b.instrs:
            if ins.op[0] in ("bra", "ret", "exit"):
                continue
            try:
                stmt = sem.lower(ins)
                lowered[".".join(ins.op)] += 1
                kinds[stmt.value.op.value] += 1
            except Refused as exc:
                refused[f"{'.'.join(ins.op)}: {exc}"] += 1
    return {
        "instructions": sum(ops.values()),
        "forms": len(ops),
        "blocks": len(kernel.blocks),
        "edges": sum(len(b.succ) for b in kernel.blocks.values()),
        "conditional branches": sum(1 for b in kernel.blocks.values() for i in b.instrs if i.op[0] == "bra" and i.guard),
        "back edges": len(_back_edges(kernel)),
        "ops": ops,
        "lowered": sum(lowered.values()),
        "refused": refused,
        "micro-ops": kinds,
        "aggregates": kernel.aggregates,
        "extern shared": kernel.extern_shared,
        "maxntid": kernel.maxntid,
    }


GROUPS = {
    "warp collectives": ("shfl.", "vote.", "bar.warp.sync"),
    "float comparisons": ("setp.lt.f", "setp.le.f", "setp.gt.f", "setp.ge.f", "setp.eq.f", "setp.ne.f",
                          "setp.leu.f", "setp.ltu.f", "setp.gtu.f", "setp.geu.f", "setp.equ.f", "setp.neu.f"),
    "selections": ("selp.",),
    "float math": ("div.rn.f", "rcp.", "sqrt.", "ex2.", "lg2.", "max.f", "min.f", "fma.", "mul.f", "add.f", "sub.f"),
    "float <-> integer": ("cvt.rn.f32.u32", "cvt.rn.f32.s32", "cvt.rzi.", "cvt.f64.f32", "cvt.rn.f32.f64"),
    "memory": ("ld.", "st."),
    "atomics": ("atom.", "red."),
}


def print_inventory():
    kernels = ptx.read_module(read(bc.BACKUP_PTX))
    names = list(kernels)
    reports = [inventory(kernels[n]) for n in names]
    short = [re.search(r"backup_kernelILi(\d+)E", n)[1] for n in names]
    print(f"{bc.BACKUP_PTX}: {len(names)} entries: " + ", ".join(f"backup_kernel<{s}>" for s in short))
    for key in ("instructions", "forms", "blocks", "edges", "conditional branches", "back edges", "lowered"):
        print(f"  {key:22s}" + "".join(f"{r[key]:>8}" for r in reports))
    print("  aggregate parameters  ", sorted(v for v, _ in reports[0]["aggregates"].values()), "bytes;",
          "extern shared aligned", list(reports[0]["extern shared"].values()), "; .maxntid", reports[0]["maxntid"])
    every = sorted(set().union(*(r["ops"] for r in reports)))
    print("\n  opcode" + " " * 26 + "".join(f"{'K=' + s:>8}" for s in short))
    for op in every:
        print(f"  {op:32s}" + "".join(f"{r['ops'].get(op, 0):>8}" for r in reports))
    print()
    for group, prefixes in GROUPS.items():
        counts = [sum(n for op, n in r["ops"].items() if op.startswith(prefixes)) for r in reports]
        print(f"  {group:22s}" + "".join(f"{c:>8}" for c in counts))
    for name, r in zip(short, reports):
        if r["refused"]:
            print(f"  REFUSED at lowering in {name}: {dict(r['refused'])}")
    print("  every instruction of every entry lowers" if not any(r["refused"] for r in reports) else "")
    print("  micro-ops (K=9):", dict(reports[0]["micro-ops"]))
    return reports


# --- float-comparison kernels ------------------------------------------------------------

SELECT_CASES = [
    ("select_gt", "x > y ? a : b", bc.select_spec, {}, True),
    ("fire", "(s - 1 > 0) ? 1 : 0", bc.fire_spec, {}, True),
    ("normalise", "t > 0 ? sqrt(w) / max(t, FLT_MIN) : u  (a diamond)", bc.normalise_spec, {}, True),
    ("select_lt", "x < y ? a : b", bc.relation_spec, {"rel": "lt"}, True),
    ("select_eq", "x == y ? a : b", bc.relation_spec, {"rel": "eq"}, True),
    # right specs that Lemma's proof writer cannot show equal: it does not derive b = 1 - (1 - b)
    # (BACKUP_REPORT.md, false negative 4). Expected refused until the prover improves.
    ("select_ge", "x >= y ? a : b  (prover false negative)", bc.relation_spec, {"rel": "ge"}, False),
    ("select_ne", "x != y ? a : b  (prover false negative)", bc.relation_spec, {"rel": "ne"}, False),
    ("select_gt", "WRONG spec: arms swapped", bc.select_spec, {"flip": True}, False),
    ("select_gt", "WRONG spec: >= for >", bc.select_spec, {"ge": True}, False),
    ("fire", "WRONG spec: threshold 0.5", bc.fire_spec, {"threshold": 0.5}, False),
    ("normalise", "WRONG spec: arms swapped", bc.normalise_spec, {"swap": True}, False),
    ("normalise", "WRONG spec: max(t, 0)", bc.normalise_spec, {"tiny": 0.0}, False),
]


def verify_select(kernel, spec):
    """PROVED, or the refusal: vc.verify over 2 blocks of 4 threads, one Bend claim per store."""
    try:
        rep = vc.verify(kernel, spec, grid=(2,), block=(4,), names=bc.names(kernel), loops=[])
    except (Unknown, Refused) as exc:
        return False, f"refused: {exc}"
    bad = [n for n, r, a, b in rep.result if not (r.ok and r.claim)]
    return (not bad), ("PROVED" if not bad else f"refused: Bend did not derive {bad}")


def run_select(text=None):
    kernels = ptx.read_module(text or read(SELECT_PTX))
    ok = True
    for name, what, make, kw, want in SELECT_CASES:
        t0 = time.time()
        proved, verdict = verify_select(kernels[name], make(**kw))
        ok &= proved == want
        print(f"  {'ok ' if proved == want else 'BAD'} {name:10s} {what:52s} {verdict[:90]}  [{time.time() - t0:.1f}s]")
    return ok


# --- the backup kernel's stage-2 fragment ------------------------------------------------

STOP = Op.WARP_SYNC


def stage2_lanes(kernel, nv, A, vlist):
    """Every lane of one warp through the stage-2 normalisation of compute_policy_lane:
    from the `max.f64` after the f64 warp reduction to the next `bar.warp.sync`.

    Hypotheses (the PTX before the fragment computes them; not checked here):
      %rd10   the warp's total tot (a real input)   %r12    the lane, 0..31
      %r2285  nv, the number of legal actions        %r16, %r17, %r32  &S.w, &S.wv, &S.vlist
      S.wv[v] = wv[v] (a real input) for v < nv, S.vlist[v] = vlist[v], S.w[a] = 0 for a < A.
    %p84 (lane >= nv) is computed by the start block's own first instruction."""
    o = bc.offsets(A, 9)
    addr = {n: 4 * o[n] for n in ("w", "wv", "vlist")}      # warp 0: its region starts at byte 0
    start = fragment.locate(kernel, "max.f64")
    first = kernel.blocks[start[0]].instrs[0]
    if first.op != ("setp", "ge", "u32") or first.args != ("%p84", "%r12", "%r2285"):
        raise Unknown(f"the start block does not open with lane >= nv: {first}")
    lanes = []
    for lane in range(32):
        cells = {}
        for v in range(nv):
            cells[addr["wv"] + 4 * v] = F(Read("wv", (IConst(v),)))
            cells[addr["vlist"] + 4 * v] = I(const(vlist[v]), 32)
        for a in range(A):
            cells[addr["w"] + 4 * a] = F(bc.Const(0.0))
        mem = fragment.SharedMap(cells)
        regs = {"%rd10": F(Read("tot", (IConst(0),))), "%r12": I(const(lane), 32), "%r2285": I(const(nv), 32),
                "%r16": I(const(addr["w"]), 32), "%r17": I(const(addr["wv"]), 32),
                "%r32": I(const(addr["vlist"]), 32)}
        sem.step(first, regs, mem.dom, mem)
        fragment.run(kernel, start, regs, mem, lambda ins: sem.lower(ins).value.op == STOP
                     if ins.op[0] not in ("bra", "ret", "exit") else False)
        lanes.append(mem)
    return lanes, addr


def stage2_claims(lanes, addr, nv, vlist, values):
    """The lanes' stores against the spec values: one writer per address, no lane reads what
    another writes (so the lanes may run one after another), exactly the addresses
    S.wv[v] and S.w[vlist[v]] for v < nv written, each with the value of v."""
    writer, readers = {}, collections.defaultdict(set)
    for lane, mem in enumerate(lanes):
        for a in mem.loads:
            readers[a].add(lane)
        for a, value in mem.stores:
            if a in writer and writer[a][0] != lane:
                raise Unknown(f"shared byte {a} is stored by lanes {writer[a][0]} and {lane}")
            writer[a] = (lane, value)          # the lane's last store to a
    for a, (lane, _) in writer.items():
        if readers[a] - {lane}:
            raise Unknown(f"shared byte {a} is stored by lane {lane} and read by lanes {sorted(readers[a] - {lane})}")
    want = {}
    for v in range(nv):
        want[addr["wv"] + 4 * v] = (f"wv_{v}", values[v])
        want[addr["w"] + 4 * vlist[v]] = (f"w_{vlist[v]}", values[v])
    if set(writer) != set(want):
        raise Unknown(f"the lanes store {sorted(set(writer) ^ set(want))[:6]} ... beyond or short of the spec's elements")
    return [(name, (), (), writer[a][1].e, wanted) for a, (name, wanted) in sorted(want.items())]


def run_stage2(nv=5, A=5, vlist=None, values=None, text=None, timeout=600):
    """(proved, message): the fragment's stores, derived by Bend from the spec values."""
    vlist = vlist if vlist is not None else list(range(nv))
    values = values if values is not None else bc.normalise_values(nv)
    kernel = bc.entry(ptx.read_module(text or read(bc.BACKUP_PTX)))
    try:
        lanes, addr = stage2_lanes(kernel, nv, A, vlist)
        vcs = stage2_claims(lanes, addr, nv, vlist, values)
    except (Unknown, Refused) as exc:
        return False, f"refused: {exc}"
    spec = Program([Input("wv", (nv,)), Input("tot", (1,))], [], [])
    # One Bend claim per distinct (stored value, spec value): S.wv[v] and S.w[vlist[v]] hold
    # the very same expression, so one derivation serves both. As in vc.verify, each claim
    # is its own program (several equal bodies in one program trip Lemma's proof writer).
    distinct = {}
    for name, vars_, shape, got, want in vcs:
        distinct.setdefault((got, want), (name, vars_, shape, got, want))
    for claim in distinct.values():
        result, _, _ = vc._flat(spec, [claim], timeout)
        if not (result.ok and result.claim):
            return False, f"refused: Bend did not derive {claim[0]} ({result.reason[:80]})"
    return True, (f"PROVED: Bend derived {len(distinct)} distinct claims for the {len(vcs)} stores "
                  f"(S.wv and S.w at nv = {nv}, A = {A})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--nv", type=int, default=5)
    ap.add_argument("--A", type=int, default=None)
    args = ap.parse_args()
    if args.inventory:
        print_inventory()
        return 0
    t0 = time.time()
    print("float comparisons and selections (k/select.cu, 2 blocks x 4 threads):")
    ok = run_select()
    A = args.A or args.nv
    # legal actions: every action but those a % 5 == 4 when A > nv, in increasing order
    vlist = list(range(A)) if A == args.nv else [a for a in range(A) if a % 5 != 4][:args.nv]
    if len(vlist) != args.nv:
        raise SystemExit(f"cannot pick {args.nv} legal actions of {A}")
    print(f"backup_kernel<9> stage-2 fragment, 32 lanes, nv = {args.nv}, A = {A}:")
    t1 = time.time()
    proved, msg = run_stage2(args.nv, A, vlist)
    print(f"  {'ok ' if proved else 'BAD'} {msg}  [{time.time() - t1:.1f}s]")
    ok &= proved
    for what, kw in (("WRONG spec: arms swapped", {"values": bc.normalise_values(args.nv, swap=True)}),
                     ("WRONG spec: max(tot, 0)", {"values": bc.normalise_values(args.nv, tiny=0.0)})):
        t1 = time.time()
        proved, msg = run_stage2(args.nv, A, vlist, **kw)
        ok &= not proved
        print(f"  {'ok ' if not proved else 'BAD'} {what:28s} {msg[:90]}  [{time.time() - t1:.1f}s]")
    print(f"{time.time() - t0:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
