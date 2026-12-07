"""Floyd-style verification conditions for a PTX graph against a Lemma spec.

The proposer (an LLM, here a person) gives, at each loop head, the value of every
register the loop changes on entry to iteration m, and the number of iterations T.
The verifier then checks, path by path between cutpoints:

  entry   the registers on reaching the head are the invariant at m = 0
  step    after iteration m the loop goes round again exactly when m + 1 < T, and the
          registers are then the invariant at m + 1
  stores  every value stored is the spec's value at the element stored, and the
          stores of all threads and iterations write each output element exactly once
  exit    what runs after the loop, from the invariant at m = T - 1

The symbolic integer domain checks path ranges and joins each bitproof rewrite to the
polynomial consumed by the VC. Bend checks the bit laws and derives each float claim.
The finite-launch stem route additionally checks the observed word results in Bend.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from lemma import core, prove
from lemma.core import Def, IBin, IConst, IVar, Input, Program
import bitproof
import ints
import literal
from ints import Poly, Ranges, Unknown, const, var
import symbolic
from symbolic import F, I, P


@dataclass
class Loop:
    head: str
    var: str
    trips: int
    ints: dict          # register -> Poly over the iteration variable and thread variables
    floats: dict        # register -> core.Expr over the same
    post: str | None = None       # the block the loop leaves to, read from the invariant at m = T
    shared: dict = field(default_factory=dict)   # phase -> shared array -> (element IExpr -> Expr)


@dataclass
class Report:
    bit_laws: list = field(default_factory=list)
    int_checks: list = field(default_factory=list)
    float_vcs: list = field(default_factory=list)     # (name, vars, shape, from the PTX, wanted)
    stores: list = field(default_factory=list)        # (buffer, Poly element, var ranges, site)
    result: object = None


def verify_one_barrier(kernel, *, grid_x, block_x, make_mem):
    """Finite 1-D launch. All lanes must meet at one common bar.sync 0 per CTA.

    The memory contract supplies symbolic inputs, checks accesses/stores, and
    establishes its shared invariant in seal(). Resume the same lane states.
    """
    from bounded import Graph
    from sem import Refused

    kernel.check_block((block_x,))
    if min(grid_x, block_x) < 1:
        raise Refused("empty launch")
    graph = Graph(kernel)
    for bx in range(grid_x):
        mem = make_mem()
        mem.ids = {f"%{reg}.{axis}": value for axis in "yz"
                   for reg, value in (("tid", 0), ("ctaid", 0), ("ntid", 1), ("nctaid", 1))}
        mem.ids.update({"%ctaid.x": bx, "%ntid.x": block_x, "%nctaid.x": grid_x})
        lanes = [graph.lane(mem.dom, mem) for _ in range(block_x)]
        barriers = []
        for tx, lane in enumerate(lanes):
            mem.ids["%tid.x"] = tx
            barriers.append(next(lane, None))
        if None in barriers or len(set(barriers)) != 1:
            raise Refused("CTA lanes did not reach the same barrier")
        # Number sites from the actual CFG. This certificate binds each lane to
        # its common barrier, independent of how blocks happen to be named.
        labels = list(kernel.blocks)
        mem.dom.proofs.sequence([labels.index(label) for label, _ in barriers],
                                [labels.index(barriers[0][0])] * block_x)
        mem.dom.proofs.sequence([pc for _, pc in barriers], [barriers[0][1]] * block_x)
        mem.seal()
        for tx, lane in enumerate(lanes):
            mem.ids["%tid.x"] = tx
            if next(lane, None) is not None:
                raise Refused("unexpected second barrier")
    return graph.checked


def _sub_poly(p: Poly, m: dict, R) -> Poly:
    out = const(0)
    for mono, c in p.terms:
        t = const(c)
        for a in mono:
            if a.kind == "var":
                t = t * (m[a.name] if a.name in m else var(a.name))
            elif a.kind == "div":
                t = t * ints.div(_sub_poly(a.arg, m, R), a.c, R)
            else:
                t = t * ints.mod(_sub_poly(a.arg, m, R), a.c, R)
        out = out + t
    return out


MAX_THREADS = 1 << 24
MAX_BOXES = 64


def _scalar(p, ty, value):
    """A by-value integer parameter: its type holds the value, and it is a natural number
    (the integer certificates are over the naturals)."""
    if ty not in ("s32", "u32", "b32", "s64", "u64", "b64"):
        raise Unknown(f"by-value parameter {p} of type {ty}")
    w = int(ty[1:])
    hi = (1 << (w - 1)) - 1 if ty.startswith("s") else (1 << w) - 1
    if not 0 <= value <= hi:
        raise Unknown(f"by-value parameter {p} = {value} outside [0, {hi}] for {ty}")
    return value, w


def _thread_grid(thread_vars):
    n = int(np.prod([k for _, k in thread_vars])) if thread_vars else 1
    if n > MAX_THREADS:
        raise Unknown(f"{n} threads: too many to enumerate a thread-dependent condition")
    axes = np.meshgrid(*[np.arange(k, dtype=np.int64) for _, k in thread_vars], indexing="ij")
    return {v: a for (v, _), a in zip(thread_vars, axes)}


def _eval_poly(p: Poly, env: dict, shape=()):
    """The polynomial's exact value at every point of `env` (numpy int64; floor division
    and remainder, which the atoms denote for the non-negative values they are made of)."""
    def big(x):                                   # exact Python integer bound of |x|
        return int(np.abs(x).max(initial=0))

    out = np.zeros(shape, np.int64)
    for mono, c in p.terms:
        t = np.full(shape, c, np.int64)
        for a in mono:
            if a.kind == "var":
                if a.name not in env:
                    raise Unknown(f"{p} depends on {a.name}, which is not a thread or loop variable here")
                x = env[a.name]
            else:
                x = _eval_poly(a.arg, env, shape)
                if (x < 0).any():
                    raise Unknown(f"{a} of a negative value")
                x = x // a.c if a.kind == "div" else x % a.c
            if big(t) * big(x) >= 1 << 62:          # no int64 product may wrap
                raise Unknown(f"{p} is too large to enumerate")
            t = t * x
        if big(out) + big(t) >= 1 << 62:
            raise Unknown(f"{p} is too large to enumerate")
        out = out + t
    return out


def _taken(conds, env, shape):
    """Which threads of the launch satisfy every condition of a path."""
    mask = np.ones(shape, bool)
    for p, taken in conds:
        if not isinstance(p, P) or not all(isinstance(x, I) for x in (p.a, p.b)):
            raise Unknown(f"condition {p} is not a comparison of exact integers")
        a, b = _eval_poly(p.a.p, env, shape), _eval_poly(p.b.p, env, shape)
        r = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[p.cmp]
        mask &= (r != p.neg) == taken
    return mask


def _in_bounds_where(buf, e, size, env, mask, shape):
    vals = _eval_poly(e, env, shape)[mask]
    if vals.size and (vals.min() < 0 or vals.max() >= size):
        raise Unknown(f"{buf}: element {e} is outside [0, {size}) for threads that take this path "
                      f"(values [{vals.min()}, {vals.max()}])")


def _boxes(mask):
    """Disjoint boxes, as (lo, hi) per axis, whose union is exactly the true cells."""
    if mask.ndim == 0:
        return [()] if mask else []
    out, i = [], 0
    while i < mask.shape[0]:
        j = i
        while j + 1 < mask.shape[0] and np.array_equal(mask[j + 1], mask[i]):
            j += 1
        out.extend(((i, j),) + sub for sub in _boxes(mask[i]))
        i = j + 1
    return out


def _boxes_of(mask, thread_vars):
    """Each box as (variables, extents, substitution): a variable fixed in the box becomes
    its number, a variable over lo..hi becomes v + lo with v in 0..hi - lo."""
    boxes = _boxes(mask)
    if len(boxes) > MAX_BOXES:
        raise Unknown(f"the threads that take a path form {len(boxes)} boxes (more than {MAX_BOXES})")
    out = []
    for box in boxes:
        vars_, shape_, sub = [], [], {}
        for (v, _), (lo, hi) in zip(thread_vars, box):
            if lo == hi:
                sub[v] = const(lo)
                continue
            vars_.append(v)
            shape_.append(hi - lo + 1)
            if lo:
                sub[v] = var(v) + const(lo)
        out.append((tuple(vars_), tuple(shape_), sub))
    return out


def _holds(p: P, R: Ranges, env: dict):
    """Evaluate a comparison at concrete values of its variables."""
    if not isinstance(p, P) or not all(isinstance(x, I) for x in (p.a, p.b)):
        raise Unknown(f"condition {p} is not a comparison of exact integers")

    def ev(x):
        q = _sub_poly(x.p, {k: const(v) for k, v in env.items()}, R)
        if q.const() is None:
            raise Unknown(f"condition {x.p} depends on more than {sorted(env)}")
        return q.const()
    a, b = ev(p.a), ev(p.b)
    r = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[p.cmp]
    return r != p.neg


def _fresh(e, counter):
    """`e` with every reduction variable renamed to a fresh name (`_r0`, `_r1`, ...), so a
    substitution into it cannot capture."""
    if isinstance(e, (core.Const, core.Read, core.Rand, core.Prev)):
        return e
    if isinstance(e, (core.Add, core.Mul)):
        return type(e)(_fresh(e.a, counter), _fresh(e.b, counter))
    if isinstance(e, core.Neg):
        return core.Neg(_fresh(e.a, counter))
    if isinstance(e, core.Fn):
        return core.Fn(e.name, _fresh(e.a, counter))
    if isinstance(e, core.Select):
        return core.Select(e.i, e.j, _fresh(e.a, counter), _fresh(e.b, counter))
    if isinstance(e, core.Reduction):
        name = f"_r{next(counter)}"
        body = core.subst(e.body, {e.var: IVar(name)})
        return type(e)(name, e.size, _fresh(body, counter), _fresh(e.init, counter))
    raise Unknown(f"cannot inline {type(e).__name__}")


def inline(spec: Program, e, held, counter=None, depth=0):
    """`e` with every read of a spec definition not in `held` replaced by that definition's
    body at the indices read: an expression over the spec's inputs and `held` only."""
    import itertools
    counter = counter if counter is not None else itertools.count()
    if depth > 256:
        raise Unknown("definitions nest too deeply to inline")

    def read(r):
        d = spec.get(r.tensor)
        if r.tensor in held or d is None:
            return r
        if isinstance(d.body, core.Scan):
            # not inlined: the read stays, and a claim that needs it is refused by the gate
            # (the tensor is not defined there), after the VC reports any earlier blocker
            return r
        body = core.subst(_fresh(d.body, counter), dict(zip(d.vars, r.idx)))
        return inline(spec, body, held, counter, depth + 1)

    return core.map_reads(e, read, lambda x: x)


def stage_spec(spec: Program, outs, held) -> Program:
    """The claim of one launch in an ordered sequence: each buffer it writes (`outs`, spec
    definitions) as a function of the spec's inputs and the tensors earlier launches proved
    and wrote (`held`), which it reads as inputs."""
    inputs = list(spec.inputs)
    names = {i.name for i in inputs}
    for name in held:
        if name not in names:
            d = spec.get(name)
            if d is None:
                raise Unknown(f"{name} is neither a spec input nor a spec definition")
            inputs.append(Input(name, d.shape))
    defs = []
    for out in outs:
        d = spec.get(out)
        if d is None:
            raise Unknown(f"intermediate buffer {out} has no definition in the spec")
        body = d.body if isinstance(d.body, core.Scan) else inline(spec, d.body, set(held))
        defs.append(Def(out, d.vars, d.shape, body))
    return Program(inputs, defs, list(outs))


def verify_launches(spec: Program, launches, *, timeout=600):
    """An ordered sequence of launches, each `(kernel, grid, block, names)`, against one
    spec. Launch k is verified against `stage_spec`: it may read the spec's inputs and the
    buffers launches before it wrote (each proved to hold its spec definition in full),
    and must write each other buffer it is passed, exactly once per element. A buffer is
    written by one launch only; every spec output must be written. By composition the
    outputs then hold the spec's values."""
    held = [i.name for i in spec.inputs]
    reports = []
    for kernel, grid, block, names in launches:
        bufs = list(dict.fromkeys(b for b in names.values() if isinstance(b, str)))
        outs = [b for b in bufs if b not in held]
        if not outs:
            raise Unknown(f"launch of {kernel.name} writes no buffer")
        try:
            stage = stage_spec(spec, outs, [h for h in held if h in bufs])
            reports.append(verify(kernel, stage, grid=grid, block=block, names=names, loops=[], timeout=timeout))
        except Unknown as exc:
            if len(launches) == 1:
                raise
            raise Unknown(f"launch {len(reports) + 1} of {len(launches)} ({kernel.name}): {exc}") from exc
        held.extend(outs)
    missing = [o for o in spec.outputs if o not in held]
    if missing:
        raise Unknown(f"no launch writes {', '.join(missing)}")
    return reports


def verify(kernel, spec: Program, *, grid, block, names: dict, loops: list[Loop], timeout=600):
    if kernel.aggregates or kernel.extern_shared:
        raise Unknown("aggregate parameters and dynamic shared memory require a bounded launch ABI")
    kernel.check_block(block)
    rep = Report()
    thread_vars, ranges, ids = [], {}, {}
    for axis, n in zip("xyz", grid):
        ids[f"%nctaid.{axis}"] = I(const(n), 32)
        if n > 1:
            ranges[f"b{axis}"] = (0, n - 1); thread_vars.append((f"b{axis}", n))
            ids[f"%ctaid.{axis}"] = I(var(f"b{axis}"), 32)
        else:
            ids[f"%ctaid.{axis}"] = I(const(0), 32)
    for axis, n in zip("xyz", block):
        ids[f"%ntid.{axis}"] = I(const(n), 32)
        if n > 1:
            ranges[f"t{axis}"] = (0, n - 1); thread_vars.append((f"t{axis}", n))
            ids[f"%tid.{axis}"] = I(var(f"t{axis}"), 32)
        else:
            ids[f"%tid.{axis}"] = I(const(0), 32)
    for axis in "xyz":
        ids.setdefault(f"%ctaid.{axis}", I(const(0), 32)); ids.setdefault(f"%tid.{axis}", I(const(0), 32))
        ids.setdefault(f"%ntid.{axis}", I(const(1), 32)); ids.setdefault(f"%nctaid.{axis}", I(const(1), 32))
    params, shapes, scalars = {}, {}, {}
    for p, ty in kernel.params:
        buf = names[p]
        if isinstance(buf, bool):
            raise Unknown(f"parameter {p} bound to {buf}")
        if isinstance(buf, int):
            # A by-value size: this launch's number, exactly as grid and block are.
            scalars[p] = _scalar(p, ty, buf)
            continue
        if ty not in ("u64", "b64", "s64") or p in kernel.aggregates:
            raise Unknown(f"buffer {buf} bound to parameter {p} of type {ty}")
        ranges["@" + buf] = (1 << 32, 1 << 44)
        params[p] = I(var("@" + buf), 64)
        shapes[buf] = spec.shape_of(buf)
    for s, nbytes in kernel.shared.items():
        ranges["&" + s] = (0, 1 << 16)
        shapes[s] = (nbytes // 4,)
    for lp in loops:
        ranges[lp.var] = (0, lp.trips - 1)
    R = Ranges(ranges)
    dom = literal.LitTerms(R)
    for p, (value, w) in scalars.items():
        params[p] = dom.iconst(value, w)          # with its certificate tree
    heads = {lp.head: lp for lp in loops}
    outputs = set(spec.outputs)

    def mem():
        m = symbolic._Mem(kernel, ids, params, shapes, R, dom)
        m.written = tuple(names[p] for p, _ in kernel.params if names[p] in outputs)
        return m

    tv = tuple(v for v, _ in thread_vars)
    tshape = tuple(n for _, n in thread_vars)
    sites = []                         # (buffer, element Poly, vars, shapes, value, site id)

    shared_sites = []                  # (phase, array, element, vars, shape, value, invariant)
    block_vars = tuple(v for v in tv if v.startswith("t"))

    def store_events(path, vars_, shape_, sub=None, lp=None):
        for k, (space, buf, e, val) in enumerate(path.stores):
            if space == "bar":
                continue
            if space.startswith("shared@"):
                phase = int(space.split("@")[1])
                inv = (lp.shared.get(phase + 1, {}) if lp else {}).get(buf)
                if inv is None or sub:
                    raise Unknown(f"a store to {buf} in phase {phase}: no invariant for what the next phase reads")
                shared_sites.append((phase, buf, e, vars_, shape_, val, inv))
                continue
            if sub:
                e = _sub_poly(e, sub, R)
                val = F(ints.canonical(core.subst(val.e, {kk: ints.to_iexpr(v) for kk, v in sub.items()}), R))
            sites.append((buf, e, vars_, shape_, val, f"{path.start}->{path.end}#{k}"))

    # entry ------------------------------------------------------------------------------
    # The threads that take each path are computed exactly, over the whole launch. A path
    # no thread takes is dropped; a path some threads take is split into boxes of threads
    # whose union is exactly those threads, and its accesses and stores range over them.
    grid_env = None                    # every thread's indices, built for the first condition
    pre = None
    for path in symbolic.explore(kernel, kernel.entry, {}, set(heads), mem):
        mask = None                     # None: every thread takes the path
        if path.conds:
            grid_env = grid_env if grid_env is not None else _thread_grid(thread_vars)
            mask = _taken(path.conds, grid_env, tshape)
            if not mask.any():
                continue
            if mask.all():
                mask = None
        if mask is None:
            for buf, e, size in path.bounds:
                symbolic.in_bounds(R, buf, e, size)
        else:
            if path.end != "ret":
                raise Unknown("a thread-dependent condition before a loop (not in this driver)")
            for buf, e, size in path.bounds:
                _in_bounds_where(buf, e, size, grid_env, mask, tshape)
            for vars_, shape_, sub in _boxes_of(mask, thread_vars):
                rep.int_checks.append((f"{path.start}->{path.end}: threads {dict(zip(vars_, shape_))} after {sub}",
                                       path.conds, True))
                store_events(path, vars_, shape_, sub=sub or None)
            continue
        if path.end == "ret":
            store_events(path, tv, tshape)
            continue
        lp = heads[path.end]
        at0 = {lp.var: const(0)}
        for r, want in lp.ints.items():
            got = path.regs[r].p
            ok = got == _sub_poly(want, at0, R)
            rep.int_checks.append((f"entry {r}", got, ok))
            if not ok:
                raise Unknown(f"entry: {r} is {got}, the invariant says {_sub_poly(want, at0, R)}")
        for r, want in lp.floats.items():
            rep.float_vcs.append((f"entry_{r[1:]}", tv, tshape, path.regs[r].e,
                                  ints.canonical(core.subst(want, {lp.var: IConst(0)}), R)))
        store_events(path, tv, tshape)
        pre = path.regs

    # loops ------------------------------------------------------------------------------
    def written_from(head):
        """Every register an instruction reachable from `head` writes."""
        seen, todo, out = set(), [head], set()
        while todo:
            b = todo.pop()
            if b in seen:
                continue
            seen.add(b)
            for ins in kernel.blocks[b].instrs:
                if ins.op[0] not in ("st", "bra", "bar", "ret") and ins.args and isinstance(ins.args[0], str):
                    out.add(ins.args[0])
            todo.extend(kernel.blocks[b].succ)
        return out

    lp_loads = {}
    for lp in loops:
        # a register the loop (or anything after it) may write holds only what the invariant says
        regs = {r: v for r, v in pre.items() if r not in written_from(lp.head)}
        for r, p in lp.ints.items():
            regs[r] = I(p, 64 if r.startswith("%rd") else 32)
        for r, e in lp.floats.items():
            regs[r] = F(ints.canonical(e, R))
        mv = (lp.var,) + tv
        go_round = [m for m in range(lp.trips) if m + 1 < lp.trips]
        cuts = set(heads) | ({lp.post} if lp.post else set())

        def lmem():
            m = mem()
            m.shared_inv = lp.shared
            return m

        body = symbolic.explore(kernel, lp.head, regs, cuts, lmem)
        around = [p for p in body if p.end == lp.head]
        # the way out computes the same registers (the test is the body's last instruction):
        # then the step condition holds for every m, the last included
        out_same = bool(lp.post) and len(around) == 1 and all(
            o.end == lp.post and all(o.regs[r] == around[0].regs[r] for r in list(lp.ints) + list(lp.floats))
            for o in body if o.end != lp.head)
        for path in body:
            taken_at = [m for m in range(lp.trips)
                        if all(_holds(p, R, {lp.var: m}) == t for p, t in path.conds)]
            if taken_at:                    # every access in bounds for the iterations that take this path
                Rp = Ranges({**R.r, lp.var: (min(taken_at), max(taken_at))})
                for buf, e, size in path.bounds:
                    symbolic.in_bounds(Rp, buf, e, size)
            if path.end == lp.head:
                ok = taken_at == go_round
                rep.int_checks.append((f"{lp.head}: goes round exactly when m + 1 < {lp.trips}", path.conds, ok))
                if not ok:
                    raise Unknown(f"the loop goes round at m in {taken_at[:5]}..., not exactly m + 1 < {lp.trips}")
                nxt = {lp.var: var(lp.var) + const(1)}
                for r, want in lp.ints.items():
                    got = path.regs[r].p
                    ok = got == _sub_poly(want, nxt, R)
                    rep.int_checks.append((f"step {r}", got, ok))
                    if not ok:
                        raise Unknown(f"step: {r} is {got}, the invariant says {_sub_poly(want, nxt, R)}")
                n_step = lp.trips if out_same else lp.trips - 1
                for r, want in lp.floats.items():
                    rep.float_vcs.append((f"step_{r[1:]}", mv, (n_step,) + tshape, path.regs[r].e,
                                          ints.canonical(core.subst(want, {lp.var: IBin("+", IVar(lp.var), IConst(1))}), R)))
                continue
            ok = taken_at == [lp.trips - 1]
            rep.int_checks.append((f"{lp.head}: leaves exactly at m = {lp.trips - 1}", path.conds, ok))
            if not ok:
                raise Unknown(f"the loop leaves at m in {taken_at[:5]}, not at {lp.trips - 1} only")
            if lp.post:
                if path.end != lp.post or not out_same:
                    raise Unknown("the way out does not compute what going round does")
            elif path.end != "ret":
                raise Unknown("one loop per kernel in this driver")
        # shared memory: in no phase does a thread load an array that a thread stores, the
        # phase the loop wraps around in (its last and its first) counted as one
        lp_loads[lp.head] = {(ph, buf) for p in body for ph, buf, kind in p.log if kind == "ld"}
        for p in around:
            nb = sum(1 for st in p.stores if st[0] == "bar")
            phases = {}
            for ph, buf, kind in p.log:
                key = 0 if ph == nb else ph
                phases.setdefault((key, buf), set()).add(kind)
            for (ph, buf), kinds in phases.items():
                ok = kinds != {"ld", "st"}
                rep.int_checks.append((f"phase {ph}: {buf} is loaded or stored, not both", kinds, ok))
                if not ok:
                    raise Unknown(f"{buf} is loaded and stored in one phase")
        # stores: those every path of an iteration makes run for every m; those only the path
        # that goes round makes, for m < T - 1; those only the way out makes, at m = T - 1
        lists = [p.stores for p in body]
        n = 0
        while all(len(l) > n for l in lists) and all(l[n] == lists[0][n] for l in lists):
            n += 1
        store_events(symbolic.Path(lp.head, lp.head, {}, [], lists[0][:n]), mv, (lp.trips,) + tshape, lp=lp)
        for p in body:
            if p.end == lp.head:
                store_events(symbolic.Path(lp.head, lp.head, {}, [], p.stores[n:]), mv, (lp.trips - 1,) + tshape, lp=lp)
            else:
                store_events(symbolic.Path(lp.head, "ret", {}, [], p.stores[n:]), tv, tshape,
                             sub={lp.var: const(lp.trips - 1)}, lp=lp)
        if lp.post:                   # after the loop: the registers are the invariant at m = T
            last = {lp.var: const(lp.trips)}
            after = {r: v for r, v in regs.items() if r not in lp.ints and r not in lp.floats}
            for r, p in lp.ints.items():
                after[r] = I(_sub_poly(p, last, R), 64 if r.startswith("%rd") else 32)
            for r, e in lp.floats.items():
                after[r] = F(ints.canonical(core.subst(e, {lp.var: IConst(lp.trips)}), R))
            for path in symbolic.explore(kernel, lp.post, after, set(heads), mem):
                if path.end != "ret" or path.conds:
                    raise Unknown("after the loop: straight to ret in this driver")
                for buf, e, size in path.bounds:
                    symbolic.in_bounds(R, buf, e, size)
                store_events(path, tv, tshape)

    # shared memory: each phase's stores give the next phase's invariant, every element once
    groups = {}
    for phase, buf, e, vars_, shape_, val, inv in shared_sites:
        want = ints.canonical(inv(ints.to_iexpr(e)), R)
        rep.float_vcs.append((f"shared_{buf[-1]}{phase}_{len(rep.float_vcs)}", vars_, shape_, val.e, want))
        groups.setdefault((phase, buf), []).append((buf, e, block_vars, tuple(dict(zip(vars_, shape_))[v] for v in block_vars), ""))
    for lp in loops:
        for ph, buf in lp_loads.get(lp.head, ()):
            ok = (ph - 1, buf) in groups
            rep.int_checks.append((f"phase {ph}: {buf} is loaded, and the phase before stores it", "", ok))
            if not ok:
                raise Unknown(f"{buf} is loaded in phase {ph}, but no store in phase {ph - 1} says what it holds")
    for (phase, buf), mine in groups.items():
        ok, why = _one_writer(mine, int(np.prod(shapes[buf])), R)
        rep.int_checks.append((f"phase {phase}: the block's threads store each element of {buf} once", why, ok))
        if not ok:
            raise Unknown(f"{buf}: {why}")

    # stores: values ---------------------------------------------------------------------
    for buf, e, vars_, shape_, val, site in sites:
        if buf not in outputs:
            raise Unknown(f"store to {buf}, which is not an output")
        d = spec.get(buf)
        idx = symbolic._Mem.index(mem(), buf, e, defer=True)   # bounds: checked per path
        want = core.subst(d.body, {v: ints.to_iexpr(i) for v, i in zip(d.vars, idx)})
        rep.float_vcs.append((f"store_{len(rep.stores)}", vars_, shape_, val.e, want))
        rep.stores.append((buf, e, vars_, shape_, site))

    # stores: each output element exactly once -----------------------------------------
    for out in outputs:
        mine = [s for s in rep.stores if s[0] == out]
        ok, why = _one_writer(mine, int(np.prod(spec.shape_of(out))), R)
        if not ok:
            ok, why = _enumerated(mine, int(np.prod(spec.shape_of(out))), R, why)
        rep.int_checks.append((f"{out}: every element written exactly once", why, ok))
        if not ok:
            raise Unknown(f"{out}: {why}")

    try:
        rep.bit_laws = bitproof.check_symbolic(dom, timeout)
    except bitproof.NoProof as exc:
        raise Unknown(str(exc)) from exc

    # floats: one flat gate call ---------------------------------------------------------
    rep.result = [(v[0],) + _flat(spec, [v], timeout) for v in rep.float_vcs]    # one claim per condition
    return rep


def _one_writer(stores, size, R):
    """The stores' element polynomials, over their variables and store sites, are a
    mixed-radix numbering of 0 .. size - 1: each element once."""
    if not stores:
        return False, "no store"
    base = None
    digits = {}
    offsets = []
    for buf, e, vars_, shape_, site in stores:
        rng = dict(zip(vars_, shape_))
        lin, c0, digits_of = {}, 0, {}
        for mono, c in e.terms:
            if mono == ():
                c0 = c
                continue
            a = mono[0] if len(mono) == 1 else None
            if a is not None and a.kind == "var":
                lin[a.name] = (c, rng.get(a.name))
                digits_of.setdefault(a.name, []).append(("all", None))
            elif (a is not None and a.kind in ("div", "mod") and len(a.arg.terms) == 1
                  and a.arg.terms[0][1] == 1 and len(a.arg.terms[0][0]) == 1 and a.arg.terms[0][0][0].kind == "var"):
                v = a.arg.terms[0][0][0].name          # a digit of a variable: v // c or v % c
                if v not in rng or rng[v] % a.c:
                    return False, f"digit {a} of {v} does not divide its range"
                lin[repr(a)] = (c, rng[v] // a.c if a.kind == "div" else a.c)
                digits_of.setdefault(v, []).append((a.kind, a.c))
            else:
                return False, f"element {e} is not linear in the thread and loop variables and their digits"
        for v in vars_:                                  # each variable: itself, or both its digits by one base
            ds = digits_of.get(v, [])
            if not ds:
                return False, f"element {e} does not use {v}: several threads store one element"
            if ds != [("all", None)] and sorted(ds) != [("div", ds[0][1]), ("mod", ds[0][1])]:
                return False, f"element {e} does not number {v} one to one"
        if set(digits_of) != set(vars_):
            return False, f"element {e} does not use every variable of {vars_}"
        d = tuple(sorted(lin.values()))
        if base is None:
            base = d
        elif d != base:
            return False, "store sites number their elements differently"
        offsets.append(c0)
    offsets.sort()
    radix = list(base)
    if len(offsets) > 1:
        step = offsets[1] - offsets[0]
        if offsets != list(range(offsets[0], offsets[0] + step * len(offsets), step)):
            return False, f"store sites at offsets {offsets} are not evenly spaced"
        radix.append((step, len(offsets)))
    if offsets[0] != 0:
        return False, "the first element written is not 0"
    radix.sort()
    stride = 1
    for c, n in radix:
        if c != stride:
            return False, f"digits {radix} skip or repeat elements"
        stride *= n
    if stride != size:
        return False, f"digits {radix} cover {stride} elements of {size}"
    return True, f"mixed radix {radix}"


def _shared(got, earlier):
    """`got` with each subterm that an earlier condition's PTX side computed (the value
    a register held when it was stored) read from that condition's tensor instead. The
    PTX computes each value once; so does the program the flat gate sees."""
    for name, vars_, value in earlier:
        if got == value:
            return core.Read(name, tuple(IVar(v) for v in vars_))
    if isinstance(got, (core.Add, core.Mul)):
        return type(got)(_shared(got.a, earlier), _shared(got.b, earlier))
    if isinstance(got, (core.Neg,)):
        return core.Neg(_shared(got.a, earlier))
    if isinstance(got, core.Fn):
        return core.Fn(got.name, _shared(got.a, earlier))
    return got


def _enumerated(stores, size, R, why):
    """Every element each store site writes, over its whole box of variables, counted:
    each output element must be written exactly once. Exhaustive at this shape."""
    count = np.zeros(size, np.int64)
    for buf, e, vars_, shape_, site in stores:
        if int(np.prod(shape_)) > MAX_THREADS:
            return False, f"{why}; {int(np.prod(shape_))} stores are too many to enumerate"
        grids = np.meshgrid(*[np.arange(n, dtype=np.int64) for n in shape_], indexing="ij")
        env = dict(zip(vars_, grids))
        try:
            vals = _eval_poly(e, env, grids[0].shape if grids else ()).reshape(-1)
        except Unknown as exc:
            return False, f"{why}; {exc}"
        if vals.size and (vals.min() < 0 or vals.max() >= size):
            return False, f"{why}; element {e} leaves [0, {size})"
        np.add.at(count, vals, 1)
    if (count != 1).any():
        return False, f"{why}; enumerated: {int((count == 0).sum())} elements unwritten, {int((count > 1).sum())} written twice"
    return True, f"enumerated at this shape ({why})"


def _flat(spec, vcs, timeout, share=False):
    defs_a, defs_b, earlier = [], [], []
    vcs = sorted(vcs, key=lambda v: not v[0].startswith("store"))     # stores first: steps reuse them
    for name, vars_, shape_, got, want in vcs:
        defs_a.append(Def(name, tuple(vars_), tuple(shape_), want))
        body = _shared(got, [(n, v, g) for n, v, s, g in earlier
                             if v == tuple(vars_) and all(a >= b for a, b in zip(s, shape_))]) if share else got
        defs_b.append(Def(name, tuple(vars_), tuple(shape_), body))
        earlier.append((name, tuple(vars_), tuple(shape_), got))
    a = Program(list(spec.inputs), defs_a, [d.name for d in defs_a])
    b = Program(list(spec.inputs), defs_b, [d.name for d in defs_b])
    os.environ["LEMMA_STRICT"] = "1"
    return prove.check(a, b, timeout=timeout), a, b


@dataclass
class StemVerdict:
    reached: set
    word_laws: int
    stencil_laws: int
    result: prove.Result
    launch: tuple
    ptx_sha256: str | None
    spec_sha256: str


def stem_verdict(reached, words, div36, spec, stores, launch, digest, timeout):
    """Both the integer evidence from this execution and its own tensor claim are mandatory."""
    from hashlib import sha256
    from sem import Refused
    from stem_claim import check_fold
    try:
        check_fold(timeout)
    except (bitproof.NoProof, OSError) as exc:
        raise Refused(str(exc)) from exc
    # The PTX fold and epilogue expand to the traced equations. Try reflexivity at each
    # regenerated obligation; Bend must also derive both output laws of this pair.
    candidate = stores.program()
    try:
        certificate = prove.skeleton(prove.laws(spec, candidate)).replace("?TODO", "{==}")
        result = prove.check(spec, candidate, proof=certificate, timeout=timeout)
    except prove.Unsupported as exc:
        raise Refused(f"unsupported tensor claim: {exc}") from exc
    if not result.ok or not result.claim:
        raise Refused(f"stem tensor claim: {result.reason}\n{result.output[:240]}")
    try:
        stencil = stores.check_stencil(timeout)
        count = words.check(div36, timeout)
    except (bitproof.NoProof, OSError) as exc:
        raise Refused(str(exc)) from exc
    return StemVerdict(reached, count, stencil, result, launch, digest, sha256(spec.text().encode()).hexdigest())


def verify_collectives(kernel, block_x, mem):
    """Conservative full-CTA convergence. Only bar.sync advances memory epochs."""
    from bounded import CollectiveGraph
    from sem import Refused

    kernel.check_block((block_x,))
    if block_x < 32 or block_x % 32:
        raise Refused("collectives require whole warps")
    graph = CollectiveGraph(kernel)
    lanes = [graph.lane(mem.dom, mem) for _ in range(block_x)]
    while True:
        site = None
        payload = []
        for tid, lane in enumerate(lanes):
            mem.tid = tid
            event = next(lane, (None, None, None))
            if tid and site != event[:2]:
                raise Refused("divergent CTA collective or branch")
            site = event[:2]
            payload.append(event[2])
        if site == (None, None):
            mem.finish()
            return graph.checked
        ins = kernel.blocks[site[0]].instrs[site[1]]
        if ins.op[0] == "bra":
            if len(set(payload)) != 1:
                raise Refused(f"divergence across {ins}")
        elif ins.op[0] == "bar":
            mem.barrier()
        else:
            for start in range(0, block_x, 32):
                mem.warp(ins, start, payload[start:start + 32])
