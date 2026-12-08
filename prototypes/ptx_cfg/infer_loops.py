"""Untrusted: propose the cutpoint invariants `vc.verify` checks, for loops nvcc kept.

Nothing here is trusted. A proposal is a list of `vc.Loop`s; `vc.verify` checks each
one exactly as it checks a hand-written invariant (entry, step, exit, stores, coverage,
shared-memory phases, and a Bend-derived claim for every float condition). A wrong or
missing guess can only make a correct kernel fail to prove.

How a loop is read, for one launch (every size is a number here):
  1. The loops are the natural loops of the CFG (a back edge to a block that dominates
     it). A loop with another loop inside is not proposed for.
  2. The registers on reaching the head come from exploring the path that reaches it.
     The loop is then run one trip at a time, symbolically, from those registers: the
     integer registers as polynomials in the thread variables, every float register the
     loop carries as an opaque placeholder. Each trip must be taken by every thread of
     the launch, or by none. The trip on which the loop leaves gives the trip count T.
  3. Every integer register the loop changes must be linear in the trip m:
     v_k = v_0 + k (v_1 - v_0) at every trip seen. That is the integer invariant.
  4. A float register adds the same number of terms on every trip (an `Add` tree with
     the placeholder as one leaf), or takes the maximum with them (`max.f32`). The terms
     of all trips are fitted to one body f(j) (`fold_sums.fit`) and checked against it,
     and the invariant is `init + sum[j: U m](f(j))` or `max[j: U m](f(j), init)`. The
     maximum is proposed but Bend does not derive its entry or step claims yet (a
     false negative pinned in test_loop_infer.py).
  5. Shared memory a loop stores in one phase and loads in the next gets, as its phase
     invariant, the value the one storing thread stored: the thread is solved from the
     element variable `vc.ELEM` (`vc._invert`, a mixed-radix numbering of the block's
     threads), once, giving an expression over ELEM, the trip and the block. `vc.verify`
     substitutes each element into it, so it is one function of the element's value.
  6. A loop is proposed for wherever the threads reach it as `vc.verify` decides them: by
     every thread, or (a guard before it) by boxes of threads, simulated over the whole
     launch (a register is a polynomial valid at every thread); one loop after another;
     not at all (a dead loop, no thread reaches it: nothing is proposed for it).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from lemma import core
from lemma.core import Add, Const, IBin, IConst, IVar, Max, Read, Sum
import fold_sums
import ints
import literal
import prover_patch  # noqa: F401  (untrusted proof search: peel 8m + 1 + ... + 1 back to 8m)
import symbolic
import threads
import uop
import vc
from ints import Poly, Ranges, Unknown, const, var
from symbolic import F, I

MAX_TRIPS = 4096          # trips simulated one at a time to find T
MAX_SECONDS = 60          # per loop
_PLACE = "\0carried "      # a placeholder tensor: the value a float register held on entry to the trip


class NoProposal(Exception):
    """No invariant was found: the caller keeps the verifier's own refusal."""


REFUSALS: dict[str, str] = {}     # kernel name -> why nothing was proposed (diagnostics only)


# --- the CFG -------------------------------------------------------------------------

def natural_loops(kernel) -> dict[str, set[str]]:
    """Each loop head and the blocks of its natural loop (every back edge to it)."""
    seen, stack, back = set(), [], []
    on = set()

    # iterative DFS (PTX bodies can be thousands of blocks)
    it = [(kernel.entry, iter(kernel.blocks[kernel.entry].succ))]
    seen.add(kernel.entry); on.add(kernel.entry)
    while it:
        b, succ = it[-1]
        nxt = next(succ, None)
        if nxt is None:
            it.pop(); on.discard(b)
            continue
        if nxt in on:
            back.append((b, nxt))
        elif nxt not in seen:
            seen.add(nxt); on.add(nxt)
            it.append((nxt, iter(kernel.blocks[nxt].succ)))
    pred = {b: [] for b in kernel.blocks}
    for b, blk in kernel.blocks.items():
        for s in blk.succ:
            pred.setdefault(s, []).append(b)
    loops: dict[str, set[str]] = {}
    for tail, head in back:
        body, todo = {head}, [tail]
        while todo:
            x = todo.pop()
            if x not in body:
                body.add(x)
                todo.extend(pred.get(x, ()))
        loops.setdefault(head, set()).update(body)
    return loops


def has_loop(kernel) -> bool:
    return bool(natural_loops(kernel))


# --- the launch, as vc.verify sets it up ----------------------------------------------

class _Launch:
    """The same thread ids, parameters, shapes and ranges `vc.verify` uses (untrusted copy:
    if it differed, a proposal would only fail to check)."""

    def __init__(self, kernel, spec, grid, block, names, scratch_in=None):
        self.kernel, self.spec = kernel, spec
        ids, ranges, tvars = {}, {}, []
        for axis, n in zip("xyz", grid):
            ids[f"%nctaid.{axis}"] = I(const(n), 32)
            if n > 1:
                ranges[f"b{axis}"] = (0, n - 1); tvars.append((f"b{axis}", n))
                ids[f"%ctaid.{axis}"] = I(var(f"b{axis}"), 32)
            else:
                ids[f"%ctaid.{axis}"] = I(const(0), 32)
        for axis, n in zip("xyz", block):
            ids[f"%ntid.{axis}"] = I(const(n), 32)
            if n > 1:
                ranges[f"t{axis}"] = (0, n - 1); tvars.append((f"t{axis}", n))
                ids[f"%tid.{axis}"] = I(var(f"t{axis}"), 32)
            else:
                ids[f"%tid.{axis}"] = I(const(0), 32)
        for axis in "xyz":
            ids.setdefault(f"%ctaid.{axis}", I(const(0), 32)); ids.setdefault(f"%tid.{axis}", I(const(0), 32))
            ids.setdefault(f"%ntid.{axis}", I(const(1), 32)); ids.setdefault(f"%nctaid.{axis}", I(const(1), 32))
        params, shapes, index = {}, {}, {}
        scratch_in = scratch_in or {}
        for p, ty in kernel.params:
            buf = names[p]
            if isinstance(buf, bool):
                raise NoProposal(f"parameter {p} bound to {buf}")
            if isinstance(buf, int):
                continue
            ranges["@" + buf] = (1 << 32, 1 << 44)
            params[p] = I(var("@" + buf), 64)
            shapes[buf] = ((scratch_in[buf].size,) if buf in scratch_in else spec.shape_of(buf))
            inp = next((i for i in spec.inputs if i.name == buf), None)
            if inp is not None and inp.kind == "index":
                index[buf] = inp.bound
        for s, nbytes in kernel.shared.items():
            ranges["&" + s] = (0, 1 << 16)
            shapes[s] = (nbytes // 4,)
        self.ranges = ranges
        self.ids, self.params, self.shapes, self.index = ids, params, shapes, index
        self.tvars = tvars
        self.tv = tuple(v for v, _ in tvars)
        self.tshape = tuple(n for _, n in tvars)
        self.block_vars = tuple(v for v in self.tv if v.startswith("t"))
        self.outputs = tuple(names[p] for p, _ in kernel.params if names[p] in set(spec.outputs))
        self.scalar_params = {p: (v, ty) for p, ty in kernel.params for v in [names[p]]
                              if isinstance(v, int) and not isinstance(v, bool)}
        self.with_loops({})

    def with_loops(self, loop_ranges: dict):
        self.loop_ranges = dict(loop_ranges)
        self.R = Ranges({**self.ranges, **loop_ranges})
        self.dom = literal.LitTerms(self.R)
        params = dict(self.params)
        for p, (value, ty) in self.scalar_params.items():
            params[p] = self.dom.iconst(*vc._scalar(p, ty, value))
        self.full_params = params

    def mem(self, shared_inv=None, derive=True):
        m = symbolic._Mem(self.kernel, self.ids, self.full_params, self.shapes, self.R, self.dom)
        m.written = self.outputs
        m.index_bounds = self.index
        if shared_inv is not None:
            m.shared_inv = shared_inv
        if derive:
            m.derive = set()          # loads no invariant covers yet: opaque values
        return m

    def grid(self):
        return vc._thread_grid(self.tvars)

    def boxes(self, conds):
        """The threads that take a path with these conditions, as `vc.verify` decides them:
        None for every thread, else a list of boxes (empty: no thread)."""
        if not conds:
            return None
        full = tuple((0, n - 1) for _, n in self.tvars)
        bs = threads.decompose(conds, self.tvars, self.R, vc.MAX_BOXES)
        return None if bs == [full] else bs

    def all_or_none(self, conds, ctx=()):
        """True if every thread that satisfies `ctx` (the conditions that reached the loop)
        takes a path with these conditions, False if none does."""
        bs = self.boxes(tuple(ctx) + tuple(conds))
        if bs == self.boxes(ctx):
            return True
        if not bs:
            return False
        raise NoProposal("a thread-dependent branch inside or after the loop")


# --- reading a trip ---------------------------------------------------------------------

def _place(r):
    return F(Read(_PLACE + r, ()))


def _placeholders(e) -> set:
    found = set()

    def look(x):
        if isinstance(x, Read) and x.tensor.startswith(_PLACE):
            found.add(x.tensor[len(_PLACE):])
        return x
    core.map_reads(e, look, lambda r: r)
    return found


def _sum_terms(e, r):
    """`e` as the placeholder of r plus terms that do not mention any placeholder."""
    leaves = fold_sums.leaves(e)
    mine = [x for x in leaves if isinstance(x, Read) and x.tensor == _PLACE + r]
    rest = [x for x in leaves if not (isinstance(x, Read) and x.tensor == _PLACE + r)]
    if len(mine) != 1 or any(_placeholders(x) for x in rest):
        return None
    return rest


def _max_terms(e, r):
    """`e` as max(placeholder of r, terms...): a chain of one-term maxima (max.f32)."""
    terms = []
    while True:
        if isinstance(e, Read) and e.tensor == _PLACE + r:
            return terms[::-1]
        if not (isinstance(e, Max) and e.size == 1) or _mentions(e.body, e.var):
            return None
        in_init, in_body = bool(_placeholders(e.init)), bool(_placeholders(e.body))
        if in_init and not in_body:
            terms.append(e.body)
            e = e.init
        elif in_body and not in_init:
            terms.append(e.init)
            e = e.body
        else:
            return None


def _mentions(e, v):
    return v in fold_sums._names(e)


def _explore(L, head, regs, cuts, shared_inv=None):
    return symbolic.explore(L.kernel, head, regs, cuts,
                            lambda: L.mem(shared_inv, derive=shared_inv is None))


def _taken_path(L, paths, ctx=()):
    live = [p for p in paths if L.all_or_none(p.conds, ctx)]
    if len(live) != 1:
        raise NoProposal(f"{len(live)} paths are taken by every thread")
    return live[0]


# --- one loop -----------------------------------------------------------------------------

def _post(kernel, body):
    out = {s for b in body for s in kernel.blocks[b].succ if s not in body}
    if len(out) != 1:
        raise NoProposal(f"a loop with {len(out)} ways out")
    return out.pop()


def _written(kernel, blocks):
    out = set()
    for b in blocks:
        for ins in kernel.blocks[b].instrs:
            if ins.op[0] not in ("st", "bra", "bar", "ret") and ins.args and isinstance(ins.args[0], str):
                out.add(ins.args[0])
    return out


def _reachable(kernel, start, stop=()):
    seen, todo = set(), [start]
    while todo:
        b = todo.pop()
        if b not in seen and b not in stop:
            seen.add(b)
            todo.extend(kernel.blocks[b].succ)
    return seen


def _simulate(L, head, post, pre, carried_f, cuts, shared_at=None, trips_known=None, ctx=()):
    """Run the loop one trip at a time from `pre`. Returns T, the registers on reaching
    the head at trips 0 .. T - 1, and each trip's path (the last one leaves). Shared
    loads read `shared_at(k)` on trip k, or an opaque value when it is None."""
    t0 = time.time()
    regs = dict(pre)
    for r in carried_f:
        regs[r] = _place(r)
    states, trips = [], []
    for k in range(MAX_TRIPS if trips_known is None else trips_known):
        if time.time() - t0 > MAX_SECONDS:
            raise NoProposal(f"loop at {head}: more than {MAX_SECONDS} s to simulate")
        states.append(regs)
        inv = shared_at(k) if shared_at else None
        path = _taken_path(L, _explore(L, head, regs, cuts, inv), ctx)
        trips.append(path)
        if path.end == post:
            return k + 1, states, trips
        if path.end != head:
            raise NoProposal(f"loop at {head}: a trip ends at {path.end}")
        regs = dict(path.regs)
        for r in carried_f:
            regs[r] = _place(r)
    raise NoProposal(f"loop at {head}: more than {MAX_TRIPS} trips")


def _shared_invariants(L, head, post, regs, cuts, mvar):
    """Each shared array a trip stores in phase p, read in phase p + 1 as what its one
    storing thread stored: the thread solved from the element (`vc._invert`). Symbolic in
    the trip variable; vc checks every store against it and one writer per element."""
    paths = [p for p in _explore(L, head, regs, cuts) if p.end in (head, post)]
    around = [p for p in paths if p.end == head]
    if len(around) != 1:
        raise NoProposal(f"loop at {head}: {len(around)} paths go round (shared memory)")
    sites = {}
    for space, buf, e, val in around[0].stores:
        if not space.startswith("shared@"):
            continue
        ph = int(space.split("@")[1])
        if _placeholders(val.e) or any(r.tensor.startswith("unresolved") for r in _reads(val.e)):
            raise NoProposal(f"loop at {head}: {buf} stores a value carried or loaded from shared memory")
        sites.setdefault((ph + 1, buf), []).append((e, val.e))
    out = {}
    for (ph, buf), mine in sites.items():
        # the storing thread solved from the element variable, once: an expression over it
        R = L.R.narrowed({vc.ELEM: (0, int(np.prod(L.shapes[buf])) - 1)})
        found = []
        for e, v in mine:
            try:
                found.append(vc._subst_expr(v, vc._invert(e, var(vc.ELEM), L.block_vars, R), R))
            except Unknown:
                pass
        if len(found) != 1:
            raise NoProposal(f"loop at {head}: {len(found)} store sites of {buf} solve for its element")
        out.setdefault(ph, {})[buf] = found[0]
    return out


def _reads(e):
    found = []
    core.map_reads(e, lambda r: found.append(r) or r, lambda r: r)
    return found


def _at_trip(L, shared, mvar, k):
    """The phase invariants with the trip variable at k, as the memory reads them."""
    at = {ph: {buf: core.subst(f, {mvar: IConst(k)}) for buf, f in arrays.items()} for ph, arrays in shared.items()}
    return vc.phase_contents(at, {v for v in L.tv if v.startswith("b")})


def _linear(values: list[Poly], m: Poly) -> Poly | None:
    v0 = values[0]
    d = values[1] - v0 if len(values) > 1 else const(0)
    for k, v in enumerate(values):
        if v != v0 + d * const(k):
            return None
    return v0 + d * m


def _fit_reduction(kind, terms_per_trip, j):
    """The body f(j) whose instances U k + u are the trips' terms, U the terms per trip."""
    U = len(terms_per_trip[0])
    if U == 0 or any(len(t) != U for t in terms_per_trip):
        return None, 0
    terms = [fold_sums.close(t) for trip in terms_per_trip for t in trip]
    if len(terms) == 1:
        body = terms[0]
        if _mentions(body, j):
            return None, 0
        return body, U
    body = fold_sums.fit(terms, j)
    if body is None or not fold_sums.check(terms, j, len(terms), body):
        return None, 0
    return body, U


def _fold_init(init, terms_per_trip, j):
    """When the value on entry is the first instances of the loop's own body: a sum of
    terms (nvcc's straight-line head before a remainder loop), or a sum over its first n0
    instances (an earlier loop's, which this one continues). That body and n0, else None."""
    flat = [fold_sums.close(t) for trip in terms_per_trip for t in trip]
    size = None
    if isinstance(init, Sum):
        size = init.size if isinstance(init.size, int) else fold_sums.close_i(init.size)
    if isinstance(init, Sum) and init.init == Const(0.0) and isinstance(size, (int, IConst)):
        n0 = size if isinstance(size, int) else size.value
        body = core.subst(init.body, {init.var: IVar(j)}) if init.var != j else init.body
        got = Counter(fold_sums.close(core.subst(body, {j: IConst(n0 + i)})) for i in range(len(flat)))
        return (body, n0) if flat and got == Counter(flat) and not _placeholders(init) else None
    lead = [x for x in fold_sums.leaves(init) if x != Const(0.0)]
    if not lead or _placeholders(init):
        return None
    terms = [fold_sums.close(t) for t in lead] + [fold_sums.close(t) for trip in terms_per_trip for t in trip]
    body = fold_sums.fit(terms, j)
    if body is None or not fold_sums.check(terms, j, len(terms), body):
        return None
    return body, len(lead)


def _fresh(spec, base="j"):
    taken = set()
    for d in spec.defs:
        taken |= set(d.vars) | fold_sums._names(d.body)
    k = 0
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


def infer_loop(L, head, body, pre, cuts, mvar, jvar, ctx=()):
    kernel = L.kernel
    post = _post(kernel, body)
    after = _reachable(kernel, head)
    written = _written(kernel, after)
    changed = _written(kernel, body)
    # a predicate the loop writes holds no invariant: vc refuses a read of it before its write
    carried = [r for r in sorted(pre) if r in written and isinstance(pre[r], (I, F))]
    carried_f = [r for r in carried if isinstance(pre[r], F) and r in changed]
    T, states, trips = _simulate(L, head, post, pre, carried_f, cuts | {post}, ctx=ctx)
    M = var(mvar)
    m = IVar(mvar)
    ints_inv, floats_inv = {}, {}
    # The way out may leave mid-trip (v7: 16 rows a trip, 8 in the last). Then it is not
    # the trip going round, and it runs on to `ret` instead of reading the invariant at T.
    exit_path = trips[-1]
    through = True
    for r in carried:
        if not isinstance(pre[r], I):
            continue
        vals = [s[r].p for s in states]
        if len(vals) < 2:
            vals.append(exit_path.regs[r].p)
        inv = _linear(vals, M)
        if inv is None:
            raise NoProposal(f"loop at {head}: {r} is not linear in the trip ({vals[:3]} ...)")
        ints_inv[r] = inv
        if exit_path.regs[r].p != vc._sub_poly(inv, {mvar: const(T)}, L.R):
            through = False
    shared = {}
    if any(sp.startswith("shared@") for p in trips for sp, *_ in p.stores):
        if L.boxes(ctx) is not None:
            raise NoProposal(f"loop at {head}: shared memory in a loop only some threads reach")
        L.with_loops({**L.loop_ranges, mvar: (0, T - 1)})
        regs = dict(pre)
        for r, p in ints_inv.items():
            regs[r] = I(p, pre[r].w)
        for r in carried_f:
            regs[r] = _place(r)
        shared = _shared_invariants(L, head, post, regs, cuts | {post}, mvar)
        T2, states, trips = _simulate(L, head, post, pre, carried_f, cuts | {post},
                                      lambda k: _at_trip(L, shared, mvar, k), T)
        if T2 != T or trips[-1].end != exit_path.end:
            raise NoProposal(f"loop at {head}: the trips differ once shared memory is read")
    for r in carried:
        if not isinstance(pre[r], F):
            continue
        init = pre[r].e
        if r not in changed:
            floats_inv[r] = init
            continue
        outs = [p.regs[r] for p in (trips if through else trips[:-1])]
        if not outs or not all(isinstance(o, F) for o in outs):
            raise NoProposal(f"loop at {head}: {r} is not a float on every trip")
        for kind, split in (("sum", _sum_terms), ("max", _max_terms)):
            per = [split(o.e, r) for o in outs]
            if all(p is not None for p in per):
                break
        else:
            raise NoProposal(f"loop at {head}: {r} is neither a running sum nor a running maximum")
        f, U = _fit_reduction(kind, per, jvar)
        if f is None:
            raise NoProposal(f"loop at {head}: the terms of {r} are not one body over the trips")
        n = IBin("*", IConst(U), m) if U != 1 else m
        if kind == "sum":
            s = Sum(jvar, n, f)
            whole = _fold_init(init, per, jvar) if init != Const(0.0) else None
            if whole is not None:     # the terms added before the loop are its first instances
                g, n0 = whole
                s = Sum(jvar, IBin("+", IConst(n0), n), g)
            floats_inv[r] = s if init == Const(0.0) or whole is not None else Add(init, s)
        else:
            floats_inv[r] = Max(jvar, n, f, init)
    if not through:
        if T < 2:
            raise NoProposal(f"loop at {head}: one trip, left mid-trip")
        post = None
    return vc.Loop(head, mvar, T, ints_inv, floats_inv, post=post, shared=shared), states, trips


def propose(kernel, spec, *, grid, block, names, scratch_in=None) -> list:
    """The loops to pass to `vc.verify` for this launch, or NoProposal."""
    try:
        return _propose(kernel, spec, grid, block, names, scratch_in)
    except (NoProposal, Unknown):
        raise
    except uop.Refused as exc:
        raise NoProposal(f"an instruction in the loop is refused: {exc}") from exc
    except Exception as exc:       # a proposer bug only loses the proposal, never a refusal
        raise NoProposal(f"proposer error {type(exc).__name__}: {exc}") from exc


def _propose(kernel, spec, grid, block, names, scratch_in):
    known = {i.name for i in spec.inputs} | {d.name for d in spec.defs}
    if scratch_in or any(isinstance(b, str) and b not in known for b in names.values()):
        raise NoProposal("scratch buffers with loops (vc.verify takes no loop invariants with them)")
    loops_cfg = natural_loops(kernel)
    if not loops_cfg:
        return []
    for h, body in loops_cfg.items():
        inner = [h2 for h2 in loops_cfg if h2 != h and h2 in body]
        if inner:
            raise NoProposal(f"loop at {h} has a loop inside ({', '.join(inner)})")
    L = _Launch(kernel, spec, grid, block, names, scratch_in)
    heads = set(loops_cfg)
    proposed, done = [], set()
    pending = []

    def reach(paths, ctx=()):
        """The loops these paths reach, with the conditions under which they do: those no
        thread takes are dead (nothing is proposed); a guard leaves boxes of threads."""
        for p in paths:
            conds = tuple(ctx) + tuple(p.conds)
            if L.boxes(conds) == [] or p.end == "ret":
                continue
            if p.end in done or any(q[0] == p.end for q in pending):
                raise NoProposal(f"loop at {p.end} is reached twice")
            pending.append((p.end, p.regs, conds))

    reach(_explore(L, kernel.entry, {}, heads))
    while pending:
        head, pre, ctx = pending.pop(0)
        done.add(head)
        mvar = f"m{len(proposed)}" if len(loops_cfg) > 1 else "m"
        lp, states, trips = infer_loop(L, head, loops_cfg[head], pre, heads, mvar, _fresh(spec), ctx)
        L.with_loops({**L.loop_ranges, mvar: (0, lp.trips - 1)})
        proposed.append(lp)
        if lp.post is None:            # left mid-trip: on to ret, nothing to propose after it
            rest = _explore(L, trips[-1].end, dict(trips[-1].regs), heads)
            if any(p.end != "ret" for p in rest if L.boxes(ctx + tuple(p.conds)) != []):
                raise NoProposal(f"loop at {head}: left mid-trip, and not straight to ret")
            continue
        # what follows the loop, as vc.verify reads it: the registers the loop leaves alone,
        # and its invariant at m = T
        changed = _written(kernel, _reachable(kernel, head, {lp.post}))
        after = {r: v for r, v in pre.items() if r not in changed}
        last = {mvar: const(lp.trips)}
        for r, p in lp.ints.items():
            after[r] = I(vc._sub_poly(p, last, L.R), pre[r].w)
        for r, e in lp.floats.items():
            after[r] = F(ints.canonical(core.subst(e, {mvar: IConst(lp.trips)}), L.R))
        if lp.post in heads:           # its way out is the next loop's head
            reach([symbolic.Path(lp.post, lp.post, after, [], [])], ctx)
        else:
            reach(_explore(L, lp.post, after, heads), ctx)
    return proposed
