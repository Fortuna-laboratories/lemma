"""Untrusted: propose the cutpoint invariants `vc.verify` checks, for loops nvcc kept.

Nothing here is trusted. A proposal is a list of `vc.Loop`s; `vc.verify` checks each
one exactly as it checks a hand-written invariant (entry, step, exit, stores, coverage,
shared-memory phases, and a Bend-derived claim for every float condition). A wrong or
missing guess can only make a correct kernel fail to prove.

How a loop is read, for one launch (every size is a number here):
  1. The loops are the natural loops of the CFG (a back edge to a block that dominates
     it). Two levels at most: a loop whose inner loop has a loop inside is not proposed
     for. The outer loop's trips are run through its inner loops one inner trip at a time
     (`_through`); each inner loop is then read as any loop, from the registers on
     reaching it at a symbolic outer trip (its trip variable `{outer}_0`, `{outer}_1`, ...),
     and its stores count as the outer loop's (its trip a digit of a writer).
  2. The registers on reaching the head come from exploring the path that reaches it.
     The loop is then run one trip at a time, symbolically, from those registers: the
     integer registers as polynomials in the thread variables, every float register the
     loop carries as an opaque placeholder. Each trip must be taken by every thread of
     the launch, or by none. The trip on which the loop leaves gives the trip count T.
     A loop still going round after FAST_PREFIX trips is not run one trip at a time:
     its integer registers, linear over those trips, give the registers at any trip k
     directly. T is solved from one trip read at a symbolic k: the first k at which
     the way out is taken, decided over k as `vc.verify` decides iterations
     (`threads.decompose`; `!=`, `<`, ... alike). Where that is undecided, T is searched
     for by reading single trips k (doubling k, then bisecting; not for `!=`). The
     trips then read are the prefix, one in the middle and the last two, each checked
     to give the integer registers predicted for the next. Where that fails, or the
     terms do not fit over those trips, the loop is run one trip at a time again, up to
     MAX_TRIPS. `vc.verify` checks entry, step and exit as for any proposal.
  3. Every integer register the loop changes must be linear in the trip m:
     v_k = v_0 + k (v_1 - v_0) at every trip seen. That is the integer invariant.
  4. A float register adds the same number of terms on every trip (an `Add` tree with
     the placeholder as one leaf, 0.0 dropped), or takes the maximum with them
     (`max.f32`). The terms of the prefix are fitted to one body f(j) (`fold_sums.fit`:
     index constants affine in j, or digits of it such as j // 28 and j % 28), and each
     trip k read must add exactly the instances U k .. U k + U - 1 of it, U the terms
     per trip. Terms whose index chains differ only in form (`tx` and `tx + 1 + 1`) are
     fitted again in one normal form (`fold_sums.norm_index`) when they do not fit as
     they are. The invariant is `init + sum[j: U m](f(j))` or `max[j: U m](f(j), init)`.
     The maximum is proposed but Bend does not derive its entry or step claims yet (a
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
  7. A loop without a barrier that stores shared memory gets `Loop.stored`: what each
     array holds once it has left, the (trip, thread) pair that stored ELEM solved from it
     (several sites of an unrolled loop as one over the virtual trip U m + k). Later
     explorations read it in the phases after the barrier that follows, as vc does.
  8. Scratch buffers (`scratch_in`, `scratch_out`) are read and stored as `vc.verify` does.
  9. A running sum whose trips add whole sums (`s += a + b`) is proposed as the sum of
     those, when the spec sums such a body; and terms that fit no body alone may continue
     the sum the value on entry already is (one short trip after an unrolled head).
 10. A float register that is neither holds a row of a recurrence of the spec (`recur`, a
     `core.Scan` def) when each trip applies its step U times (`_fit_recur`, the step
     matched with + and * as multisets): `d[base + U m, *idx]`, idx the thread's indices
     its reads bind, base the row the first trip starts from. The value on entry must be
     d's base (row 0) or a row of d (an earlier loop's way out) with the steps up to base
     applied (a straight-line head). The index of a summed term may also be two digits of
     its rank (`fold_sums.fits`: 128 (j // 4) + j % 4), or ranked by the trips (each trip
     a grid of rows: j // 8 + 128 (j % 8)), each guess checked trip by trip.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from lemma import core
from lemma.core import Add, Const, IBin, IConst, IVar, Max, Mul, Read, Sum
from . import fold_sums
from . import ints
from . import literal
from . import prover_patch
from . import symbolic
from . import threads
from . import uop
from . import vc
from .ints import Poly, Ranges, Unknown, const, var
from .symbolic import F, I

MAX_TRIPS = 4096          # trips simulated one at a time to find T, when T is not solved
FAST_PREFIX = 64          # trips simulated one at a time before T is solved from them
MAX_FAST_TRIPS = 1 << 31  # the largest T searched for
MAX_SECONDS = 60          # per loop
_PLACE = "\0carried "      # a placeholder tensor: the value a float register held on entry to the trip


class NoProposal(Exception):
    """No invariant was found: the caller keeps the verifier's own refusal."""


MAX_ARRIVALS = 16                  # paths into one loop head (disjoint thread sets) proposed for at most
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
    # a spin-wait (`waits`) is no counted loop: the explorer runs it as one step
    from . import waits
    for head in waits.find(kernel).all_heads():
        if loops.get(head) == {head}:
            del loops[head]
    return loops


def has_loop(kernel) -> bool:
    return bool(natural_loops(kernel))


# --- the launch, as vc.verify sets it up ----------------------------------------------

class _Launch:
    """The same thread ids, parameters, shapes and ranges `vc.verify` uses (untrusted copy:
    if it differed, a proposal would only fail to check)."""

    def __init__(self, kernel, spec, grid, block, names, scratch_in=None, scratch_out=None, devices=None):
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
        scratch_in, scratch_out = scratch_in or {}, dict(scratch_out or {})
        self.scratch_in, self.scratch_out = scratch_in, scratch_out
        flags = devices.flags if devices is not None else {}
        for p, ty in kernel.params:
            buf = names[p]
            if isinstance(buf, bool):
                raise NoProposal(f"parameter {p} bound to {buf}")
            if isinstance(buf, int):
                continue
            if isinstance(buf, vc.Epoch):          # as vc.verify binds it
                if buf.flag not in flags:
                    raise NoProposal(f"epoch of {buf.flag}, which is no flag buffer")
                name = f"epoch_{buf.flag}"
                top = max(buf.offset, getattr(devices.held.get(buf.flag), "top", 0))
                ranges[name] = (flags[buf.flag][1] + 1, (1 << 32) - 1 - top)
                params[p] = I(var(name) + ints.const(buf.offset), 32)
                continue
            ranges["@" + buf] = (1 << 32, 1 << 44)
            params[p] = I(var("@" + buf), 64)
            if buf in flags:
                shapes[buf] = vc.flag_shape(devices, buf)
                continue
            shapes[buf] = (scratch_out[buf] if buf in scratch_out else
                           (scratch_in[buf].size,) if buf in scratch_in else spec.shape_of(buf))
            inp = next((i for i in spec.inputs if i.name == buf), None)
            if inp is not None and inp.kind == "index":
                index[buf] = inp.bound
        for s, nbytes in kernel.shared.items():
            ranges["&" + s] = (0, 1 << 16)
            shapes[s] = (nbytes // 4,)
        # the proposal reads 4-byte elements (as `symbolic._Mem` does without `elements`);
        # vc.verify checks it with each buffer's own element size
        self.dev_blocks = vc.device_axis(devices, kernel, names, shapes, lambda b: 4, ranges, tvars, params)
        self.ranges = ranges
        self.ids, self.params, self.shapes, self.index = ids, params, shapes, index
        self.tvars = tvars
        self.tv = tuple(v for v, _ in tvars)
        self.tshape = tuple(n for _, n in tvars)
        self.block_vars = tuple(v for v in self.tv if v.startswith("t"))
        self.outputs = tuple(names[p] for p, _ in kernel.params if names[p] in set(spec.outputs))
        # flags, as vc.verify sets them: the flag buffers, and the outputs a load after a
        # spin-wait reads at their definition (vc._check_sync checks it)
        self.flags = frozenset(b for b in names.values() if isinstance(b, str) and b in flags)
        self.guarded = {}
        if self.flags:
            for buf in self.outputs:
                d = spec.get(buf)
                if not isinstance(d.body, core.Scan):
                    self.guarded[buf] = vc._definition_at(d, shapes[buf])
        # one CTA: an output stored before a barrier is read back after it, at its spec
        # definition (`vc._ReadBack`, which `vc.verify` checks: every store a claim, every
        # store before every load, no loop with a barrier). Several CTAs: no barrier orders
        # their global accesses, and a read back is refused (`symbolic._Mem.load`).
        self.one_cta = all(n == 1 for n in grid) and devices is None
        self.readback = {}
        if self.one_cta:
            for buf in self.outputs:
                d = spec.get(buf)
                if buf not in self.readback and not isinstance(d.body, core.Scan):
                    self.readback[buf] = vc._definition_at(d, shapes[buf])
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

    phase, held = 0, {}         # where an exploration starts, as vc.verify numbers phases
    nested = {}                 # inner loop head -> (its way out, its vc.Loop or None): see `_through`
    expand = True               # continue paths through the loops of `nested`
    symbolic = False            # ... read once from their invariants (else run one trip at a time)
    inner_mode = False          # reading a loop inside another (its shared stores are the outer's)
    inner_found = []            # the invariants `_inner_invariants` found
    loops_cfg = {}
    inner_vars = ()             # the trip variables of `nested`'s invariants (digits of a writer)
    ctx = ()                    # the conditions that reached the loop being read

    def mem(self, shared_inv=None, derive=True):
        m = symbolic._Mem(self.kernel, self.ids, self.full_params, self.shapes, self.R, self.dom)
        m.written = self.outputs
        m.index_bounds = self.index
        m.blocks = self.dev_blocks
        m.scratch, m.scratch_out = self.scratch_in, frozenset(self.scratch_out)
        m.phase = self.phase
        if shared_inv is None and self.held:
            # what earlier loops left in shared memory, readable in the phases after theirs
            nbar = sum(1 for b in self.kernel.blocks.values() for i in b.instrs if i.op[0] == "bar")
            shared_inv = {ph: {buf: fn for buf, (fn, sp) in self.held.items() if ph > sp}
                          for ph in range(self.phase, self.phase + nbar + 1)}
        if shared_inv is not None:
            m.shared_inv = shared_inv
        m.global_raw = self.one_cta
        if self.flags:
            m.flags, m.guarded = self.flags, self.guarded
        if self.readback:
            m.shared_inv = vc._ReadBack(m.shared_inv, self.readback)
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
    rest = [x for x in leaves if not (isinstance(x, Read) and x.tensor == _PLACE + r) and x != Const(0.0)]
    if len(mine) != 1 or any(_placeholders(x) for x in rest):
        return None
    return rest


def _spine_terms(e, r):
    """`e` as the placeholder of r plus whole summands: the `Add` nodes on the way from the
    root down to the placeholder, each one's other side kept as one term (`s += a + b` adds
    the one term a + b), 0.0 dropped. None if the placeholder is not on one such way."""
    terms = []
    while not (isinstance(e, Read) and e.tensor == _PLACE + r):
        if not isinstance(e, Add):
            return None
        pa, pb = bool(_placeholders(e.a)), bool(_placeholders(e.b))
        if pa == pb:
            return None
        terms.append(e.b if pa else e.a)
        e = e.a if pa else e.b
    return [t for t in reversed(terms) if t != Const(0.0)]


def _skeleton(e):
    """The shape of a term: its constructors and the tensors it reads, no index."""
    if isinstance(e, Read):
        return ("read", e.tensor)
    if isinstance(e, Const):
        return ("const",)
    if isinstance(e, core.Reduction):
        return (type(e).__name__, _skeleton(e.body), _skeleton(e.init))
    parts = [_skeleton(getattr(e, f)) for f in e.__dataclass_fields__ if isinstance(getattr(e, f), core.Expr)]
    return (type(e).__name__, *parts)


def _grouped(e, shape):
    """`e` as a sum of whole terms of the skeleton `shape` (0.0 dropped), or None."""
    if _skeleton(e) == shape:
        return [e]
    if e == Const(0.0):
        return []
    if isinstance(e, Add):
        a, b = _grouped(e.a, shape), _grouped(e.b, shape)
        return None if a is None or b is None else a + b
    return None


def _spec_groups(spec) -> bool:
    """Whether a reduction of the spec sums a body that is itself a sum (`sum[j](a + b)`):
    a loop adding `a + b` each trip is then proposed as that, not as its leaves."""
    found = []

    def look(x):
        if isinstance(x, core.Reduction) and isinstance(x.body, Add):
            found.append(x)
        for f in getattr(x, "__dataclass_fields__", ()):
            y = getattr(x, f)
            if isinstance(y, core.Expr):
                look(y)
    for d in spec.defs:
        look(d.body)
    return bool(found)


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
    """The paths from `head` to the next cutpoint. A path that reaches the head of a loop
    inside the one being read (`L.nested`) is continued through it (`_through`)."""
    paths = _raw(L, head, regs, cuts, shared_inv)
    if L.nested and L.expand:
        paths = _through(L, head, paths, cuts, shared_inv)
    return paths


def _raw(L, head, regs, cuts, shared_inv=None):
    return symbolic.explore(L.kernel, head, regs, cuts,
                            lambda: L.mem(shared_inv, derive=shared_inv is None))


def _through(L, head, paths, cuts, shared_inv):
    """Each path that ends at the head H of a loop inside the one being read (not `head`
    itself), continued through that loop and on from its way out, as one path: its
    conditions, stores, accesses and phase log joined. The inner loop is run one trip at
    a time (`L.nested[H]` has no invariant yet: the registers at its way out are what its
    last trip computes), or read once from its invariant (its stores over its own trip
    variable, its registers at the way out the invariant at its T)."""
    out, todo = [], list(paths)
    while todo:
        p = todo.pop(0)
        if p.end not in L.nested or p.end == head:
            out.append(p)
            continue
        H = p.end
        post, ilp = L.nested[H]
        saved = L.phase
        L.phase = saved + sum(1 for st in p.stores if st[0] == "bar")
        try:
            stores, log = [], []
            if ilp is None or not L.symbolic:
                regs = dict(p.regs)
                for _ in range(MAX_TRIPS):
                    q = _taken_path(L, _raw(L, H, regs, cuts | {post}, shared_inv), L.ctx)
                    stores += q.stores
                    log += q.log
                    regs = dict(q.regs)
                    if q.end == post:
                        break
                    if q.end != H:
                        raise NoProposal(f"loop at {H}: a trip ends at {q.end}")
                else:
                    raise NoProposal(f"loop at {H}: more than {MAX_TRIPS} trips")
            else:
                changed = _written(L.kernel, _reachable(L.kernel, H, {post}))
                iregs = {r: v for r, v in p.regs.items() if r not in changed}
                for r, q in ilp.ints.items():
                    iregs[r] = I(q, p.regs[r].w if r in p.regs and isinstance(p.regs[r], I) else 32)
                for r, e in ilp.floats.items():
                    iregs[r] = F(ints.canonical(e, L.R))
                trips = [q for q in _raw(L, H, iregs, cuts | {post}, shared_inv) if q.end in (H, post)]
                if not trips:
                    raise NoProposal(f"loop at {H}: no trip reaches its head or its way out")
                stores, log = list(trips[0].stores), list(trips[0].log)
                regs = {r: v for r, v in iregs.items()}
                for r, q in ilp.ints.items():
                    regs[r] = I(vc._sub_poly(q, {ilp.var: const(ilp.trips)}, L.R), iregs[r].w)
                for r, e in ilp.floats.items():
                    regs[r] = F(ints.canonical(core.subst(e, {ilp.var: IConst(ilp.trips)}), L.R))
            rest = [symbolic.Path(post, post, regs, [], [])] if post in cuts else _raw(L, post, regs, cuts, shared_inv)
        finally:
            L.phase = saved
        for q in rest:
            todo.append(symbolic.Path(p.start, q.end, q.regs, list(p.conds) + list(q.conds),
                                      list(p.stores) + stores + list(q.stores), list(p.bounds) + list(q.bounds),
                                      list(p.log) + log + list(q.log), reads=list(p.reads) + list(q.reads),
                                      gathers=list(p.gathers) + list(q.gathers)))
    return out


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


def _simulate(L, head, post, pre, carried_f, cuts, shared_at=None, ks=None, ctx=(), fast=None):
    """Run the loop one trip at a time from `pre`. Returns T, the registers on reaching
    the head at the trips read, each such trip's path (the last one leaves), and the trip
    numbers read: 0 .. T - 1, or (T solved, see `_fast`) a prefix 0 .. K - 1 and a few
    later trips. Shared loads read `shared_at(k)` on trip k, or an opaque value when it
    is None. `ks`: read exactly these trips (the numbers an earlier call returned; T is
    then ks[-1] + 1 if the last one leaves, else None). `fast`: (the integer registers
    carried, the registers the loop writes), which allows T to be solved for."""
    t0 = time.time()
    regs = dict(pre)
    for r in carried_f:
        regs[r] = _place(r)
    states, trips = [], []
    prefix = MAX_TRIPS if ks is None else _prefix(ks)
    k = 0
    while k < prefix:
        if time.time() - t0 > MAX_SECONDS:
            raise NoProposal(f"loop at {head}: more than {MAX_SECONDS} s to simulate")
        if ks is None and fast is not None and k == FAST_PREFIX:
            got = _fast(L, head, post, pre, carried_f, cuts, shared_at, ctx, states, regs, fast, t0)
            if got is not None:
                return got[0], states + got[1], trips + got[2], list(range(k)) + got[3]
        states.append(regs)
        inv = shared_at(k) if shared_at else None
        path = _taken_path(L, _explore(L, head, regs, cuts, inv), ctx)
        trips.append(path)
        if path.end == post:
            return k + 1, states, trips, list(range(k + 1))
        if path.end != head:
            raise NoProposal(f"loop at {head}: a trip ends at {path.end}")
        regs = dict(path.regs)
        for r in carried_f:
            regs[r] = _place(r)
        k += 1
    if ks is None:
        raise NoProposal(f"loop at {head}: more than {MAX_TRIPS} trips")
    if prefix == len(ks):
        return None, states, trips, list(ks)
    at = _extrapolate(pre, carried_f, states, fast)
    if at is None:
        raise NoProposal(f"loop at {head}: the integer registers are not linear over the first trips")
    for k in ks[prefix:]:
        regs = at(k)
        path = _taken_path(L, _explore(L, head, regs, cuts, shared_at(k) if shared_at else None), ctx)
        states.append(regs)
        trips.append(path)
    T = ks[-1] + 1 if trips[-1].end == post else None
    return T, states, trips, list(ks)


def _prefix(ks):
    """How many trip numbers lead `ks` as 0, 1, 2, ..."""
    return next((i for i, k in enumerate(ks) if k != i), len(ks))


def _lines(states, ints_c):
    """Each carried integer register as (v_0, v_1 - v_0) over `states` (trips 0, 1, ...),
    or None if one is not linear over them."""
    lines = {}
    for r in ints_c:
        vals = [s[r].p for s in states]
        if _linear(vals, var("\0k")) is None:
            return None
        lines[r] = (vals[0], vals[1] - vals[0])
    return lines


def _extrapolate(pre, carried_f, states, fast):
    """The registers on reaching the head at trip k, as `vc.verify` builds them from an
    invariant: each integer register carried at v_0 + k (v_1 - v_0), fitted to `states`
    (trips 0, 1, ...), each float carried a placeholder, any other register the loop
    writes left out, the rest as on entry. None if a carried integer is not linear."""
    if fast is None or len(states) < 2:
        return None
    ints_c, changed = fast
    lines = _lines(states, ints_c)
    if lines is None:
        return None
    base = {r: v for r, v in pre.items() if r not in changed}

    def at(k):
        """At trip k: a number, or a polynomial (a symbolic trip)."""
        regs = dict(base)
        for r, (v0, d) in lines.items():
            regs[r] = I(v0 + d * (const(k) if isinstance(k, int) else k), pre[r].w)
        for r in carried_f:
            regs[r] = _place(r)
        return regs
    return at


_TRIP = "\0trip"           # the trip, symbolic, while T is solved for


def _solve(L, head, post, at, cuts, K):
    """T from one trip read at a symbolic trip k in [0, N) (N growing up to MAX_FAST_TRIPS):
    the first k >= K at which the path that leaves is taken, decided over k as `vc.verify`
    decides a loop's iterations (`threads.decompose`). Its conditions must not depend on
    the thread. None when that cannot be decided (the caller then searches)."""
    saved = dict(L.loop_ranges)
    try:
        for N in (1 << 12, 1 << 16, 1 << 20, 1 << 24, MAX_FAST_TRIPS):
            if N <= K:
                continue
            L.with_loops({**saved, _TRIP: (0, N - 1)})
            first = []
            for p in _explore(L, head, at(var(_TRIP)), cuts):
                if p.end != post:
                    continue
                if not p.conds:
                    return None
                threads.check_vars(p.conds, {_TRIP}, "the trip")
                first += [max(lo, K) for (lo, hi), in threads.decompose(p.conds, [(_TRIP, N)], L.R) if hi >= K]
            if first:
                return min(first) + 1
    except (Unknown, NoProposal, uop.Refused):
        return None
    finally:
        L.with_loops(saved)
    return None


def _fast(L, head, post, pre, carried_f, cuts, shared_at, ctx, states, nxt, fast, t0):
    """T for a loop still going round after the trips in `states` (`nxt` the registers
    the last of them left), without running the trips between: the registers at trip k
    from the linear integer registers (`_extrapolate`), and the trip it leaves on solved
    for (`_solve`) or else searched for by reading single trips (doubling, then
    bisecting). Returns T, and the trips read
    after the prefix (one in the middle and the last two): their registers, paths and
    numbers; or None (run it one trip at a time instead). Each trip read is checked to
    give the integer registers predicted for the next. The search takes the loop to go
    round until it leaves; `vc.verify` checks that it does."""
    ints_c, _ = fast
    at = _extrapolate(pre, carried_f, states, fast)
    K = len(states)
    if at is None or any(nxt[r].p != at(K)[r].p for r in ints_c):
        return None

    def trip(k):
        if time.time() - t0 > MAX_SECONDS:
            raise NoProposal(f"loop at {head}: more than {MAX_SECONDS} s to simulate")
        path = _taken_path(L, _explore(L, head, at(k), cuts, shared_at(k) if shared_at else None), ctx)
        if path.end not in (head, post):
            raise NoProposal(f"loop at {head}: a trip ends at {path.end}")
        return path

    try:
        T = _solve(L, head, post, at, cuts, K)
        if T is None:                     # search: trip lo goes round; is hi the last trip?
            lo, hi = K - 1, K
            while trip(hi).end == head:
                lo, hi = hi, 2 * hi
                if hi >= MAX_FAST_TRIPS:
                    return None
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if trip(mid).end == head:
                    lo = mid
                else:
                    hi = mid
            T = hi + 1
        tail = sorted({k for k in (T // 2, T - 2, T - 1) if k >= K})
        paths = [trip(k) for k in tail]
    except (NoProposal, Unknown):
        return None
    for k, path in zip(tail, paths):
        if k == T - 1:
            if path.end != post:
                return None
        elif path.end != head or any(path.regs[r].p != at(k + 1)[r].p for r in ints_c):
            return None
    return T, [at(k) for k in tail], paths, tail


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
                found.append(vc._subst_expr(v, vc._invert(e, var(vc.ELEM), L.block_vars + L.inner_vars, R), R,
                                            rejoin=True))
            except Unknown:
                pass
        if len(found) != 1:
            raise NoProposal(f"loop at {head}: {len(found)} store sites of {buf} solve for its element")
        out.setdefault(ph, {})[buf] = found[0]
    return out


def _inner_invariants(L, head, pre, ints_inv, carried_f, cuts, mvar, ctx, T):
    """The invariants of the loops inside the loop at `head` (two levels), each read as any
    loop is, from the registers on reaching it at a symbolic trip of the outer loop (its
    integer invariant `ints_inv`): their trip variables `{mvar}_0`, `{mvar}_1`, ... Each
    must be reached by one path from the outer head or from the way out of the one before.
    Sets `L.nested` to them (`_through` then reads them once, symbolically)."""
    saved = dict(L.loop_ranges)
    L.with_loops({**saved, mvar: (0, T - 1)})
    regs = dict(pre)
    for r, p in ints_inv.items():
        regs[r] = I(p, pre[r].w)
    for r in carried_f:
        regs[r] = _place(r)
    found, seen = [], set()
    L.expand, L.inner_mode = False, True
    try:
        paths = [p for p in _raw(L, head, regs, cuts) if p.end in L.nested]
        while paths:
            if len(paths) != 1:
                raise NoProposal(f"loop at {head}: {len(paths)} paths reach the loops inside it")
            p = paths[0]
            H = p.end
            ipost, _ = L.nested[H]
            if H in seen:
                raise NoProposal(f"loop at {H} is reached twice inside the loop at {head}")
            seen.add(H)
            if any(_placeholders(v.e) for r, v in p.regs.items() if isinstance(v, F) and r in
                   _written(L.kernel, _reachable(L.kernel, H, {ipost}))):
                raise NoProposal(f"loop at {H}: changes a float the loop at {head} carries")
            ivar = f"{mvar}_{len(found)}"
            ilp, _, _ = infer_loop(L, H, L.loops_cfg[H], p.regs, cuts, ivar, _fresh(L.spec), ctx)
            if ilp.post != ipost:
                raise NoProposal(f"loop at {H}: leaves mid-trip, inside the loop at {head}")
            L.with_loops({**L.loop_ranges, ivar: (0, ilp.trips - 1)})
            found.append(ilp)
            changed = _written(L.kernel, _reachable(L.kernel, H, {ipost}))
            after = {r: v for r, v in p.regs.items() if r not in changed}
            for r, q in ilp.ints.items():
                after[r] = I(vc._sub_poly(q, {ivar: const(ilp.trips)}, L.R), p.regs[r].w)
            for r, e in ilp.floats.items():
                after[r] = F(ints.canonical(core.subst(e, {ivar: IConst(ilp.trips)}), L.R))
            rest = [symbolic.Path(ipost, ipost, after, [], [])] if ipost in cuts else _raw(L, ipost, after, cuts)
            paths = [q for q in rest if q.end in L.nested]
    finally:
        L.expand, L.inner_mode = True, False
    if seen != set(L.nested):
        raise NoProposal(f"loop at {head}: the loops inside it at {sorted(set(L.nested) - seen)} are not reached")
    L.nested = {h: (post, next(lp for lp in found if lp.head == h)) for h, (post, _) in L.nested.items()}
    L.inner_vars = tuple(lp.var for lp in found)
    return found


def _flat(kernel, head, post):
    """Whether no barrier is in the loop (the blocks from its head, its way out excluded)."""
    return not any(i.op[0] == "bar" for b in _reachable(kernel, head, {post} if post else set())
                   for i in kernel.blocks[b].instrs)


def _stored_contents(L, head, post, regs, cuts, mvar):
    """What a loop without a barrier leaves in each shared array it stores: at element ELEM,
    the value the one (trip, thread) pair whose store is ELEM stored, the pair solved from
    ELEM (`vc._invert`, a mixed-radix numbering of the trip and the block's threads). With
    several store sites (an unrolled `e += 4`), each site's solution is tried at every site:
    one that gives every site's value is proposed. vc checks every store against it and one
    writer per element over (trip, thread)."""
    paths = [p for p in _explore(L, head, regs, cuts) if p.end in (head, post)]
    if not paths:
        raise NoProposal(f"loop at {head}: no trip reaches the head or the way out")
    sites = {}
    for space, buf, e, val in paths[0].stores:
        if not space.startswith("shared@"):
            continue
        if _placeholders(val.e) or any(r.tensor.startswith("unresolved") for r in _reads(val.e)):
            raise NoProposal(f"loop at {head}: {buf} stores a value carried or loaded from shared memory")
        sites.setdefault(buf, []).append((e, val.e))
    if any(_shared_list(p) != _shared_list(paths[0]) for p in paths[1:]):
        raise NoProposal(f"loop at {head}: the paths of a trip store shared memory differently")
    digits = (mvar,) + L.block_vars
    out = {}
    for buf, mine in sites.items():
        size = int(np.prod(L.shapes[buf]))
        R = L.R.narrowed({vc.ELEM: (0, size - 1)})
        found = []
        for e, v in mine:
            lo, hi = L.R.of(e)
            Rk = L.R.narrowed({vc.ELEM: (max(lo, 0), min(hi, size - 1))})
            try:
                cand = vc._subst_expr(v, vc._invert(e, var(vc.ELEM), digits, Rk), Rk, R, rejoin=True)
            except (Unknown, KeyError):
                continue
            if mvar in vc._index_vars(cand) or any(t in vc._index_vars(cand) for t in L.block_vars):
                continue
            if all(_same(cand, e2, v2, L.R) for e2, v2 in mine):
                found.append(cand)
        if not found and len(mine) > 1:
            # an unrolled loop: U sites a trip, site k at the virtual trip t = U m + k
            cand = _merged_contents(L, mine, mvar, digits[1:], size)
            if cand is not None and all(_same(cand, e2, v2, L.R) for e2, v2 in mine):
                found.append(cand)
        if not found:
            raise NoProposal(f"loop at {head}: no store site of {buf} gives what the loop leaves there")
        out[buf] = found[0]
    return out


_VTRIP = "\0t"         # the virtual trip of an unrolled loop's store sites


def _retrip(p, mvar, U, k):
    """p, linear in the trip m at its top level (A m + rest, A divisible by U, m nowhere
    else), over the virtual trip t = U m + k: (A / U) t + rest - (A / U) k. None if not."""
    A, rest = 0, const(0)
    for mono, c in p.terms:
        if any(a.kind == "var" and a.name == mvar for a in mono):
            if mono != (ints.Atom("var", name=mvar),):
                return None
            A = c
            continue
        if any(a.kind != "var" and mvar in threads.poly_vars(a.arg) for a in mono):
            return None
        rest = rest + Poly.of({mono: c})
    if A % U:
        return None
    return const(A // U) * var(_VTRIP) + rest - const((A // U) * k)


def _merged_contents(L, mine, mvar, block_vars, size):
    """The sites of an unrolled loop as one site over the virtual trip t = U m + k (site k
    the k-th by its element's constant): each site's element and value, written over t,
    must be one element and one value; that site is then inverted from ELEM. None if not."""
    U = len(mine)
    A = next((c for mono, c in mine[0][0].terms if mono == (ints.Atom("var", name=mvar),)), 0)
    if not A or A % U:
        return None
    offs = [e.d().get((), 0) for e, _ in mine]
    o0, step = min(offs), A // U
    ks = [(o - o0) // step if (o - o0) % step == 0 else None for o in offs]
    if sorted(k for k in ks if k is not None) != list(range(U)):
        return None
    T = L.R.of(var(mvar))[1] + 1
    Rt = L.R.narrowed({_VTRIP: (0, U * T - 1)})
    elems, values = set(), set()
    for (e, v), k in zip(mine, ks):
        et = _retrip(e, mvar, U, k)
        if et is None:
            return None
        try:
            vt = core.map_index(v, lambda x, k=k: _retrip_i(x, mvar, U, k, L.R, Rt))
            vt = ints.canonical(vt, Rt)
        except (Unknown, KeyError, ValueError):
            return None
        elems.add(et)
        values.add(vt)
    if len(elems) != 1 or len(values) != 1:
        return None
    (et,), (vt,) = elems, values
    R = Rt.narrowed({vc.ELEM: (0, size - 1)})
    try:
        sigma = vc._invert(et, var(vc.ELEM), (_VTRIP,) + tuple(block_vars), R)
        cand = vc._subst_expr(vt, sigma, R, rejoin=True)
    except (Unknown, KeyError):
        return None
    if _VTRIP in vc._index_vars(cand) or mvar in vc._index_vars(cand) or \
            any(t in vc._index_vars(cand) for t in block_vars):
        return None
    return cand


def _retrip_i(x, mvar, U, k, R, Rt):
    p = _retrip(ints.from_iexpr(x, R), mvar, U, k)
    if p is None:
        raise ValueError("not linear in the trip")
    return ints.to_iexpr(p)


def _shared_list(p):
    return [(b, e, val.e) for space, b, e, val in p.stores if space.startswith("shared@")]


def _same(contents, e, value, R):
    """Whether `contents` at element e is `value` (both in normal form under R)."""
    try:
        got = ints.canonical(core.subst(contents, {vc.ELEM: ints.to_iexpr(e)}), R)
        return got == ints.canonical(value, R)
    except (Unknown, KeyError):
        return False


def _reads(e):
    found = []
    core.map_reads(e, lambda r: found.append(r) or r, lambda r: r)
    return found


def _at_trip(L, shared, mvar, k):
    """The phase invariants with the trip variable at k, as the memory reads them."""
    at = {ph: {buf: core.subst(f, {mvar: IConst(k)}) for buf, f in arrays.items()} for ph, arrays in shared.items()}
    return vc.phase_contents(at, {v for v in L.tv if vc.grid_var(v)})


def _linear(values: list[Poly], m: Poly, ks=None) -> Poly | None:
    """v_0 + k (v_1 - v_0) at each trip k read (`ks`, a prefix from 0; default 0, 1, ...)."""
    ks = range(len(values)) if ks is None else ks
    v0 = values[0]
    d = values[1] - v0 if len(values) > 1 else const(0)
    for k, v in zip(ks, values):
        if v != v0 + d * const(k):
            return None
    return v0 + d * m


def _norms():
    """The forms terms are compared in: closed as they are; then also with their index
    chains in one normal form (`fold_sums.norm_index`)."""
    return (fold_sums.close, lambda t: fold_sums.norm_index(fold_sums.close(t)))


def _strip0(e):
    """`e` with each `x + 0` in an index written `x`."""
    def f(x):
        if isinstance(x, IBin):
            a, b = f(x.a), f(x.b)
            if x.op == "+" and b == IConst(0):
                return a
            return IBin(x.op, a, b)
        return x
    return core.map_index(e, f)


def _adds(body, j, start, terms, norm) -> bool:
    """The instances start .. start + len(terms) - 1 of body are `terms` (in form `norm`),
    as multisets."""
    got = Counter(norm(core.subst(body, {j: IConst(start + i)})) for i in range(len(terms)))
    return got == Counter(terms)


def _fit_reduction(kind, terms_per_trip, j, ks=None):
    """The body f(j) whose instances U k .. U k + U - 1 are the terms of trip k, U the terms
    per trip, `ks` the trip numbers read (a prefix 0 .. K - 1, maybe later trips). Fitted
    on the prefix, checked on every trip read. Returns (body, U, the form the terms are
    compared in), or (None, 0, None)."""
    ks = list(range(len(terms_per_trip))) if ks is None else ks
    U = len(terms_per_trip[0])
    if U == 0 or any(len(t) != U for t in terms_per_trip):
        return None, 0, None
    K = _prefix(ks)
    for norm in _norms():
        per = [[norm(t) for t in trip] for trip in terms_per_trip]
        terms = [t for trip in per[:K] for t in trip]
        if len(terms) == 1 and len(per) == 1:
            if _mentions(terms[0], j):
                return None, 0, None
            return terms[0], U, norm
        # each guess, best first (the groups of U terms reveal a permuted rank: `fits`)
        for body in fold_sums.fits(terms, j, unit=U):
            body = _strip0(body)
            if j in fold_sums._names(body, inner_only=True):
                return None, 0, None
            if all(_adds(body, j, U * k, trip, norm) for k, trip in zip(ks, per)):
                return body, U, norm
    return None, 0, None


def _fold_init(init, terms_per_trip, j, norm=fold_sums.close, shape=None):
    """When the value on entry is the first instances of the loop's own body: a sum of
    terms (nvcc's straight-line head before a remainder loop), or a sum over its first n0
    instances (an earlier loop's, which this one continues). That body and n0, else None.
    `terms_per_trip` are the terms of trips 0, 1, ..., compared in form `norm`."""
    flat = [norm(t) for trip in terms_per_trip for t in trip]
    size = None
    if isinstance(init, Sum):
        size = init.size if isinstance(init.size, int) else fold_sums.close_i(init.size)
    if isinstance(init, Sum) and init.init == Const(0.0) and isinstance(size, (int, IConst)):
        n0 = size if isinstance(size, int) else size.value
        body = core.subst(init.body, {init.var: IVar(j)}) if init.var != j else init.body
        ok = bool(flat) and not _placeholders(init) and _adds(body, j, n0, flat, norm)
        return (body, n0) if ok else None
    lead = ([x for x in fold_sums.leaves(init) if x != Const(0.0)] if shape is None else
            _grouped(init, shape))
    if not lead or _placeholders(init):
        return None
    terms = [norm(t) for t in lead] + flat
    for body in fold_sums.fits(terms, j):
        body = _strip0(body)
        if _adds(body, j, 0, terms, norm):
            return body, len(lead)
    return None


# --- a value carried as a recurrence of the spec (`recur`, a `core.Scan` def) --------------

MAX_PEEL = 4096           # applications of a step peeled off one value at most


def _scans(spec):
    """The recurrences of the spec: defs whose body is a `Scan` (row axis first)."""
    return [d for d in spec.defs if isinstance(d.body, core.Scan) and d.vars]


def _f32_eq(a, b) -> bool:
    """Two constants that name one binary32 value (the PTX side holds 0.9 as its f32).
    Untrusted: `vc` compares the claim's constants by its own rules."""
    return a == b or float(np.float32(a)) == float(np.float32(b))


def _ac_items(e, cls):
    """The operands of the maximal tree of `cls` (Add or Mul) at e, left to right."""
    out, stack = [], [e]
    while stack:
        x = stack.pop()
        if isinstance(x, cls):
            stack += (x.b, x.a)
        else:
            out.append(x)
    return out


def _ac_same(a, b) -> bool:
    """a and b are one value up to the order and grouping of their sums and products."""
    if a is b or a == b:
        return True
    for cls in (Add, Mul):
        if isinstance(a, cls) and isinstance(b, cls):
            xs, ys = _ac_items(a, cls), _ac_items(b, cls)
            if len(xs) != len(ys):
                return False
            for x in xs:
                i = next((i for i, y in enumerate(ys) if _ac_same(x, y)), None)
                if i is None:
                    return False
                ys.pop(i)
            return True
    return False


class _Unify:
    """Matches a step (or base) of a recurrence, a template over the def's variables, against
    a concrete value: sums and products as multisets (+ and * are associative and commutative
    over the reals), constants as binary32, `Prev` matching any value (one value for all of
    them). Binds the row variable, the other axes' variables (index expressions) and the
    value the step was applied to. Untrusted: a match only shapes a proposal."""

    def __init__(self, row, rest):
        self.row, self.rest = row, tuple(rest)

    def run(self, t, e, binds=None):
        return self.expr(t, e, dict(binds or {}))

    def expr(self, t, e, b):
        if isinstance(t, core.Prev):
            return self.prev(t, e, b)
        if isinstance(t, Const):
            return b if isinstance(e, Const) and _f32_eq(t.value, e.value) else None
        if isinstance(t, Read):
            if not isinstance(e, Read) or e.tensor != t.tensor or len(e.idx) != len(t.idx):
                return None
            for ti, ei in zip(t.idx, e.idx):
                b = self.index(ti, ei, b)
                if b is None:
                    return None
            return b
        if isinstance(t, (Add, Mul)):
            if not isinstance(e, type(t)):
                return None
            return self.bag(_ac_items(t, type(t)), _ac_items(e, type(t)), b, type(t))
        if isinstance(t, core.Neg):
            return self.expr(t.a, e.a, b) if isinstance(e, core.Neg) else None
        if isinstance(t, core.Fn):
            return self.expr(t.a, e.a, b) if isinstance(e, core.Fn) and e.name == t.name else None
        return b if t == e else None

    def prev(self, t, e, b):
        if tuple(t.idx) != tuple(IVar(v) for v in self.rest):
            return None                     # the row before at other indices: not one register
        if "\0prev" in b:
            return b if _ac_same(b["\0prev"], e) else None
        return {**b, "\0prev": e}

    def bag(self, ts, es, b, cls):
        """Each template operand matched to a distinct operand of e (backtracking); a `Prev`
        among them, matched last, takes the rest: one operand, or (the value the step was
        applied to is itself a tree of `cls`, flattened into this one) several."""
        wild = [t for t in ts if isinstance(t, core.Prev)]
        if len(wild) > 1 or (len(es) != len(ts) and not wild) or len(es) < len(ts):
            return None
        ts = [t for t in ts if not isinstance(t, core.Prev)] + wild
        return self._bag(ts, list(es), b, cls)

    def _bag(self, ts, es, b, cls):
        if not ts:
            return b if not es else None
        t, rest = ts[0], ts[1:]
        if isinstance(t, core.Prev) and not rest:
            if not es:
                return None
            value = es[0]
            for x in es[1:]:
                value = cls(value, x)
            return self.prev(t, value, b)
        for i, e in enumerate(es):
            got = self.expr(t, e, b)
            if got is not None:
                got = self._bag(rest, es[:i] + es[i + 1:], got, cls)
                if got is not None:
                    return got
        return None

    def index(self, t, e, b):
        if isinstance(t, IVar) and (t.name == self.row or t.name in self.rest):
            if t.name in b:
                return b if b[t.name] == e else None
            return {**b, t.name: e}
        if isinstance(t, IConst):
            e = fold_sums.close_i(e)
            return b if isinstance(e, IConst) and e.value == t.value else None
        if isinstance(t, IBin):
            if not isinstance(e, IBin) or e.op != t.op:
                return None
            b = self.index(t.a, e.a, b)
            return None if b is None else self.index(t.b, e.b, b)
        return b if t == e else None


def _row_of(b, row):
    """The row a match bound, as a number, or None."""
    x = b.get(row)
    x = fold_sums.close_i(x) if x is not None else None
    return x.value if isinstance(x, IConst) else None


def _peel(u, d, e):
    """e as the step of recurrence d applied once: (the value it was applied to, the row, the
    other axes' bindings), or None."""
    b = u.run(d.body.step, e)
    if b is None or "\0prev" not in b:
        return None
    r = _row_of(b, u.row)
    if r is None:
        return None
    return b["\0prev"], r, {v: b[v] for v in u.rest if v in b}


def _peel_all(u, d, e, stop):
    """Peel the step off e until `stop(x)`: the rows, innermost first, the bindings, and the
    value reached. None if a step does not match, or the bindings of two steps differ."""
    rows, binds = [], {}
    while not stop(e):
        if len(rows) >= MAX_PEEL:
            return None
        got = _peel(u, d, e)
        if got is None:
            break
        e, r, b = got
        for v, x in b.items():
            if binds.setdefault(v, x) != x:
                return None
        rows.append(r)
    return rows[::-1], binds, e


def _fit_recur(spec, r, init, outs, kss, mvar):
    """The invariant of a float register carried as a recurrence of the spec: on entry to
    trip m it holds row base + U m of `d` (a `Scan` def) at the thread's indices `idx`, read
    as `d[base + U m, *idx]`. Each trip read must apply d's step U times to the value it
    entered with (the placeholder), at rows base + U k .. base + U k + U - 1; the value on
    entry must be d's base at idx, or a row of d itself (an earlier loop's way out), with
    the steps of rows 0 (or that row) .. base - 1 applied to it (a straight-line head).
    None if no recurrence of the spec gives that. Untrusted: `vc.verify` checks entry, step
    and exit as for any proposal."""
    place = _place(r).e
    for d in _scans(spec):
        u = _Unify(d.vars[0], d.vars[1:])
        rows_per, binds = [], {}
        for o in outs:
            got = _peel_all(u, d, o.e, lambda x: x == place)
            if got is None or got[2] != place or not got[0]:
                break
            rows, b, _ = got
            if any(binds.setdefault(v, x) != x for v, x in b.items()):
                break
            rows_per.append(rows)
        else:
            if not rows_per:
                continue
            U, base = len(rows_per[0]), rows_per[0][0]
            if any(rows != list(range(base + U * k, base + U * k + U)) for k, rows in zip(kss, rows_per)):
                continue
            entry = _recur_entry(u, d, init, base, binds)
            if entry is None:
                continue
            idx = tuple(entry[v] for v in d.vars[1:])
            m = IVar(mvar)
            row = IBin("*", IConst(U), m) if U != 1 else m
            row = IBin("+", row, IConst(base)) if base else row
            return Read(d.name, (row,) + idx)
    return None


def _recur_entry(u, d, init, base, binds):
    """The bindings of d's other axes on entry, when `init` is row `base` of d: its step
    peeled off down to d's base (rows 0 .. base - 1), or down to a read of d at a row
    (an earlier loop's way out). None if not."""
    def anchored(x):
        return isinstance(x, Read) and x.tensor == d.name
    got = _peel_all(u, d, init, anchored)
    if got is None:
        return None
    rows, b, e = got
    for v, x in b.items():
        if binds.setdefault(v, x) != x:
            return None
    if anchored(e):
        r0 = fold_sums.close_i(e.idx[0])
        if not isinstance(r0, IConst) or len(e.idx) != len(d.vars):
            return None
        for v, x in zip(d.vars[1:], e.idx[1:]):
            if binds.setdefault(v, x) != x:
                return None
        start = r0.value
    else:
        b0 = u.run(core.subst(d.body.base, {d.vars[0]: IConst(0)}), e, binds)
        if b0 is None or "\0prev" in b0:
            return None
        binds = {v: x for v, x in b0.items() if v != d.vars[0]}
        start = 0
    if rows != list(range(start, start + len(rows))) or start + len(rows) != base:
        return None
    if any(v not in binds for v in d.vars[1:]):
        return None
    return binds


def _fresh(spec, base="j"):
    taken = set()
    for d in spec.defs:
        taken |= set(d.vars) | fold_sums._names(d.body)
    k = 0
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


def infer_loop(L, head, body, pre, cuts, mvar, jvar, ctx=()):
    """The invariant of one loop: first with T solved after FAST_PREFIX trips; when that
    proposal is not found and the loop is short enough, again one trip at a time."""
    try:
        return _infer_loop(L, head, body, pre, cuts, mvar, jvar, ctx, fast=True)
    except NoProposal as exc:
        T = getattr(exc, "sampled", None)
        if T is None or T > MAX_TRIPS:
            raise
    return _infer_loop(L, head, body, pre, cuts, mvar, jvar, ctx, fast=False)


def _infer_loop(L, head, body, pre, cuts, mvar, jvar, ctx, fast):
    kernel = L.kernel
    post = _post(kernel, body)
    # a loop inside another: what it carries is what its own trips write (the outer loop's
    # registers written after it are the outer loop's)
    after = _reachable(kernel, head, {post}) if L.inner_mode else _reachable(kernel, head)
    written = _written(kernel, after)
    changed = _written(kernel, body)
    # a predicate the loop writes holds no invariant: vc refuses a read of it before its write
    carried = [r for r in sorted(pre) if r in written and isinstance(pre[r], (I, F))]
    carried_f = [r for r in carried if isinstance(pre[r], F) and r in changed]
    ints_c = [r for r in carried if isinstance(pre[r], I)]
    hint = (ints_c, changed) if fast else None
    T, states, trips, ks = _simulate(L, head, post, pre, carried_f, cuts | {post}, ctx=ctx, fast=hint)
    try:
        return _invariant(L, head, post, pre, cuts, mvar, jvar, ctx, carried, carried_f, changed,
                          T, states, trips, ks, hint)
    except NoProposal as exc:
        if len(ks) < T:               # read only some trips: the caller may read them all
            exc.sampled = T
        raise


def _invariant(L, head, post, pre, cuts, mvar, jvar, ctx, carried, carried_f, changed, T, states, trips, ks, hint):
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
        inv = _linear(vals, M, ks if len(ks) == len(vals) else None)
        if inv is None:
            raise NoProposal(f"loop at {head}: {r} is not linear in the trip ({vals[:3]} ...)")
        ints_inv[r] = inv
        if exit_path.regs[r].p != vc._sub_poly(inv, {mvar: const(T)}, L.R):
            through = False
    shared, stored = {}, {}
    if L.nested and head not in L.nested:
        # loops inside this one: their invariants, this loop's trip variable in scope
        L.inner_found = _inner_invariants(L, head, pre, ints_inv, carried_f, cuts, mvar, ctx, T)
    if L.inner_mode:
        pass                          # a loop inside another: its stores are the outer loop's
    elif any(sp.startswith("shared@") for p in trips for sp, *_ in p.stores) and _flat(L.kernel, head, post):
        # no barrier in the loop: what its trips store across (trip, thread) is what it leaves.
        # Reached under a guard on the grid variables only, whole CTAs run it (vc.verify
        # holds what it leaves only on the paths under that guard)
        bs = L.boxes(ctx)
        if bs is not None and not vc._block_uniform(bs, L.tvars):
            raise NoProposal(f"loop at {head}: shared memory in a loop only some threads reach")
        if not through:
            raise NoProposal(f"loop at {head}: stores shared memory and leaves mid-trip")
        saved = dict(L.loop_ranges)
        L.with_loops({**saved, mvar: (0, T - 1)})
        regs = dict(pre)
        for r, p in ints_inv.items():
            regs[r] = I(p, pre[r].w)
        for r in carried_f:
            regs[r] = _place(r)
        try:
            stored = _stored_contents(L, head, post, regs, cuts | {post}, mvar)
        finally:
            L.with_loops(saved)
    elif any(sp.startswith("shared@") for p in trips for sp, *_ in p.stores):
        if L.boxes(ctx) is not None:
            raise NoProposal(f"loop at {head}: shared memory in a loop only some threads reach")
        L.with_loops({**L.loop_ranges, mvar: (0, T - 1)})
        regs = dict(pre)
        for r, p in ints_inv.items():
            regs[r] = I(p, pre[r].w)
        for r in carried_f:
            regs[r] = _place(r)
        L.symbolic = True             # loops inside: read once, from their invariants
        try:
            shared = _shared_invariants(L, head, post, regs, cuts | {post}, mvar)
        finally:
            L.symbolic = False
        T2, states, trips, ks2 = _simulate(L, head, post, pre, carried_f, cuts | {post},
                                           lambda k: _at_trip(L, shared, mvar, k), ks, ctx, hint)
        if T2 != T or ks2 != ks or trips[-1].end != exit_path.end or any(
                p.end != head for p in trips[:-1]):
            raise NoProposal(f"loop at {head}: the trips differ once shared memory is read")
    for r in carried:
        if not isinstance(pre[r], F):
            continue
        init = pre[r].e
        if r not in changed:
            floats_inv[r] = init
            continue
        outs = [p.regs[r] for p in (trips if through else trips[:-1])]
        kss = ks if through else ks[:-1]
        if not outs or not all(isinstance(o, F) for o in outs):
            raise NoProposal(f"loop at {head}: {r} is not a float on every trip")
        for kind, split in (("sum", _sum_terms), ("max", _max_terms)):
            per = [split(o.e, r) for o in outs]
            if all(p is not None for p in per):
                break
        else:
            # a recurrence of the spec (`recur`): the register holds one of its rows
            rec = _fit_recur(L.spec, r, init, outs, kss, mvar)
            if rec is None:
                raise NoProposal(f"loop at {head}: {r} is neither a running sum nor a running maximum, "
                                 "nor a recurrence of the spec")
            floats_inv[r] = rec
            continue
        shape = None                  # the skeleton of a whole term, when the trips add whole sums
        if kind == "sum" and _spec_groups(L.spec):
            spine = [_spine_terms(o.e, r) for o in outs]
            shapes = {_skeleton(t) for trip in (spine if all(x is not None for x in spine) else [[None]])
                      for t in trip if t is not None}
            if all(x for x in spine if x is not None) and None not in spine and len(shapes) == 1 and \
                    spine != per and isinstance(spine[0][0], Add):
                per, shape = spine, shapes.pop()
        jv, taken, i = jvar, set().union(*(fold_sums._names(t) for trip in per for t in trip)), 0
        while jv in taken:            # the sum's variable is named by none of its terms
            i += 1
            jv = f"{jvar}_{i}"
        f, U, norm = _fit_reduction(kind, per, jv, kss)
        if f is None and kind == "sum" and init != Const(0.0) and per and per[0] and \
                all(len(t) == len(per[0]) for t in per):
            # the terms alone fit no body (one short trip: x[4] twice), but they continue
            # the sum the value on entry already is (an unrolled loop before a remainder)
            K, U = _prefix(kss), len(per[0])
            for nm in _norms():
                whole = _fold_init(init, per[:K], jv, nm, shape)
                if whole is not None and all(_adds(whole[0], jv, whole[1] + U * k, [nm(t) for t in trip], nm)
                                             for k, trip in zip(kss, per)):
                    f, norm = whole[0], nm
                    break
        if f is None:
            raise NoProposal(f"loop at {head}: the terms of {r} are not one body over the trips")
        n = IBin("*", IConst(U), m) if U != 1 else m
        if kind == "sum":
            s = Sum(jv, n, f)
            K = _prefix(kss)
            whole = _fold_init(init, per[:K], jv, norm, shape) if init != Const(0.0) else None
            if whole is not None and not all(   # each trip read adds the next instances of it
                    _adds(whole[0], jv, whole[1] + U * k, [norm(t) for t in trip], norm)
                    for k, trip in zip(kss, per)):
                whole = None
            if whole is not None:     # the terms added before the loop are its first instances
                g, n0 = whole
                s = Sum(jv, IBin("+", IConst(n0), n), g)
            floats_inv[r] = s if init == Const(0.0) or whole is not None else Add(init, s)
        else:
            floats_inv[r] = Max(jv, n, f, init)
    if not through:
        if T < 2:
            raise NoProposal(f"loop at {head}: one trip, left mid-trip")
        post = None
    return vc.Loop(head, mvar, T, ints_inv, floats_inv, post=post, shared=shared, stored=stored), states, trips


def _readable(lp, R):
    """Refuse, as no proposal, a float invariant `vc.verify` cannot put in normal form: an
    index such as j // 28 of a reduction's own variable j has no range in `ints.canonical`
    (it ranges the launch's and the loops' variables only), and vc.verify would stop
    there with a KeyError instead of a refusal. Lifts itself once ints.canonical gives a
    reduction's variable its range [0, size - 1] in its body."""
    for r, e in lp.floats.items():
        try:
            ints.canonical(e, R)
        except KeyError as exc:
            raise NoProposal(f"loop at {lp.head}: the invariant of {r} indexes by {exc} (a reduction's "
                             "own variable), which ints.canonical gives no range") from exc


def propose(kernel, spec, *, grid, block, names, scratch_in=None, scratch_out=None, devices=None) -> list:
    """The loops to pass to `vc.verify` for this launch, or NoProposal. `scratch_in`
    (name -> `vc._Scratch`) and `scratch_out` (name -> shape) as `vc.verify` takes them: a
    scratch read is the value its one writer stored, a scratch store is like any store."""
    try:
        return _propose(kernel, spec, grid, block, names, scratch_in, scratch_out, devices)
    except (NoProposal, Unknown):
        raise
    except uop.Refused as exc:
        raise NoProposal(f"an instruction in the loop is refused: {exc}") from exc
    except Exception as exc:       # a proposer bug only loses the proposal, never a refusal
        raise NoProposal(f"proposer error {type(exc).__name__}: {exc}") from exc


def _propose(kernel, spec, grid, block, names, scratch_in, scratch_out=None, devices=None):
    known = {i.name for i in spec.inputs} | {d.name for d in spec.defs}
    known |= set(scratch_in or ()) | set(scratch_out or ())
    known |= set(devices.flags) if devices is not None else set()
    unknown = sorted({b for b in names.values() if isinstance(b, str) and b not in known})
    if unknown:
        raise NoProposal(f"buffer {', '.join(unknown)} is neither in the spec nor a scratch buffer")
    loops_cfg = natural_loops(kernel)
    if not loops_cfg:
        return []
    inner_of = {h: [h2 for h2 in loops_cfg if h2 != h and h2 in body] for h, body in loops_cfg.items()}
    for h, inner in inner_of.items():
        deep = [h2 for h2 in inner if inner_of[h2]]
        if deep:            # two levels at most: an outer loop, and loops inside it with none inside
            raise NoProposal(f"loop at {h} has a loop inside ({', '.join(deep)}) that has a loop inside")
    L = _Launch(kernel, spec, grid, block, names, scratch_in, scratch_out, devices)
    L.loops_cfg = loops_cfg
    heads = set(loops_cfg)
    proposed, done = [], set()
    pending = []
    reached = {}                       # loop head -> the thread boxes of each arrival so far

    def reach(paths, ctx=(), phase=0, held=None):
        """The loops these paths reach, with the conditions under which they do: those no
        thread takes are dead (nothing is proposed); a guard leaves boxes of threads. With
        each, the phase it is reached in and what shared memory holds (as vc.verify)."""
        for p in paths:
            conds = tuple(ctx) + tuple(p.conds)
            if L.boxes(conds) == [] or p.end == "ret":
                continue
            # reached again (by threads apart from the first: vc.verify runs the loop for
            # each): the same invariant, the way on from it explored again. Threads in common
            # with an earlier arrival (a cycle through the head the CFG walk did not cut)
            # would be explored without end: no proposal.
            mine = vc._box_dicts(L.boxes(conds), L.tvars)
            for other in reached.setdefault(p.end, []):
                if any(threads.overlap(x, y) for x in mine for y in other):
                    raise NoProposal(f"loop at {p.end} is reached twice by one thread")
            if len(reached[p.end]) >= MAX_ARRIVALS:
                raise NoProposal(f"loop at {p.end} is reached by more than {MAX_ARRIVALS} paths")
            reached[p.end].append(mine)
            bars = sum(1 for st in p.stores if st[0] == "bar")
            pending.append((p.end, p.regs, conds, phase + bars, dict(held or {})))

    def explore_from(start, regs, phase, held):
        L.phase, L.held = phase, held
        try:
            return _explore(L, start, regs, heads)
        finally:
            L.phase, L.held = 0, {}

    reach(_explore(L, kernel.entry, {}, heads))
    epoch = 0
    by_head = {}                       # head -> (its proposal, the trips read at its first arrival)
    while pending:
        head, pre, ctx, phase, held = pending.pop(0)
        done.add(head)
        flat = _flat(kernel, head, _post(kernel, loops_cfg[head]))
        if head in by_head:
            # a later arrival: the invariant proposed at the first (vc.verify checks it here)
            lp, trips = by_head[head]
            if lp.stored or lp.shared or lp.post is None:
                raise NoProposal(f"loop at {head} is reached twice, and leaves shared memory or leaves mid-trip")
        else:
            mvar = f"m{len(proposed)}" if len(loops_cfg) > 1 else "m"
            L.phase, L.held = (phase, held) if flat else (0, {})
            L.nested = {h2: (_post(kernel, loops_cfg[h2]), None) for h2 in inner_of[head]}
            L.ctx, L.inner_found, L.inner_vars = ctx, [], ()
            try:
                lp, states, trips = infer_loop(L, head, loops_cfg[head], pre, heads, mvar, _fresh(spec), ctx)
                inner_found = list(L.inner_found)
            finally:
                L.phase, L.held = 0, {}
                L.nested, L.inner_found, L.inner_vars = {}, [], ()
            if inner_of[head] and len(inner_found) != len(inner_of[head]):
                raise NoProposal(f"loop at {head}: no invariant for the loops inside it")
            L.with_loops({**L.loop_ranges, mvar: (0, lp.trips - 1)})
            _readable(lp, L.R)
            proposed.append(lp)
            proposed.extend(inner_found)
            by_head[head] = (lp, trips)
        mvar = lp.var
        flat = flat and not lp.shared
        if flat:
            phase_out, held_out = phase, dict(held)
            for buf, f in vc.phase_contents({0: lp.stored}, {v for v in L.tv if vc.grid_var(v)}).get(0, {}).items():
                held_out[buf] = (f, phase)
        else:
            epoch += 1 << 20
            phase_out, held_out = epoch, {}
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
            reach([symbolic.Path(lp.post, lp.post, after, [], [])], ctx, phase_out, held_out)
        else:
            reach(explore_from(lp.post, after, phase_out, held_out), ctx, phase_out, held_out)
    return proposed
