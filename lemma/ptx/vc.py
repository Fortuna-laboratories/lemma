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

from collections import Counter
import dataclasses
import math
import re
import os
import sys
from dataclasses import dataclass, field

import numpy as np

from lemma import core, prove
from lemma.core import Def, IBin, IConst, IVar, Input, Program
from . import bitproof
from . import fold_sums
from . import ints
from . import literal
from .ints import Poly, Ranges, Unknown, const, var
from . import symbolic
from .symbolic import F, I, P
from . import threads


# The device variable of a launch on several GPUs, named as the shard_map reader names a
# mesh coordinate (`stablehlo.define_on_devices`, docs/xla.md): u0 is the rank.
DEVICE_VAR = "u0"


def grid_var(v: str) -> bool:
    """A thread coordinate that tells CTAs apart: the grid's, and the device's (each rank's
    CTAs are distinct CTAs, which share no memory a barrier orders)."""
    return v.startswith("b") or v == DEVICE_VAR


@dataclass(frozen=True)
class Devices:
    """One kernel launched on every rank `u0 < n`, with the host synchronizing the ranks
    before the launch and after it (events or a device sync): no flag, fence or wait in
    the kernel. It is verified as one launch whose threads have one more coordinate, u0.

    `ranks` maps a pointer parameter to the rank whose memory it points at, an index
    expression over u0 (`// lemma: peer`), and every other pointer parameter bound to a
    sharded buffer to u0 itself. A sharded buffer (`// lemma: sharded`) is one spec tensor
    whose leading axis splits into n equal blocks, rank r holding block r: the parameter's
    address is the buffer's base plus r blocks. A rank's own definition is a tensor with
    the rank as its leading axis (u0, blocks of one), as the shard_map reader writes it.
    Every other buffer is replicated: one tensor, the same values on every rank."""
    n: int
    ranks: dict = field(default_factory=dict)     # parameter -> core.IExpr over u0
    # Flag buffers (multi-GPU step 2, MULTI_GPU_STEP2.md): name -> (flags on each rank,
    # their value when the module is called, the epoch parameter or None). A flag buffer
    # is split by rank as a sharded buffer is (a pointer to it is moved by `ranks`), is no
    # spec tensor, and proves nothing by itself: `_check_sync` reads its releases and waits.
    flags: dict = field(default_factory=dict)
    # What every flag may hold when this launch starts: flag buffer -> `Held`, carried by
    # `verify_launches` from the launches before it. Empty: the module's start (`Held.start`).
    held: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Epoch:
    """A by-value `unsigned` parameter that is the epoch of flag buffer `flag`
    (`// lemma: flag ... epoch P`): bound to one variable e over [init + 1, 2^32 - 1 - top],
    held in a register as e + `offset`, so that one VC covers every call. `offset` is C of a
    `// lemma: epoch P+C for KERNEL` line, else 0; `top` is the largest offset of the
    module. Trusted (the host): e is above `init` on the first call, the host passes e + C
    to the kernel of an epoch line, and every later call's e is above e + top of the call
    before (no wrap)."""
    flag: str
    offset: int = 0


@dataclass(frozen=True)
class Held:
    """What every flag of a buffer may hold when a launch starts. `values` None: every flag
    is below the epoch e (the module's first launch on an epoch buffer: the host's init
    on the first call, else at most e + top of the call before, below this call's e).
    Else every flag holds one of `values` (Polys over the epoch variable): the host's
    `init` (no epoch: reset before every call), or the values the last launch on the
    buffer released (each flag released exactly once there). `by` names who left them;
    `top` is the module's largest epoch offset (the epoch's range)."""
    values: tuple | None
    by: str
    top: int = 0

    @staticmethod
    def start(init, epoch, top=0):
        if epoch is not None:
            return Held(None, "the host's init or the call before", top)
        return Held((const(init),), f"the host (init {init})", top)


def device_axis(devices, kernel, names, shapes, nbytes, ranges, thread_vars, params):
    """Add the device coordinate u0 to a launch's threads and bind each pointer parameter
    to one rank's block of a sharded or flag buffer: the block's own base, a variable
    `@buf~p`, since each rank's block is its own allocation on its own GPU. The blocks, for
    `symbolic._Mem.blocks`: `buf~p` -> (buf, the rank, a Poly over u0, the block's
    elements, p). An access through p is then the buffer's element rank * block + offset,
    with the offset checked to stay inside the block (per path, every thread and rank):
    an access past a block's end is past another GPU's allocation, not in the next rank's
    block."""
    blocks = {}
    if devices is None:
        return blocks
    if devices.n < 2:
        raise Unknown(f"a launch on {devices.n} ranks")
    if DEVICE_VAR in ranges:
        raise Unknown(f"{DEVICE_VAR} is already a variable of the launch")
    ranges[DEVICE_VAR] = (0, devices.n - 1)
    thread_vars.insert(0, (DEVICE_VAR, devices.n))
    R = Ranges(ranges)
    pointers = {p for p, _ in kernel.params if isinstance(names[p], str)}
    for p, rank in devices.ranks.items():
        if p not in pointers:
            raise Unknown(f"rank of {p}, which is not a pointer parameter of {kernel.name}")
        buf = names[p]
        shape = shapes[buf]
        if not shape or shape[0] % devices.n:
            raise Unknown(f"{p} points at one rank's block of {buf}, but {buf}'s leading axis (shape {shape}) "
                          f"does not split into {devices.n} blocks")
        r = ints.from_iexpr(rank, R)
        lo, hi = R.of(r)
        if lo < 0 or hi >= devices.n:
            raise Unknown(f"the rank of {p}, {ints.to_iexpr(r) if lo >= 0 else r}, may leave 0 .. {devices.n - 1}")
        block = f"{buf}~{p}"
        if "@" + block in ranges:
            raise Unknown(f"@{block} is already a variable of the launch")
        ranges["@" + block] = (1 << 32, 1 << 44)
        params[p] = I(var("@" + block), 64)
        blocks[block] = (buf, r, math.prod(shape) // devices.n, p)
    for p in pointers:
        if names[p] in devices.flags and p not in devices.ranks:
            raise Unknown(f"{p} points at flag buffer {names[p]} on no rank")
    return blocks


def flag_shape(devices, buf):
    """A flag buffer's shape: its flags on every rank, rank r's block the r-th."""
    size = devices.flags[buf][0]
    return (devices.n * size,)


@dataclass
class Loop:
    head: str
    var: str
    trips: int
    ints: dict          # register -> Poly over the iteration variable and thread variables
    floats: dict        # register -> core.Expr over the same
    post: str | None = None       # the block the loop leaves to, read from the invariant at m = T
    # phase -> shared array -> what it holds at element ELEM in that phase: a core.Expr over
    # ELEM, the iteration variable and the grid's block variables only (`phase_contents`)
    shared: dict = field(default_factory=dict)
    # shared array -> what it holds at element ELEM once every thread has left the loop: a
    # core.Expr over ELEM and the grid's block variables only. For a loop without a barrier
    # whose trips store the array across (trip, thread), every element by one such pair;
    # read in the phases after the barrier that follows the loop (`verify` checks all of it)
    stored: dict = field(default_factory=dict)


# The element variable of a shared-memory phase invariant. The invariant is data, an
# expression the verifier substitutes the element into, never a function it asks: so it
# is one function of the element's value, whatever expression names the element.
ELEM = "_elem"


def phase_contents(shared: dict, allowed) -> dict:
    """Each phase invariant (an expression over ELEM, see `Loop.shared`) as the function of
    the element expression the symbolic memory reads it through: the expression with ELEM
    replaced by the element. Refused: anything that is not a `core.Expr`, and an expression
    that names a variable other than ELEM and `allowed` (the iteration variable and the
    grid's block variables). A thread-in-block variable would mean the storing thread at
    the store and the loading thread at the load: one element, two values."""
    import itertools
    out = {}
    for ph, arrays in shared.items():
        for buf, body in arrays.items():
            if not isinstance(body, core.Expr):
                raise Unknown(f"the phase {ph} invariant of {buf} is a {type(body).__name__}, not an expression "
                              f"over the element variable {ELEM}")
            # every bound variable renamed apart first (`_r0`, ...): a binder cannot hide a
            # free use of its name, and the element substituted in cannot be captured
            body = _fresh(body, itertools.count())
            free = _index_vars(body) - {ELEM} - set(allowed)
            if free:
                raise Unknown(f"the phase {ph} invariant of {buf} names {', '.join(sorted(free))}: only the element "
                              f"{ELEM}, {', '.join(sorted(allowed)) or 'no other variable'} may appear")
            out.setdefault(ph, {})[buf] = lambda x, body=body: core.subst(body, {ELEM: x})
    return out


@dataclass
class Report:
    bit_laws: list = field(default_factory=list)
    int_checks: list = field(default_factory=list)
    float_vcs: list = field(default_factory=list)     # (name, vars, shape, from the PTX, wanted)
    stores: list = field(default_factory=list)        # (buffer, Poly element, var ranges, site)
    store_domains: list = field(default_factory=list) # (buffer, element over the launch, {var: (lo, hi)})
    result: object = None
    scratch: dict = field(default_factory=dict)       # scratch buffer this launch wrote -> _Scratch
    scratch_reads: list = field(default_factory=list) # (buffer, element, site, sigma) it read
    temps: list = field(default_factory=list)         # the PTX side's named intermediates (_Temps)
    flags_left: dict = field(default_factory=dict)    # flag buffer -> the values its releases stored


def verify_one_barrier(kernel, *, grid_x, block_x, make_mem):
    """Finite 1-D launch. All lanes must meet at one common bar.sync 0 per CTA.

    The memory contract supplies symbolic inputs, checks accesses/stores, and
    establishes its shared invariant in seal(). Resume the same lane states.
    """
    from .bounded import Graph
    from .sem import Refused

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
            if a.kind == "var" and a.name in R.data and a.name not in m:
                # tensor[element]: the substitution moves its element, so its atom too
                tensor, element = R.data[a.name]
                moved = _sub_poly(element, m, R)
                t = t * (var(a.name) if moved == element else
                         R.data_var(tensor, moved, R._data_ranges[a.name][1] + 1))
            elif a.kind == "var":
                t = t * (m[a.name] if a.name in m else var(a.name))
            elif a.kind == "div":
                t = t * ints.div(_sub_poly(a.arg, m, R), a.c, R)
            else:
                t = t * ints.mod(_sub_poly(a.arg, m, R), a.c, R)
        out = out + t
    return out


def _subst_expr(e, sub: dict, R, R_to=None, rejoin=False):
    """`e` with thread variables replaced by the polynomials of `sub`, in canonical form.
    Index expressions go through `_sub_poly`, so data atoms move with their elements.
    `e` is read under R, the ranges of its own variables; the result is simplified under
    R_to (default R), the ranges of the variables `sub` puts in. A box from v + lo reads
    `e` launch-wide and simplifies the result over the box: never `e` over the box."""
    R_to = R if R_to is None else R_to
    return _subst_ranged(e, sub, R, R_to, rejoin)


def _subst_ranged(e, sub, R, R_to, rejoin=False):
    """`_subst_expr`, descending into reductions: a reduction's own variable v is ranged
    over [0, size - 1] in its body (size an upper bound of its size, under R where the body
    is read and under R_to where the result is simplified), so `j // 28` and `j % 28` of a
    sum's j have a normal form. Sound: the body is only ever read at those v (a size that
    may be 0 reads it nowhere, and any range will do). The binder shadows a variable of
    `sub` of its name, and is renamed apart from every variable `sub` puts in. `rejoin`:
    each index's digits put back together after the substitution (`_rejoin`)."""
    def idx(x, R, R_to, sub):
        if not sub and R_to is R and not rejoin:
            return ints.to_iexpr(ints.from_iexpr(x, R))
        p = _sub_poly(ints.from_iexpr(x, R), sub, R_to)
        return ints.to_iexpr(_rejoin(p, R_to) if rejoin else p)

    def top(size, Rr):
        """[0, the largest value of size - 1] (at least 0), size read under Rr."""
        if isinstance(size, int):
            return (0, max(size - 1, 0))
        return (0, max(Rr.of(ints.from_iexpr(size, Rr))[1] - 1, 0))

    put_in = set()
    for p in sub.values():
        for mono, _ in p.terms:
            for a in mono:
                put_in |= threads.poly_vars(Poly.of({(a,): 1}))

    def walk(e, R, R_to, sub):
        if isinstance(e, core.Reduction):
            size = core.map_size(e.size, lambda x: idx(x, R, R_to, sub))
            v, body = e.var, e.body
            if v in put_in:                         # a variable `sub` puts in: rename the binder apart
                taken = put_in | _index_vars(body) | set(R.r) | set(R_to.r)
                n = 0
                while f"{v}_{n}" in taken:
                    n += 1
                body, v = core.subst(body, {v: IVar(f"{v}_{n}")}), f"{v}_{n}"
            inner = {k: x for k, x in sub.items() if k != v}
            Rb, Rb_to = R.narrowed({v: top(e.size, R)}), R_to.narrowed({v: top(size, R_to)})
            if R_to is R and not inner and not rejoin:
                Rb_to = Rb
            return type(e)(v, size, walk(body, Rb, Rb_to, inner), walk(e.init, R, R_to, sub))
        if isinstance(e, (core.Add, core.Mul)):
            return type(e)(walk(e.a, R, R_to, sub), walk(e.b, R, R_to, sub))
        if isinstance(e, core.Neg):
            return core.Neg(walk(e.a, R, R_to, sub))
        if isinstance(e, core.Fn):
            return core.Fn(e.name, walk(e.a, R, R_to, sub))
        if isinstance(e, core.Select):
            return core.Select(idx(e.i, R, R_to, sub), idx(e.j, R, R_to, sub),
                               walk(e.a, R, R_to, sub), walk(e.b, R, R_to, sub))
        if isinstance(e, core.Scan):
            return core.Scan(walk(e.base, R, R_to, sub), walk(e.step, R, R_to, sub))
        return core.map_index(e, lambda x: idx(x, R, R_to, sub))     # Const, Read, Rand, Prev
    return walk(e, R, R_to, dict(sub))


def _iread(x, R, shapes):
    """An index expression with each data atom read back as the index tensor's element it
    stands for: `IRead(tensor, multi-index)`."""
    if isinstance(x, IVar) and x.name in R.data:
        tensor, element = R.data[x.name]
        shape = shapes[tensor]
        idx, e = [], element
        for d in reversed(shape[1:]):
            idx.append(ints.mod(e, d, R))
            e = ints.div(e, d, R)
        idx.append(e)
        return core.IRead(tensor, tuple(_iread(ints.to_iexpr(i), R, shapes) for i in reversed(idx)))
    if isinstance(x, IBin):
        return IBin(x.op, _iread(x.a, R, shapes), _iread(x.b, R, shapes))
    return x


def _canonical_or_same(x, R):
    """An index expression in normal form under R, or unchanged when it mentions what R
    does not range (a reduction variable, an index tensor read)."""
    try:
        return ints.to_iexpr(ints.from_iexpr(x, R))
    except (Unknown, KeyError):
        return x


def _rejoined_or_same(x, R):
    """An index expression in normal form under R with its digits rejoined (`_rejoin`:
    64 * (v // 64) + v % 64 is v), or `_canonical_or_same` when that refuses."""
    try:
        return ints.to_iexpr(_rejoin(ints.from_iexpr(x, R), R))
    except (Unknown, KeyError):
        return _canonical_or_same(x, R)


def _with_ireads(e, R, shapes):
    if not R.data:
        return e
    return core.map_index(e, lambda x: _iread(x, R, shapes))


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
                    if a.name.startswith("$"):
                        raise Unknown(f"{p} depends on loaded index data ({a.name}): a data-dependent condition")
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


def _in_bounds_where(buf, e, size, boxes, R, thread_vars):
    """`e` is inside [0, size) at every thread of the boxes (the threads that take a path):
    decided on each box by its interval, halving undecided boxes down to single threads
    within a budget (`threads.forall`)."""
    if R.data_atoms(e):
        # An element that depends on loaded index data: over each box of the threads that
        # take the path, its interval (the data atoms over their spec bounds) is inside.
        for vars_, shape_, sub in _boxes_of(boxes, thread_vars):
            Rb = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_)})
            symbolic.in_bounds(Rb, buf, _sub_poly(e, sub, Rb), size)
        return
    names = [v for v, _ in thread_vars]

    def inside(b):
        lo, hi = R.narrowed(b).of(e)
        return True if 0 <= lo and hi < size else False if hi < 0 or lo >= size else None
    for box in boxes:
        ok, where = threads.forall(threads.as_ranges(box, names), inside)
        if not ok:
            lo, hi = R.narrowed(where).of(e)
            raise Unknown(f"{buf}: element {e} is outside [0, {size}) for threads that take this path "
                          f"(values [{lo}, {hi}])")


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


def _mask(boxes, thread_vars):
    """The enumerated mask of a box list (None: every thread), for the small-launch
    fallbacks only."""
    shape = tuple(n for _, n in thread_vars)
    if boxes is None:
        return np.ones(shape, bool)
    m = np.zeros(shape, bool)
    for box in boxes:
        m[tuple(slice(lo, hi + 1) for lo, hi in box)] = True
    return m


def _box_dicts(boxes, thread_vars):
    """Each box as {variable: (lo, hi)}, every thread variable present (None: the launch)."""
    names = [v for v, _ in thread_vars]
    if boxes is None:
        return [{v: (0, n - 1) for v, n in thread_vars}]
    return [threads.as_ranges(b, names) for b in boxes]


def _boxes_of(boxes, thread_vars):
    """Each box as (variables, extents, substitution): a variable fixed in the box becomes
    its number, a variable over lo..hi becomes v + lo with v in 0..hi - lo."""
    if isinstance(boxes, np.ndarray):
        boxes = _boxes(boxes)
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


def _iterations(conds, lp, R, thread_vars=(), runners=None):
    """The iterations m of loop `lp` at which every (condition, taken) holds as taken, as
    sorted runs [(lo, hi)]: decided symbolically over the iteration axis.

    A condition may also read the thread variables (`for (e = tx; e < 16; e += 4)`): then
    it is decided over (m, thread) boxes (`threads.decompose`), and every thread that runs
    the loop (`runners`: {variable: (lo, hi)} boxes, None for every thread) must take the
    path at exactly the same iterations; else refused (a thread-dependent trip count)."""
    if not conds:
        return [(0, lp.trips - 1)]
    names = [v for v, _ in thread_vars]
    try:
        threads.check_vars(conds, {lp.var}, "the loop's iteration variable")
    except Unknown:
        if not names:
            raise
        threads.check_vars(conds, {lp.var, *names}, "the loop's iteration variable or a thread variable")
    else:
        return [b[0] for b in threads.decompose(conds, [(lp.var, lp.trips)], R)]
    boxes = threads.decompose(conds, [(lp.var, lp.trips)] + list(thread_vars), R, MAX_BOXES)
    runners = runners or [{v: (0, n - 1) for v, n in thread_vars}]
    by_run = {}
    for b in boxes:
        by_run.setdefault(b[0], []).append(dict(zip(names, b[1:])))
    # the m axis cut at every run's ends: on each piece, a thread takes the path at every m
    # of the piece or at none (a run is one set of thread boxes over all its m)
    cuts = sorted({lo for lo, _ in by_run} | {hi + 1 for _, hi in by_run} | {0, lp.trips})
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        hi -= 1
        subs = [s for (a, b), ss in by_run.items() if a <= lo and hi <= b for s in ss]
        state = set()
        for run in runners:
            inside = sum(threads.volume({v: (max(s[v][0], run[v][0]), min(s[v][1], run[v][1])) for v in names})
                         for s in subs if threads.overlap(s, run))
            total = threads.volume({v: run[v] for v in names})
            state.add("all" if inside == total else "none" if inside == 0 else "some")
        if state - {"all"} and state - {"none"}:
            raise Unknown(f"the loop at {lp.head} takes a path at m in {lo}..{hi} at some of its threads only "
                          "(a thread-dependent trip count)")
        if state == {"all"}:
            if out and out[-1][1] == lo - 1:
                out[-1] = (out[-1][0], hi)
            else:
                out.append((lo, hi))
    return out


def _first(runs, n=5):
    out = []
    for lo, hi in runs:
        out.extend(range(lo, min(hi, lo + n) + 1))
    return out[:n]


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
    return Program(inputs, _recurrences(spec, defs, held, outs) + defs, list(outs))


def _recurrences(spec: Program, exprs, held, have=()) -> list:
    """The recurrences (`core.Scan` definitions, which `inline` keeps as reads) that the
    expressions `exprs` (definitions' bodies too) read, directly or through each other,
    other than the tensors `held` (inputs here) and `have` (defined here already): each
    with its row 0 and step inlined down to the spec's inputs, `held` and other
    recurrences, in the spec's order (each after the recurrences it reads). Definitions
    only, never outputs: a claim that reads `t1[16 * m, c]` (a loop invariant, or a spec
    claim that reads the recurrence) is about the spec's own tensor, which the flat gate
    is given on both sides (`_flat`)."""
    import itertools
    held, have = set(held), set(have)
    found, bodies, todo = set(), {}, []

    def look(e):
        if isinstance(e, Def):
            e = e.body
        core.map_reads(e, lambda r: todo.append(r.tensor) or r, lambda r: r)
    for e in exprs:
        look(e)
    counter = itertools.count()
    while todo:
        name = todo.pop()
        d = spec.get(name)
        if name in found or name in held or name in have or d is None or not isinstance(d.body, core.Scan):
            continue
        found.add(name)
        bodies[name] = core.Scan(inline(spec, d.body.base, held, counter), inline(spec, d.body.step, held, counter))
        look(bodies[name])
    return [Def(d.name, d.vars, d.shape, bodies[d.name]) for d in spec.defs if d.name in found]


def verify_launches(spec: Program, launches, *, timeout=600, types=None, scratch=None, devices=None):
    """An ordered sequence of launches, each `(kernel, grid, block, names)`, against one
    spec. Launch k is verified against `stage_spec`: it may read the spec's inputs and the
    buffers launches before it wrote (each proved to hold its spec definition in full),
    and must write each other buffer it is passed, exactly once per element. A buffer is
    written by one launch only; every spec output must be written. By composition the
    outputs then hold the spec's values.

    `scratch` names temporary buffers outside the spec, with their shapes. The one launch
    that writes a scratch buffer proves nothing about it by itself: what it stores, each
    element by at most one thread, is carried as derived contents (`_Scratch`). A later
    launch, on any grid, reads at element j the value the thread that stored j stored,
    and its own claims then cover that computation; every element it reads is checked,
    thread by thread, to have that one writer. A scratch buffer is never a spec tensor, is
    read only after its writer launch, is written by one launch, and must be read by a
    later launch: written and never read, its contents would leave the module unproved.

    `devices`, one `Devices` or None per launch: a launch on every rank at once (see
    `Devices`). The host orders the launches, so a later launch reads what every rank's
    earlier launch wrote, on its own rank or a peer's."""
    scratch = dict(scratch or {})
    devices = list(devices) if devices is not None else [None] * len(launches)
    if len(devices) != len(launches):
        raise Unknown(f"{len(devices)} device bindings for {len(launches)} launches")
    if any(d is not None for d in devices) and scratch:
        raise Unknown("scratch buffers in a launch on several ranks")
    spec_names = {i.name for i in spec.inputs} | {d.name for d in spec.defs} | set(spec.outputs)
    for name in scratch:
        if name in spec_names:
            raise Unknown(f"scratch buffer {name} is a spec tensor: its contents must be proved, not carried")
    # flags: what every flag may hold when each launch starts (`Held`), carried from launch
    # to launch: the host's initial state, then the values the last launch on it released
    flag_state, tops = {}, {}
    for (kernel, _, _, names), dev in zip(launches, devices):
        flag_bufs = set(dev.flags) if dev is not None else set()
        for name in flag_bufs:
            if name in spec_names or name in scratch:
                raise Unknown(f"flag buffer {name} is a spec tensor or a scratch buffer")
            if flag_state.setdefault(name, dev.flags[name]) != dev.flags[name]:
                raise Unknown(f"flag buffer {name} is declared two ways")
        for b in names.values():
            if isinstance(b, Epoch):
                tops[b.flag] = max(tops.get(b.flag, 0), b.offset)
    flag_state = {b: Held.start(init, ep, tops.get(b, 0)) for b, (_, init, ep) in flag_state.items()}
    held = [i.name for i in spec.inputs]
    written, read = {}, set()          # scratch buffer -> contents; scratch buffers some launch read
    reports = []
    for (kernel, grid, block, names), dev in zip(launches, devices):
        flag_bufs = set(dev.flags) if dev is not None else set()
        bufs = list(dict.fromkeys(b for b in names.values() if isinstance(b, str) and b not in flag_bufs))
        s_in = {b: written[b] for b in bufs if b in written}
        s_out = {b: scratch[b] for b in bufs if b in scratch and b not in written}
        outs = [b for b in bufs if b not in held and b not in scratch]
        if not outs and not s_out and not s_in:
            raise Unknown(f"launch of {kernel.name} writes no buffer")
        # tensors the scratch contents read (earlier launches' proved buffers) are inputs here too
        carried = set()
        for contents in s_in.values():
            for site in contents.sites:
                core.map_reads(site.value, lambda r: carried.add(r.tensor) or r, lambda r: r)
        try:
            stage = stage_spec(spec, outs, [h for h in held if h in bufs or h in carried])
            if dev is not None and dev.flags:
                dev = dataclasses.replace(dev, held={b: flag_state[b] for b in dev.flags})
            rep = verify(kernel, stage, grid=grid, block=block, names=names, timeout=timeout,
                         loops=_proposed_loops(kernel, stage, grid, block, names, s_in, s_out, devices=dev),
                         types=types, scratch_in=s_in, scratch_out=s_out, devices=dev)
        except Unknown as exc:
            if len(launches) == 1:
                raise
            raise Unknown(f"launch {len(reports) + 1} of {len(launches)} ({kernel.name}): {exc}") from exc
        if not outs and not s_out:
            raise Unknown(f"launch of {kernel.name} writes no buffer")
        for b, values in rep.flags_left.items():
            flag_state[b] = Held(values, f"launch {len(reports) + 1} of {len(launches)} ({kernel.name})",
                                 flag_state[b].top)
        reports.append(rep)
        held.extend(outs)
        written.update(rep.scratch)
        read |= {g[0] for g in rep.scratch_reads}
    missing = [o for o in spec.outputs if o not in held]
    if missing:
        raise Unknown(f"no launch writes {', '.join(missing)}")
    # an epoch buffer when the module returns: every flag is at most e + top, so the next
    # call, whose e the host passes above e + top (trusted), starts with every flag below it
    for b, h in sorted(flag_state.items()):
        if h.values is None:
            continue                   # no launch takes it (one that does releases every flag)
        ep = next(d.flags[b][2] for d in devices if d is not None and b in d.flags)
        if ep is None:
            continue                   # no epoch: the host resets the flags before every call
        e = var(f"epoch_{b}")
        offs = [(v - e).const() for v in h.values]
        ok = all(o is not None and 0 <= o <= h.top for o in offs)
        reports[-1].int_checks.append((f"flag {b}: when the module returns every flag is at most {ep} + {h.top}, "
                                       f"left by {h.by}: the next call's {ep} is above it (host)",
                                       ", ".join(_ix(v) for v in h.values), ok))
        if not ok:
            raise Unknown(f"flag {b}: when the module returns, a flag may hold "
                          f"{', '.join(_ix(v) for v in h.values)}, not at most {ep} + {h.top}")
    unread = [b for b in written if b not in read]
    if unread:
        raise Unknown(f"scratch buffer {', '.join(unread)} is written but no later launch reads it "
                      "(its contents would leave the module unproved)")
    return reports


def _proposed_loops(kernel, spec, grid, block, names, scratch_in, scratch_out=None, devices=None):
    """Cutpoint invariants for a kernel's loops, from the untrusted proposer: checked by
    `verify` exactly as hand-written ones. None proposed: `[]`, and `verify` refuses at
    the loop as before. A kernel without loops gets `[]` without asking."""
    from . import infer_loops
    if not infer_loops.has_loop(kernel):
        return []
    try:
        loops = infer_loops.propose(kernel, spec, grid=grid, block=block, names=names, scratch_in=scratch_in,
                                    scratch_out=scratch_out, devices=devices)
    except (infer_loops.NoProposal, Unknown) as exc:
        infer_loops.REFUSALS[kernel.name] = str(exc)
        return []
    return loops


def _cycle_heads(kernel) -> set:
    """The targets of the back edges of a depth-first search from the entry: every cycle
    reachable from the entry passes one of them. A spin-wait (`waits`) is no cycle head:
    the explorer runs it as one step, or refuses it (and refuses a cycle through it)."""
    from . import waits
    return _back_edge_targets(kernel) - waits.find(kernel).all_heads()


def _back_edge_targets(kernel) -> set:
    out = set()
    seen, on = {kernel.entry}, {kernel.entry}
    stack = [(kernel.entry, iter(kernel.blocks[kernel.entry].succ))]
    while stack:
        b, succ = stack[-1]
        nxt = next(succ, None)
        if nxt is None:
            stack.pop()
            on.discard(b)
        elif nxt in on:
            out.add(nxt)
        elif nxt not in seen:
            seen.add(nxt)
            on.add(nxt)
            stack.append((nxt, iter(kernel.blocks[nxt].succ)))
    return out


def _held(p: Poly, w: int, R) -> I:
    """A register the invariant gives, with the tree of its word for the certificates: the
    natural `p` itself, or, a 32-bit `p` that may be negative (a counter nvcc runs up from
    -k to 0), the word `pos - neg` wrapped to 32 bits, whose two's-complement reading is p
    wherever p is in [-2^31, 2^31). Elsewhere it has no tree (and refuses where one is read)."""
    if all(c >= 0 for _, c in p.terms) or w != 32:
        return I(p, w)
    lo, hi = R.of(p)
    if lo < -(1 << 31) or hi >= 1 << 31:
        return I(p, w)
    pos = Poly.of({m: c for m, c in p.terms if c > 0})
    neg = Poly.of({m: -c for m, c in p.terms if c < 0})
    return I(p, w, ("sub", literal.of_poly(pos), literal.of_poly(neg)))


# A literal tree over variables whose ranges hold at most this many points is checked by
# evaluating it at every one of them (a constant tree at its one point), not by Bend.
EXACT_POINTS = 1 << 12


def _exact_certificates(dom, rep, loop_vars=()):
    """The integer certificates decided by exact evaluation: each literal tree that is
    constant (`7 & 3`) or varies in loop iteration variables only (a counter over the trips
    of a short loop), over at most EXACT_POINTS points, is evaluated with PTX's meaning at every point
    (`bitproof.evaluate`) and compared with the polynomial the VC used there: equal, or,
    for a negative polynomial and a tree that wraps to 32 bits, the word of its
    two's-complement reading. Those are removed from the trees Bend checks; a mismatch
    refuses."""
    names = {literal.name(v): v for v in dom.R.r}
    for t, want in list(dom.results.items()):
        used, seen, todo = set(), set(), [t]
        while todo:
            x = todo.pop()
            if id(x) in seen:
                continue
            seen.add(id(x))
            if x[0] == "var":
                used.add(x[1])
            todo.extend(a for a in x[1:] if isinstance(a, tuple))
        if any(v not in names or names[v] not in loop_vars for v in used):
            continue                    # a thread, base or data variable: Bend decides it
        axes = [(v, dom.R.r[names[v]]) for v in sorted(used)]
        npoints = math.prod(hi - lo + 1 for _, (lo, hi) in axes)      # exact: no int64 wrap
        if npoints > EXACT_POINTS or any(lo < 0 for _, (lo, _) in axes):
            continue
        grids = np.meshgrid(*[np.arange(lo, hi + 1, dtype=np.int64) for _, (lo, hi) in axes], indexing="ij")
        points = list(zip(*[g.reshape(-1).tolist() for g in grids])) if axes else [()]
        for pt in points:
            env = dict(zip([v for v, _ in axes], pt))
            got = bitproof.evaluate(t, env)
            at = _sub_poly(want, {names[v]: const(x) for v, x in env.items()}, dom.R).const()
            if at is None:              # the polynomial names more than the tree: Bend decides
                break
            # a 32-bit word (its root wraps to 32 bits) read as signed: the reading Terms gives
            # an s32 or b32 value (and a negative one never reaches an unsigned or wider use)
            word = t[0] in ("wrap", "sub", "mulhi")
            if not (got == at or (word and -(1 << 31) <= at < 0 and got == at + (1 << 32))):
                raise Unknown(f"a literal tree evaluates to {got} where the VC uses {at} ({env})")
        else:
            del dom.results[t]
            rep.int_checks.append((f"literal tree for {want}: evaluated at its {npoints} points", "exact", True))


def _thread_atoms(p: Poly, names) -> bool:
    """Whether `p` mentions any of the variables `names`, inside atoms too."""
    for mono, _ in p.terms:
        for a in mono:
            if (a.kind == "var" and a.name in names) or (a.kind != "var" and _thread_atoms(a.arg, names)):
                return True
    return False


def _invert(e: Poly, f: Poly, block_vars, R):
    """Writer thread variables `sigma` with e(sigma) = f, read as a mixed-radix numbering:
    e = offset + sum of c_k * digit_k, a digit being a block thread variable v or one of
    v // c, v % c. Each digit is (f - offset) // c_k, modulo the next coefficient over
    c_k. A heuristic: vc checks every reader, box by box (`_reads_from`)."""
    if threads.xor_shaped(e):
        return threads.invert(e, f, block_vars, R)
    off, digits = const(0), []
    for mono, c in e.terms:
        term = Poly.of({mono: c})
        if not _thread_atoms(term, block_vars):
            off = off + term
            continue
        a = mono[0] if len(mono) == 1 else None
        if a is None or c <= 0:
            raise Unknown(f"shared element {e} is not a numbering of the block's threads")
        if a.kind == "var" and a.name in block_vars:
            digits.append((c, a.name, "all", None))
        elif (a.kind in ("div", "mod") and len(a.arg.terms) == 1 and a.arg.terms[0][1] == 1
              and len(a.arg.terms[0][0]) == 1 and a.arg.terms[0][0][0].kind == "var"
              and a.arg.terms[0][0][0].name in block_vars):
            digits.append((c, a.arg.terms[0][0][0].name, a.kind, a.c))
        else:
            raise Unknown(f"shared element {e} is not a numbering of the block's threads")
    digits.sort(key=lambda d: d[0])
    rest = f - off
    parts = {}
    for k, (c, v, kind, dc) in enumerate(digits):
        x = ints.div(rest, c, R)
        if k + 1 < len(digits):
            nxt = digits[k + 1][0]
            if nxt % c:
                raise Unknown(f"shared element {e}: coefficients {c} and {nxt} are not a mixed radix")
            x = ints.mod(x, nxt // c, R)
        parts.setdefault(v, {})[kind] = (dc, x)
    sigma = {}
    for v, got in parts.items():
        if set(got) == {"all"}:
            sigma[v] = got["all"][1]
        elif set(got) == {"div", "mod"} and got["div"][0] == got["mod"][0]:
            sigma[v] = got["div"][1] * const(got["div"][0]) + got["mod"][1]
        else:
            raise Unknown(f"shared element {e} does not number {v} one to one")
    return sigma


@dataclass
class _Site:
    e: Poly                 # element, over the writer's thread variables
    value: object           # core.Expr stored, over the same
    boxes: list             # the threads that execute this store: {variable: (lo, hi)} boxes
    thread_vars: tuple = ()

    @property
    def mask(self):
        """The enumerated mask of `boxes` (small-launch fallbacks only)."""
        names = [v for v, _ in self.thread_vars]
        return _mask([tuple(b[v] for v in names) for b in self.boxes], self.thread_vars)


# A check the symbolic route cannot decide falls back to counting thread by thread only on
# launches at most this large; past it, the check refuses.
ENUM_CAP = 1 << 16


def _launch_size(thread_vars):
    return int(np.prod([n for _, n in thread_vars])) if thread_vars else 1


def _reads_from(site_boxes, sigma, f, e_site, R, outer, inner, extra=None):
    """Whether, at every thread of the box `outer` (a reader's box), the writer that `sigma`
    solves (its variables `inner`, the others the reader's own) executes the store site
    (its threads are `site_boxes`) and stored there exactly the element f read:
    e_site(sigma) = f. Decided as an identity of polynomials over the box, else by
    intervals on halves of it (`threads.forall`). `extra(box)` adds one more condition."""
    Rb = R.narrowed(outer)
    try:
        g = _rejoin(_sub_poly(e_site, sigma, Rb), Rb) - _rejoin(_sub_poly(f, {}, Rb), Rb)
    except Unknown:
        return False
    same = not g.terms

    def check(b):
        RR = R.narrowed(b)
        hull = {}
        for v in inner:
            hull[v] = RR.of(sigma[v])
        for v, r in b.items():
            hull.setdefault(v, r)
        if any(threads.contains(wb, hull) for wb in site_boxes):
            where = True
        elif not any(threads.overlap(wb, hull) for wb in site_boxes):
            return False
        else:
            where = None
        if same:
            elem = True
        else:
            lo, hi = RR.of(g)
            elem = True if lo == hi == 0 else False if lo > 0 or hi < 0 else None
            if elem is False:
                return False
        more = extra(b) if extra else True
        if more is False:
            return False
        return True if where and elem and more else None
    ok, _ = threads.forall_safe(outer, check)
    return ok


class _Temps:
    """Named intermediate values of the PTX side (`_Derived.at`): each store site of derived
    contents as a definition over the writer's thread variables, `T[bx, tx] = value stored
    by thread (bx, tx)`, read at the writer a load solves for. A name only: at every thread
    a load reads (checked by `_check_derived` to execute the site), `T` at the solved writer
    is the inlined value exactly. It keeps a value read k times across p phases from being
    copied k^p times into a claim. `inputs`: the stage spec's inputs, against which each
    definition must be well-formed (every read in bounds over the definition's box)."""

    def __init__(self, inputs, thread_vars, R, shapes):
        self.inputs, self.thread_vars, self.R, self.shapes = list(inputs), tuple(thread_vars), R, shapes
        self.defs = {}              # name -> Def, in the order defined (each reads only earlier ones)
        self.sites = {}             # (buffer, phase, site) -> name, or None: inline that site

    def read(self, buf, phase, k, site, sigma, R):
        """`Read(T, writer)` for the value site k stores at the writer `sigma` solves for
        (the reader's own grid variables), or None to inline the value. The writer's index
        must be inside T's box for every thread of the launch (R): the claim's program is
        checked well-formed by intervals, the threads that take the path unknown to it."""
        key = (buf, phase, k)
        if key not in self.sites:
            self.sites[key] = self._define(buf, phase, k, site)
        name = self.sites[key]
        if name is None:
            return None
        polys = [sigma[v] if v in sigma else var(v) for v, _ in self.thread_vars]
        try:
            idx = tuple(ints.to_iexpr(p) for p in polys)
            if any(not 0 <= R.of(p)[0] <= R.of(p)[1] < n for p, n in zip(polys, self.defs[name].shape)):
                return None             # not inside T for every thread: inline instead
        except Unknown:
            return None                 # an index with a negative coefficient: inline instead
        return core.Read(name, idx)

    def stored(self, buf, head, body, size, boxes):
        """What a barrier-free loop leaves in `buf` (`Loop.stored`: an expression over ELEM
        and the grid variables) as a named definition `T[ELEM, b...]` over every element of
        the array and the CTAs that run the loop (`boxes`, the hull from CTA 0 on each axis;
        None: every CTA), read at the element a load reads: the function `phase_contents`
        gives, `Read(T, (x, b...))`. Each claim that reads it is checked well-formed by the
        gate over its own box (a load's element is in bounds at every thread that runs it,
        checked per path), and fails closed if not. None when T is not well-formed over its
        whole box (a read out of bounds at an element no thread loads): inlined instead."""
        key = ("stored", buf, head)
        names = [v for v, _ in self.thread_vars]
        grid = [(v, n if boxes is None else max(threads.as_ranges(b, names)[v][1] for b in boxes) + 1)
                for v, n in self.thread_vars if v.startswith("b")]
        if key not in self.sites:
            import itertools
            name = "".join(c if c.isalnum() else "_" for c in f"st_{buf}_{head}")
            while name in self.defs or any(i.name == name for i in self.inputs):
                name += "_"
            d = Def(name, (ELEM,) + tuple(v for v, _ in grid), (size,) + tuple(n for _, n in grid),
                    _with_ireads(_fresh(body, itertools.count()), self.R, self.shapes))
            try:
                prove._wellformed(Program(self.inputs, [*self.defs.values(), d], [name]), "candidate")
                self.defs[name] = d
                self.sites[key] = name
            except prove.Unsupported:
                self.sites[key] = None
        name = self.sites[key]
        if name is None:
            return None

        return lambda x: core.Read(name, (x,) + tuple(IVar(v) for v, _ in grid))

    def _define(self, buf, phase, k, site):
        names = [v for v, _ in self.thread_vars]
        if not names or not site.boxes:
            return None
        if _index_vars(site.value) - set(names) - set(self.R.data):
            return None                 # names a variable outside the launch's threads
        # over the hull of the threads that execute the site, from thread 0 on each axis
        shape = tuple(max(b[v][1] for b in site.boxes) + 1 for v in names)
        body = _with_ireads(site.value, self.R, self.shapes)
        name = "".join(c if c.isalnum() else "_" for c in f"sh_{buf}_{phase}_{k}")
        while name in self.defs or any(i.name == name for i in self.inputs):
            name += "_"
        d = Def(name, tuple(names), shape, body)
        try:
            prove._wellformed(Program(self.inputs, [*self.defs.values(), d], [name]), "candidate")
        except prove.Unsupported:
            return None                 # a read out of bounds somewhere in the hull: inline
        self.defs[name] = d
        return name


def _alpha(e):
    """`e` with every reduction variable renamed `_a{h}`, h its height (one more than the
    tallest reduction in its body): two terms that differ only in the names they bind become
    equal. A binder strictly inside another is lower, one strictly outside it higher, so no
    renaming captures; the caller makes sure no other name in `e` starts with `_a`."""
    def go(x):
        if isinstance(x, core.Reduction):
            body, hb = go(x.body)
            init, hi = go(x.init)
            name = f"_a{hb + 1}"
            body = core.subst(body, {x.var: IVar(name)}) if x.var != name else body
            return type(x)(name, x.size, body, init), max(hb + 1, hi)
        if isinstance(x, (core.Add, core.Mul)):
            (a, ha), (b, hb) = go(x.a), go(x.b)
            return type(x)(a, b), max(ha, hb)
        if isinstance(x, core.Neg):
            a, h = go(x.a)
            return core.Neg(a), h
        if isinstance(x, core.Fn):
            a, h = go(x.a)
            return core.Fn(x.name, a), h
        if isinstance(x, core.Select):
            (a, ha), (b, hb) = go(x.a), go(x.b)
            return core.Select(x.i, x.j, a, b), max(ha, hb)
        return x, 0
    return go(e)[0]


def _lin(e):
    """`e` with each index that is not a constant written `x + c`: the summands of its
    top-level tree of `+` in their order, then all its constant summands added into one
    `c` (0 when there is none). Equal over the naturals (+ is associative and commutative):
    `16 * m + 1 + 1` and `16 * m` become `16 * m + 2` and `16 * m + 0`, one shape."""
    def summands(x):
        return summands(x.a) + summands(x.b) if isinstance(x, IBin) and x.op == "+" else [x]

    def index(x):
        if isinstance(x, IConst):
            return x
        parts = summands(x)
        c = sum(p.value for p in parts if isinstance(p, IConst))
        rest = [p for p in parts if not isinstance(p, IConst)]
        if not rest:
            return x
        out = rest[0]
        for p in rest[1:]:
            out = IBin("+", out, p)
        return IBin("+", out, IConst(c))
    return core.map_index(e, index)


def _faithful(e):
    """`e` with each constant c read as Lemma's sources read a literal (`core.real_literal`,
    the shortest decimal for it), only where that decimal rounds back to c itself in binary32:
    then it is within half an ulp of c and names c alone (binary32's rounding is monotone),
    so no two constants become one. `9.999999974752427e-07` (the f32 of 1e-6) reads 1e-06.
    Where real_literal names another number it is not applied: it reads 2^-10 (exactly a
    bfloat16) as 0.00098, which no binary32 rounds to 2^-10, and FLT_MIN as 1.18e-38.
    Applied to a claim only, after every bit-exact test of a constant (`fast_exp`'s
    log2(e), `log_of_lg2`'s ln(2), `recip`'s powers of two) has read the exact value."""
    def const(v):
        if not math.isfinite(v) or v == 0.0 or float(np.float32(v)) != v:
            return v                    # not a binary32 value: left as it is
        r = core.real_literal(v)
        return r if float(np.float32(r)) == v else v

    def go(x):
        if isinstance(x, core.Const):
            return core.Const(const(x.value))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(go(x.a), go(x.b))
        if isinstance(x, core.Neg):
            return core.Neg(go(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, go(x.a))
        if isinstance(x, core.Select):
            return core.Select(x.i, x.j, go(x.a), go(x.b))
        if isinstance(x, core.Reduction):
            return type(x)(x.var, x.size, go(x.body), go(x.init))
        return x
    return go(e)


MAX_PERMUTE = 1 << 16          # the largest sum `_unpermute` enumerates


def _unpermute(e):
    """`e` with each `sum[k:n](body)` whose every use of k is one index expression s(k),
    s naming no other variable, and s a one-to-one map of 0..n-1 onto itself (decided by
    evaluating it at every k, n at most MAX_PERMUTE), written `sum[k:n](body at s(k) = k)`.
    Exact over the reals: the same n terms, in another order. A loop that walks a row as
    `128 * (k % 8) + k // 8` (its 8 lanes' strides, trip by trip) sums the spec's row."""
    from . import fold_sums

    def ev(x, k, j):
        if isinstance(x, IConst):
            return x.value
        if isinstance(x, IVar) and x.name == k:
            return j
        if isinstance(x, IBin):
            a, b = ev(x.a, k, j), ev(x.b, k, j)
            if x.op == "+":
                return a + b
            if x.op == "*":
                return a * b
            if x.op == "//" and b > 0:
                return a // b
            if x.op == "%" and b > 0:
                return a % b
        raise KeyError(x)

    def go(x):
        if isinstance(x, core.Reduction):
            body, init = go(x.body), go(x.init)
            k, n = x.var, x.size
            if (isinstance(x, core.Sum) and isinstance(n, int) and 1 < n <= MAX_PERMUTE
                    and k not in fold_sums._names(body, inner_only=True)):
                found = set()
                core.map_index(body, lambda ix: found.add(ix) or ix
                               if k in _index_vars(core.Read("_", (ix,))) else ix)
                if len(found) == 1:
                    sk = found.pop()
                    if sk != IVar(k) and _index_vars(core.Read("_", (sk,))) == {k}:
                        try:
                            vals = [ev(sk, k, j) for j in range(n)]
                        except KeyError:
                            vals = None
                        if vals is not None and sorted(vals) == list(range(n)):
                            body = core.map_index(body, lambda ix: IVar(k) if ix == sk else ix)
            return type(x)(k, n, body, init)
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(go(x.a), go(x.b))
        if isinstance(x, core.Neg):
            return core.Neg(go(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, go(x.a))
        if isinstance(x, core.Select):
            return core.Select(x.i, x.j, go(x.a), go(x.b))
        return x
    return go(e)


def _relu_of_step(e):
    """`e` with each `step(u) * v` (either order), u and v the same real once additions of
    0.0 are dropped, written relu(v), and each `0.0 + x` written x. Exact over the reals:
    step(y) = [y > 0] (`core._elementary`), so step(y) * y is y where y > 0 and 0 elsewhere,
    which is max(y, 0). `selp` reads `y > 0 ? y : 0` as `0 + step(y) * (y - 0)`
    (`symbolic.choose`); a spec writes relu(y)."""
    zero = core.Const(0.0)

    def drop0(x):
        while isinstance(x, core.Add) and (x.a == zero or x.b == zero):
            x = x.b if x.a == zero else x.a
        return x

    def go(x):
        if isinstance(x, core.Mul):
            a, b = go(x.a), go(x.b)
            for s, v in ((a, b), (b, a)):
                if isinstance(s, core.Fn) and s.name == "step" and drop0(s.a) == drop0(v):
                    return core.Fn("relu", drop0(v))
            return core.Mul(a, b)
        if isinstance(x, core.Add):
            a, b = go(x.a), go(x.b)
            return b if a == zero else a if b == zero else core.Add(a, b)
        if isinstance(x, core.Neg):
            return core.Neg(go(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, go(x.a))
        if isinstance(x, core.Select):
            return core.Select(x.i, x.j, go(x.a), go(x.b))
        if isinstance(x, core.Reduction):
            return type(x)(x.var, x.size, go(x.body), go(x.init))
        return x
    return go(e)


def _unzero(x):
    """An index `x + 0` as `x` (equal over the naturals)."""
    return x.a if isinstance(x, IBin) and x.op == "+" and x.b == IConst(0) else x


def _reroll(e, fresh):
    """`e` with each written-out reduction given back in the form a spec writes it, so the
    flat gate (whose sizes are opaque) can meet the spec's `sum[k:n]` / `max[k:n]` inside an
    exp, a reciprocal or another reduction:

      * a tree of `Add` nodes whose leaves, 0.0 dropped, are n >= 2 terms becomes
        `Sum(k, n, body)` (the sum of its leaves, in any order: addition of reals is
        associative and commutative);
      * a chain of one-term maxima `max(... max(max(init, b0), b1) ..., b_{n-1})`, as
        `max.f32` reads (`Terms.fop`), becomes `Max(k, n, body, init)`, the maximum of init
        and the b_i (maximum is associative and commutative too).

    Each is admitted only if `fold_sums.check` finds that the n instances of body, closed,
    are exactly the terms, closed, with their bound variables renamed by height (`_alpha`)
    and their index constants gathered (`_lin`), neither of which changes a value, as
    multisets; `fold_sums.fit` only guesses body.
    Anything else keeps its shape, its parts rerolled. `fresh()` gives a variable name used
    nowhere (and not of the form `_a...`)."""
    from . import fold_sums
    if any(n.startswith("_a") for n in fold_sums._names(e)):
        return e

    def roll(exprs, sums=False):
        """(var, body, n): the terms as one reduction's instances, as they are or else with
        their index constants gathered (`_lin`, which may write `v + 0`); None if neither.
        `sums`: the terms of a sum, which may also be several interleaved families (never
        a maximum's: max(x0, y0, x1, y1) is not a maximum over k of x_k + y_k)."""
        if len(exprs) < 2:
            return None, None, 0
        for norm in (lambda t: t, _lin):
            terms = [fold_sums.close(norm(_alpha(t))) for t in exprs]
            var = fresh()
            body = fold_sums.fit(terms, var)
            if body is not None and fold_sums.check(terms, var, len(terms), body):
                # each index x + 0 that `_lin` wrote is x: the same value, the gate's shape
                return var, core.map_index(body, _unzero), len(terms)
            var, body, n = interleaved(terms) if sums else (None, None, 0)
            if var is not None:
                return var, core.map_index(body, _unzero), n
        return None, None, 0

    def interleaved(terms):
        """Several families of n terms each (a trip adds `a_k + b_k`: `rank += higher +
        (1 - higher - lower) * before[e, f]`, two leaves a trip), as `Sum(k, n, a + b)`:
        the terms grouped by skeleton, each group fitted over one fresh variable. Admitted
        only if the leaves of the n instances of the joint body, closed, are exactly the
        terms, as multisets (`fold_sums.check` on each family, and on all of them at once)."""
        groups = {}
        for t in terms:
            groups.setdefault(fold_sums._skeleton(t)[0], []).append(t)
        sizes = {len(g) for g in groups.values()}
        if len(groups) < 2 or len(groups) > 8 or len(sizes) != 1 or min(sizes) < 2:
            return None, None, 0
        n, var, bodies = sizes.pop(), fresh(), []
        for g in groups.values():
            b = fold_sums.fit(g, var)
            if b is None or not fold_sums.check(g, var, n, b):
                return None, None, 0
            bodies.append(b)
        body = bodies[0]
        for b in bodies[1:]:
            body = core.Add(body, b)
        inst = [leaf for i in range(n) for leaf in fold_sums.leaves(fold_sums.close(core.subst(body, {var: IConst(i)})))]
        if var in fold_sums._names(body, inner_only=True) or Counter(inst) != Counter(terms):
            return None, None, 0
        return var, body, n

    def go(x):
        if isinstance(x, core.Add):
            parts = fold_sums.leaves(x)
            done = {id(t): go(t) for t in parts}
            var, body, n = roll([done[id(t)] for t in parts if t != core.Const(0.0)], sums=True)
            if var is not None:
                return core.Sum(var, n, body, core.Const(0.0))
            # not one family: each family of leaves (one skeleton, two or more of them) that
            # rolls is one sum, the other leaves kept (`s + T[16 m + 0] + ... + T[16 m + 15]`,
            # a step's invariant and the trip's 16 named reads, is s + sum[k:16](T[16 m + k]))
            kids = [done[id(t)] for t in parts if t != core.Const(0.0)]
            fams = {}
            for t in kids:
                fams.setdefault(fold_sums._skeleton(fold_sums.close(_lin(_alpha(t))))[0], []).append(t)
            if 1 < len(fams) and any(len(f) > 1 for f in fams.values()):
                out, hit = [], False
                for f in fams.values():
                    var, body, n = roll(f, sums=True) if len(f) > 1 else (None, None, 0)
                    if var is None:
                        out.extend(f)
                    else:
                        out.append(core.Sum(var, n, body, core.Const(0.0)))
                        hit = True
                if hit:
                    e = out[0]
                    for t in out[1:]:
                        e = core.Add(e, t)
                    return e

            def rebuild(y):
                return core.Add(rebuild(y.a), rebuild(y.b)) if isinstance(y, core.Add) else done[id(y)]
            return rebuild(x)
        if isinstance(x, core.Max) and x.size == 1:
            chain, y = [], x
            while isinstance(y, core.Max) and y.size == 1 and y.var not in _index_vars(y.body):
                chain.append(y)
                y = y.init
            if not chain:                   # a one-term max over its own variable: as any reduction
                return core.Max(x.var, x.size, go(x.body), go(x.init))
            bodies = [go(m.body) for m in chain]
            init = go(y)
            var, body, n = roll(bodies)
            if var is not None:
                return core.Max(var, n, body, init)
            out = init
            for m, b in zip(reversed(chain), reversed(bodies)):
                out = core.Max(m.var, 1, b, out)
            return out
        if isinstance(x, core.Mul):
            return core.Mul(go(x.a), go(x.b))
        if isinstance(x, core.Neg):
            return core.Neg(go(x.a))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, go(x.a))
        if isinstance(x, core.Select):
            return core.Select(x.i, x.j, go(x.a), go(x.b))
        if isinstance(x, core.Reduction):
            return type(x)(x.var, x.size, go(x.body), go(x.init))
        return x
    return go(e)


def _merge_sums(e, temps, vars_, shape_):
    """`e` with each `sum[k:a](T[..., k, ...])`, T a named intermediate (`temps`) whose body
    is `sum[j:b](g)` and that the sum reads at k in place of one of its variables v (its
    other indices free of k), replaced by `sum[r:a*b](g at v = r // b, j = r % b)`; None
    when there is none.

    Sound: T at an index is T's definition there (`T` is the PTX side's name for it, and
    the claim's program defines it so), and (k, j) -> b k + j maps 0..a-1 x 0..b-1 one to
    one onto 0..ab-1, so the two sums add the same terms (over the reals, in any order).
    The indices are put in normal form over the new variable's range with their digits
    rejoined (`_rejoin`: 16 (r // 16) + r % 16 is r)."""
    import itertools
    defs = {d.name: d for d in temps}
    rng = {v: (0, n - 1) for v, n in zip(vars_, shape_)}
    fresh = _fresh_names(e, *[d.body for d in temps])
    hit = [False]
    counter = itertools.count(1 << 21)

    def merge(x, bound):
        if not (isinstance(x, core.Sum) and isinstance(x.size, int) and x.init == core.Const(0.0)
                and isinstance(x.body, core.Read) and x.body.tensor in defs):
            return None
        d = defs[x.body.tensor]
        inner = d.body
        if not (isinstance(inner, core.Sum) and isinstance(inner.size, int) and inner.init == core.Const(0.0)):
            return None
        k, idx = x.var, x.body.idx
        # the one index that reads k: k itself, or (a reader's own offset) base + k
        at = [i for i, ix in enumerate(idx) if k in _index_vars(core.Read("_", (ix,)))]
        if len(at) != 1:
            return None
        a, b = x.size, inner.size
        if idx[at[0]] == IVar(k):
            if a > d.shape[at[0]]:                          # the read of T in bounds, as the gate checks it
                return None
        else:
            # T read at base + k (base free of k, k's coefficient 1: a reader's own offset), in
            # T's box at every point of the claim and of the sum (the merged sum reads T's
            # body there, which is T there only inside its box)
            Rk = Ranges({**rng, **bound, k: (0, a - 1)})
            try:
                pk = ints.from_iexpr(idx[at[0]], Rk)
                lo, hi = Rk.of(pk)
                rest = _index_vars(core.Read("_", (ints.to_iexpr(pk - var(k)),)))
            except (Unknown, KeyError):
                return None
            if k in rest:
                return None
            if not 0 <= lo <= hi < d.shape[at[0]]:
                return None
            for i, ix in enumerate(idx):
                if i == at[0]:
                    continue
                try:
                    lo, hi = Ranges({**rng, **bound}).of(ints.from_iexpr(ix, Ranges({**rng, **bound})))
                except (Unknown, KeyError):
                    return None
                if not 0 <= lo <= hi < d.shape[i]:
                    return None
        body = _fresh(inner, counter)                       # binders apart from what goes in
        j, g = body.var, body.body
        g = core.subst(g, {v: ix for v, ix in zip(d.vars, idx)})
        r = fresh()
        Rin = Ranges({**rng, **bound, k: (0, a - 1), j: (0, b - 1)})
        Rout = Ranges({**rng, **bound, r: (0, a * b - 1)})
        try:
            sub = {k: ints.div(var(r), b, Rout), j: ints.mod(var(r), b, Rout)}
            g = _subst_ranged(g, sub, Rin, Rout, rejoin=True)
        except (Unknown, KeyError):
            return None
        if {k, j} & _index_vars(g):
            return None
        hit[0] = True
        return core.Sum(r, a * b, g)

    def go(x, bound):
        m = merge(x, bound)
        if m is not None:
            return m
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(go(x.a, bound), go(x.b, bound))
        if isinstance(x, core.Neg):
            return core.Neg(go(x.a, bound))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, go(x.a, bound))
        if isinstance(x, core.Select):
            return core.Select(x.i, x.j, go(x.a, bound), go(x.b, bound))
        if isinstance(x, core.Reduction) and isinstance(x.size, int):
            return type(x)(x.var, x.size, go(x.body, {**bound, x.var: (0, max(x.size - 1, 0))}), go(x.init, bound))
        return x
    out = go(e, {})
    return out if hit[0] else None


def _fresh_names(*exprs):
    """A source of variable names that no expression of `exprs` mentions, free or bound."""
    import itertools
    from . import fold_sums
    used = set()
    for e in exprs:
        used |= fold_sums._names(e) | _index_vars(e)
    gen = (f"_k{i}" for i in itertools.count())
    return lambda: next(n for n in gen if n not in used)


class _Derived:
    """What a shared array holds after the barrier that ends the last phase storing it: at
    element j, the value its one writer stored, read through the writer's thread variables
    solved from j. `vc._check_derived` checks every read against the stores, box by box.
    With `temps`, the value is read from a named definition of the site (`_Temps`)."""

    def __init__(self, buf, phase, sites, block_vars, R, temps=None):
        self.buf, self.phase, self.sites, self.block_vars = buf, phase, sites, block_vars
        self.R, self.temps = R, temps

    def at(self, f: Poly, R):
        found = []
        for k, site in enumerate(self.sites):
            try:
                sigma = _invert(site.e, f, self.block_vars, R)
            except Unknown:
                continue
            found.append((k, sigma))
        if len(found) != 1:
            raise Unknown(f"a load of {self.buf} at {f}: {len(found)} store sites of phase {self.phase} "
                          f"could have written it (one is needed)")
        k, sigma = found[0]
        for v in self.block_vars:
            # a thread variable the element does not name, which every thread executing the
            # site has at one value (`if (tid < 1) s[0] = ...`): the writer's is that value
            pinned = {b[v] for b in self.sites[k].boxes if v in b}
            if v not in sigma and len(pinned) == 1 and len({*next(iter(pinned))}) == 1:
                sigma = {**sigma, v: const(next(iter(pinned))[0])}
        if self.temps is not None:
            named = self.temps.read(self.buf, self.phase, k, self.sites[k], sigma, R)
            if named is not None:
                return named, k, sigma
        return _subst_expr(self.sites[k].value, sigma, R), k, sigma


def _phase_stores(path, buf):
    """(phase, element, value) of each store of `buf` on the path. A shared store carries
    its phase; a global one (an output a one-CTA launch reads back) is in the phase of the
    barriers the path passed before it."""
    bars = 0
    for sp, b, e, val in path.stores:
        if sp == "bar":
            bars += 1
        elif b == buf and sp.startswith("shared@"):
            yield int(sp.split("@")[1]), e, val
        elif b == buf and sp == "global":
            yield bars, e, val


def _shared_stores(path, phase, buf):
    return [(e, val) for ph, e, val in _phase_stores(path, buf) if ph == phase]


def _derive(taken, p, buf, thread_vars, shapes, R, temps=None, glob=False):
    """The contents of `buf` read in phase p: the stores of the last phase q < p that
    stores it, by the threads that take each path (`taken`: (path, boxes or None)).
    `glob`: buf is an output a one-CTA launch reads back; a refusal says so.

    At most one thread of a block stores each element: shown symbolically
    (`threads.injective` over the block's variables, the block's own index a parameter),
    else counted thread by thread on a small launch, else refused."""
    stored = {ph for path, _ in taken for ph, _, _ in _phase_stores(path, buf)}
    q = max((x for x in stored if x < p), default=None)
    what = f"{buf} is read and written by the kernel: " if glob else ""
    if p in stored:
        raise Unknown(f"{what}{buf} is loaded and stored in phase {p} (no barrier between a store and a load)")
    if q is None:
        raise Unknown(f"{what}{buf} is loaded in phase {p}, but no earlier phase stores it (an uninitialized read)")
    size = int(np.prod(shapes[buf]))
    sites = []
    for path, boxes in taken:
        for e, val in _shared_stores(path, q, buf):
            for s in sites:
                if s.e == e and s.value == val.e:
                    s.boxes = s.boxes + _box_dicts(boxes, thread_vars)
                    break
            else:
                sites.append(_Site(e, val.e, _box_dicts(boxes, thread_vars), tuple(thread_vars)))
    for s in sites:                         # every store of the phase inside the array
        for b in s.boxes:
            ok, _ = threads.forall_safe(b, lambda bb, e=s.e: (lambda lh: True if 0 <= lh[0] and lh[1] < size else
                                        False if lh[1] < 0 or lh[0] >= size else None)(R.narrowed(bb).of(e)))
            if not ok:
                raise Unknown(f"{buf}: a store of phase {q} outside [0, {size})")
    block_vars = tuple(v for v, _ in thread_vars if v.startswith("t"))
    grid_vars = tuple(v for v, _ in thread_vars if grid_var(v))
    ok, why = threads.injective([(s.e, s.boxes) for s in sites], block_vars, grid_vars, R)
    if not ok:
        _count_writers(sites, buf, q, size, thread_vars, why)
    d = _Derived(buf, q, sites, block_vars, R, temps)
    d.why = why
    return d


def _count_writers(sites, buf, q, size, thread_vars, why):
    """The small-launch fallback of `_derive`: count each element's writers per block."""
    if _launch_size(thread_vars) > ENUM_CAP:
        raise Unknown(f"{buf}: the stores of phase {q} are not shown to store each element at most once "
                      f"per block ({why}), and {_launch_size(thread_vars)} threads are too many to count")
    env = _thread_grid(thread_vars)
    tshape = tuple(n for _, n in thread_vars)
    bvars = [v for v, _ in thread_vars if grid_var(v)]
    count = np.zeros(tuple(n for v, n in thread_vars if grid_var(v)) + (size,), np.int64)
    for s in sites:
        mask = s.mask
        el = _eval_poly(s.e, env, tshape)[mask]
        np.add.at(count, tuple(env[v][mask] for v in bvars) + (el,), 1)
    if (count > 1).any():
        raise Unknown(f"{buf}: {int((count > 1).sum())} elements are stored by more than one thread in "
                      f"phase {q} (duplicate writers)")


def _nested(taken, d):
    """Whether contents `d` (derived from the stores of phase d.phase) are stored from values
    some path read from derived contents first: a value read k times in each of p phases is
    then copied k^p times into a claim when inlined (`_Temps` names it instead)."""
    return any(r[0] <= d.phase for path, _ in taken for r in path.reads)


def _phased(path, outputs=()):
    """Whether a path passes a barrier, or stores or loads shared memory (a store of one of
    the global buffers `outputs`, which a one-CTA launch logs, does not count)."""
    return (any(not (kind == "st" and buf in outputs) for _, buf, kind in path.log)
            or any(st[0] == "bar" or st[0].startswith("shared@") for st in path.stores))


class _ReadBack:
    """Phase contents (`_Mem.shared_inv`) with, in every phase, each output of a one-CTA
    launch with loops: its spec definition at the element read (`verify` checks that every
    store of it is before every load, and claims what each store stores)."""

    def __init__(self, base, outputs):
        self.base, self.outputs = base, outputs

    def get(self, phase, default=None):
        got = self.base.get(phase) if self.base is not None else None
        return {**(got or {}), **self.outputs}


class _definition_at:
    """What a load of an output read back reads at flat element f (a Poly), through the
    derived-contents protocol of `_Mem._phased` (`at`): `d`'s body at f's multi-index, its
    reduction variables renamed apart, each index in normal form where it has one (an index
    tensor's read, `y[s] == label`, is kept as it is). Its reads are marked READBACK: no
    writer to check (`_check_derived` skips them; `verify` checks the phases)."""

    phase = -1

    def __init__(self, d: Def, shape):
        self.d, self.shape = d, tuple(shape)

    def at(self, f: Poly, R):
        import itertools
        x = ints.to_iexpr(f)
        idx = core.unflat_index(x, self.shape) if len(self.shape) != 1 else (x,)
        body = core.subst(_fresh(self.d.body, itertools.count()), dict(zip(self.d.vars, idx)))
        return core.map_index(body, lambda i: _canonical_or_same(i, R)), READBACK, {}


READBACK = "read back"


def _check_barriers(taken, rep, thread_vars=None):
    """Every thread passes the same barrier instructions in the same order, so a phase
    number names the same span of the launch for all of them.

    With `thread_vars`: of every CTA, its own threads. A barrier orders the threads of one
    CTA only, and shared memory is a CTA's own, so two paths whose threads lie in disjoint
    sets of CTAs (`if (blockIdx.x < 512)`: every thread of a CTA agrees) need not pass
    the same barriers. Two paths with a CTA in common must."""
    seqs = [(tuple(st[1] for st in path.stores if st[0] == "bar"), boxes) for path, boxes in taken]
    if thread_vars is None or len({s for s, _ in seqs}) <= 1:
        bad = len({s for s, _ in seqs}) > 1
    else:
        ctas = [_cta_boxes(b, thread_vars) for _, b in seqs]
        bad = any(seqs[i][0] != seqs[j][0] and _ctas_meet(ctas[i], ctas[j])
                  for i in range(len(seqs)) for j in range(i))
    rep.int_checks.append(("every thread reaches the same barriers (of its CTA)", len({s for s, _ in seqs}), not bad))
    if bad:
        raise Unknown("the threads reach different barriers (a barrier under a thread-dependent branch)")


def _cta_boxes(boxes, thread_vars):
    """The CTAs a path's threads are in: each box over the grid variables only (None: all)."""
    if boxes is None:
        return None
    names = [v for v, _ in thread_vars]
    return [{v: r for v, r in threads.as_ranges(b, names).items() if v.startswith("b")} for b in boxes]


def _ctas_meet(a, b):
    """Whether two sets of CTA boxes share a CTA (None: every CTA)."""
    if a is None or b is None:
        return bool(a is None or a) and bool(b is None or b)
    return any(all(max(x[v][0], y[v][0]) <= min(x[v][1], y[v][1]) for v in x) for x in a for y in b)


def _block_uniform(boxes, thread_vars):
    """Whether the threads of `boxes` are whole CTAs: every box spans each thread axis of
    the block (tx, ty, tz) in full, so it constrains the grid variables only. Every thread
    of a CTA then agrees on taking the path (a guard on `blockIdx` alone): a barrier, or
    shared memory a loop leaves, on it is met by the whole CTA or by none of it."""
    if not boxes:
        return False
    names = [v for v, _ in thread_vars]
    full = {v: (0, n - 1) for v, n in thread_vars if v.startswith("t")}
    return all(all(threads.as_ranges(b, names)[v] == r for v, r in full.items()) for b in boxes)


def _check_derived(taken, derived, thread_vars, shapes, R, rep):
    """The checks that make derived shared contents what the threads read, over exactly the
    threads that take each path: one barrier sequence for all threads; no array loaded and
    stored in one phase; and each derived load reads, at every thread, an element that one
    thread stored in the phase it was derived from, the thread its solved variables name.

    The last is decided per box of readers (`_reads_from`): the solved writer, in the
    reader's block, executes the store site, and the site's element there is the element
    read. At most one thread of the block stores it (`_derive`), so it is the one store."""
    _check_barriers(taken, rep)
    kinds = {}
    for path, _ in taken:
        for ph, buf, kind in path.log:
            kinds.setdefault((ph, buf), set()).add(kind)
    for (ph, buf), k in sorted(kinds.items()):
        ok = k != {"ld", "st"}
        rep.int_checks.append((f"phase {ph}: {buf} is loaded or stored, not both", sorted(k), ok))
        if not ok:
            raise Unknown(f"{buf} is loaded and stored in phase {ph} (no barrier between a store and a load)")
    if not derived:
        return
    for ph, bufs in derived.items():        # the final paths store what the derivation used
        for buf, d in bufs.items():
            again = _derive(taken, ph, buf, thread_vars, shapes, R)
            same = (again.phase == d.phase and len(again.sites) == len(d.sites) and all(
                a.e == b.e and a.value == b.value and a.boxes == b.boxes for a, b in zip(again.sites, d.sites)))
            if not same:
                raise Unknown(f"{buf}: the stores of phase {d.phase} changed once later phases were derived")
    for path, boxes in taken:
        for ph, buf, f, k, sigma in path.reads:
            if k == READBACK:            # an output's definition (`_ReadBack`), not derived
                continue
            d = derived[ph][buf]
            site = d.sites[k]
            for v in d.block_vars:
                if v not in sigma:
                    raise Unknown(f"{buf}: element {site.e} does not name the writer's {v}")
            ok = all(_reads_from(site.boxes, sigma, f, site.e, R, b, d.block_vars)
                     for b in _box_dicts(boxes, thread_vars))
            rep.int_checks.append((f"phase {ph}: each load of {buf} at {f} reads the one store of phase {d.phase} "
                                   f"by thread {sigma}", d.why, ok))
            if not ok:
                raise Unknown(f"{buf}: a load of phase {ph} at {f} reads an element that no single thread "
                              f"stored in phase {d.phase} (an uninitialized read or a wrong writer)")


def _index_vars(e) -> set:
    """Every index variable `e` mentions, in reads, selects and reduction sizes, less the
    variables its reductions bind."""
    out = set()

    def look(x):
        if isinstance(x, IVar):
            out.add(x.name)
        elif isinstance(x, IBin):
            look(x.a); look(x.b)
        elif isinstance(x, core.IRead):
            for i in x.idx:
                look(i)
        return x

    bound = set()

    def walk(x):
        if isinstance(x, core.Reduction):
            bound.add(x.var)
        for f in getattr(x, "__dataclass_fields__", ()):
            y = getattr(x, f)
            for z in (y if isinstance(y, tuple) else (y,)):
                if isinstance(z, core.IExpr):
                    look(z)
                elif hasattr(z, "__dataclass_fields__"):
                    walk(z)
        return x

    walk(e)
    return out - bound


def _one_atom(p: Poly):
    """The atom when `p` is exactly one atom with coefficient 1, else None."""
    if len(p.terms) == 1 and p.terms[0][1] == 1 and len(p.terms[0][0]) == 1:
        return p.terms[0][0][0]
    return None


def _rejoin(p: Poly, R) -> Poly:
    """`p` with a number taken apart into digits put back together, by identities of
    floor division and remainder over the naturals (every atom's argument is one):

        (Q % M) % b = Q % b                    for b dividing M
        (Q // a) // b = Q // (a * b)
        (M / b) * (Q // M) + (Q % M) // b = Q // b     for b dividing M (b = 1: Q)

    A writer that numbers its threads `bx * 8 + tx` and a reader that solves them as
    digits of the element it reads meet in such sums. Each rewrite is applied only under
    its side condition (b divides M; the coefficients match), and every atom's argument
    is a natural (ints.div and ints.mod refuse a value that may be negative)."""
    out = const(0)
    for mono, c in p.terms:
        t = const(c)
        for a in mono:
            if a.kind == "var":
                t = t * var(a.name)
                continue
            arg = _rejoin(a.arg, R)
            inner = _one_atom(arg)
            if inner is not None and a.kind == "mod" and inner.kind == "mod" and inner.c % a.c == 0:
                t = t * ints.mod(inner.arg, a.c, R)
            elif inner is not None and a.kind == "div" and inner.kind == "div":
                t = t * ints.div(inner.arg, inner.c * a.c, R)
            else:
                t = t * (ints.div(arg, a.c, R) if a.kind == "div" else ints.mod(arg, a.c, R))
        out = out + t
    while True:
        d = out.d()
        for mono, k in d.items():
            # a digit joined to the digits below it, for naturals Q (X = Q // b, b = 1: Q):
            #   a * ((Q // (b * a)) % r) + X % a = X % (a * r)
            #   a * (Q // (b * a)) + X % a = X
            hit = _join_digit(mono, k, d, R) if len(mono) == 1 else None
            if hit is not None:
                out = out - hit[0] + hit[1]
                break
        else:
            mono = None
        if mono is not None:
            continue
        for mono, k in d.items():
            if len(mono) != 1 or mono[0].kind == "var":
                continue
            a = mono[0]
            if a.kind == "mod":                       # (Q % M) // 1
                rem, b = a, 1
            elif a.kind == "div" and _one_atom(a.arg) is not None and _one_atom(a.arg).kind == "mod":
                rem, b = _one_atom(a.arg), a.c
            else:
                continue
            if rem.c % b:
                continue
            quo = (ints.Atom("div", arg=rem.arg, c=rem.c),)
            if d.get(quo, 0) != k * (rem.c // b):
                continue
            out = out - Poly.of({mono: k, quo: k * (rem.c // b)}) + const(k) * ints.div(rem.arg, b, R)
            break
        else:
            return out


def _numbering(e: Poly, names, n_of):
    """The digits of a mixed-radix numbering `e` (its constant term aside): (coefficient,
    how many values the digit takes) for each term that is a variable of `names`, or one
    of v // c, v % c, over its range (`n_of[v]` values from 0). None when `e` is not such
    a sum, or a digit's span reaches past the next coefficient (digits that overlap)."""
    out = []
    for mono, c in e.terms:
        if mono == ():
            continue
        a = mono[0] if len(mono) == 1 else None
        if a is None or c <= 0:
            return None
        if a.kind == "var" and a.name in names:
            n = n_of[a.name]
        elif (a.kind in ("div", "mod") and len(a.arg.terms) == 1 and a.arg.terms[0][1] == 1
              and len(a.arg.terms[0][0]) == 1 and a.arg.terms[0][0][0].kind == "var"
              and a.arg.terms[0][0][0].name in names):
            nv = n_of[a.arg.terms[0][0][0].name]
            n = (nv - 1) // a.c + 1 if a.kind == "div" else min(a.c, nv)
        else:
            return None
        out.append((c, n))
    out.sort()
    for (c, n), (c2, _) in zip(out, out[1:]):
        if c * n > c2:
            return None
    return out


def _fit_index(polys, points):
    """Integer coefficients beta with polys[k] = polys[0] + sum_j beta_j (points[k][j] -
    points[0][j]) for every k, the differences constants; None when there are none."""
    from fractions import Fraction
    diffs = []
    for p in polys:
        d = (p - polys[0]).const()
        if d is None:
            return None
        diffs.append(d)
    nj = len(points[0])
    rows = [[Fraction(points[k][j] - points[0][j]) for j in range(nj)] + [Fraction(diffs[k])]
            for k in range(len(polys))]
    beta, r = [Fraction(0)] * nj, 0
    pivots = []
    for col in range(nj):                       # Gaussian elimination, exact
        piv = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        rows[r] = [x / rows[r][col] for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                rows[i] = [a - rows[i][col] * b for a, b in zip(rows[i], rows[r])]
        pivots.append((r, col))
        r += 1
    for r_, col in pivots:
        beta[col] = rows[r_][-1]
    if any(x.denominator != 1 for x in beta):
        return None
    beta = [int(x) for x in beta]
    for k in range(len(polys)):                 # every equation, exactly
        if sum(b * (points[k][j] - points[0][j]) for j, b in enumerate(beta)) != diffs[k]:
            return None
    return beta


def _family(sites, thread_vars, R, buf):
    """Store sites that differ only in a constant: one site over the writer's variables and
    site digits. `acc[a][b]` stored at `base + 16 a + 2 b` for a, b in 0..1 (an unrolled
    tile of outputs in each thread) is four sites whose offsets fill the gaps of the
    base's mixed radix; as one site at `base + 16 _s1 + 2 _s0` the element read solves
    for the site digits as for the thread (`_invert`), and the value is the four values'
    common form, each constant index that differs between them an affine function of the
    digits (`_fit_index`).

    Returns (site, the digit variables with their sizes, R with them ranged) or None. The
    site's boxes are each original site's boxes at its digits; its element at each site's
    digits is that site's element, and its value there, in canonical form, that site's
    value: checked here, so the site is the original stores renamed, nothing more (which
    thread stores which element is unchanged, as is the at-most-once check over them)."""
    if len(sites) < 2:
        return None
    names = {v for v, _ in thread_vars}
    n_of = dict(thread_vars)
    base = Poly.of({m: c for m, c in sites[0].e.terms if m != ()})
    offsets = [sites[k].e.d().get((), 0) for k in range(len(sites))]
    if any(Poly.of({m: c for m, c in st.e.terms if m != ()}) != base for st in sites):
        return None
    digits = _numbering(base, names, n_of)
    if digits is None:
        return None
    gaps, cur = [], 1                           # the positions the base leaves free
    for c, n in digits:
        if c > cur:
            if c % cur:
                return None
            gaps.append((cur, c // cur))
        cur = c * n
    points = []
    for off in offsets:
        pt = [(off // g) % r for g, r in gaps]
        if off < 0 or sum(x * g for x, (g, _) in zip(pt, gaps)) != off:
            return None
        points.append(tuple(pt))
    if len(set(points)) != len(points):
        return None
    used = [j for j in range(len(gaps)) if len({pt[j] for pt in points}) > 1]
    taken = names | set(R.r)
    svars = []
    for j in used:
        k = 0
        while f"_s{j}_{k}" in taken:
            k += 1
        svars.append((f"_s{j}_{k}", gaps[j][1]))
    gaps = [gaps[j] for j in used]
    points = [tuple(pt[j] for j in used) for pt in points]
    Rs = R.narrowed({v: (0, n - 1) for v, n in svars})
    S = [var(v) for v, _ in svars]
    element = base + const(offsets[0] - sum(x * g for x, (g, _) in zip(points[0], gaps)))
    for x, (g, _) in zip(S, gaps):
        element = element + const(g) * x

    def fit(xs):
        """One index expression for the sites' `xs`, over the digits."""
        try:
            ps = [ints.from_iexpr(x, Rs) for x in xs]
        except (Unknown, KeyError):
            raise Unknown("index")
        if all(p == ps[0] for p in ps):
            return xs[0]
        beta = _fit_index(ps, points)
        if beta is None:
            raise Unknown("index")
        p = ps[0]
        for b, x, x0 in zip(beta, S, points[0]):
            p = p + const(b) * (x - const(x0))
        return ints.to_iexpr(p)

    def common(es):
        e0 = es[0]
        if any(type(e) is not type(e0) for e in es):
            raise Unknown("shape")
        if isinstance(e0, (core.Const, core.Prev)):
            if any(e != e0 for e in es):
                raise Unknown("shape")
            return e0
        if isinstance(e0, core.Read):
            if any(e.tensor != e0.tensor or len(e.idx) != len(e0.idx) for e in es):
                raise Unknown("shape")
            return core.Read(e0.tensor, tuple(fit([e.idx[i] for e in es]) for i in range(len(e0.idx))))
        if isinstance(e0, (core.Add, core.Mul)):
            return type(e0)(common([e.a for e in es]), common([e.b for e in es]))
        if isinstance(e0, core.Neg):
            return core.Neg(common([e.a for e in es]))
        if isinstance(e0, core.Fn):
            if any(e.name != e0.name for e in es):
                raise Unknown("shape")
            return core.Fn(e0.name, common([e.a for e in es]))
        if isinstance(e0, core.Select):
            return core.Select(fit([e.i for e in es]), fit([e.j for e in es]),
                               common([e.a for e in es]), common([e.b for e in es]))
        raise Unknown("shape")          # reductions (bound variables), Rand, ...
    try:
        value = common([st.value for st in sites])
    except Unknown:
        return None
    for st, pt in zip(sites, points):       # the family at each site's digits is that site
        at = {v: const(x) for (v, _), x in zip(svars, pt)}
        try:
            same_e = _sub_poly(element, at, R) == st.e
            mine = ints.canonical(core.subst(value, {v: IConst(x) for (v, _), x in zip(svars, pt)}), R)
            same_v = mine == ints.canonical(st.value, R)
        except (Unknown, KeyError):
            return None
        if not (same_e and same_v):
            return None
    boxes = [{**b, **{v: (x, x) for (v, _), x in zip(svars, pt)}} for st, pt in zip(sites, points) for b in st.boxes]
    tv = tuple(thread_vars) + tuple(svars)
    return _Site(element, value, boxes, tv), tuple(svars), Rs


def _join_digit(mono, k, d, R):
    """For `_rejoin`: the term k * mono, a digit `(Q // c) % r` or `Q // c` of a natural Q,
    and the digit below it in `d` (c = b * a: `(Q // b) % a`, with coefficient k / a),
    as (both terms, their sum as one term) by the identities of floor division and
    remainder: a * ((Q // (b a)) % r) + (Q // b) % a = (Q // b) % (a r), and
    a * (Q // (b a)) + (Q // b) % a = Q // b. None when no such pair is in `d`."""
    hi = mono[0]
    if hi.kind == "mod" and _one_atom(hi.arg) is not None and _one_atom(hi.arg).kind == "div":
        q, r = _one_atom(hi.arg), hi.c
    elif hi.kind == "div":
        q, r = hi, None
    else:
        return None
    Q, c = q.arg, q.c
    for a in range(2, c + 1):
        if c % a or k % a:
            continue
        b, kk = c // a, k // a
        try:
            x = ints.div(Q, b, R) if b > 1 else Q
            low = ints.mod(x, a, R)
        except Unknown:
            continue
        key = _one_atom(low)
        if key is None or d.get((key,), 0) != kk:
            continue
        try:
            joined = ints.mod(x, a * r, R) if r is not None else x
        except Unknown:
            continue
        return Poly.of({mono: k, (key,): kk}), const(kk) * joined
    return None


class _Scratch:
    """What a scratch buffer holds after the one launch that writes it: at element j, the
    value the one thread that stored j stored, read through that thread's variables solved
    from j. The values are over the writer's thread variables and ranges (`R`); a reading
    launch substitutes the solved variables into them under its own ranges."""

    def __init__(self, buf, size, sites, thread_vars, R, launch):
        self.buf, self.size, self.sites, self.thread_vars, self.R = buf, size, sites, thread_vars, R
        self.launch = launch
        self.vars = tuple(v for v, _ in thread_vars)
        self.owner = None           # per element, the site that stores it (small writers only)
        self.reader = None          # the reading launch's thread variables, set by verify
        self.family = None          # (site, digit variables, R): the sites as one (`_family`)

    def site(self, k):
        """Store site k; k = len(sites) is the family of all of them (`_family`)."""
        return self.family[0] if k == len(self.sites) and self.family else self.sites[k]

    def vars_of(self, k):
        """The writer variables site k's element and value are over."""
        if k == len(self.sites) and self.family:
            return self.vars + tuple(v for v, _ in self.family[1])
        return self.vars

    def _solve_family(self, f, R):
        """The writer's variables and site digits with the family's element at them = f,
        exactly (as an identity of polynomials, digits rejoined); else None."""
        if not self.family:
            return None
        site, svars, Rs = self.family
        names = self.vars_of(len(self.sites))
        try:
            sigma = _invert(site.e, f, names, R)
        except Unknown:
            return None
        for v in names:
            pinned = {b[v] for b in site.boxes if v in b}
            if v not in sigma and len(pinned) == 1 and all(b.get(v) is not None for b in site.boxes):
                lo, hi = next(iter(pinned))
                if lo == hi:
                    sigma = {**sigma, v: const(lo)}
        if set(sigma) != set(names):
            return None
        try:
            if _rejoin(_sub_poly(site.e, sigma, R), R) != _rejoin(_sub_poly(f, {}, R), R):
                return None
        except Unknown:
            return None
        return sigma

    def solve(self, k, f, R):
        """The writer's thread variables, as polynomials over the reader's, with element
        e(sigma) = f: a mixed-radix reading of site k's element (`_invert`, over all of
        the writer's thread variables). A heuristic: `_check_scratch_reads` checks it."""
        site = self.sites[k]
        sigma = _invert(site.e, f, self.vars, R)
        for v in self.vars:
            # a variable the element does not name, at one value over every box of the site
            # (a loop's trip at a store outside that loop, pinned to 0): the writer's is that
            pinned = {b[v] for b in site.boxes if v in b}
            if v not in sigma and len(pinned) == 1 and all(b.get(v) is not None for b in site.boxes):
                lo, hi = next(iter(pinned))
                if lo == hi:
                    sigma = {**sigma, v: const(lo)}
        if set(sigma) != set(self.vars):
            raise Unknown(f"scratch buffer {self.buf}: element {site.e} does not name every writer thread "
                          f"variable {self.vars}")
        return sigma

    def counted(self):
        """How often each element is stored, and the site that stores it: by enumeration,
        for small writer launches only."""
        if _launch_size(self.thread_vars) > ENUM_CAP:
            raise Unknown(f"scratch buffer {self.buf}: {_launch_size(self.thread_vars)} writer threads are "
                          "too many to count")
        env = _thread_grid(self.thread_vars)
        tshape = tuple(n for _, n in self.thread_vars)
        count = np.zeros(self.size, np.int64)
        owner = np.full(self.size, -1, np.int64)
        for k, site in enumerate(self.sites):
            el = _eval_poly(site.e, env, tshape)[site.mask]
            np.add.at(count, el, 1)
            owner[el] = k
        self.owner = owner
        return count, owner

    def _reader_env(self):
        if self.reader is None or _launch_size(self.reader) > ENUM_CAP:
            return None
        return _thread_grid(self.reader), tuple(n for _, n in self.reader)

    def carry(self, value, sigma, R):
        """The writer's value with its thread variables replaced, all at once, by `sigma`
        (over the reader's variables), each index in normal form under the reader's ranges
        with its digits rejoined (`_rejoin`: three identities of floor division and
        remainder over the naturals, each applied only under its side condition). A
        reduction's own variable is ranged over its size in its body (`_subst_ranged`)."""
        return _subst_ranged(value, sigma, self.R, R, rejoin=True)

    def at(self, f: Poly, R):
        found = []
        for k in range(len(self.sites)):
            try:
                found.append((k, self.solve(k, f, R)))
            except Unknown:
                continue
        def exact(k, sg):
            try:
                return _rejoin(_sub_poly(self.sites[k].e, sg, R), R) == _rejoin(_sub_poly(f, {}, R), R)
            except Unknown:
                return False
        if self.family and not (len(found) == 1 and exact(*found[0])) and \
                len([1 for k, sg in found if exact(k, sg)]) != 1:
            # no one site is exactly the element read: the sites as one, their digits
            # solved from the element as the thread's are (an interleaved tile of outputs)
            sigma = self._solve_family(f, R)
            if sigma is not None:
                k = len(self.sites)
                value = _subst_ranged(self.family[0].value, sigma, self.family[2], R, rejoin=True)
                free = _index_vars(value) - set(R.r)
                if free:
                    raise Unknown(f"scratch buffer {self.buf}: the value read at {f} still names {sorted(free)}")
                return value, k, sigma
        if len(found) > 1:
            # several sites solve: keep those whose element at the solved writer is f itself
            found = [(k, sg) for k, sg in found if exact(k, sg)] or found
        env = self._reader_env() if len(found) > 1 else None
        if len(found) > 1 and env is not None and _launch_size(self.thread_vars) <= ENUM_CAP:
            # still several: keep the one that owns the elements read (small launches)
            try:
                if self.owner is None:
                    self.counted()
                fv = _eval_poly(f, *env).reshape(-1)
                fv = fv[(fv >= 0) & (fv < self.size)]
                owners = set(self.owner[fv].tolist())
                found = [(k, sg) for k, sg in found if owners == {k}]
            except Unknown:
                pass
        if len(found) != 1:
            raise Unknown(f"a read of scratch buffer {self.buf} at {f}: {len(found)} store sites of launch "
                          f"{self.launch} could have written it (one is needed)")
        k, sigma = found[0]
        value = self.carry(self.sites[k].value, sigma, R)
        free = _index_vars(value) - set(R.r)
        if free:
            raise Unknown(f"scratch buffer {self.buf}: the value read at {f} still names {sorted(free)}")
        return value, k, sigma


def _as_dicts(boxes, thread_vars):
    """A path's threads as {variable: (lo, hi)} boxes: None (every thread) and tuple boxes
    over `thread_vars` converted, a list of dicts (a loop body's (trip, thread) boxes) kept."""
    if boxes is not None and boxes and isinstance(boxes[0], dict):
        return list(boxes)
    return _box_dicts(boxes, thread_vars)


def _collect_scratch(taken, outs, shapes, thread_vars, R, name):
    """The scratch buffers this launch writes: each store site and the threads that execute
    it. Every element at most once: shown symbolically (`threads.injective` over all the
    launch's thread variables), else counted on a small launch, else refused.

    With loops, `thread_vars` also holds each loop's trip variable (over 0 .. T - 1) and
    `taken` gives each path's (trip, thread) boxes as dicts over all of them (a store
    outside a loop at its trip pinned to 0): a writer is then a (trip, thread) pair, and
    every element is stored by at most one such pair."""
    out = {}
    for buf in outs:
        size = int(np.prod(shapes[buf]))
        sites = []
        for path, boxes in taken:
            for sp, b, e, val in path.stores:
                if b != buf or sp != "global":
                    continue
                if R.data_atoms(e) or any(v in R.data for v in _index_vars(val.e)):
                    raise Unknown(f"scratch buffer {buf}: a stored value or element depends on loaded index data")
                for site in sites:
                    if site.e == e and site.value == val.e:
                        site.boxes = site.boxes + _as_dicts(boxes, thread_vars)
                        break
                else:
                    sites.append(_Site(e, val.e, _as_dicts(boxes, thread_vars), tuple(thread_vars)))
        if not sites:
            continue
        contents = _Scratch(buf, size, sites, thread_vars, R, name)
        for site in sites:
            for b in site.boxes:
                ok, _ = threads.forall_safe(b, lambda bb, e=site.e: (lambda lh: True if 0 <= lh[0] and lh[1] < size else
                                            False if lh[1] < 0 or lh[0] >= size else None)(R.narrowed(bb).of(e)))
                if not ok:
                    raise Unknown(f"scratch buffer {buf}: a store outside [0, {size})")
        ok, why = threads.injective([(s.e, s.boxes) for s in sites], tuple(v for v, _ in thread_vars), (), R)
        contents.why = why
        if not ok:
            if _launch_size(thread_vars) > ENUM_CAP:
                raise Unknown(f"scratch buffer {buf}: the stores are not shown to store each element at most once "
                              f"({why}), and {_launch_size(thread_vars)} threads are too many to count")
            count, _ = contents.counted()        # small writer: count (the fallback)
            if (count > 1).any():
                raise Unknown(f"scratch buffer {buf}: {int((count > 1).sum())} elements are stored by more "
                              "than one thread (duplicate writers)")
        contents.family = _family(sites, thread_vars, R, buf)
        out[buf] = contents
    return out


def _check_scratch_reads(taken, scratch_in, thread_vars, R, rep):
    """Each scratch read, at every thread that takes its path, decided per box of readers
    (`_reads_from`): the element is in the buffer, the solved writer is a thread of the
    writer's launch that executes the solved store site, and that site stores exactly this
    element there. The writer stores each element at most once (`_collect_scratch`), so
    nothing else stores it."""
    for path, boxes in taken:
        for buf, f, k, sigma in path.gathers:
            d = scratch_in[buf]
            site, wvars = d.site(k), d.vars_of(k)

            def inside(b, f=f, size=d.size):
                lo, hi = R.narrowed(b).of(f)
                return True if 0 <= lo and hi < size else False if hi < 0 or lo >= size else None
            ok = all(set(sigma) == set(wvars) and
                     _reads_from(site.boxes, sigma, f, site.e, R, b, wvars, extra=inside)
                     for b in _as_dicts(boxes, thread_vars))
            rep.int_checks.append((f"each read of scratch {buf} at {f} is the one store of launch {d.launch} "
                                   f"by thread {sigma}", d.why, ok))
            if not ok:
                raise Unknown(f"scratch buffer {buf}: a read at {f} is not of an element exactly one thread of "
                              f"launch {d.launch} stored (an unwritten element or a wrong writer)")
            rep.scratch_reads.append((buf, f, k, sigma))


def _cond_vars(conds) -> set | None:
    """Every variable the branch conditions mention (inside atoms too), or None when one is
    not an integer comparison."""
    out = set()

    def poly_vars(p):
        for mono, _ in p.terms:
            for a in mono:
                if a.kind == "var":
                    out.add(a.name)
                else:
                    poly_vars(a.arg)

    def walk(c):
        if isinstance(c, P):
            for x in (c.a, c.b):
                if not isinstance(x, I):
                    return False
                poly_vars(x.p)
            return True
        if isinstance(c, symbolic.PB):
            return all(walk(x) for x in c.args)
        return False
    for c, _ in conds:
        if not walk(c):
            return None
    return out


def _ix(p: Poly) -> str:
    """An index polynomial as Lemma writes it (diagnostics)."""
    return core.pi(ints.to_iexpr(p))


def _check_sync(taken, flag_bufs, flags, epochs, held, devices, thread_vars, R, rep, exactly_once):
    """The flag argument of MULTI_GPU_STEP2.md, over the paths some thread takes that make
    flag events (`taken`: (path, its conditions with the context that reached it, boxes)).

    1. Each flag element is released exactly once, over the threads of every rank, and
       every flag store is a release (`symbolic._Mem` refuses any other store to a flag).
    2. Every release stores a fresh value: a constant, or (with an epoch) exactly the epoch
       the host passes this launch, e + C (`Epoch`), that no flag holds when the launch
       starts (`held`, a `Held` per buffer: the host's init, below e at the module's first
       launch on an epoch buffer, or the values the last launch on the buffer released,
       which this check returns in `rep.flags_left`).
    3. Each wait is matched: for σ = (u0 := ρ(u0)), ρ the launching rank or a rank of a
       peer line, a release whose flag element at σ is the element the wait reads (in
       normal form), on a path whose conditions are the wait's and do not mention u0 (so
       thread (ρ(u0), c) makes it when thread (u0, c) waits), storing the value waited for.
       That release is then the only store of that value to that flag, and the acquire that
       read it synchronizes with it.
    4. Each guarded load (an output loaded after a wait on its path, which reads the
       output's definition) is preceded on its path by a wait matched by some (σ, release)
       whose path stores that output, before the release (before its fence), at an element
       that is the loaded one at σ. The exactly-once check of the output makes that store
       the element's only one: the load reads it (happens-before through the flag).

    Equality is checked, never assumed: the choice of ρ cannot make a proof wrong."""
    tv = [v for v, _ in thread_vars]

    def show(p):
        """A flag value as Lemma writes it, the epoch variable by its parameter's name."""
        text = _ix(p)
        for b, (name, _) in epochs.items():
            text = re.sub(rf"\b{name}\b", flags[b][2], text)
        return text
    # 1. each flag element released exactly once
    released, domains = {b: [] for b in flag_bufs}, []
    for path, _, boxes in taken:
        for k, ev in enumerate(path.sync):
            if ev.kind != "release":
                continue
            site = f"{path.start}->{path.end}#release{k}"
            if boxes is None:
                released[ev.buf].append((ev.buf, ev.element, tuple(tv), tuple(n for _, n in thread_vars), site))
                domains.append((ev.buf, ev.element, {v: (0, n - 1) for v, n in thread_vars}))
                continue
            for vars_, shape_, sub in _boxes_of(boxes, thread_vars):
                domain = {}
                for v, n in zip(vars_, shape_):
                    lo = (sub[v] - var(v)).const() if v in sub else 0
                    domain[v] = (lo, lo + n - 1)
                for v, x in sub.items():
                    if x.const() is not None:
                        domain[v] = (x.const(), x.const())
                domains.append((ev.buf, ev.element, domain))
                Rb = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_)})
                released[ev.buf].append((ev.buf, _sub_poly(ev.element, sub, Rb), vars_, shape_, site))
    for buf in sorted(flag_bufs):
        ok, why = exactly_once(buf, released[buf], domains, flag_shape(devices, buf)[0])
        rep.int_checks.append((f"flag {buf}: every element released exactly once", why, ok))
        if not ok:
            raise Unknown(f"flag {buf}: {why}")
    # 2. every release stores a fresh value: with an epoch, exactly the epoch the host
    #    passes this launch; without, a constant. Fresh: no flag holds it when the launch
    #    starts (`Held`: the module's start, or what the last launch on the flag released)
    left = {b: [] for b in flag_bufs}
    for path, _, _ in taken:
        for ev in path.sync:
            if ev.kind != "release":
                continue
            _, init, ep = flags[ev.buf]
            if ep is not None:
                name, off = epochs[ev.buf]
                ok = ev.value == var(name) + const(off)
                lo, _ = R.r[name]
                why = (f"{ev.buf}: the release stores {show(ev.value)}, but every flag is only known to be "
                       f"below {ep} ({lo} <= {ep} < 2^32): an earlier call may have left it" if not off else
                       f"{ev.buf}: the release stores {show(ev.value)}, not {ep} + {off}, the epoch the host "
                       "passes this launch")
            else:
                ok = ev.value.const() is not None
                why = f"{ev.buf}: the release stores {show(ev.value)}, not a constant"
            rep.int_checks.append((f"flag {ev.buf}: the release stores the epoch or a constant", show(ev.value), ok))
            if not ok:
                raise Unknown(why)
            h = held.get(ev.buf) or Held.start(init, ep)
            if h.values is None:
                ok = R.of(ev.value - var(epochs[ev.buf][0]))[0] >= 0
                why = (f"{ev.buf}: the release stores {show(ev.value)}, but every flag is only known to be "
                       f"below {ep}: an earlier call may have left it")
            else:
                bad = [v for v in h.values if R.of(ev.value - v)[0] <= 0 <= R.of(ev.value - v)[1]]
                ok = not bad
                why = (f"{ev.buf}: the release stores {show(ev.value)}, but a flag may already hold "
                       f"{show(bad[0]) if bad else ''} when the launch starts, left by {h.by}: a wait could "
                       "observe that earlier release")
            rep.int_checks.append((f"flag {ev.buf}: the release stores {show(ev.value)}, which no flag holds when "
                                   f"the launch starts (" + ("every flag is below " + ep if h.values is None else
                                   "each holds " + " or ".join(show(v) for v in h.values)) + f", left by {h.by})",
                                   show(ev.value), ok))
            if not ok:
                raise Unknown(why)
            left[ev.buf].append(ev.value)
    rep.flags_left = {b: tuple(dict.fromkeys(vs)) for b, vs in left.items()}
    # 3. every wait matched with a release of the thread its σ names
    rhos = [(DEVICE_VAR, var(DEVICE_VAR))]
    for rank in devices.ranks.values():
        rho = ints.from_iexpr(rank, R)
        if all(rho != r for _, r in rhos):
            rhos.append((core.pi(rank), rho))
    releases = [(ev, conds, path, j) for path, conds, _ in taken for j, ev in enumerate(path.sync)
                if ev.kind == "release"]
    matches = {}
    for path, conds, _ in taken:
        for k, ev in enumerate(path.sync):
            if ev.kind != "wait":
                continue
            found, near = [], []
            names = _cond_vars(conds)
            plain = names is not None and names <= set(tv) - {DEVICE_VAR}
            for text, rho in rhos:
                for r, rconds, rpath, j in releases:
                    if r.buf != ev.buf or _sub_poly(r.element, {DEVICE_VAR: rho}, R) != ev.element:
                        continue
                    if not plain or rconds != conds:
                        near.append(f"the release of thread (u0 := {text}) stores it on other branch conditions, or "
                                    "on conditions that mention u0 or more than the thread coordinates")
                    elif r.value != ev.value:
                        near.append(f"the release of thread (u0 := {text}) stores {show(r.value)}, the wait "
                                    f"reads until {show(ev.value)}")
                    elif rpath is not path or j > k:
                        # thread (ρ(u0), c) takes this path too: its release must come before
                        # its own wait, or every thread waits before it releases (deadlock)
                        near.append(f"the release of thread (u0 := {text}) is not before the wait on the path "
                                    "they both take (each thread would wait before it releases)")
                    else:
                        found.append((text, rho, r))
            matches[id(path), k] = found
            ok = bool(found)
            rep.int_checks.append((f"{ev.buf}: the spin-wait at {ev.site} reads {_ix(ev.element)}, released "
                                   f"by the thread {', '.join(t for t, _, _ in found)}", _ix(ev.element), ok))
            if not ok:
                raise Unknown(f"{ev.buf}: the spin-wait at {ev.site} reads element {_ix(ev.element)}, which "
                              f"no release of the launch's thread (u0 := {' or '.join(t for t, _ in rhos)}) with the "
                              f"same coordinates stores{': ' + '; '.join(near) if near else ''}")
    # 4. every guarded load reads an element stored before the release its wait observes
    for path, conds, _ in taken:
        for k, ev in enumerate(path.sync):
            if ev.kind != "guarded":
                continue
            seen, ok = [], False
            for j in range(k):
                if path.sync[j].kind != "wait":
                    continue
                for text, rho, r in matches[id(path), j]:
                    stored = [_sub_poly(e, {DEVICE_VAR: rho}, R) for space, b, e, _ in r.stores
                              if space == "global" and b == ev.buf]
                    if any(e == ev.element for e in stored):
                        ok = True
                        rep.int_checks.append((f"{ev.buf}: the load at {_ix(ev.element)} after the spin-wait "
                                               f"at {path.sync[j].site} reads the store of thread (u0 := {text}) "
                                               "before the release it observes", "vc._check_sync", True))
                        break
                    who = ("its own thread's release" if text == DEVICE_VAR else
                           f"the release of thread (u0 := {text})")
                    seen.append(f"the wait at {path.sync[j].site} observes {who}, which stores {ev.buf} at "
                                f"{', '.join(_ix(e) for e in stored)} before it" if stored else
                                f"no store of {ev.buf} comes before the release the wait at {path.sync[j].site} "
                                f"observes ({who})")
                if ok:
                    break
            if not ok:
                raise Unknown(f"{ev.buf} is read and written by the kernel: the load of {ev.buf} at "
                              f"{_ix(ev.element)} after a spin-wait is not of a store before the release it "
                              f"observes: {'; '.join(seen)}")


def verify(kernel, spec: Program, *, grid, block, names: dict, loops: list[Loop], timeout=600, types=None,
           scratch_in=None, scratch_out=None, shared_temps=False, devices=None):
    """`types`, when given, is each buffer's element type as the source declares it
    (`int`, `float`): an index input must be `int` memory and every other buffer `float`.
    `scratch_in` (name -> `_Scratch`) and `scratch_out` (name -> shape) are the scratch
    buffers earlier launches wrote and this one writes (see `verify_launches`).

    `shared_temps`: read derived contents (shared arrays, and global buffers a one-CTA
    launch reads back) from named definitions (`_Temps`), not inlined at every read. Off by
    default; a claim past the flat gate's budget with derived contents retries with it."""
    scratch_in, scratch_out = dict(scratch_in or {}), dict(scratch_out or {})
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
    params, shapes, scalars, index, elements = {}, {}, {}, {}, {}
    flags = devices.flags if devices is not None else {}
    epochs = {}                        # flag buffer -> (the variable e of its epoch, the C of e + C)
    for p, ty in kernel.params:
        buf = names[p]
        if isinstance(buf, bool):
            raise Unknown(f"parameter {p} bound to {buf}")
        if isinstance(buf, int):
            # A by-value size: this launch's number, exactly as grid and block are.
            scalars[p] = _scalar(p, ty, buf)
            continue
        if isinstance(buf, Epoch):
            # the epoch of a flag buffer: one variable over every call, [init + 1, 2^32 - 1]
            if buf.flag not in flags or flags[buf.flag][2] is None or buf.flag in epochs:
                raise Unknown(f"parameter {p} is bound to the epoch of {buf.flag}, which has no epoch here")
            if ty not in ("u32", "b32") or p in kernel.aggregates:
                raise Unknown(f"the epoch of {buf.flag} is parameter {p} of type {ty}, not a 32-bit unsigned")
            name = f"epoch_{buf.flag}"
            if name in ranges:
                raise Unknown(f"{name} is already a variable of the launch")
            held_ = devices.held.get(buf.flag)
            top = max(buf.offset, held_.top if held_ is not None else 0)
            if buf.offset < 0 or flags[buf.flag][1] + 1 > (1 << 32) - 1 - top:
                raise Unknown(f"the epoch of {buf.flag} plus {top} leaves no 32-bit value above its init")
            # e over [init + 1, 2^32 - 1 - top]: e + offset is a 32-bit value, never wrapped
            ranges[name] = (flags[buf.flag][1] + 1, (1 << 32) - 1 - top)
            params[p] = I(var(name) + const(buf.offset), 32)
            epochs[buf.flag] = (name, buf.offset)
            continue
        if not isinstance(buf, str):
            raise Unknown(f"parameter {p} bound to {buf!r}")
        if ty not in ("u64", "b64", "s64") or p in kernel.aggregates:
            raise Unknown(f"buffer {buf} bound to parameter {p} of type {ty}")
        ranges["@" + buf] = (1 << 32, 1 << 44)
        params[p] = I(var("@" + buf), 64)
        if buf in flags:
            # 32-bit unsigned flags, no spec tensor and no typed tensor contract
            shapes[buf] = flag_shape(devices, buf)
            elements[buf] = symbolic.Element("flag", 4)
            continue
        shapes[buf] = (scratch_out[buf] if buf in scratch_out else
                       (scratch_in[buf].size,) if buf in scratch_in else spec.shape_of(buf))
        inp = next((i for i in spec.inputs if i.name == buf), None)
        is_index = inp is not None and inp.kind == "index"
        elements[buf] = symbolic.buffer_contract(
            buf, None if types is None else types.get(buf, "undeclared"), is_index,
            inp.bound if is_index else None)
        if is_index:
            index[buf] = inp.bound
    for s, nbytes in kernel.shared.items():
        ranges["&" + s] = (0, 1 << 16)
        shapes[s] = (nbytes // 4,)
    blocks = device_axis(devices, kernel, names, shapes, lambda b: elements[b].nbytes, ranges, thread_vars, params)
    flag_bufs = frozenset(b for b in names.values() if isinstance(b, str) and b in flags)
    for b, (_, _, ep) in flags.items():
        if b in flag_bufs and ep is not None and b not in epochs:
            raise Unknown(f"flag buffer {b} has epoch {ep}, which is not a parameter of {kernel.name}")
    for lp in loops:
        # one name per loop, none a thread variable, a buffer or the element variable: the
        # trip of a loop is a coordinate of its stores' writers, keyed by its name
        if lp.var in ranges or lp.var == ELEM or not lp.var or lp.var[0] in "@&$":
            raise Unknown(f"the loop at {lp.head} names its trip {lp.var}, which is already a variable here")
        if not isinstance(lp.trips, int) or lp.trips < 1:
            raise Unknown(f"the loop at {lp.head} has {lp.trips} trips")
        ranges[lp.var] = (0, lp.trips - 1)
    R = Ranges(ranges)
    dom = literal.LitTerms(R)
    temps = _Temps(spec.inputs, thread_vars, R, shapes) if shared_temps else None
    nested = []                        # per derived contents: stored from derived contents? (a retry names them)
    for p, (value, w) in scalars.items():
        params[p] = dom.iconst(value, w)          # with its certificate tree
    heads = {lp.head: lp for lp in loops}
    if len(heads) != len(loops):
        raise Unknown("two invariants for one loop head")
    grid_vars = {v for v, _ in thread_vars if grid_var(v)}
    contents = {lp.head: phase_contents(lp.shared, {lp.var} | grid_vars) for lp in loops}
    # what a barrier-free loop leaves in shared memory: over the element and the block only
    # (never the loop's own trip, or a thread of the block: one element, one value)
    stored_fns = {lp.head: phase_contents({0: lp.stored}, grid_vars).get(0, {}) for lp in loops}
    nbar = sum(1 for b in kernel.blocks.values() for i in b.instrs if i.op[0] == "bar")
    # Every cycle of the CFG passes a cutpoint: a loop head with an invariant, or a cycle
    # head without one, where a path is accepted only when no thread takes it (a dead loop).
    cuts = set(heads) | _cycle_heads(kernel)
    outputs = set(spec.outputs)

    # One CTA: `bar.sync` orders every thread's global accesses as it does its shared ones,
    # so an output stored in one phase may be read back in a later one. Without loops its
    # contents are derived as a shared array's are. With loops (all without a barrier, so
    # the launch has one phase numbering) it reads the spec's own definition of the output
    # at the element (`_ReadBack`): every store of it is a claim that it stores exactly
    # that, every element is stored exactly once, and every store is in a phase before
    # every load (checked below), so each element read holds its definition, as a later
    # launch reads what an earlier one proved. Across CTAs no barrier orders them: refused.
    one_cta = all(n == 1 for n in grid) and devices is None
    readback = {}
    # a one-CTA launch with loops logs its global stores (`global_raw`): an output's or a
    # scratch buffer's store does not stage shared memory (`_phased`)
    quiet = (outputs | set(scratch_out)) if loops and one_cta else set()
    if loops and one_cta:
        for p, _ in kernel.params:
            buf = names[p]
            if isinstance(buf, str) and buf in outputs and buf not in readback and \
                    not isinstance(spec.get(buf).body, core.Scan):
                readback[buf] = _definition_at(spec.get(buf), shapes[buf])

    def mem(phase=0, held=None):
        """The memory of an exploration that starts in `phase` (one numbering for the whole
        launch outside loops with barriers), with the shared contents `held` (array ->
        (contents, the phase that stored them)) readable in every later phase."""
        m = symbolic._Mem(kernel, ids, params, shapes, R, dom)
        m.written = tuple(names[p] for p, _ in kernel.params if names[p] in outputs)
        m.index_bounds, m.elements = index, elements
        m.blocks = blocks
        m.scratch, m.scratch_out = scratch_in, frozenset(scratch_out)
        m.global_raw = one_cta
        m.phase = phase
        if held:
            m.shared_inv = {ph: {buf: fn for buf, (fn, sp) in held.items() if ph > sp}
                            for ph in range(phase, phase + nbar + 1)}
        if readback:
            m.shared_inv = _ReadBack(m.shared_inv, readback)
        if flag_bufs:
            m.flags, m.guarded = flag_bufs, guarded
        return m

    # flags: an output loaded after a spin-wait reads its definition at the element read
    # (`_check_sync` proves the wait observes the release that follows its one store)
    guarded = {}
    if flag_bufs:
        for p, _ in kernel.params:
            buf = names[p]
            if isinstance(buf, str) and buf in outputs and not isinstance(spec.get(buf).body, core.Scan):
                guarded[buf] = _definition_at(spec.get(buf), shapes[buf])
    sync_taken = []                    # (path, its conditions with the context, boxes): paths with flag events

    tv = tuple(v for v, _ in thread_vars)
    tshape = tuple(n for _, n in thread_vars)
    staged = []                        # per path explored before a loop's way out: whether it passed a phase
    derived_paths = {}                 # id -> path, for the paths whose shared stores _check_derived covers
    sites = []                         # (buffer, element Poly, vars, shapes, value, site id, box, as run)
    plain = set()                      # float VCs whose PTX side is the value the path computed, as is

    shared_sites = []                  # (phase, array, element, vars, shape, value, invariant)
    stored_sites = []                  # (loop, phase, array, element, vars, shape, value, contents)
    phase_table = {}                   # (phase, array) -> {"ld", "st"}, in the launch's one numbering
    stored_at = {}                     # (phase, array) -> the barrier-free loop that stores it then
    flat_loops = set()                 # heads of loops without a barrier, run in the launch's phases
    epoch = [0]                        # past a loop with barriers: a fresh phase numbering
    block_vars = tuple(v for v in tv if v.startswith("t"))

    def store_events(path, vars_, shape_, sub=None, lp=None, box=False, wvars=None):
        for k, (space, buf, e, val) in enumerate(path.stores):
            if space == "bar" or buf in scratch_out:      # scratch: _collect_scratch
                continue
            if space.startswith("shared@"):
                if not loops or id(path) in derived_paths:
                    continue            # derived contents: _check_derived covers these stores
                phase = int(space.split("@")[1])
                if lp is not None and lp.head in flat_loops:
                    # a barrier-free loop: what it leaves in the array (`Loop.stored`)
                    inv = stored_fns[lp.head].get(buf)
                    if inv is None or sub:
                        raise Unknown(f"a store to {buf} in the loop at {lp.head}: no invariant for what the "
                                      "array holds after the loop")
                    stored_sites.append((lp, phase, buf, e, vars_, shape_, val, inv, wvars))
                    continue
                inv = (contents[lp.head].get(phase + 1, {}) if lp else {}).get(buf)
                if inv is None or sub:
                    raise Unknown(f"a store to {buf} in phase {phase}: no invariant for what the next phase reads")
                shared_sites.append((phase, buf, e, vars_, shape_, val, inv, wvars or block_vars))
                continue
            # the threads (and iterations) that make this store, in launch coordinates, and
            # its element over them: for the symbolic exactly-once check
            domain = {}
            for v, n in zip(vars_, shape_):
                lo = (sub[v] - ints.var(v)).const() if sub and v in sub else 0
                domain[v] = (lo, lo + n - 1)
            for v, x in (sub or {}).items():
                if x.const() is not None:
                    domain[v] = (x.const(), x.const())
            rep.store_domains.append((buf, e, domain))
            if sub is not None:
                # canonical over the box: its variables range over 0 .. extent - 1 only
                Rb = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_)})
                e = _sub_poly(e, sub, Rb)
                if R.data:
                    val = F(_subst_expr(val.e, sub, R, Rb))
                else:
                    val = F(ints.canonical(core.subst(val.e, {kk: ints.to_iexpr(v) for kk, v in sub.items()}), Rb))
            sites.append((buf, e, vars_, shape_, val, f"{path.start}->{path.end}#{k}", box, sub is None))

    # entry ------------------------------------------------------------------------------
    # The threads that take each path are decided symbolically, as boxes over the launch
    # (`threads.decompose`): the boxes are exactly the threads whose path conditions hold.
    # A path no thread takes is dropped; a path some threads take ranges over its boxes,
    # and its accesses and stores range over them. The conditions of the path that reached
    # a loop still hold after it (thread variables do not change), so a path after the loop
    # is decided under them too.
    full = tuple((0, n - 1) for _, n in thread_vars)

    def boxes_of(path, ctx=()):
        """Which threads take the path, as boxes: None for all of them."""
        conds = tuple(ctx) + tuple(path.conds)
        if not conds:
            return None
        bs = threads.decompose(conds, thread_vars, R, MAX_BOXES)
        return None if bs == [full] else bs

    def live(paths, ctx=()):
        """The paths some thread takes, with their boxes; a path that ends at a cycle head
        without an invariant is refused unless no thread takes it."""
        out = []
        for p in paths:
            b = boxes_of(p, ctx)
            if b is not None and not b:
                continue
            if p.end != "ret" and p.end not in heads:
                raise Unknown(f"cycle at {p.end} without a cutpoint invariant")
            out.append((p, b))
        return out

    for contents_in in scratch_in.values():      # the launch that reads it (and the trips of its loops)
        contents_in.reader = list(thread_vars) + [(lp.var, lp.trips) for lp in loops]
    # With loops: every path some thread takes, with its (trip, thread) boxes as dicts over
    # the thread variables and the trip variables of the loops it is inside, for the scratch
    # checks (`_check_scratch_reads`, `_collect_scratch`) once every path is known.
    scratch_taken = []

    def explore_plain(start, regs, ctx=(), phase=0, held=None):
        """The paths from `start` (with loops: contents only from invariants and what loops
        leave). A load no phase's contents cover reads an opaque value while exploring, and
        is refused only on a path some thread takes (`live`, under `ctx`): the threads that
        skipped a guarded loop explore the branch after it that reads what the loop left
        (`if (b < 2)` again, or the `else` of the guard), which none of them takes."""
        pend = set()

        def pmem():
            m = mem(phase, held)
            m.derive = pend
            return m
        paths = symbolic.explore(kernel, start, regs, cuts, pmem)
        if pend:
            for p, _ in live(paths, ctx):
                if "unresolved " in repr((p.regs, p.stores, p.conds, p.bounds)):
                    ph, buf = min(pend)
                    raise Unknown(f"a load of {buf} in phase {ph}, for which no invariant says what it holds")
        return paths

    if loops:
        entry_paths = explore_plain(kernel.entry, {})
        staged.extend(_phased(p, quiet) for p in entry_paths)
    else:
        # Without loops the shared arrays need no invariant: each phase's contents are
        # derived from the stores of the phase before, one phase at a time, exploring again
        # once a phase is known, until every shared load reads derived contents.
        derived = {}
        while True:
            pending = set()

            def dmem():
                m = mem()
                m.shared_inv, m.derive = derived, pending
                return m
            entry_paths = symbolic.explore(kernel, kernel.entry, {}, cuts, dmem)
            if not pending:
                break
            taken = live(entry_paths)
            _check_barriers(taken, rep)
            first = min(ph for ph, _ in pending)
            for ph, buf in sorted(pending):
                if ph == first:
                    derived.setdefault(ph, {})[buf] = _derive(taken, ph, buf, thread_vars, shapes, R, temps,
                                                              glob=buf not in kernel.shared)
                    nested.append(_nested(taken, derived[ph][buf]))
        taken = live(entry_paths)
        _check_derived(taken, derived, thread_vars, shapes, R, rep)
        if scratch_in:
            _check_scratch_reads(taken, scratch_in, thread_vars, R, rep)
        if scratch_out:
            rep.scratch = _collect_scratch(taken, scratch_out, shapes, thread_vars, R, kernel.name)

    def record(path, boxes):
        """A path's accesses in bounds and its stores, at the threads that take it."""
        if boxes is None:
            for buf, e, size in path.bounds:
                symbolic.in_bounds(R, buf, e, size)
            store_events(path, tv, tshape)
            return
        for buf, e, size in path.bounds:
            _in_bounds_where(buf, e, size, boxes, R, thread_vars)
        for vars_, shape_, sub in _boxes_of(boxes, thread_vars):
            rep.int_checks.append((f"{path.start}->{path.end}: threads {dict(zip(vars_, shape_))} after {sub}",
                                   path.conds, True))
            store_events(path, vars_, shape_, sub=sub, box=True)

    def explore_after(start, regs, ctx, phase=0, held=None):
        """The paths from `start`, the way out of a loop, to `ret`. Shared contents derived
        as in a launch without loops, when that is all of them: no barrier, shared store or
        shared load before `start` (so its phases are numbered from 0 and the paths from it
        make every store a phase reads), no loop with phase invariants, and every path from
        it ends at `ret` (no later loop). Otherwise the plain exploration, as before."""
        plain = lambda: explore_plain(start, regs, ctx, phase, held)
        if any(staged) or any(lp.shared or lp.stored for lp in loops) or phase or held:
            return plain()
        derived = {}
        while True:
            pending = set()

            def dmem():
                m = mem()
                m.shared_inv, m.derive = derived, pending
                if readback:
                    m.shared_inv = _ReadBack(derived, readback)
                return m
            paths = symbolic.explore(kernel, start, regs, cuts, dmem)
            if any(p.end != "ret" for p in paths):
                return plain()
            if not pending:
                break
            taken = live(paths, ctx)
            _check_barriers(taken, rep)
            first = min(ph for ph, _ in pending)
            for ph, buf in sorted(pending):
                if ph == first:
                    derived.setdefault(ph, {})[buf] = _derive(taken, ph, buf, thread_vars, shapes, R, temps,
                                                              glob=buf not in kernel.shared)
                    nested.append(_nested(taken, derived[ph][buf]))
        if derived:
            _check_derived(live(paths, ctx), derived, thread_vars, shapes, R, rep)
            derived_paths.update((id(p), p) for p in paths)
        return paths

    # loop head -> its arrivals (the live path into it, its conditions, boxes, phase, held),
    # each run below on its own; order: (head, arrival) in the order reached
    arrivals, order = {}, []

    def log_phases(paths):
        """Each path's shared loads and stores, in the launch's one phase numbering."""
        for p in paths:
            for ph, buf, kind in p.log:
                phase_table.setdefault((ph, buf), set()).add(kind)

    def arrive(paths, ctx=(), phase=0, held=None):
        taken = live(paths, ctx)
        log_phases(p for p, _ in taken)
        if any(b is not None for _, b in taken):
            # threads part ways here: every one passes the same barriers as the threads of
            # its CTA (none after a loop only some threads of a CTA run, checked there)
            _check_barriers(taken, rep, thread_vars)
        for path, boxes in taken:
            record(path, boxes)
            if path.sync:
                sync_taken.append((path, tuple(ctx) + tuple(path.conds), boxes))
            if loops:
                scratch_taken.append((path, _box_dicts(boxes, thread_vars)))
            if path.end == "ret":
                continue
            # A loop reached by several paths: each a disjoint set of threads (the paths of
            # one exploration part ways at a branch; each later exploration goes on under
            # the conditions that reached it), run on its own below. Checked disjoint here.
            for other in arrivals.get(path.end, ()):
                a, b = _box_dicts(boxes, thread_vars), _box_dicts(other[2], thread_vars)
                if any(threads.overlap(x, y) for x in a for y in b):
                    raise Unknown(f"the loop at {path.end} is reached by two paths that share a thread")
            bars = sum(1 for st in path.stores if st[0] == "bar")
            arrivals.setdefault(path.end, []).append(
                (path, tuple(ctx) + tuple(path.conds), boxes, phase + bars, dict(held or {})))
            order.append((path.end, len(arrivals[path.end]) - 1))

    arrive(entry_paths)

    # loops ------------------------------------------------------------------------------
    def reachable(head, stop=()):
        """The blocks reachable from `head` without passing a block of `stop`."""
        seen, todo = set(), [head]
        while todo:
            b = todo.pop()
            if b in seen or b in stop:
                continue
            seen.add(b)
            todo.extend(kernel.blocks[b].succ)
        return seen

    def written_in(blocks):
        """Every register an instruction of `blocks` writes."""
        out = set()
        for b in blocks:
            for ins in kernel.blocks[b].instrs:
                if ins.op[0] not in ("st", "bra", "bar", "ret") and ins.args and isinstance(ins.args[0], str):
                    out.add(ins.args[0])
        return out

    lp_loads = {}
    done = 0
    while done < len(order):
        head, k_arr = order[done]
        lp = heads[head]
        done += 1
        path_in, ctx, boxes, phase_in, held = arrivals[head][k_arr]
        # the claims of a loop's second (third, ...) arrival: named apart
        sfx = f"_a{k_arr}" if k_arr else ""
        if len(arrivals[head]) > 1 and (lp.stored or lp.shared):
            raise Unknown(f"the loop at {lp.head} is reached by more than one path, and leaves shared memory or "
                          "has phase invariants (not in this driver)")
        pre = path_in.regs
        stop = {lp.post} if lp.post else set()
        # A loop with no barrier (and no phase invariants) runs in the phase it is reached
        # in: its loads read what earlier phases left (`held`), its stores are what it leaves
        # (`Loop.stored`), and the launch's one phase numbering goes on through it.
        flat = not lp.shared and not any(i.op[0] == "bar" for b in reachable(lp.head, stop)
                                         for i in kernel.blocks[b].instrs)
        if flat:
            flat_loops.add(lp.head)
        if lp.stored:
            if not flat:
                raise Unknown(f"the loop at {lp.head} says what it leaves in shared memory, but has a barrier or "
                              "phase invariants (its stores are not all in one phase)")
            if not lp.post:
                raise Unknown(f"the loop at {lp.head} says what it leaves in shared memory, but leaves mid-trip")
            if boxes is not None and not _block_uniform(boxes, thread_vars):
                # every thread of a CTA that runs it runs it: what it leaves is the CTA's,
                # held only on the paths under the guard (the others never read it)
                raise Unknown(f"the loop at {lp.head} is reached by only some threads of a CTA, and says what it "
                              "leaves in shared memory (not in this driver)")
            for buf in lp.stored:
                if buf not in kernel.shared:
                    raise Unknown(f"the loop at {lp.head} says what it leaves in {buf}, which is not a shared array")
                if (phase_in, buf) in stored_at:
                    raise Unknown(f"{buf} is stored in phase {phase_in} by two loops ({stored_at[phase_in, buf]} "
                                  f"and {lp.head})")
                stored_at[phase_in, buf] = lp.head
        # The threads that run the loop: every thread, or (a guard before it) a union of
        # boxes, each a box of its own below. Only some threads of a CTA run it: then no CTA
        # barrier may follow (the others would never meet it) and no shared memory is read
        # through a phase invariant. Whole CTAs run it (a guard on the grid variables only,
        # `_block_uniform`): every thread of each such CTA meets the barriers after it, and
        # the others, in other CTAs, are no party to them (`_check_barriers` per CTA).
        if boxes is None:
            parts = [(tv, tshape, None, {})]
        else:
            if lp.shared:
                raise Unknown(f"the loop at {lp.head} is reached by only some threads, and has shared-memory "
                              "phase invariants (not in this driver)")
            uniform = _block_uniform(boxes, thread_vars)
            after_head = reachable(lp.head)
            bars = sorted(b for b in after_head if any(i.op[0] == "bar" for i in kernel.blocks[b].instrs))
            if bars and not uniform:
                raise Unknown(f"a CTA barrier ({bars[0]}) in or after the loop at {lp.head}, which only some "
                              "threads reach (a barrier under a thread-dependent branch)")
            parts = []
            for vars_, shape_, sub in _boxes_of(boxes, thread_vars):
                # each variable over its box in the launch's own numbering: v + lo over lo..hi
                ranges_ = {}
                for v, n in zip(vars_, shape_):
                    lo = (sub[v] - var(v)).const() if v in sub else 0
                    if lo is None:
                        raise Unknown(f"the threads that reach the loop at {lp.head}: a box {sub} not of the "
                                      "form v + lo")
                    ranges_[v] = (lo, lo + n - 1)
                for v, x in sub.items():
                    if v not in ranges_:
                        if x.const() is None:
                            raise Unknown(f"the threads that reach the loop at {lp.head}: a box {sub} not of the "
                                          "form v + lo")
                        ranges_[v] = (x.const(), x.const())
                parts.append((vars_, shape_, sub, ranges_))
            rep.int_checks.append((f"{lp.head}: reached by the threads {[p[3] for p in parts]}, "
                                   + ("whole CTAs (barriers after it met by each)" if uniform else
                                      "no barrier after it"), ctx, True))

        def claim(name, lead_vars, lead_shape, got, want, lead_ranges=None):
            """got = want at every iteration of `lead_vars` and every thread that runs the loop."""
            for i, (vars_, shape_, sub, _) in enumerate(parts):
                nm = (name if len(parts) == 1 else f"{name}_box{i}") + sfx
                if sub is None:
                    plain.add(nm)
                    rep.float_vcs.append((nm, lead_vars + vars_, lead_shape + shape_, got, want))
                    continue
                Rb = R.narrowed({**{v: (0, n - 1) for v, n in zip(vars_, shape_)}, **(lead_ranges or {})})
                cs = {k: ints.to_iexpr(x) for k, x in sub.items()}
                g = _subst_expr(got, sub, R, Rb) if R.data else ints.canonical(core.subst(got, cs), Rb)
                w = _subst_expr(want, sub, R, Rb) if R.data else ints.canonical(core.subst(want, cs), Rb)
                rep.float_vcs.append((nm, lead_vars + vars_, lead_shape + shape_, g, w))

        def stores_over(path, lead_vars, lead_shape, at=None, wvars=None):
            """The stores of `path` at every thread that runs the loop; `at` fixes iterations (a
            variable of `lead_vars` it fixes is dropped from them)."""
            keep = [(v, n) for v, n in zip(lead_vars, lead_shape) if v not in (at or {})]
            lv, ls = tuple(v for v, _ in keep), tuple(n for _, n in keep)
            for vars_, shape_, sub, _ in parts:
                if sub is None and at is None:
                    store_events(path, lead_vars + vars_, lead_shape + shape_, lp=lp, wvars=wvars)
                elif sub is None:
                    store_events(path, lv + vars_, ls + shape_, sub=at, lp=lp, wvars=wvars)
                else:
                    store_events(path, lv + vars_, ls + shape_, sub={**sub, **(at or {})}, lp=lp, box=True,
                                 wvars=wvars)

        at0 = {lp.var: const(0)}
        for r, want in lp.ints.items():
            got = pre[r].p if r in pre and isinstance(pre[r], I) else None
            ok = got == _sub_poly(want, at0, R)
            rep.int_checks.append((f"entry {r}", got, ok))
            if not ok:
                raise Unknown(f"entry: {r} is {got}, the invariant says {_sub_poly(want, at0, R)}")
        for r, want in lp.floats.items():
            if r not in pre or not isinstance(pre[r], F):
                raise Unknown(f"entry: {r} holds no float on reaching {lp.head}")
            claim(f"entry_{r[1:]}", (), (), pre[r].e, ints.canonical(core.subst(want, {lp.var: IConst(0)}), R))

        # A register the loop may write holds only what the invariant says; one only written
        # once it has left (from its way out on) keeps its value through the loop.
        changed = written_in(reachable(lp.head, stop))
        regs = {r: v for r, v in pre.items() if r not in changed}
        for r, p in lp.ints.items():
            regs[r] = _held(p, 64 if r.startswith("%rd") else 32, R)
        for r, e in lp.floats.items():
            regs[r] = F(ints.canonical(e, R))
        mv = (lp.var,)
        go_round = [(0, lp.trips - 2)] if lp.trips > 1 else []

        def lmem(lp=lp):
            if flat:
                m = mem(phase_in, held)
            else:
                m = mem()
                m.shared_inv = contents[lp.head]
            m.no_sync = True            # no flag event in a counted loop (nor in a loop inside it)
            return m

        body = []
        runners = [{**{v: (0, n - 1) for v, n in thread_vars}, **rng} for _, _, _, rng in parts]
        full_rng = {v: (0, n - 1) for v, n in thread_vars}
        loop_blocks = reachable(lp.head, stop) if lp.post else set()
        inner = {h for h in heads if h != lp.head and h in loop_blocks}
        inner_done = set()

        def run_inner(p_in, ph0):
            """A loop inside this one (`ilp`), reached by `p_in` from this loop's head (whose
            exploration started in phase ph0): checked as any loop, its entry, step, way out
            and stores at every trip of this one (this loop's trip variable in scope, over
            all its trips), then continued from its way out. Returns the paths of this loop's
            trip through it: `p_in`, the inner loop (its registers the invariant at its T),
            and each path on from its way out, as one path (conditions, stores, accesses and
            phase log joined; the inner loop's own stores and log are checked here and its
            log joined in too). Only a loop without a barrier, inside no third loop, reached
            on every trip of this one by every thread that runs it, at one place."""
            ilp = heads[p_in.end]
            reach_runs = _iterations(p_in.conds, lp, R, thread_vars, runners)
            if not reach_runs:              # no trip of any thread takes this path
                return []
            if ilp.head in inner_done:
                raise Unknown(f"the loop at {ilp.head} is reached by more than one path of the loop at {lp.head}")
            inner_done.add(ilp.head)
            if ilp.shared or ilp.stored or not ilp.post:
                raise Unknown(f"the loop at {ilp.head}, inside the loop at {lp.head}, has phase invariants, says what "
                              "it leaves in shared memory, or leaves mid-trip (not in this driver)")
            istop = {ilp.post}
            iblocks = reachable(ilp.head, istop)
            if any(i.op[0] == "bar" for b in iblocks for i in kernel.blocks[b].instrs):
                raise Unknown(f"a barrier in the loop at {ilp.head}, inside the loop at {lp.head} (not in this driver)")
            if any(h in iblocks for h in heads if h != ilp.head) or lp.head in iblocks:
                raise Unknown(f"the loop at {ilp.head} has a loop inside, inside the loop at {lp.head} (not in "
                              "this driver)")
            ok = reach_runs == [(0, lp.trips - 1)]
            rep.int_checks.append((f"{ilp.head}: reached on every trip of {lp.head}", p_in.conds, ok))
            if not ok:
                raise Unknown(f"the loop at {ilp.head} is not reached on every trip of the loop at {lp.head} "
                              "(not in this driver)")
            phase_h = ph0 + sum(1 for st in p_in.stores if st[0] == "bar")
            T, Ti, mo, mi = lp.trips, ilp.trips, lp.var, ilp.var
            outer_all = {mo: (0, T - 1)}
            pre_i = p_in.regs
            for r, want in ilp.ints.items():
                got = pre_i[r].p if r in pre_i and isinstance(pre_i[r], I) else None
                ok = got == _sub_poly(want, {mi: const(0)}, R)
                rep.int_checks.append((f"entry {r} ({ilp.head})", got, ok))
                if not ok:
                    raise Unknown(f"entry: {r} is {got} at {ilp.head}, the invariant says {_sub_poly(want, {mi: const(0)}, R)}")
            for r, want in ilp.floats.items():
                if r not in pre_i or not isinstance(pre_i[r], F):
                    raise Unknown(f"entry: {r} holds no float on reaching {ilp.head}")
                claim(f"entry_{r[1:]}_{mi}", (mo,), (T,), pre_i[r].e,
                      ints.canonical(core.subst(want, {mi: IConst(0)}), R), outer_all)
            ichanged = written_in(iblocks)
            iregs = {r: v for r, v in pre_i.items() if r not in ichanged}
            for r, p in ilp.ints.items():
                iregs[r] = _held(p, 64 if r.startswith("%rd") else 32, R)
            for r, e in ilp.floats.items():
                iregs[r] = F(ints.canonical(e, R))

            def imem():
                m = lmem()
                m.phase = phase_h
                return m
            ibody = []
            for path in symbolic.explore(kernel, ilp.head, iregs, cuts | istop | stop, imem):
                runs = _iterations(path.conds, ilp, R, thread_vars, runners)
                if runs:
                    ibody.append((path, runs))
            if not ibody:
                raise Unknown(f"no iteration of the loop at {ilp.head} takes any path")
            iaround = [p for p, _ in ibody if p.end == ilp.head]
            same = len(iaround) == 1 and all(
                o.end == ilp.post and all(o.regs[r] == iaround[0].regs[r] for r in list(ilp.ints) + list(ilp.floats))
                for o, _ in ibody if o.end != ilp.head)
            lead, igo = (mo, mi), ([(0, Ti - 2)] if Ti > 1 else [])
            for path, runs in ibody:
                if any(st[0] == "bar" for st in path.stores):
                    raise Unknown(f"a barrier in the loop at {ilp.head}")
                for _, _, _, rng in parts:
                    Rp = R.narrowed({**rng, **outer_all, mi: (runs[0][0], runs[-1][1])})
                    for buf, e, size in path.bounds:
                        symbolic.in_bounds(Rp, buf, e, size)
                scratch_taken.append((path, [{**full_rng, **rng, **outer_all, mi: run}
                                             for _, _, _, rng in parts for run in runs]))
                if path.end == ilp.head:
                    ok = runs == igo
                    rep.int_checks.append((f"{ilp.head}: goes round exactly when {mi} + 1 < {Ti}", path.conds, ok))
                    if not ok:
                        raise Unknown(f"the loop at {ilp.head} goes round at {mi} in {_first(runs)}..., not exactly "
                                      f"{mi} + 1 < {Ti}")
                    nxt = {mi: var(mi) + const(1)}
                    for r, want in ilp.ints.items():
                        got = path.regs[r].p
                        ok = got == _sub_poly(want, nxt, R)
                        rep.int_checks.append((f"step {r} ({ilp.head})", got, ok))
                        if not ok:
                            raise Unknown(f"step: {r} is {got} at {ilp.head}, the invariant says {_sub_poly(want, nxt, R)}")
                    n_step = Ti if same else Ti - 1
                    for r, want in ilp.floats.items():
                        claim(f"step_{r[1:]}_{mi}", lead, (T, n_step), path.regs[r].e,
                              ints.canonical(core.subst(want, {mi: IBin("+", IVar(mi), IConst(1))}), R),
                              {**outer_all, mi: (0, n_step - 1)})
                    continue
                ok = runs == [(Ti - 1, Ti - 1)] and path.end == ilp.post
                rep.int_checks.append((f"{ilp.head}: leaves exactly at {mi} = {Ti - 1}", path.conds, ok))
                if not ok:
                    raise Unknown(f"the loop at {ilp.head} leaves at {mi} in {_first(runs)} (to {path.end}), not at "
                                  f"{Ti - 1} only")
                if not same:
                    last, end = {mi: const(Ti - 1)}, {mi: const(Ti)}
                    for r, want in ilp.ints.items():
                        got = path.regs.get(r)
                        got = _sub_poly(got.p, last, R) if isinstance(got, I) else None
                        ok = got == _sub_poly(want, end, R)
                        rep.int_checks.append((f"exit {r} ({ilp.head})", got, ok))
                        if not ok:
                            raise Unknown(f"exit: {r} is {got} at {ilp.head}, the invariant at {mi} = {Ti} says "
                                          f"{_sub_poly(want, end, R)}")
                    Rm = R.narrowed({mi: (0, 0)})
                    shift = {mi: var(mi) + const(Ti - 1)} if Ti > 1 else {}
                    for r, want in ilp.floats.items():
                        got = path.regs.get(r)
                        if not isinstance(got, F):
                            raise Unknown(f"exit: {r} holds no float on leaving {ilp.head}")
                        claim(f"exit_{r[1:]}_{mi}", lead, (T, 1), _subst_expr(got.e, shift, R, Rm) if shift else got.e,
                              ints.canonical(core.subst(want, {mi: IBin("+", IVar(mi), IConst(Ti))}), Rm),
                              {**outer_all, mi: (0, 0)})
            # the inner loop's stores, at every trip of both loops: its trip is a writer coordinate
            wv = (mi,) + block_vars if not flat else (mo, mi) + block_vars
            lists = [p.stores for p, _ in ibody]
            n = 0
            while all(len(l) > n for l in lists) and all(l[n] == lists[0][n] for l in lists):
                n += 1
            stores_over(symbolic.Path(ilp.head, ilp.head, {}, [], lists[0][:n]), lead, (T, Ti), wvars=wv)
            for p, _ in ibody:
                if p.end == ilp.head:
                    stores_over(symbolic.Path(ilp.head, ilp.head, {}, [], p.stores[n:]), lead, (T, Ti - 1), wvars=wv)
                else:
                    stores_over(symbolic.Path(ilp.head, "ret", {}, [], p.stores[n:]), lead, (T, Ti),
                                at={mi: const(Ti - 1)}, wvars=wv)
            # on from its way out, its registers the invariant at its T
            after = dict(iregs)
            for r, p in ilp.ints.items():
                after[r] = _held(_sub_poly(p, {mi: const(Ti)}, R), 64 if r.startswith("%rd") else 32, R)
            for r, e in ilp.floats.items():
                after[r] = F(ints.canonical(core.subst(e, {mi: IConst(Ti)}), R))
            ilog = [x for p, _ in ibody for x in p.log]
            if ilp.post in cuts:
                rest = [symbolic.Path(ilp.post, ilp.post, after, [], [])]
            else:
                rest = symbolic.explore(kernel, ilp.post, after, cuts | stop, imem)
            return [symbolic.Path(lp.head, q.end, q.regs, list(p_in.conds) + list(q.conds),
                                  list(p_in.stores) + list(q.stores), list(p_in.bounds) + list(q.bounds),
                                  list(p_in.log) + ilog + list(q.log),
                                  reads=list(p_in.reads) + list(q.reads), gathers=list(p_in.gathers) + list(q.gathers))
                    for q in rest]

        explored = list(symbolic.explore(kernel, lp.head, regs, cuts | stop, lmem))
        ph0 = phase_in if flat else 0
        trip_paths = []
        while explored:
            path = explored.pop(0)
            if path.end in inner:
                explored.extend(run_inner(path, ph0))
            else:
                trip_paths.append(path)
        for path in trip_paths:
            # the iterations that take this path (the same at every thread that runs the loop)
            runs = _iterations(path.conds, lp, R, thread_vars, runners)
            if runs:                                    # none: no iteration of any thread takes it
                body.append((path, runs))
        staged.extend(_phased(p, quiet) for p, _ in body)
        for path, runs in body:         # a trip's path at the iterations that take it, every thread running it
            scratch_taken.append((path, [{**full_rng, **rng, lp.var: run} for _, _, _, rng in parts for run in runs]))
        around = [p for p, _ in body if p.end == lp.head]
        # the way out computes the same registers (the test is the body's last instruction):
        # then the step condition holds for every m, the last included
        out_same = bool(lp.post) and len(around) == 1 and all(
            o.end == lp.post and all(o.regs[r] == around[0].regs[r] for r in list(lp.ints) + list(lp.floats))
            for o, _ in body if o.end != lp.head)
        for path, runs in body:
            # every access in bounds for the iterations and the threads that take this path
            for _, _, _, rng in parts:
                Rp = R.narrowed({**rng, lp.var: (runs[0][0], runs[-1][1])})
                for buf, e, size in path.bounds:
                    symbolic.in_bounds(Rp, buf, e, size)
            if path.end == lp.head:
                ok = runs == go_round
                rep.int_checks.append((f"{lp.head}: goes round exactly when m + 1 < {lp.trips}", path.conds, ok))
                if not ok:
                    raise Unknown(f"the loop goes round at m in {_first(runs)}..., not exactly m + 1 < {lp.trips}")
                nxt = {lp.var: var(lp.var) + const(1)}
                for r, want in lp.ints.items():
                    got = path.regs[r].p
                    ok = got == _sub_poly(want, nxt, R)
                    rep.int_checks.append((f"step {r}", got, ok))
                    if not ok:
                        raise Unknown(f"step: {r} is {got}, the invariant says {_sub_poly(want, nxt, R)}")
                n_step = lp.trips if out_same else lp.trips - 1
                for r, want in lp.floats.items():
                    claim(f"step_{r[1:]}", mv, (n_step,), path.regs[r].e,
                          ints.canonical(core.subst(want, {lp.var: IBin("+", IVar(lp.var), IConst(1))}), R),
                          {lp.var: (0, n_step - 1)})
                continue
            ok = runs == [(lp.trips - 1, lp.trips - 1)]
            rep.int_checks.append((f"{lp.head}: leaves exactly at m = {lp.trips - 1}", path.conds, ok))
            if not ok:
                raise Unknown(f"the loop leaves at m in {_first(runs)}, not at {lp.trips - 1} only")
            if lp.post:
                if path.end != lp.post:
                    raise Unknown("the way out does not compute what going round does")
                if not out_same:
                    # The way out read on its own, at the one trip that takes it (m = T - 1):
                    # its registers are the invariant at m = T, which is what follows reads.
                    last = {lp.var: const(lp.trips - 1)}
                    end = {lp.var: const(lp.trips)}
                    for r, want in lp.ints.items():
                        got = path.regs.get(r)
                        got = _sub_poly(got.p, last, R) if isinstance(got, I) else None
                        ok = got == _sub_poly(want, end, R)
                        rep.int_checks.append((f"exit {r}", got, ok))
                        if not ok:
                            raise Unknown(f"exit: {r} is {got} at m = {lp.trips - 1}, the invariant at m = "
                                          f"{lp.trips} says {_sub_poly(want, end, R)}")
                    # floats: as a step claim, over the one trip m' = m - (T - 1) in [0, 0],
                    # so the gate meets sum[j: n](f) + f(n) = sum[j: n + 1](f) as in a step
                    Rm = R.narrowed({lp.var: (0, 0)})
                    shift = {lp.var: var(lp.var) + const(lp.trips - 1)} if lp.trips > 1 else {}
                    for r, want in lp.floats.items():
                        got = path.regs.get(r)
                        if not isinstance(got, F):
                            raise Unknown(f"exit: {r} holds no float on leaving {lp.head}")
                        nxt = IBin("+", IVar(lp.var), IConst(lp.trips))
                        claim(f"exit_{r[1:]}", mv, (1,), _subst_expr(got.e, shift, R, Rm) if shift else got.e,
                              ints.canonical(core.subst(want, {lp.var: nxt}), Rm), {lp.var: (0, 0)})
            elif path.end != "ret":
                raise Unknown(f"the loop at {lp.head} leaves mid-trip, and not to ret (not in this driver)")
        # shared memory: in no phase does a thread load an array that a thread stores, the
        # phase the loop wraps around in (its last and its first) counted as one
        # (over every path of a trip, the way out included: a trip that leaves stores and
        # loads in one phase as much as one that goes round)
        if flat:                        # in the launch's phases: checked with every other path
            log_phases(p for p, _ in body)
        else:
            lp_loads.setdefault(lp.head, set()).update(
                (ph, buf) for p, _ in body for ph, buf, kind in p.log if kind == "ld")
        phases = {}
        for p, _ in body:
            nb = sum(1 for st in p.stores if st[0] == "bar")
            for ph, buf, kind in p.log:
                key = 0 if ph == nb and p.end == lp.head else ph
                phases.setdefault((key, buf), set()).add(kind)
        for (ph, buf), kinds in sorted(phases.items()):
            ok = kinds != {"ld", "st"}
            rep.int_checks.append((f"phase {ph}: {buf} is loaded or stored, not both", kinds, ok))
            if not ok:
                raise Unknown(f"{buf} is loaded and stored in one phase")
        # stores: those every path of an iteration makes run for every m; those only the path
        # that goes round makes, for m < T - 1; those only the way out makes, at m = T - 1
        if not body:
            raise Unknown(f"no iteration of the loop at {lp.head} takes any path")
        lists = [p.stores for p, _ in body]
        n = 0
        while all(len(l) > n for l in lists) and all(l[n] == lists[0][n] for l in lists):
            n += 1
        stores_over(symbolic.Path(lp.head, lp.head, {}, [], lists[0][:n]), mv, (lp.trips,))
        for p, _ in body:
            if p.end == lp.head:
                stores_over(symbolic.Path(lp.head, lp.head, {}, [], p.stores[n:]), mv, (lp.trips - 1,))
            else:
                stores_over(symbolic.Path(lp.head, "ret", {}, [], p.stores[n:]), mv, (lp.trips,),
                            at={lp.var: const(lp.trips - 1)})
        if lp.post:                   # after the loop: the registers are the invariant at m = T
            last = {lp.var: const(lp.trips)}
            after = dict(regs)
            for r, p in lp.ints.items():
                after[r] = _held(_sub_poly(p, last, R), 64 if r.startswith("%rd") else 32, R)
            for r, e in lp.floats.items():
                after[r] = F(ints.canonical(core.subst(e, {lp.var: IConst(lp.trips)}), R))
            # what shared memory holds from here: with what this loop leaves, or (past a loop
            # with barriers, whose phases are its own) nothing, in a fresh phase numbering
            if flat:
                phase_out, held_out = phase_in, dict(held)
                for buf in lp.stored:
                    fn = stored_fns[lp.head][buf]
                    if temps is None:
                        nested.append(False)       # inlined at every read: a retry may name it
                    else:
                        named = temps.stored(buf, lp.head, lp.stored[buf], int(np.prod(shapes[buf])), boxes)
                        if named is not None:
                            fn = named
                    held_out[buf] = (fn, phase_in)
            else:
                epoch[0] += 1 << 20
                phase_out, held_out = epoch[0], {}
            # on to `ret` or to the next loop, decided under the conditions that reached this one
            if lp.post in cuts:          # the way out is a loop head itself: reached as it is
                arrive([symbolic.Path(lp.post, lp.post, after, [], [])], ctx, phase_out, held_out)
            else:
                arrive(explore_after(lp.post, after, ctx, phase_out, held_out), ctx, phase_out, held_out)

    # shared memory: each phase's stores give the next phase's invariant, every element once
    groups = {}
    for phase, buf, e, vars_, shape_, val, inv, wv in shared_sites:
        want = ints.canonical(inv(ints.to_iexpr(e)), R)
        rep.float_vcs.append((f"shared_{buf[-1]}{phase}_{len(rep.float_vcs)}", vars_, shape_, val.e, want))
        dims = dict(zip(vars_, shape_))
        if any(v not in dims for v in wv):
            raise Unknown(f"{buf}: a store of phase {phase} at a fixed trip of a loop inside")
        # the writers of one element: the block's threads (and the trip of a loop inside)
        groups.setdefault((phase, buf), []).append((buf, e, wv, tuple(dims[v] for v in wv), ""))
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

    # shared memory a barrier-free loop leaves: every store is the contents at its element,
    # and the block's (trip, thread) pairs store every element exactly once
    left = {}
    for lp, phase, buf, e, vars_, shape_, val, inv, wv in stored_sites:
        want = ints.canonical(inv(ints.to_iexpr(e)), R)
        rep.float_vcs.append((f"stored_{buf[-1]}{phase}_{len(rep.float_vcs)}", vars_, shape_, val.e, want))
        dims = dict(zip(vars_, shape_))
        wv = wv or (lp.var,) + block_vars
        if any(v not in dims for v in wv):
            raise Unknown(f"{buf}: a store in the loop at {lp.head} at a fixed trip")
        left.setdefault((lp.head, buf), []).append((buf, e, wv, tuple(dims[v] for v in wv), ""))
    for lp in loops:
        for buf in lp.stored:
            ok, why = _one_writer(left.get((lp.head, buf), []), int(np.prod(shapes[buf])), R)
            rep.int_checks.append((f"{lp.head}: the block's (trip, thread) pairs store each element of {buf} "
                                   "once", why, ok))
            if not ok:
                raise Unknown(f"{buf}: what the loop at {lp.head} leaves: {why}")
    # no phase both loads and stores an array (the launch's one numbering, loops without a
    # barrier included): a load never races a store, and reads what an earlier phase left
    for (ph, buf), kinds in sorted(phase_table.items()):
        ok = kinds != {"ld", "st"}
        if not ok or any(lp.stored for lp in loops):
            rep.int_checks.append((f"phase {ph}: {buf} is loaded or stored, not both", sorted(kinds), ok))
        if not ok:
            raise Unknown(f"{buf} is loaded and stored in phase {ph} (no barrier between a store and a load)")

    # outputs read back (one CTA, loops): every loop without a barrier (one phase numbering),
    # every store of the output before every load of it
    back = sorted({buf for (ph, buf), kinds in phase_table.items() if buf in readback and "ld" in kinds})
    if back:
        bad = sorted(lp.head for lp in loops if lp.head not in flat_loops)
        rep.int_checks.append((f"{', '.join(back)} read back: no loop has a barrier", bad, not bad))
        if bad:
            raise Unknown(f"{back[0]} is read back by a launch with a loop with barriers ({bad[0]}), whose phases "
                          "are its own (not in this driver)")
        for buf in back:
            st = [ph for (ph, b), kinds in phase_table.items() if b == buf and "st" in kinds]
            ld = [ph for (ph, b), kinds in phase_table.items() if b == buf and "ld" in kinds]
            ok = bool(st) and max(st) < min(ld)
            rep.int_checks.append((f"{buf} read back: every store (phases {sorted(set(st))}) before every load "
                                   f"(phases {sorted(set(ld))})", "phase table", ok))
            if not ok:
                raise Unknown(f"{buf} is read back in phase {min(ld)}, but stored in phase "
                              f"{max(st) if st else 'none'} (a load before a store, or no barrier between them)")

    # scratch buffers with loops: over every (trip, thread) box of every path ---------------
    if loops and (scratch_in or scratch_out):
        trip_vars = [(lp.var, lp.trips) for lp in loops]
        pin = {v: (0, 0) for v, _ in trip_vars}          # a store or read outside a loop: trip 0
        taken_t = [(p, [{**pin, **b} for b in bs]) for p, bs in scratch_taken]
        if scratch_in:
            _check_scratch_reads(taken_t, scratch_in, thread_vars, R, rep)
        if scratch_out:
            rep.scratch = _collect_scratch(taken_t, scratch_out, shapes, list(thread_vars) + trip_vars, R, kernel.name)

    # stores: values ---------------------------------------------------------------------
    for buf, e, vars_, shape_, val, site, box, as_run in sites:
        if buf in scratch_in:
            raise Unknown(f"scratch buffer {buf} is stored by a second launch (an earlier launch wrote it)")
        if buf not in outputs:
            raise Unknown(f"store to {buf}, which is not an output")
        d = spec.get(buf)
        m = mem()
        m.R = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_) if v in R.r})   # this site's box
        idx = symbolic._Mem.index(m, buf, e, defer=True)   # bounds: checked per path
        # the spec at the element stored, its closed index arithmetic (0 + 1) evaluated
        want = core.map_index(core.subst(d.body, {v: ints.to_iexpr(i) for v, i in zip(d.vars, idx)}),
                              fold_sums.close_i)
        if box:
            # a box of the threads on a guarded path: the spec's own index arithmetic,
            # (v + 16) % 16 or v // 8, in the box's normal form too, as the PTX side is
            want = core.map_index(want, lambda x, Rb=m.R: _rejoined_or_same(x, Rb))
        if as_run:
            plain.add(f"store_{len(rep.stores)}")
        rep.float_vcs.append((f"store_{len(rep.stores)}", vars_, shape_, val.e, want))
        rep.stores.append((buf, e, vars_, shape_, site))

    # stores: each output element exactly once -----------------------------------------
    def exactly_once(out, mine, domains, size):
        ok, why = _one_writer(mine, size, R)
        if not ok:
            # every store site with the threads that make it, in launch coordinates
            recs = {}
            for buf, e0, dmn in domains:
                if buf == out:
                    recs.setdefault(e0, []).append(dmn)
            digit_vars = tuple(sorted({v for doms in recs.values() for d in doms for v in d}))
            ok2, why2 = threads.exactly_once(list(recs.items()), size, digit_vars, R)
            ok, why = (True, why2) if ok2 else _enumerated(mine, size, R, f"{why}; {why2}")
        return ok, why

    for out in outputs:
        mine = [s for s in rep.stores if s[0] == out]
        ok, why = exactly_once(out, mine, rep.store_domains, int(np.prod(spec.shape_of(out))))
        rep.int_checks.append((f"{out}: every element written exactly once", why, ok))
        if not ok:
            raise Unknown(f"{out}: {why}")

    # flags: every element released exactly once, and every wait and guarded load matched
    if flag_bufs:
        _check_sync(sync_taken, flag_bufs, flags, epochs, devices.held, devices, thread_vars, R, rep,
                    exactly_once)
    elif sync_taken:
        raise Unknown("flag events in a launch without flag buffers")

    try:
        _exact_certificates(dom, rep, {lp.var for lp in loops})
        rep.bit_laws = bitproof.check_symbolic(dom, timeout)
    except bitproof.NoProof as exc:
        raise Unknown(str(exc)) from exc

    # floats: one flat gate call ---------------------------------------------------------
    rep.float_vcs = _cut_at_claims(rep.float_vcs, plain, rep, every=bool(flag_bufs))
    if R.data:                     # data atoms become the index tensors' reads they stand for
        rep.float_vcs = [(n, v, s, _with_ireads(got, R, shapes), want) for n, v, s, got, want in rep.float_vcs]
    if temps is not None:
        rep.temps = list(temps.defs.values())
        for d in rep.temps:
            n = _terms(d.body, {})
            if n > MAX_CLAIM_TERMS:
                raise Unknown(f"{d.name}: a definition of {n} terms is beyond the flat gate's budget of "
                              f"{MAX_CLAIM_TERMS} (an unrolled reduction)")
    for i, (name, vars_, shape_, got, want) in enumerate(rep.float_vcs):
        n = max(_terms(got, {}), _terms(want, {}))
        if n > MAX_CLAIM_TERMS:     # an unrolled reduction: fold each sum back, term by term
            (got, gf), (want, wf) = fold_sums.fold(got, vars_), fold_sums.fold(want, vars_)
            rep.float_vcs[i] = (name, vars_, shape_, got, want)
            for k in gf + wf:
                rep.int_checks.append((f"{name}: an unrolled sum of {k} terms is one sum[k:{k}], term by term",
                                       "fold_sums.check", True))
            n = max(_terms(got, {}), _terms(want, {}))
        if n > MAX_CLAIM_TERMS:
            if nested and temps is None:
                # derived contents inlined at every read: name them instead, and start over.
                # Nested or not: one array of 32-term values read 32 times is 1,024 terms
                # inlined (`choose`'s ranks, read by every chosen expert), 32 reads named.
                return verify(kernel, spec, grid=grid, block=block, names=names, loops=loops, timeout=timeout,
                              types=types, scratch_in=scratch_in, scratch_out=scratch_out, shared_temps=True)
            raise Unknown(f"{name}: a claim of {n} terms is beyond the flat gate's budget of {MAX_CLAIM_TERMS} "
                          "(an unrolled reduction)")
    rep.result = []                # one claim per condition
    rolled = None                  # rep.temps with each written-out reduction rerolled, once needed
    for i, v in enumerate(rep.float_vcs):
        name, vars_, shape_, got, want = v
        tried = set()

        def attempt(g, w, ts, why=None):
            """The claim g = w, reading the intermediates ts, at the gate: once, and only
            within the budget as the gate unfolds it (each intermediate inlined at each read)."""
            if (g, w, tuple(ts)) in tried:
                return None
            tried.add((g, w, tuple(ts)))
            if _unfolded(g, ts) > MAX_CLAIM_TERMS:
                return None
            r = _flat(spec, [(name, vars_, shape_, g, w)], timeout, temps=ts)
            if r[0].ok and r[0].claim and why:
                rep.float_vcs[i] = (name, vars_, shape_, g, w)
                rep.int_checks.append((f"{name}: {why[0]}", why[1], True))
            return r

        def rerolled():
            nonlocal rolled
            if rolled is None:
                rolled = [Def(d.name, d.vars, d.shape, _reroll(d.body, _fresh_names(d.body))) for d in rep.temps]
            return _reroll(got, _fresh_names(got)), rolled

        ROLL = ("each written-out reduction is one sum or max, term by term (Bend did not derive "
                "the written-out form)", "fold_sums.check")
        res = None
        if rep.temps:
            # named intermediates: each read once; their written-out reductions rerolled first
            # (the gate unfolds an intermediate at each read, rerolled it stays small)
            again, ts = rerolled()
            res = attempt(again, want, ts, ROLL)
        if not (res and res[0].ok and res[0].claim):
            res = attempt(got, want, rep.temps) or res
        if not (res and res[0].ok and res[0].claim):
            # Bend did not derive it. A written-out nest of sums (an unrolled stencil, whose
            # sliding window x[r, u + j] Lemma's normalizer does not gather) is given to the
            # gate as the spec's own sum when its terms are exactly the sum's instances
            # (fold_sums.fold_as): Python decides that equality, Bend's part is reflexive.
            Rv = Ranges({x: (0, n - 1) for x, n in zip(vars_, shape_)})

            def canon(e, Rv=Rv):
                try:
                    return ints.canonical(e, Rv)
                except (Unknown, KeyError):
                    return e
            folded = fold_sums.fold_as(got, want, canon)
            if folded is not None:
                res = attempt(folded, want, rep.temps, ("the written-out sum is the spec's sum, term by term "
                                                        "(Bend did not derive the written-out form)",
                                                        "fold_sums.fold_as")) or res
        if not (res and res[0].ok and res[0].claim):
            # Still not derived. Sizes are opaque to the gate, so a written-out reduction
            # nested in an exp or another reduction never meets the spec's sum[k:n] or
            # max[k:n]: give each back as one (`_reroll`, admitted by fold_sums.check), in
            # the claim and in the named intermediates it reads.
            again, ts = rerolled()
            res = attempt(again, want, ts, ROLL) or res
        if not (res and res[0].ok and res[0].claim):
            # Still not: a binary32 immediate (the f32 of 1e-6) against the decimal a spec
            # writes (1e-06). Each constant read as its literal where that is exact in
            # binary32 (`_faithful`), both sides, as they are and with reductions rerolled.
            for g, ts in ((got, rep.temps), rerolled()):
                r = attempt(_faithful(g), _faithful(want), [Def(d.name, d.vars, d.shape, _faithful(d.body)) for d in ts],
                            ("each binary32 constant is the decimal that names it (core.real_literal, exact "
                             "in binary32)", "vc._faithful"))
                res = r or res
                if res and res[0].ok and res[0].claim:
                    break
        if not (res and res[0].ok and res[0].claim):
            # Still not: a sum taken as partial sums (`sum[k:8](ps[k])`, each partial sum a
            # named intermediate `ps[k] = sum[j:16](g)`), against the spec's one sum over
            # all 128 terms. As one sum (`_merge_sums`), as computed and rerolled.
            for g, ts in ((got, rep.temps), rerolled()):
                merged = _merge_sums(g, ts, vars_, shape_)
                if merged is None:
                    continue
                r = attempt(merged, want, ts, ("a sum of partial sums, each a named intermediate, is one sum over "
                                               "their terms (k, j) -> b k + j", "vc._merge_sums"))
                res = r or res
                if res and res[0].ok and res[0].claim:
                    break
        if not (res and res[0].ok and res[0].claim):
            # Still not: `y > 0 ? y : 0` read through selp as `0 + step(y) * y`, against the
            # spec's relu(y) (`_relu_of_step`), as computed and rerolled.
            for g, ts in ((got, rep.temps), rerolled()):
                g2, ts2 = _relu_of_step(g), [Def(d.name, d.vars, d.shape, _relu_of_step(d.body)) for d in ts]
                if g2 == g and all(a.body == b.body for a, b in zip(ts, ts2)):
                    continue
                r = attempt(g2, want, ts2, ("step(y) * y is relu(y): y where y > 0, else 0 (step(y) = [y > 0])",
                                            "vc._relu_of_step"))
                res = r or res
                if res and res[0].ok and res[0].claim:
                    break
        if not (res and res[0].ok and res[0].claim):
            # Still not: a sum walked in another order (`sum[k:n](f(s(k)))`, s one to one
            # on 0..n-1) against the spec's sum[k:n](f(k)) (`_unpermute`).
            for g, ts in ((got, rep.temps), rerolled()):
                g2 = _unpermute(g)
                if g2 == g:
                    continue
                r = attempt(g2, _unpermute(want), ts, ("a sum over a one-to-one map of its index onto 0..n-1 is the "
                                                       "same sum (the map evaluated at every index)", "vc._unpermute"))
                res = r or res
                if res and res[0].ok and res[0].claim:
                    break
        if res is None:
            raise Unknown(f"{name}: a claim of {_unfolded(got, rep.temps)} terms, its intermediates unfolded, is "
                          f"beyond the flat gate's budget of {MAX_CLAIM_TERMS}")
        rep.result.append((rep.float_vcs[i][0],) + res)
    if rolled is not None:
        rep.temps_rolled = rolled
    return rep


# The flat gate normalizes each claim as a tree; past a few thousand terms (a long unrolled
# reduction) it runs for many minutes. Every claim proved so far has at most a few hundred;
# a 7,242-term claim (logits-697c4fe88c89) ran 10 minutes and hit the prover's own search budget.
MAX_CLAIM_TERMS = 4096


def _unfolded(e, temps):
    """The size of `e` as the gate unfolds it: each read of an intermediate of `temps` counted
    as the unfolded size of that intermediate's body."""
    sizes = {}
    for d in temps:                     # each reads only earlier ones
        sizes[d.name] = _unfolded_in(d.body, sizes, {})
    return _unfolded_in(e, sizes, {})


def _unfolded_in(e, sizes, memo):
    if id(e) in memo:
        return memo[id(e)]
    n = sizes[e.tensor] if isinstance(e, core.Read) and e.tensor in sizes else 1
    for f in getattr(e, "__dataclass_fields__", ()):
        x = getattr(e, f)
        for y in (x if isinstance(x, tuple) else (x,)):
            if hasattr(y, "__dataclass_fields__"):
                n += _unfolded_in(y, sizes, memo)
    memo[id(e)] = n
    return n


def _terms(e, memo):
    """The size of an expression as a tree (shared subterms counted at each use)."""
    if id(e) in memo:
        return memo[id(e)]
    n = 1
    for f in getattr(e, "__dataclass_fields__", ()):
        x = getattr(e, f)
        for y in (x if isinstance(x, tuple) else (x,)):
            if hasattr(y, "__dataclass_fields__"):
                n += _terms(y, memo)
    memo[id(e)] = n
    return n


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
        if step == 0:
            return False, f"two store sites write the same elements (offset {offsets[0]})"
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
    total = sum(int(np.prod(s[3])) for s in stores)
    if total > ENUM_CAP:
        return False, f"{why}; {total} stores are too many to enumerate"
    count = np.zeros(size, np.int64)
    for buf, e, vars_, shape_, site in stores:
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


def _unroll(got, want, recs, vars_, shape_):
    """The claim got = want with each read of a recurrence (`recs`: name -> its `core.Scan`
    definition) at row P + k, for k above the least row P + k0 that the claim reads at the
    same P and other indices, replaced by its definition: the step at row P + k - 1, with
    the row before read as `t[P + k - 1, ...]`, again until row P + k0. A read at a constant
    row is taken down to row 0, the recurrence's row 0. So `t1[16 * m + 16, c]` is sixteen
    steps of `t1[16 * m, c]`, which both sides then read as the spec's tensor.

    Definitional, as `inline` is: row r + 1 of `recur(row 0: base; row v0 + 1: step)` is
    step at v0 = r. Applied only where the claim's variables (each over 0 .. n - 1) keep
    the row read in 1 .. rows - 1 (row 0 in 0 .. 0); a read under a reduction, or at a
    row that is not a polynomial of the claim's variables, is left as it is."""
    if not recs:
        return got, want
    if (_bound(got) | _bound(want)) & set(vars_):
        return got, want            # a reduction binds a claim variable's name: no row is read as it
    Rv = Ranges({v: (0, n - 1) for v, n in zip(vars_, shape_)})
    least = {}

    def key(r):
        if r.tensor not in recs or not r.idx:
            return None
        try:
            p = ints.from_iexpr(r.idx[0], Rv)
            lo, hi = Rv.of(p)
        except (Unknown, KeyError):
            return None
        k = p.const()
        base = p - const(p.d().get((), 0))
        return (r.tensor, base, r.idx[1:]), p.d().get((), 0), (lo, hi), k is not None

    def look(r):
        got_k = key(r)
        if got_k is not None:
            g, k, _, _ = got_k
            least[g] = min(least.get(g, k), k)
        return r
    for e in (got, want):
        core.map_reads(e, look, lambda x: x)
    memo = {}
    import itertools
    counter = itertools.count(1 << 20)          # apart from the claim's own `_r<k>` names

    def unfold(r, depth=0):
        got_k = key(r)
        if got_k is None or depth > 4096:
            return r
        g, k, (lo, hi), pure = got_k
        d = recs[r.tensor]
        rows = d.shape[0]
        if pure and k == 0:                         # row 0: the recurrence's row 0
            sub = dict(zip(d.vars[1:], r.idx[1:]))
            return core.subst(_fresh(d.body.base, counter), {d.vars[0]: IConst(0), **sub})
        if not pure and k <= least.get(g, k):
            return r
        if not (1 <= lo and hi <= rows - 1):
            return r
        if r in memo:
            return memo[r]
        row = ints.to_iexpr(ints.from_iexpr(r.idx[0], Rv) - const(1))
        sub = {d.vars[0]: row, **dict(zip(d.vars[1:], r.idx[1:]))}
        # reduction variables renamed apart first: the row and indices substituted in are
        # over the claim's variables, and a binder must not capture them
        step = _map_prev(core.subst(_fresh(d.body.step, counter), sub), lambda x: core.Read(r.tensor, (row, *x.idx)))
        out = core.map_reads(step, lambda x: unfold(x, depth + 1), lambda x: x)
        memo[r] = out
        return out

    def top(x):
        return unfold(x)
    return (core.map_reads(got, top, lambda x: x), core.map_reads(want, top, lambda x: x))


def _bound(e) -> set:
    """The variables the reductions in `e` bind."""
    out = set()

    def go(x):
        if isinstance(x, core.Reduction):
            out.add(x.var)
        for f in getattr(x, "__dataclass_fields__", ()):
            y = getattr(x, f)
            if isinstance(y, core.Expr):
                go(y)
    go(e)
    return out


def _map_prev(e, f):
    """`e` with every `core.Prev` replaced by f(prev)."""
    if isinstance(e, core.Prev):
        return f(e)
    if isinstance(e, (core.Const, core.Read, core.Rand)):
        return e
    if isinstance(e, (core.Add, core.Mul)):
        return type(e)(_map_prev(e.a, f), _map_prev(e.b, f))
    if isinstance(e, core.Neg):
        return core.Neg(_map_prev(e.a, f))
    if isinstance(e, core.Fn):
        return core.Fn(e.name, _map_prev(e.a, f))
    if isinstance(e, core.Select):
        return core.Select(e.i, e.j, _map_prev(e.a, f), _map_prev(e.b, f))
    if isinstance(e, core.Reduction):
        return type(e)(e.var, e.size, _map_prev(e.body, f), _map_prev(e.init, f))
    raise Unknown(f"a recurrence step holds a {type(e).__name__}")


def _cut_at_claims(vcs, plain, rep, every=False):
    """Each claim past the flat gate's budget with every subterm of its PTX side that is,
    as computed (the same value object), the PTX side of another claim replaced by that
    claim's spec side. A state carried through an unrolled loop and stored at every row
    (`s = 0.9 * s + x[t] - step(s - 1)`, read twice a row) is a tree that doubles each row;
    cut at each store, every claim is one row.

    Sound as rewriting by an equality that is itself a claim, every one of which must be
    derived: claim j is used in claim i only over the same variables, on a box no larger
    than j's, and either its PTX side is a proper subterm of i's (strictly smaller), or
    the two are one value and j is a store, i not (a step claim whose register is the
    last row stored). That order is well-founded, so no claim is proved from itself. Only
    claims whose PTX side is the path's value as is (`plain`: no box substitution, which
    would rename the variables) take part.

    `every`: cut every such claim, not only those past the budget. A launch with flags
    does (MULTI_GPU_STEP2.md): `y = acc + peer` is then `part[u0] + part[peer]`, the own
    partial read through the claim that stores it, as step 1's all-reduce claim is."""
    over = [i for i, v in enumerate(vcs)
            if v[0] in plain and (every or max(_terms(v[3], {}), _terms(v[4], {})) > MAX_CLAIM_TERMS)]
    if not over:
        return vcs
    by_id = {}
    for j, (name, vars_, shape_, got, want) in enumerate(vcs):
        if name in plain:
            by_id.setdefault(id(got), []).append((j, name.startswith("store_"), tuple(vars_), tuple(shape_), want))
    out = list(vcs)
    for i in over:
        name, vars_, shape_, got, want = vcs[i]
        mine, used = name.startswith("store_"), set()

        def source(x, top):
            for j, store, v, s, w in by_id.get(id(x), ()):
                if j == i or v != tuple(vars_) or any(a < b for a, b in zip(s, shape_)):
                    continue
                if top and not (store and not mine):
                    continue
                used.add(vcs[j][0])
                return w
            return None
        memo = {}

        def go(x, top=False):
            if id(x) in memo:
                return memo[id(x)]
            w = source(x, top)
            if w is not None:
                r = w
            elif isinstance(x, (core.Add, core.Mul)):
                r = type(x)(go(x.a), go(x.b))
            elif isinstance(x, core.Neg):
                r = core.Neg(go(x.a))
            elif isinstance(x, core.Fn):
                r = core.Fn(x.name, go(x.a))
            elif isinstance(x, core.Select):
                r = core.Select(x.i, x.j, go(x.a), go(x.b))
            else:
                r = x               # leaves, and reductions (a bound variable could capture)
            memo[id(x)] = r
            return r
        new = go(got, True)
        if used:
            out[i] = (name, vars_, shape_, new, want)
            rep.int_checks.append((f"{name}: its PTX side read through the claims {sorted(used)} (cut at each "
                                   "claim's value; every claim is derived)", "vc._cut_at_claims", True))
    return out


def _flat(spec, vcs, timeout, share=False, temps=()):
    defs_a, defs_b, earlier = [], [], []
    vcs = sorted(vcs, key=lambda v: not v[0].startswith("store"))     # stores first: steps reuse them
    recs = {d.name: d for d in spec.defs if isinstance(d.body, core.Scan)}
    vcs = [(n, v, s, *_unroll(g, w, recs, v, s)) for n, v, s, g, w in vcs]
    for name, vars_, shape_, got, want in vcs:
        defs_a.append(Def(name, tuple(vars_), tuple(shape_), want))
        body = _shared(got, [(n, v, g) for n, v, s, g in earlier
                             if v == tuple(vars_) and all(a >= b for a, b in zip(s, shape_))]) if share else got
        defs_b.append(Def(name, tuple(vars_), tuple(shape_), body))
        earlier.append((name, tuple(vars_), tuple(shape_), got))
    # the spec's recurrences a claim reads (`stage_spec` carries them, never as outputs):
    # the same definitions on both sides, before the claims, so `t1[16 * m, c]` in a loop
    # invariant or in the spec's own claim is the spec's tensor on each side
    rec = _recurrences(spec, [*defs_a, *defs_b, *temps], {i.name for i in spec.inputs},
                       {d.name for d in [*defs_a, *defs_b, *temps]})
    a = Program(list(spec.inputs), [*rec, *defs_a], [d.name for d in defs_a])
    # the PTX side's named intermediates (`_Temps`) before the claims; unread ones are dead
    b = Program(list(spec.inputs), [*rec, *temps, *defs_b], [d.name for d in defs_b])
    os.environ["LEMMA_STRICT"] = "1"
    patch = sys.modules.get("prover_patch")
    if patch is not None:
        from lemma import autoprove
        saved = autoprove._Prover.peel
        autoprove._Prover.peel = patch.peel_all
        try:
            return prove.check(a, b, timeout=timeout), a, b
        finally:
            autoprove._Prover.peel = saved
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
    from .sem import Refused
    from .stem_claim import check_fold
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
    from .bounded import CollectiveGraph
    from .sem import Refused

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
