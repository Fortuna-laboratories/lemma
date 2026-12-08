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
import fold_sums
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
    scratch: dict = field(default_factory=dict)       # scratch buffer this launch wrote -> _Scratch
    scratch_reads: list = field(default_factory=list) # (buffer, element, site, sigma) it read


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


def _subst_expr(e, sub: dict, R, R_to=None):
    """`e` with thread variables replaced by the polynomials of `sub`, in canonical form.
    Index expressions go through `_sub_poly`, so data atoms move with their elements.
    `e` is read under R, the ranges of its own variables; the result is simplified under
    R_to (default R), the ranges of the variables `sub` puts in. A box from v + lo reads
    `e` launch-wide and simplifies the result over the box: never `e` over the box."""
    R_to = R if R_to is None else R_to
    if not sub:
        return ints.canonical(e, R_to) if R_to is R else core.map_index(
            e, lambda x: ints.to_iexpr(_sub_poly(ints.from_iexpr(x, R), {}, R_to)))
    return core.map_index(e, lambda x: ints.to_iexpr(_sub_poly(ints.from_iexpr(x, R), sub, R_to)))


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


def _in_bounds_where(buf, e, size, env, mask, shape, R=None, thread_vars=()):
    if R is not None and R.data_atoms(e):
        # An element that depends on loaded index data: over each box of the threads that
        # take the path, its interval (the data atoms over their spec bounds) is inside.
        for vars_, shape_, sub in _boxes_of(mask, thread_vars):
            Rb = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_)})
            symbolic.in_bounds(Rb, buf, _sub_poly(e, sub, Rb), size)
        return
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


def verify_launches(spec: Program, launches, *, timeout=600, types=None, scratch=None):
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
    later launch: written and never read, its contents would leave the module unproved."""
    scratch = dict(scratch or {})
    spec_names = {i.name for i in spec.inputs} | {d.name for d in spec.defs} | set(spec.outputs)
    for name in scratch:
        if name in spec_names:
            raise Unknown(f"scratch buffer {name} is a spec tensor: its contents must be proved, not carried")
    held = [i.name for i in spec.inputs]
    written, read = {}, set()          # scratch buffer -> contents; scratch buffers some launch read
    reports = []
    for kernel, grid, block, names in launches:
        bufs = list(dict.fromkeys(b for b in names.values() if isinstance(b, str)))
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
            rep = verify(kernel, stage, grid=grid, block=block, names=names, timeout=timeout,
                         loops=_proposed_loops(kernel, stage, grid, block, names, s_in),
                         types=types, scratch_in=s_in, scratch_out=s_out)
        except Unknown as exc:
            if len(launches) == 1:
                raise
            raise Unknown(f"launch {len(reports) + 1} of {len(launches)} ({kernel.name}): {exc}") from exc
        if not outs and not s_out:
            raise Unknown(f"launch of {kernel.name} writes no buffer")
        reports.append(rep)
        held.extend(outs)
        written.update(rep.scratch)
        read |= {g[0] for g in rep.scratch_reads}
    missing = [o for o in spec.outputs if o not in held]
    if missing:
        raise Unknown(f"no launch writes {', '.join(missing)}")
    unread = [b for b in written if b not in read]
    if unread:
        raise Unknown(f"scratch buffer {', '.join(unread)} is written but no later launch reads it "
                      "(its contents would leave the module unproved)")
    return reports


def _proposed_loops(kernel, spec, grid, block, names, scratch_in):
    """Cutpoint invariants for a kernel's loops, from the untrusted proposer: checked by
    `verify` exactly as hand-written ones. None proposed: `[]`, and `verify` refuses at
    the loop as before. A kernel without loops gets `[]` without asking."""
    import infer_loops
    if not infer_loops.has_loop(kernel):
        return []
    try:
        loops = infer_loops.propose(kernel, spec, grid=grid, block=block, names=names, scratch_in=scratch_in)
    except (infer_loops.NoProposal, Unknown) as exc:
        infer_loops.REFUSALS[kernel.name] = str(exc)
        return []
    # A shared-memory phase invariant is a callable that `verify` asks at the store's and
    # at each load's element expression; nothing checks that it answers as one function of
    # the element's value. Until it does, none is taken from the proposer.
    if any(lp.shared for lp in loops):
        infer_loops.REFUSALS[kernel.name] = "shared-memory phase invariants are not taken from the proposer"
        return []
    return loops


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
    c_k. A heuristic: vc checks every reader thread by enumeration."""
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
    mask: object            # bool array over the launch's threads: who executes this store


class _Derived:
    """What a shared array holds after the barrier that ends the last phase storing it: at
    element j, the value its one writer stored, read through the writer's thread variables
    solved from j. `vc._check_derived` checks every read against the stores, by thread."""

    def __init__(self, buf, phase, sites, block_vars, R):
        self.buf, self.phase, self.sites, self.block_vars = buf, phase, sites, block_vars
        self.R = R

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
        return _subst_expr(self.sites[k].value, sigma, R), k, sigma


def _shared_stores(path, phase, buf):
    return [(e, val) for sp, b, e, val in path.stores if sp == f"shared@{phase}" and b == buf]


def _derive(taken, p, buf, env, thread_vars, shapes, R):
    """The contents of `buf` read in phase p: the stores of the last phase q < p that
    stores it, by the threads that take each path (`taken`: (path, mask))."""
    tshape = tuple(n for _, n in thread_vars)
    every = np.ones(tshape, bool)
    stored = {int(sp.split("@")[1]) for path, _ in taken for sp, b, _, _ in path.stores
              if b == buf and sp.startswith("shared@")}
    q = max((x for x in stored if x < p), default=None)
    if p in stored:
        raise Unknown(f"{buf} is loaded and stored in phase {p} (no barrier between a store and a load)")
    if q is None:
        raise Unknown(f"{buf} is loaded in phase {p}, but no earlier phase stores it (an uninitialized read)")
    size = int(np.prod(shapes[buf]))
    bvars = [v for v, _ in thread_vars if v.startswith("b")]
    count = np.zeros(tuple(n for v, n in thread_vars if v.startswith("b")) + (size,), np.int64)
    sites = []
    for path, mask in taken:
        mask = every if mask is None else mask
        for e, val in _shared_stores(path, q, buf):
            el = _eval_poly(e, env, tshape)[mask]
            if el.size and (el.min() < 0 or el.max() >= size):
                raise Unknown(f"{buf}: a store of phase {q} outside [0, {size})")
            np.add.at(count, tuple(env[v][mask] for v in bvars) + (el,), 1)
            for s in sites:
                if s.e == e and s.value == val.e:
                    s.mask = s.mask | mask
                    break
            else:
                sites.append(_Site(e, val.e, mask.copy()))
    if (count > 1).any():
        raise Unknown(f"{buf}: {int((count > 1).sum())} elements are stored by more than one thread in "
                      f"phase {q} (duplicate writers)")
    block_vars = tuple(v for v, _ in thread_vars if v.startswith("t"))
    d = _Derived(buf, q, sites, block_vars, R)
    d.count = count
    return d


def _check_barriers(taken, rep):
    """Every thread passes the same barrier instructions in the same order, so a phase
    number names the same span of the launch for all of them."""
    seqs = {tuple(st[1] for st in path.stores if st[0] == "bar") for path, _ in taken}
    ok = len(seqs) <= 1
    rep.int_checks.append(("every thread reaches the same barriers", len(seqs), ok))
    if not ok:
        raise Unknown("the threads reach different barriers (a barrier under a thread-dependent branch)")


def _check_derived(taken, derived, env, thread_vars, shapes, R, rep):
    """The checks that make derived shared contents what the threads read, over exactly the
    threads that take each path: one barrier sequence for all threads; no array loaded and
    stored in one phase; and each derived load reads, at every thread, an element that one
    thread stored in the phase it was derived from, the thread its solved variables name."""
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
    tshape = tuple(n for _, n in thread_vars)
    every = np.ones(tshape, bool)
    bvars = [v for v, _ in thread_vars if v.startswith("b")]
    for ph, bufs in derived.items():        # the final paths store what the derivation used
        for buf, d in bufs.items():
            again = _derive(taken, ph, buf, env, thread_vars, shapes, R)
            same = (again.phase == d.phase and len(again.sites) == len(d.sites) and all(
                a.e == b.e and a.value == b.value and np.array_equal(a.mask, b.mask) for a, b in zip(again.sites, d.sites)))
            if not same:
                raise Unknown(f"{buf}: the stores of phase {d.phase} changed once later phases were derived")
    for path, mask in taken:
        mask = every if mask is None else mask
        for ph, buf, f, k, sigma in path.reads:
            d = derived[ph][buf]
            site = d.sites[k]
            size = int(np.prod(shapes[buf]))
            fv = _eval_poly(f, env, tshape)[mask]
            if fv.size and (fv.min() < 0 or fv.max() >= size):
                raise Unknown(f"{buf}: a load of phase {ph} outside [0, {size})")
            writer = {}
            for v, n in thread_vars:
                if v in d.block_vars:
                    if v not in sigma:
                        raise Unknown(f"{buf}: element {site.e} does not name the writer's {v}")
                    w = _eval_poly(sigma[v], env, tshape)[mask]
                    if w.size and (w.min() < 0 or w.max() >= n):
                        raise Unknown(f"{buf}: element {f} of phase {ph} solves to a thread outside the block")
                    writer[v] = w
                else:
                    writer[v] = env[v][mask]
            ok = bool(site.mask[tuple(writer[v] for v, _ in thread_vars)].all()) if thread_vars else bool(site.mask)
            ok = ok and np.array_equal(_eval_poly(site.e, writer, fv.shape), fv)
            ok = ok and bool((d.count[tuple(env[v][mask] for v in bvars) + (fv,)] == 1).all())
            rep.int_checks.append((f"phase {ph}: each load of {buf} at {f} reads the one store of phase {d.phase} "
                                   f"by thread {sigma}", "", ok))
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
    digits of the element it reads meet in such sums. `_Scratch.carry` checks every
    rewrite by evaluation over the reading launch."""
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


class _Scratch:
    """What a scratch buffer holds after the one launch that writes it: at element j, the
    value the one thread that stored j stored, read through that thread's variables solved
    from j. The values are over the writer's thread variables and ranges (`R`); a reading
    launch substitutes the solved variables into them under its own ranges."""

    def __init__(self, buf, size, sites, thread_vars, R, launch):
        self.buf, self.size, self.sites, self.thread_vars, self.R = buf, size, sites, thread_vars, R
        self.launch = launch
        self.vars = tuple(v for v, _ in thread_vars)
        self.count = np.zeros(size, np.int64)
        self.owner = np.full(size, -1, np.int64)
        self.reader = None          # the reading launch's thread grid, set by verify: (env, shape)

    def solve(self, k, f, R):
        """The writer's thread variables, as polynomials over the reader's, with element
        e(sigma) = f: a mixed-radix reading of site k's element (`_invert`, over all of
        the writer's thread variables). A heuristic: `_check_scratch_reads` checks it."""
        site = self.sites[k]
        sigma = _invert(site.e, f, self.vars, R)
        if set(sigma) != set(self.vars):
            raise Unknown(f"scratch buffer {self.buf}: element {site.e} does not name every writer thread "
                          f"variable {self.vars}")
        return sigma

    def carry(self, value, sigma, R):
        """The writer's value with its thread variables replaced, all at once, by `sigma`
        (over the reader's variables), each index in normal form under the reader's ranges
        with its digits rejoined. Each rejoined index is checked equal to the substituted
        one at every thread of the reading launch."""
        def index(x):
            p = _sub_poly(ints.from_iexpr(x, self.R), sigma, R)
            q = _rejoin(p, R)
            if q != p:
                if self.reader is None:
                    raise Unknown(f"scratch buffer {self.buf}: no reading grid to check {p} = {q} on")
                env, shape = self.reader
                if not np.array_equal(_eval_poly(p, env, shape), _eval_poly(q, env, shape)):
                    raise Unknown(f"scratch buffer {self.buf}: rejoining digits changed {p} into {q}")
            return ints.to_iexpr(q)
        return core.map_index(value, index)

    def at(self, f: Poly, R):
        found = []
        for k in range(len(self.sites)):
            try:
                found.append((k, self.solve(k, f, R)))
            except Unknown:
                continue
        if len(found) > 1 and self.reader is not None:
            # several sites solve symbolically: keep the one that owns the elements read
            env, shape = self.reader
            try:
                fv = _eval_poly(f, env, shape).reshape(-1)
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


def _collect_scratch(taken, outs, shapes, thread_vars, R, name):
    """The scratch buffers this launch writes: each store site, the threads that execute
    it, and how often each element is stored. Every element at most once."""
    tshape = tuple(n for _, n in thread_vars)
    env = _thread_grid(thread_vars)
    every = np.ones(tshape, bool)
    out = {}
    for buf in outs:
        size = int(np.prod(shapes[buf]))
        sites = []
        for path, mask in taken:
            mask = every if mask is None else mask
            for sp, b, e, val in path.stores:
                if b != buf or sp != "global":
                    continue
                if R.data_atoms(e) or any(v in R.data for v in _index_vars(val.e)):
                    raise Unknown(f"scratch buffer {buf}: a stored value or element depends on loaded index data")
                for site in sites:
                    if site.e == e and site.value == val.e:
                        site.mask = site.mask | mask
                        break
                else:
                    sites.append(_Site(e, val.e, mask.copy()))
        if not sites:
            continue
        contents = _Scratch(buf, size, sites, thread_vars, R, name)
        for k, site in enumerate(sites):
            el = _eval_poly(site.e, env, tshape)[site.mask]
            if el.size and (el.min() < 0 or el.max() >= size):
                raise Unknown(f"scratch buffer {buf}: a store outside [0, {size})")
            np.add.at(contents.count, el, 1)
            contents.owner[el] = k
        if (contents.count > 1).any():
            raise Unknown(f"scratch buffer {buf}: {int((contents.count > 1).sum())} elements are stored by more "
                          "than one thread (duplicate writers)")
        out[buf] = contents
    return out


def _check_scratch_reads(taken, scratch_in, thread_vars, shapes, rep):
    """Each scratch read, at every thread that takes its path: the element is in the
    buffer, the solved writer is a thread of the writer's launch that executes the solved
    store site, that site stores exactly this element there, and nothing else stores it."""
    tshape = tuple(n for _, n in thread_vars)
    env = _thread_grid(thread_vars)
    every = np.ones(tshape, bool)
    for path, mask in taken:
        mask = every if mask is None else mask
        for buf, f, k, sigma in path.gathers:
            d = scratch_in[buf]
            site = d.sites[k]
            fv = _eval_poly(f, env, tshape)[mask]
            ok = not fv.size or (fv.min() >= 0 and fv.max() < d.size)
            writer = {}
            for v, n in d.thread_vars:
                w = _eval_poly(sigma[v], env, tshape)[mask]
                ok = ok and (not w.size or (w.min() >= 0 and w.max() < n))
                writer[v] = w
            if ok and fv.size:
                at = tuple(writer[v] for v, _ in d.thread_vars)
                ok = bool(site.mask[at].all()) if d.thread_vars else bool(site.mask)
                ok = ok and np.array_equal(_eval_poly(site.e, writer, fv.shape), fv)
                ok = ok and bool((d.count[fv] == 1).all())
            rep.int_checks.append((f"each read of scratch {buf} at {f} is the one store of launch {d.launch} "
                                   f"by thread {sigma}", "", ok))
            if not ok:
                raise Unknown(f"scratch buffer {buf}: a read at {f} is not of an element exactly one thread of "
                              f"launch {d.launch} stored (an unwritten element or a wrong writer)")
            rep.scratch_reads.append((buf, f, k, sigma))


def verify(kernel, spec: Program, *, grid, block, names: dict, loops: list[Loop], timeout=600, types=None,
           scratch_in=None, scratch_out=None):
    """`types`, when given, is each buffer's element type as the source declares it
    (`int`, `float`): an index input must be `int` memory and every other buffer `float`.
    `scratch_in` (name -> `_Scratch`) and `scratch_out` (name -> shape) are the scratch
    buffers earlier launches wrote and this one writes (see `verify_launches`)."""
    scratch_in, scratch_out = dict(scratch_in or {}), dict(scratch_out or {})
    if loops and (scratch_in or scratch_out):
        raise Unknown("scratch buffers with loop invariants (not in this driver)")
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
    params, shapes, scalars, index = {}, {}, {}, {}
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
        shapes[buf] = (scratch_out[buf] if buf in scratch_out else
                       (scratch_in[buf].size,) if buf in scratch_in else spec.shape_of(buf))
        inp = next((i for i in spec.inputs if i.name == buf), None)
        want = "int" if inp is not None and inp.kind == "index" else "float"
        if types is not None and types.get(buf) != want:
            raise Unknown(f"{buf} is passed as {types.get(buf)}, but the spec makes it {want} memory"
                          + (f" (index[...] < {inp.bound})" if want == "int" else ""))
        if want == "int":
            if inp.bound is None or not 0 < inp.bound <= 1 << 31:
                raise Unknown(f"index tensor {buf} has no bound that fits a non-negative int ({inp.bound})")
            index[buf] = inp.bound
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
        m.index_bounds = index
        m.scratch, m.scratch_out = scratch_in, frozenset(scratch_out)
        return m

    tv = tuple(v for v, _ in thread_vars)
    tshape = tuple(n for _, n in thread_vars)
    sites = []                         # (buffer, element Poly, vars, shapes, value, site id)

    shared_sites = []                  # (phase, array, element, vars, shape, value, invariant)
    block_vars = tuple(v for v in tv if v.startswith("t"))

    def store_events(path, vars_, shape_, sub=None, lp=None, box=False):
        for k, (space, buf, e, val) in enumerate(path.stores):
            if space == "bar" or buf in scratch_out:      # scratch: _collect_scratch
                continue
            if space.startswith("shared@"):
                if not loops:           # derived contents: _check_derived covers these stores
                    continue
                phase = int(space.split("@")[1])
                inv = (lp.shared.get(phase + 1, {}) if lp else {}).get(buf)
                if inv is None or sub:
                    raise Unknown(f"a store to {buf} in phase {phase}: no invariant for what the next phase reads")
                shared_sites.append((phase, buf, e, vars_, shape_, val, inv))
                continue
            if sub is not None:
                # canonical over the box: its variables range over 0 .. extent - 1 only
                Rb = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_)})
                e = _sub_poly(e, sub, Rb)
                if R.data:
                    val = F(_subst_expr(val.e, sub, R, Rb))
                else:
                    val = F(ints.canonical(core.subst(val.e, {kk: ints.to_iexpr(v) for kk, v in sub.items()}), Rb))
            sites.append((buf, e, vars_, shape_, val, f"{path.start}->{path.end}#{k}", box))

    # entry ------------------------------------------------------------------------------
    # The threads that take each path are computed exactly, over the whole launch. A path
    # no thread takes is dropped; a path some threads take is split into boxes of threads
    # whose union is exactly those threads, and its accesses and stores range over them.
    grid_env = None                    # every thread's indices, built for the first condition

    def grid():
        nonlocal grid_env
        grid_env = grid_env if grid_env is not None else _thread_grid(thread_vars)
        return grid_env

    def mask_of(path):
        """Which threads take the path: None for all of them."""
        if not path.conds:
            return None
        mask = _taken(path.conds, grid(), tshape)
        return None if mask.all() else mask

    for contents in scratch_in.values():      # which site owns what this launch reads
        contents.reader = (grid(), tshape)
    if loops:
        entry_paths = symbolic.explore(kernel, kernel.entry, {}, set(heads), mem)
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
            entry_paths = symbolic.explore(kernel, kernel.entry, {}, set(heads), dmem)
            if not pending:
                break
            taken = [(p, m) for p in entry_paths for m in [mask_of(p)] if m is None or m.any()]
            _check_barriers(taken, rep)
            first = min(ph for ph, _ in pending)
            for ph, buf in sorted(pending):
                if ph == first:
                    derived.setdefault(ph, {})[buf] = _derive(taken, ph, buf, grid(), thread_vars, shapes, R)
        taken = [(p, m) for p in entry_paths for m in [mask_of(p)] if m is None or m.any()]
        _check_derived(taken, derived, grid_env, thread_vars, shapes, R, rep)
        if scratch_in:
            _check_scratch_reads(taken, scratch_in, thread_vars, shapes, rep)
        if scratch_out:
            rep.scratch = _collect_scratch(taken, scratch_out, shapes, thread_vars, R, kernel.name)

    pre = None
    for path in entry_paths:
        mask = mask_of(path)            # None: every thread takes the path
        if mask is not None and not mask.any():
            continue
        if mask is None:
            for buf, e, size in path.bounds:
                symbolic.in_bounds(R, buf, e, size)
        else:
            if path.end != "ret":
                raise Unknown("a thread-dependent condition before a loop (not in this driver)")
            for buf, e, size in path.bounds:
                _in_bounds_where(buf, e, size, grid_env, mask, tshape, R, thread_vars)
            for vars_, shape_, sub in _boxes_of(mask, thread_vars):
                rep.int_checks.append((f"{path.start}->{path.end}: threads {dict(zip(vars_, shape_))} after {sub}",
                                       path.conds, True))
                store_events(path, vars_, shape_, sub=sub, box=True)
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
    for buf, e, vars_, shape_, val, site, box in sites:
        if buf in scratch_in:
            raise Unknown(f"scratch buffer {buf} is stored by a second launch (an earlier launch wrote it)")
        if buf not in outputs:
            raise Unknown(f"store to {buf}, which is not an output")
        d = spec.get(buf)
        m = mem()
        m.R = R.narrowed({v: (0, n - 1) for v, n in zip(vars_, shape_) if v in R.r})   # this site's box
        idx = symbolic._Mem.index(m, buf, e, defer=True)   # bounds: checked per path
        want = core.subst(d.body, {v: ints.to_iexpr(i) for v, i in zip(d.vars, idx)})
        if box:
            # a box of the threads on a guarded path: the spec's own index arithmetic,
            # (v + 16) % 16 or v // 8, in the box's normal form too, as the PTX side is
            want = core.map_index(want, lambda x, Rb=m.R: _canonical_or_same(x, Rb))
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
    if R.data:                     # data atoms become the index tensors' reads they stand for
        rep.float_vcs = [(n, v, s, _with_ireads(got, R, shapes), want) for n, v, s, got, want in rep.float_vcs]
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
            raise Unknown(f"{name}: a claim of {n} terms is beyond the flat gate's budget of {MAX_CLAIM_TERMS} "
                          "(an unrolled reduction)")
    rep.result = [(v[0],) + _flat(spec, [v], timeout) for v in rep.float_vcs]    # one claim per condition
    return rep


# The flat gate normalizes each claim as a tree; past a few thousand terms (a long unrolled
# reduction) it runs for many minutes. Every claim proved so far has at most a few hundred;
# a 7,242-term claim (logits-697c4fe88c89) ran 10 minutes and hit the prover's own search budget.
MAX_CLAIM_TERMS = 4096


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
