"""Generalization stress suite: real CUDA compiled by NVRTC, proved through the PTX verifier.

* Large grids: thread-dependent guards, derived shared memory and a scratch buffer at
  16,384 x 256 = 4,194,304 threads and 65,536 x 1,024 = 67,108,864 threads (past the old
  enumeration cap of 2^24), with the integer checks shown symbolic: the thread-by-thread
  fallbacks are patched to fail the test if they are ever called.
* Parameterized convolutions on the CUDA cores, a shared tile with its halo: 3x3 stride 1
  on a 9x9 board, 5x5 stride 2 (a 19x19 input tile per 8x8 outputs), and 3x3 on a 19x19
  board; each proved, and mutants (wrong stride, off-by-one halo, missing barrier, wrong
  output index) refused for the reason they are wrong.
* The tensor-core route (`run_conv3x3`): the same compiled PTX proved on a 19x19 board,
  and refused against a 5x5 claim.
* Differential checks of the symbolic machinery against enumeration on small launches.

Run `python test_generalize.py` for the tests, `python test_generalize.py --report` for
the timing table in GENERALIZE_REPORT.md.
"""
import random
import sys
import time
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from lemma import core, prove
import ints
import ptx
import symbolic
import test_parity as tp
import threads
import vc
from ints import Unknown


# --- helpers ------------------------------------------------------------------------

def kernels(source):
    return {k.name: k for k in ptx.read_module(tp.nvrtc_ptx(source)).values()}


def entry(ks, name):
    return next(k for n, k in ks.items() if name in n)


def bind(kernel, *buffers):
    return dict(zip([n for n, _ in kernel.params], buffers))


@contextmanager
def no_enumeration():
    """Fail on any thread-by-thread fallback: the checks must all be symbolic."""
    def refuse(*a, **k):
        raise AssertionError("a check enumerated threads")
    with patch.object(vc, "_thread_grid", refuse), patch.object(vc, "_eval_poly", refuse), \
            patch.object(vc, "_enumerated", refuse):
        yield


class Clock:
    """Wall time of a verification, and the part of it spent in Bend subprocesses."""

    def __init__(self):
        self.bend = 0.0
        self.total = 0.0

    @contextmanager
    def __call__(self):
        real = prove._bend

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return real(*a, **k)
            finally:
                self.bend += time.perf_counter() - t
        t0 = time.perf_counter()
        with patch.object(prove, "_bend", timed):
            yield self
        self.total = time.perf_counter() - t0

    @property
    def python(self):
        return self.total - self.bend


def derived(reports):
    """Every claim of every launch derived by Bend."""
    results = [r for rep in reports for _, r, _, _ in rep.result]
    return bool(results) and all(r.ok and r.claim for r in results)


# --- large grids --------------------------------------------------------------------

SCALE = """
__global__ void scale(float* y, const float* x, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * 3.0f;
}
"""


def scale_case(G, B):
    n = G * B - (B // 2 + 3)               # the last block partly idle: two boxes of threads
    i = core.IVar("i")
    y = core.Def("y", ("i",), (n,), core.Mul(core.Read("x", (i,)), core.Const(3.0)))
    spec = core.Program([core.Input("x", (n,))], [y], ["y"])
    k = entry(kernels(SCALE), "scale")
    return spec, [(k, (G,), (B,), bind(k, "y", "x", n))], {}


# Shared memory, a thread-dependent guard and a scratch buffer between two launches: block b
# rotates its slice of x through shared memory into `part`; the second launch scales it.
ROTATE = """
__global__ void parts(float* part, const float* x, unsigned n) {
    __shared__ float s[B];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    if (WRITE_GUARD) s[WRITE_AT] = x[i] * 3.0f;
    BARRIER
    if (i < n) part[i] = s[(t + 1) % B];
}
__global__ void total(float* y, const float* part, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (TOTAL_GUARD) y[i] = part[READ_AT] * 3.0f;
}
"""


def rotate_case(G, B, idle=3, barrier="__syncthreads();", write_guard="i < n", write_at="t",
                total_guard="i < n", read_at="i"):
    n = (G - idle) * B                     # the last `idle` blocks do nothing
    source = (ROTATE.replace("BARRIER", barrier).replace("WRITE_GUARD", write_guard)
              .replace("WRITE_AT", write_at).replace("TOTAL_GUARD", total_guard)
              .replace("READ_AT", read_at).replace("[B]", f"[{B}]").replace("% B", f"% {B}"))
    ks = kernels(source)
    parts, total = entry(ks, "parts"), entry(ks, "total")
    b, t = core.IVar("b"), core.IVar("t")
    rot = core.IBin("%", core.IBin("+", t, core.IConst(1)), core.IConst(B))
    y = core.Def("y", ("b", "t"), (G - idle, B),
                 core.Mul(core.Mul(core.Read("x", (b, rot)), core.Const(3.0)), core.Const(3.0)))
    spec = core.Program([core.Input("x", (G - idle, B))], [y], ["y"])
    launches = [(parts, (G,), (B,), bind(parts, "part", "x", n)),
                (total, (G,), (B,), bind(total, "y", "part", n))]
    return spec, launches, {"part": (G * B,)}


def prove_case(case, clock=None):
    spec, launches, scratch = case
    clock = clock or Clock()
    with clock():
        reports = vc.verify_launches(spec, launches, timeout=300, scratch=scratch)
    return reports, clock


GRIDS = [(4, 8), (16384, 256), (65536, 1024)]


class LargeGridTest(unittest.TestCase):
    """The integer checks cost the same at 32 threads as at 67 million."""

    def test_guarded_grid_scales(self):
        for G, B in GRIDS:
            with self.subTest(grid=G, block=B), no_enumeration():
                reports, clock = prove_case(scale_case(G, B))
                self.assertTrue(derived(reports))
                checks = [c for rep in reports for c in rep.int_checks]
                self.assertFalse([c for c in checks if "enumerated" in str(c[1])])
                self.assertLess(clock.total, 5.0)

    def test_shared_memory_and_scratch_scale(self):
        for G, B in GRIDS:
            with self.subTest(grid=G, block=B), no_enumeration():
                reports, clock = prove_case(rotate_case(G, B))
                self.assertTrue(derived(reports))
                self.assertLess(clock.total, 5.0)

    def test_wrong_kernels_are_refused_at_four_million_threads(self):
        G, B = 16384, 256
        cases = {
            "missing barrier": (dict(barrier=""), "is loaded and stored in phase 0"),
            "unwritten shared element": (dict(write_guard=f"i < n && t < {B - 1}"),
                                         "no single thread stored in phase 0"),
            "duplicate shared writer": (dict(write_at=f"t % {B // 2}"), "at most once"),
            "guard too loose": (dict(total_guard="i <= n"), r"outside \[0, \d+\)|an unwritten element"),
            "scratch read past what was written": (dict(read_at=f"i + {B}"),
                                                   "an unwritten element or a wrong writer"),
        }
        for name, (edit, reason) in cases.items():
            with self.subTest(name), no_enumeration():
                t = time.perf_counter()
                with self.assertRaisesRegex(Unknown, reason):
                    prove_case(rotate_case(G, B, **edit))
                self.assertLess(time.perf_counter() - t, 5.0)


# --- parameterized convolutions on the CUDA cores ------------------------------------

CONV_GEOMETRIES = {          # name: (taps K, stride S, output rows, output columns, tile T)
    "3x3 stride 1, 9x9": (3, 1, 9, 9, 8),
    "5x5 stride 2, halo": (5, 2, 9, 9, 8),
    "3x3 on a 19x19 board": (3, 1, 19, 19, 8),
}


def conv_source(K, S, OH, OW, T, barrier="__syncthreads();", read_stride=None, out="oy * OW + ox",
                halo_rows=0, swap_taps=False):
    """One CTA of T x T outputs loads its input tile, halo included ((T - 1) S + K square),
    one element per thread, into shared memory; after the barrier the first T x T threads
    each sum the K x K taps. The input is the zero-padded board, HP x WP."""
    TIN, WP, HP = (T - 1) * S + K, (OW - 1) * S + K, (OH - 1) * S + K
    RS = S if read_stride is None else read_stride
    out = out.replace("OW", str(OW))
    taps = "\n".join(f"        acc += w[{dy * K + dx}] * tile[(ty * {RS} + {dx if swap_taps else dy}) * {TIN} "
                     f"+ tx * {RS} + {dy if swap_taps else dx}];" for dy in range(K) for dx in range(K))
    return f"""
__global__ void conv(float* y, const float* x, const float* w) {{
    __shared__ float tile[{TIN * TIN}];
    unsigned tx = threadIdx.x, ty = threadIdx.y;
    unsigned ox = blockIdx.x * {T} + tx, oy = blockIdx.y * {T} + ty;
    unsigned ix = ox + blockIdx.x * {T * S - T}, iy = oy + blockIdx.y * {T * S - T};
    if (iy < {HP - halo_rows} && ix < {WP}) tile[ty * {TIN} + tx] = x[iy * {WP} + ix];
    {barrier}
    if (tx < {T} && ty < {T} && oy < {OH} && ox < {OW}) {{
        float acc = 0.0f;
{taps}
        y[{out}] = acc;
    }}
}}
"""


def conv_spec(K, S, OH, OW):
    """y[oy, ox] = sum over dy, dx < K of w[dy, dx] x[oy S + dy, ox S + dx], x the padded input."""
    HP, WP = (OH - 1) * S + K, (OW - 1) * S + K
    oy, ox, dy, dx = (core.IVar(v) for v in ("oy", "ox", "dy", "dx"))

    def at(o, d):
        return core.IBin("+", core.IBin("*", o, core.IConst(S)) if S > 1 else o, d)
    body = core.Sum("dy", K, core.Sum("dx", K, core.Mul(core.Read("w", (dy, dx)),
                                                        core.Read("x", (at(oy, dy), at(ox, dx))))))
    y = core.Def("y", ("oy", "ox"), (OH, OW), body)
    return core.Program([core.Input("x", (HP, WP)), core.Input("w", (K, K))], [y], ["y"])


def conv_case(K, S, OH, OW, T, block=None, **edits):
    TIN = (T - 1) * S + K
    k = entry(kernels(conv_source(K, S, OH, OW, T, **edits)), "conv")
    grid = (-(-OW // T), -(-OH // T))
    return conv_spec(K, S, OH, OW), [(k, grid, block or (TIN, TIN), bind(k, "y", "x", "w"))], {}


class ConvolutionTest(unittest.TestCase):
    """No 9x9 or 3x3 anywhere in the verifier: kernel size, stride and board are the CUDA's."""

    def test_every_geometry_proves(self):
        for name, geo in CONV_GEOMETRIES.items():
            with self.subTest(name), no_enumeration():
                reports, clock = prove_case(conv_case(*geo))
                self.assertTrue(derived(reports))
                folds = [c for rep in reports for c in rep.int_checks if "the spec's sum, term by term" in c[0]]
                self.assertTrue(folds)

    def test_wrong_kernels_are_refused(self):
        uninitialized = "reads an element that no single thread stored in phase 0"
        for name, (K, S, OH, OW, T) in CONV_GEOMETRIES.items():
            TIN = (T - 1) * S + K
            mutants = {
                "wrong stride": (dict(read_stride=S + 1), uninitialized),
                "off-by-one halo (a block one thread short)": (dict(block=(TIN - 1, TIN - 1)), uninitialized),
                "off-by-one halo (the last input row not loaded)": (dict(halo_rows=1), uninitialized),
                "missing barrier": (dict(barrier=""), "is loaded and stored in phase 0"),
                "wrong output index (shifted)": (dict(out="oy * OW + ox + 1"), r"y: element .* is outside"),
            }
            for what, (edit, reason) in mutants.items():
                with self.subTest(geometry=name, mutant=what), self.assertRaisesRegex(Unknown, reason):
                    prove_case(conv_case(K, S, OH, OW, T, **edit))
            for what, edit in (("wrong output index (transposed)", dict(out="ox * OW + oy")),
                               ("taps transposed (w[dy, dx] against x[.. + dx, .. + dy])", dict(swap_taps=True))):
                with self.subTest(geometry=name, mutant=what):
                    reports, _ = prove_case(conv_case(K, S, OH, OW, T, **edit))
                    self.assertFalse(derived(reports))
                    self.assertTrue(any("bend rejected" in r.reason for rep in reports for _, r, _, _ in rep.result))


# --- the tensor-core route --------------------------------------------------------------

class TensorCoreGeometryTest(unittest.TestCase):
    """Scacchi's compiled bf16 MMA convolution, its board read at run time: the checker's
    geometry is a parameter, the 9x9 board one instance of it."""

    def test_a_19x19_board_proves(self):
        import run_conv3x3 as rc
        kernel = ptx.read(rc.PTX.read_text())
        g = rc.Geometry(side=19)
        self.assertEqual(g.grid, 6)
        rc.verify(kernel, False, g)

    def test_a_claim_of_another_kernel_size_is_refused(self):
        import run_conv3x3 as rc
        from sem import Refused
        kernel = ptx.read(rc.PTX.read_text())
        with self.assertRaisesRegex(Refused, "mma A fragment"):
            rc.verify(kernel, False, rc.Geometry(k=5, pad=2))
        with self.assertRaisesRegex(Refused, "mma A fragment"):   # the padding off by one
            rc.verify(kernel, False, rc.Geometry(pad=0))


# --- the symbolic machinery against enumeration -------------------------------------

def _value(p, env):
    out = 0
    for mono, c in p.terms:
        t = c
        for a in mono:
            if a.kind == "var":
                x = env[a.name]
            else:
                x = _value(a.arg, env)
                x = x // a.c if a.kind == "div" else x % a.c
            t *= x
        out += t
    return out


def _holds(p, env):
    if isinstance(p, symbolic.P):
        a, b = _value(p.a.p, env), _value(p.b.p, env)
        r = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[p.cmp]
    else:
        rs = [_holds(q, env) for q in p.args]
        r = any(rs) if p.op == "or" else all(rs)
    return r != p.neg


def _random_poly(rng, names, R):
    p = ints.const(rng.randrange(0, 20))
    for v in names:
        x = ints.var(v)
        kind = rng.choice(["all", "all", "div", "mod", "none"])
        if kind == "div":
            x = ints.div(x, rng.choice([2, 3, 4, 7]), R)
        elif kind == "mod":
            x = ints.mod(x, rng.choice([2, 3, 4, 7]), R)
        elif kind == "none":
            continue
        p = p + x * ints.const(rng.randrange(1, 9))
    return p


def _random_pred(rng, names, R, depth=0):
    if depth < 2 and rng.random() < 0.3:
        return symbolic.PB(rng.choice(["and", "or"]), (_random_pred(rng, names, R, depth + 1),
                                                       _random_pred(rng, names, R, depth + 1)), rng.random() < 0.3)
    a = symbolic.I(_random_poly(rng, names, R), 32)
    b = symbolic.I(ints.const(rng.randrange(0, 60)), 32)
    return symbolic.P(rng.choice(["lt", "le", "gt", "ge", "eq", "ne"]), a, b, rng.random() < 0.2)


class DifferentialTest(unittest.TestCase):
    """On launches small enough to enumerate, the symbolic answers are the enumerated ones."""

    def test_guard_boxes_equal_the_enumerated_boxes(self):
        rng = random.Random(7)
        decided = 0
        for trial in range(300):
            axes = [(v, rng.randrange(1, 9)) for v in rng.sample(["bx", "by", "tx", "ty"], rng.randrange(1, 4))]
            names = [v for v, _ in axes]
            R = ints.Ranges({v: (0, n - 1) for v, n in axes})
            conds = [(_random_pred(rng, names, R), rng.random() < 0.5) for _ in range(rng.randrange(1, 3))]
            grids = np.meshgrid(*[np.arange(n) for _, n in axes], indexing="ij")
            mask = np.zeros(tuple(n for _, n in axes), bool)
            for idx in np.ndindex(mask.shape):
                env = {v: int(g[idx]) for v, g in zip(names, grids)}
                mask[idx] = all(_holds(p, env) == t for p, t in conds)
            want = vc._boxes(mask)
            try:
                got = threads.decompose(conds, axes, R)
            except Unknown:
                continue                      # refused (fail closed): never a wrong answer
            decided += 1
            self.assertEqual(got, want, (trial, conds))
        self.assertGreater(decided, 250)

    def test_rejoin_is_exact(self):
        """`_rejoin`'s identities, trusted by their side conditions, against evaluation."""
        rng = random.Random(5)
        changed = 0
        for trial in range(300):
            axes = [(v, rng.randrange(1, 9)) for v in ("bx", "tx")]
            R = ints.Ranges({v: (0, n - 1) for v, n in axes})
            Q = ints.var("bx") * ints.const(rng.choice([1, 2, 4, 8, 12])) + ints.var("tx") + ints.const(rng.randrange(4))
            M = rng.choice([4, 6, 8, 12])
            b = rng.choice([d for d in range(1, M + 1) if M % d == 0])
            a = rng.choice([2, 3])
            p = rng.choice([
                ints.const(M // b) * ints.div(Q, M, R) + ints.div(ints.mod(Q, M, R), b, R),
                ints.mod(ints.mod(Q, M, R), b, R),
                ints.div(ints.div(Q, a, R), b, R),
                ints.const(M) * ints.div(Q, M, R) + ints.mod(Q, M, R),
            ])
            q = vc._rejoin(p, R)
            changed += q != p
            for bx in range(axes[0][1]):
                for tx in range(axes[1][1]):
                    env = {"bx": bx, "tx": tx}
                    self.assertEqual(_value(p, env), _value(q, env), (trial, p, q))
        self.assertGreater(changed, 50)

    def test_injective_with_digits_and_a_block_parameter(self):
        """Digit pairs v // c, v % c, and the block index as a parameter (one block's
        threads compared only with each other), as `_derive` uses them."""
        rng = random.Random(13)
        proved = 0
        for trial in range(400):
            n_tx, n_bx = rng.choice([4, 6, 8, 12]), rng.randrange(1, 4)
            R = ints.Ranges({"tx": (0, n_tx - 1), "bx": (0, n_bx - 1), "ty": (0, 2)})
            d = rng.choice([2, 3, 4])
            tx, ty = ints.var("tx"), ints.var("ty")
            e = ints.var("bx") * ints.const(rng.choice([0, 1, 5, 64]))
            if rng.random() < 0.6:
                e = e + ints.div(tx, d, R) * ints.const(rng.choice([1, 2, 3, 4, 8])) \
                      + ints.mod(tx, d, R) * ints.const(rng.choice([1, 2, 3, 4, 8]))
            else:
                e = e + tx * ints.const(rng.choice([1, 2, 3]))
            if rng.random() < 0.5:
                e = e + ty * ints.const(rng.choice([4, 8, 16, 32, 48]))
            box = {"bx": (0, n_bx - 1), "tx": tuple(sorted((rng.randrange(n_tx), rng.randrange(n_tx)))),
                   "ty": (0, rng.randrange(3))}
            records = [(e, [box])]
            if rng.random() < 0.4:
                records.append((e + ints.const(rng.choice([1, 2, 3, 64])), [box]))
            ok, _ = threads.injective(records, ("tx", "ty"), ("bx",), R)
            if not ok:
                continue
            proved += 1
            for bx in range(n_bx):
                seen = set()
                for p, boxes in records:
                    for b in boxes:
                        for t in range(b["tx"][0], b["tx"][1] + 1):
                            for u in range(b["ty"][0], b["ty"][1] + 1):
                                x = _value(p, {"bx": bx, "tx": t, "ty": u})
                                self.assertNotIn(x, seen, (trial, records))
                                seen.add(x)
        self.assertGreater(proved, 50)

    def test_injective_is_never_wrong(self):
        rng = random.Random(11)
        proved = 0
        for trial in range(400):
            axes = [(v, rng.randrange(1, 7)) for v in ("bx", "tx", "ty")[: rng.randrange(1, 4)]]
            names = [v for v, _ in axes]
            R = ints.Ranges({v: (0, n - 1) for v, n in axes})
            e = ints.const(0)
            for v, n in axes:
                if rng.random() < 0.85:
                    e = e + ints.var(v) * ints.const(rng.choice([1, 2, 3, 5, 6, 7, 8, 12, 16, 30, 36]))
            records = []
            for _ in range(rng.randrange(1, 3)):
                box = {v: tuple(sorted((rng.randrange(n), rng.randrange(n)))) for v, n in axes}
                records.append((e + ints.const(rng.randrange(0, 6)), [box]))
            ok, _ = threads.injective(records, tuple(names), (), R)
            if not ok:
                continue
            proved += 1
            seen = set()
            for p, boxes in records:
                for b in boxes:
                    for point in np.ndindex(*[hi - lo + 1 for lo, hi in b.values()]):
                        env = {v: lo + k for (v, (lo, _)), k in zip(b.items(), point)}
                        x = _value(p, env)
                        self.assertNotIn(x, seen, (trial, records))
                        seen.add(x)
        self.assertGreater(proved, 50)

    def test_the_old_tests_shapes_take_the_symbolic_route(self):
        """The 32-thread rotation of test_parity proves with no enumeration at all."""
        with no_enumeration():
            r = tp.compiled(tp.shared(), tp.roll_spec())
        self.assertEqual((r.passed, r.claims, r.reason), (4, 1, ""))


# --- the timing table ------------------------------------------------------------------

def report():
    rows = []

    def run(label, case):
        with no_enumeration():
            reports, clock = prove_case(case)
        ok = derived(reports)
        rows.append((label, ok, clock.total, clock.python, clock.bend))
        print(f"| {label} | {'proved' if ok else 'NOT PROVED'} | {clock.total:.2f} | {clock.python:.3f} | "
              f"{clock.bend:.2f} |", flush=True)

    print("| case | result | total s | integer checks and claim building s | Bend s |")
    print("|---|---|---:|---:|---:|")
    for G, B in GRIDS:
        run(f"guarded scale, grid {G} x block {B} = {G * B:,} threads", scale_case(G, B))
    for G, B in GRIDS:
        run(f"shared rotate + scratch, 2 launches of {G * B:,} threads", rotate_case(G, B))
    for name, geo in CONV_GEOMETRIES.items():
        run(f"conv {name}", conv_case(*geo))
    import run_conv3x3 as rc
    kernel = ptx.read(rc.PTX.read_text())
    for side in (9, 19):
        t = time.perf_counter()
        rc.verify(kernel, False, rc.Geometry(side=side))
        print(f"| tensor-core conv (bounded route), {side}x{side} board, {rc.Geometry(side=side).grid} CTAs | proved | "
              f"{time.perf_counter() - t:.2f} | — | — |", flush=True)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main()
