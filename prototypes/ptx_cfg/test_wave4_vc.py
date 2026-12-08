"""Wave 4, the verifier side (`vc.py`), proved through NVRTC's own PTX.

* Recurrences in scope (`vc._recurrences`, `vc._unroll`): a spec's `recur(...)` tensor is
  carried by `stage_spec` as a definition (never an output) and given to the flat gate on
  both sides, each read at row P + k taken down, step by step, to the least row the claim
  reads (row 0: the recurrence's row 0). A loop invariant `s = t1[16 m, c]` then proves
  the shipped `gated` and `lif` kernels (hand-written here: the proposer's job); an
  invariant one row off, or not the recurrence, is refused.
* Cut at each claim (`vc._cut_at_claims`): lif reads its state twice a row, so sixteen
  unrolled rows are a tree of 2^16 copies; each claim past the budget reads its PTX side
  through the earlier claims whose PTX side it contains, every claim being derived.
* Interleaved store sites (`vc._family`): `tests/test_kernels.py::PARTS` stores its scratch
  buffer at four sites (+0, +2, +16, +18) whose offsets fill the gaps of one mixed radix;
  read as one site over two site digits, every reading thread solves for its writer and
  site. Two sites at one element, and a missing site, are refused.
* Digits rejoined (`vc._join_digit`): a (Q // (b a)) % r + (Q // b) % a = (Q // b) % (a r),
  and a (Q // (b a)) + (Q // b) % a = Q // b.
* Partial sums (`vc._merge_sums`): sum[k:8](ps[k]), ps[k] = sum[j:16](g), is one sum of 128
  terms (decode's softmax denominator).
* An output read back in a one-CTA launch with loops (`vc._ReadBack`): it reads the spec's
  definition, every store of it being a claim, before every load; no barrier, several
  CTAs, and a load before the store are refused.

Run `python test_wave4_vc.py`.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from lemma import clang, core
from lemma.core import Add, Const, Def, IBin, IConst, IVar, Input, Mul, Program, Read, Sum
import ints
import parity_cases
import ptx
import run_parity as parity
import test_staging as staging
import vc
from ints import Poly, Ranges, const, var

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
M, m = var("m"), IVar("m")


def shipped(case, loops, fast=False):
    """The reports of a shipped `examples/.lemma` case, its loops' invariants `loops(kernel)`
    (hand-written: the untrusted proposer is not under test here)."""
    d = ROOT / "examples/.lemma" / case
    src = (d / "candidate.cu").read_text()
    spec = parity_cases.saved_program(d / "spec.lm")
    text, symbols = staging.compile_text(src, fast)
    kernels = ptx.read_module(text)
    for k in kernels.values():
        for b in k.blocks.values():
            for ins in b.instrs:
                parity.lower(ins)
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(src)))
    launches = parity.bind(src, kernels, symbols, decls, spec)
    with patch.object(vc, "_proposed_loops", lambda kernel, *a, **k: loops(kernel)):
        return vc.verify_launches(spec, [(kernels[l.entry], (l.grid,), (l.block,), l.args) for l in launches],
                                  timeout=60, types=parity.buffer_types(launches),
                                  scratch=parity.scratch_shapes(launches))


def derived(reps):
    return [n for rep in reps for n, r, _, _ in rep.result if not (r.ok and r.claim)]


C = IBin("+", IBin("*", IConst(64), IVar("bx")), IVar("tx"))        # c = blockIdx.x * 64 + threadIdx.x


def recurrence_loop(counters, state, tensor, row=None):
    """The unrolled-by-16 loop of gated / lif: the counters, and the state register at row
    16 m of the recurrence."""
    rc, rn, r16 = counters
    row = IBin("*", IConst(16), m) if row is None else row
    return lambda kernel: [vc.Loop("$L__BB0_3", "m", 64,
                                   {rc: const(64) * var("bx") + var("tx") + const(1048576) * M,
                                    rn: const(-1024) + const(16) * M, r16: const(16) * M},
                                   {state: Read(tensor, (row, C))})]


GATED = ("gated-58836fb00129", ("%r58", "%r59", "%r60"), "%r61", "t1")
LIF = ("lif-2f31af185510", ("%r92", "%r93", "%r94"), "%r95", "t0")


class RecurrenceTest(unittest.TestCase):
    def test_gated_proves_with_its_recurrence_as_the_invariant(self):
        case, counters, state, t = GATED
        reps = shipped(case, recurrence_loop(counters, state, t))
        self.assertEqual(derived(reps), [])
        self.assertEqual(len(reps[0].result), 18)          # entry, step, 16 stores
        staging.assert_proved(self, reps)

    def test_gated_one_row_off_is_refused(self):
        case, counters, state, t = GATED
        reps = shipped(case, recurrence_loop(counters, state, t, IBin("+", IBin("*", IConst(16), m), IConst(1))))
        self.assertIn("entry_r61", derived(reps))
        self.assertIn("store_0", derived(reps))

    def test_gated_not_the_recurrence_is_refused(self):
        case, counters, state, t = GATED
        loops = recurrence_loop(counters, state, t)
        wrong = lambda k: [vc.Loop(lp.head, lp.var, lp.trips, lp.ints, {state: Read("x", (IBin("*", IConst(16), m), C))})
                           for lp in loops(k)]
        self.assertTrue(derived(shipped(case, wrong)))

    def test_lif_proves_cut_at_each_store(self):
        case, counters, state, t = LIF
        reps = shipped(case, recurrence_loop(counters, state, t))
        self.assertEqual(derived(reps), [])
        staging.assert_proved(self, reps)
        cuts = [n for n, why, ok in reps[0].int_checks if why == "vc._cut_at_claims"]
        self.assertIn("step_r95", " ".join(cuts))           # the step reads the last store's claim

    def test_lif_one_row_off_is_refused(self):
        case, counters, state, t = LIF
        reps = shipped(case, recurrence_loop(counters, state, t, IBin("+", IBin("*", IConst(16), m), IConst(1))))
        self.assertTrue(derived(reps))


def small_recurrence():
    v0, v1 = IVar("v0"), IVar("v1")
    t = Def("t", ("v0", "v1"), (5, 3), core.Scan(Read("h", (v1,)),
                                                  Add(Mul(Read("a", (v0, v1)), core.Prev((v1,))), Read("x", (v0, v1)))))
    ret = Def("ret", ("v0", "v1"), (4, 3), Mul(Read("a", (v0, v1)), Read("t", (v0, v1))))
    return Program([Input("x", (4, 3)), Input("a", (4, 3)), Input("h", (3,))], [t, ret], ["ret"])


class UnrollTest(unittest.TestCase):
    def setUp(self):
        self.spec = small_recurrence()
        self.recs = {"t": self.spec.get("t")}

    def test_stage_spec_carries_the_recurrence_not_as_an_output(self):
        stage = vc.stage_spec(self.spec, ["ret"], ["x", "a", "h"])
        self.assertEqual([d.name for d in stage.defs], ["t", "ret"])
        self.assertEqual(stage.outputs, ["ret"])

    def test_a_row_is_taken_down_to_the_least_row_read(self):
        c = IVar("c")
        at = lambda k: Read("t", (IBin("+", IBin("*", IConst(2), m), IConst(k)) if k else IBin("*", IConst(2), m), c))
        got, want = vc._unroll(at(0), at(2), self.recs, ("m", "c"), (2, 3))
        self.assertEqual(got, at(0))
        self.assertNotIn("t[2 * m + 1", core.pe(want))
        self.assertEqual(core.reads_of(want).count("t"), 1)          # two steps of t[2 m, c]
        self.assertIn("a[2 * m + 1, c]", core.pe(want))

    def test_row_zero_is_the_recurrences_row_zero(self):
        got, _ = vc._unroll(Read("t", (IConst(1), IVar("c"))), Const(0.0), self.recs, ("c",), (3,))
        self.assertEqual(core.pe(got), "a[0, c] * h[c] + x[0, c]")

    def test_no_row_outside_the_recurrence_is_taken_down(self):
        # m up to 2: row 2 m + 2 reaches 6, past the recurrence's last row (4)
        r = Read("t", (IBin("+", IBin("*", IConst(2), m), IConst(2)), IVar("c")))
        got, _ = vc._unroll(r, Read("t", (IBin("*", IConst(2), m), IVar("c"))), self.recs, ("m", "c"), (3, 3))
        self.assertEqual(got, r)


class CutTest(unittest.TestCase):
    def test_a_claim_reads_earlier_claims_never_itself(self):
        s = Read("x", (IVar("i"),))
        chain = []
        for _ in range(13):                    # each row reads the last twice: 2^13 leaves
            s = Add(Mul(s, Const(0.5)), s)
            chain.append(s)
        vcs = [(f"store_{k}", ("i",), (4,), g, Read("w", (IConst(k), IVar("i")))) for k, g in enumerate(chain)]
        vcs.append(("step_r1", ("i",), (4,), chain[-1], Read("w", (IConst(99), IVar("i")))))
        rep = vc.Report()
        out = vc._cut_at_claims(vcs, {n for n, *_ in vcs}, rep)
        for (name, _, _, got, _), (_, _, _, new, _) in zip(vcs, out):
            self.assertLessEqual(vc._terms(new, {}), vc.MAX_CLAIM_TERMS)
            reads = {r for r in core.reads_of(new) if r == "w"}
            if name == "step_r1":
                self.assertEqual(new, vcs[12][4])               # the last store's spec side
            elif new is not got:
                self.assertTrue(reads)
                self.assertNotIn(f"w[{name[6:]},", core.pe(new))   # never its own
        self.assertEqual(vc._cut_at_claims(vcs, set(), vc.Report()), vcs)   # no plain claim: unchanged

    def test_another_box_is_not_used(self):
        s = Read("x", (IVar("i"),))
        for _ in range(13):
            s = Add(Mul(s, Const(0.5)), s)
        inner = s.a.a
        vcs = [("store_0", ("i",), (2,), inner, Read("w", (IVar("i"),))),         # a smaller box
               ("store_1", ("i",), (4,), s, Read("v", (IVar("i"),)))]
        out = vc._cut_at_claims(vcs, {"store_0", "store_1"}, vc.Report())
        self.assertIs(out[1][3], s)


# --- interleaved scratch sites ---------------------------------------------------------------

def kernels_module():
    import sys
    sys.path.insert(0, str(TESTS))
    import test_kernels
    return test_kernels


class InterleavedScratchTest(unittest.TestCase):
    def test_parts_proves(self):
        k = kernels_module()
        r = staging.measure(k.PARTS, k.product_spec())
        self.assertEqual((r.passed, r.cpu, r.reason), (4, "pass", ""))
        self.assertGreaterEqual(r.claims, 1)

    def test_two_sites_at_one_element_are_refused(self):
        # column b + tj: (b, tj) = (1, 0) and (0, 1) store one element, from two threads
        k = kernels_module()
        src = k.PARTS.replace("J * 4 + b * 2 + tj] = acc", "J * 4 + b + tj] = acc")
        self.assertNotEqual(src, k.PARTS)
        r = staging.measure(src, k.product_spec())
        self.assertEqual(r.passed, 3)
        self.assertRegex(r.reason, "duplicate writers|at most once")

    def test_a_missing_site_is_refused(self):
        k = kernels_module()
        src = k.PARTS.replace("for (int b = 0; b < 2; b++) part[", "for (int b = 0; b < 2 - a; b++) part[")
        self.assertNotEqual(src, k.PARTS)
        r = staging.measure(src, k.product_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("unwritten element or a wrong writer", r.reason)     # the family, and its gap

    def family(self, offsets, values=None):
        R = Ranges({"tx": (0, 3)})
        sites = [vc._Site(const(4) * var("tx") + const(o), values[i] if values else Read("x", (IVar("tx"),)),
                          [{"tx": (0, 3)}], (("tx", 4),)) for i, o in enumerate(offsets)]
        return vc._family(sites, [("tx", 4)], R, "p")

    def test_a_family_fills_the_gaps_of_one_radix(self):
        vals = [Read("x", (IBin("+", IVar("tx"), IConst(k)),)) for k in (0, 6)]
        site, svars, _ = self.family([0, 2], vals)
        self.assertEqual(len(svars), 1)
        s = svars[0][0]
        self.assertEqual(site.e, const(4) * var("tx") + const(1) * var(s))   # the gap below 4: digit 1
        self.assertEqual(site.value, Read("x", (ints.to_iexpr(var("tx") + const(3) * var(s)),)))
        self.assertEqual([b[s] for b in site.boxes], [(0, 0), (2, 2)])

    def test_overlapping_or_unfit_sites_are_no_family(self):
        self.assertIsNone(self.family([0, 4]))                  # 4 tx + 4 overlaps 4 (tx + 1)
        self.assertIsNone(self.family([0, 1, 3], [Read("x", (IConst(k),)) for k in (0, 1, 7)]))   # not affine
        self.assertIsNone(self.family([0, 1], [Read("x", (IConst(0),)), Read("y", (IConst(0),))]))


class RejoinTest(unittest.TestCase):
    def test_digits_of_a_quotient_rejoin(self):
        R = Ranges({"tx": (0, 63)})
        tx = var("tx")
        p = (const(2) * ints.mod(ints.div(tx, 16, R), 2, R) + ints.mod(ints.div(tx, 8, R), 2, R)
             + const(4) * ints.div(tx, 32, R))
        self.assertEqual(vc._rejoin(p, R), ints.div(tx, 8, R))
        q = sum((const(1 << k) * ints.mod(ints.div(tx, 1 << k, R), 2, R) for k in range(1, 5)),
                ints.mod(tx, 2, R)) + const(32) * ints.div(tx, 32, R)
        self.assertEqual(vc._rejoin(q, R), tx)

    def test_unmatched_digits_stay(self):
        R = Ranges({"tx": (0, 63)})
        tx = var("tx")
        p = const(2) * ints.mod(ints.div(tx, 16, R), 2, R) + const(2) * ints.mod(ints.div(tx, 8, R), 2, R)
        self.assertEqual(vc._rejoin(p, R), p)


class MergeSumsTest(unittest.TestCase):
    def test_partial_sums_are_one_sum(self):
        k, j = IVar("k"), IVar("j")
        ps = Def("ps", ("p",), (8,), Sum("j", 16, Read("x", (IBin("+", IBin("*", IConst(16), IVar("p")), j),))))
        got = vc._merge_sums(Sum("k", 8, Read("ps", (k,))), [ps], (), ())
        self.assertIsInstance(got, Sum)
        self.assertEqual(got.size, 128)
        self.assertEqual(got.body, Read("x", (IVar(got.var),)))

    def test_not_a_read_at_the_sums_variable(self):
        k = IVar("k")
        ps = Def("ps", ("p",), (8,), Sum("j", 16, Read("x", (IBin("+", IBin("*", IConst(16), IVar("p")), IVar("j")),))))
        self.assertIsNone(vc._merge_sums(Sum("k", 4, Read("ps", (IBin("*", IConst(2), k),))), [ps], (), ()))


# --- an output read back by a one-CTA launch with a loop --------------------------------------

READBACK_LOOP = """// lemma: launch two grid GRID block 32
__global__ void two(float* y, float* z, const float* x) {
    int i = blockIdx.x * 32 + threadIdx.x;
    y[i] = x[i] * 3.0f;
    BARRIER
    float s = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < 32; j++) s += y[j];
    z[i] = s;
}
"""

READ_BEFORE_STORE = """// lemma: launch two grid 1 block 32
__global__ void two(float* y, float* z, const float* x) {
    int i = threadIdx.x;
    float s = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < 32; j++) s += y[j];
    __syncthreads();
    y[i] = x[i] * 3.0f;
    z[i] = s;
}
"""


def readback_spec(n=32):
    i, j = IVar("i"), IVar("j")
    y = Def("y", ("i",), (n,), Mul(Read("x", (i,)), Const(3.0)))
    z = Def("z", ("i",), (n,), Sum("j", 32, Read("y", (j,))))
    return Program([Input("x", (n,))], [y, z], ["y", "z"])


def readback_loop(counter, pointer, acc, post=None):
    return lambda kernel, *a, **k: [vc.Loop("$L__BB0_1", "m", 32, {counter: M, pointer: var("@y") + const(4) * M},
                                            {acc: Sum("j", m, Mul(Read("x", (IVar("j"),)), Const(3.0)))},
                                            post=post)]


class ReadBackWithLoopsTest(unittest.TestCase):
    def measure(self, source, n=32, regs=("%r8", "%rd10", "%r9"), post=None):
        with patch.object(vc, "_proposed_loops", readback_loop(*regs, post=post)):
            return staging.measure(source, readback_spec(n))

    def test_one_cta_reads_back_in_a_loop(self):
        r = self.measure(READBACK_LOOP.replace("GRID", "1").replace("BARRIER", "__syncthreads();"))
        self.assertEqual((r.passed, r.cpu, r.reason), (4, "pass", ""))

    def test_a_missing_barrier_is_refused(self):
        r = self.measure(READBACK_LOOP.replace("GRID", "1").replace("BARRIER", ""))
        self.assertEqual(r.passed, 3)
        self.assertIn("no barrier between a store and a load", r.reason)

    def test_several_ctas_are_refused(self):
        r = self.measure(READBACK_LOOP.replace("GRID", "2").replace("BARRIER", "__syncthreads();"), n=64)
        self.assertEqual(r.passed, 3)
        self.assertIn("y is read and written by the kernel", r.reason)

    def test_a_load_before_the_store_is_refused(self):
        # the loop leaves to %after1, past which the barrier is: a loop without one
        r = self.measure(READ_BEFORE_STORE, regs=("%r5", "%rd11", "%r6"), post="%after1")
        self.assertEqual(r.passed, 3)
        self.assertIn("y is read back in phase 0, but stored in phase 1", r.reason)


if __name__ == "__main__":
    unittest.main()
