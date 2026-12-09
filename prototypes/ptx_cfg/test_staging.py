"""Staging across barriers, proved through the PTX verifier on NVRTC's own PTX.

* Named intermediates (`vc._Temps`): contents derived across barriers are read from one
  definition per store site, not copied into the claim at every read, so a value read k
  times across p phases does not grow k^p times. `attention_pool` (three phases of shared
  arrays read six times each) proves in fast mode in a claim of a few dozen terms, where
  inlined it was 11,551; every phase's formula and barrier mutated is refused.
* Rerolled reductions (`vc._reroll`): a written-out sum or chain of maxima is given to the
  flat gate as one `sum[k:n]` / `max[k:n]` when `fold_sums.check` finds its terms are
  exactly the instances, never otherwise.
* An output read back by the launch that writes it (`symbolic._Mem.global_raw`): only for a
  launch of one CTA, across a barrier, from the one thread that stored each element;
  multi-CTA, a missing barrier, an uninitialized element, a wrong read and a non-coherent
  load are refused. With loops (all without a barrier) it reads the spec's definition,
  every store before every load (`vc._ReadBack`, tested in test_wave4_vc.py).
* Shared memory after a loop: derived as in a launch without loops when nothing before the
  loop's way out passed a barrier or touched shared memory; a store by the one thread a
  guard admits (`if (i == 0) s[0] = ...`) is read as that thread's.
* Binary32 immediates (`vc._faithful`, applied to the spec when `vc.verify` starts): the
  spec's constants read as Lemma reads a literal (`core.real_literal`, a double rounded to
  binary32), so the spec's 1e-06 is the f32 of 1e-6; the kernel's constants keep their exact
  values, and 0.00098 is still not 2^-10.

Run `python test_staging.py`.
"""
import math
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lemma import core
from lemma.core import Add, Const, Fn, IBin, IConst, IVar, Max, Mul, Neg, Read, Sum
import ptx
import run_parity as parity
import symbolic
import vc
from test_parity import nvrtc_options

ROOT = Path(__file__).resolve().parents[2]
FAST = ("--use_fast_math",)


def measure(source, spec, fast=False, ptx_text=None, symbols=None, name="case"):
    """The whole pipeline on NVRTC's PTX for `source` (or on `ptx_text`, with the entry
    names `symbols`): compile, parse, lower, prove, replay."""
    case = parity.Case(name, source, "test", lambda: spec, True)
    if ptx_text is None:
        return parity.measure(case, (*nvrtc_options(), *(FAST if fast else ())), 30)
    with patch.object(parity, "compile_ptx", return_value=(ptx_text, symbols)):
        return parity.measure(case, (), 30)


def compile_text(source, fast=False):
    from lemma import clang
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(source)))
    return parity.compile_ptx(source, decls, (*nvrtc_options(), *(FAST if fast else ())))


def reports(source, spec, fast=False):
    """The verifier's reports, launch by launch, for `source` against `spec`."""
    from lemma import clang
    text, symbols = compile_text(source, fast)
    kernels = ptx.read_module(text)
    for kernel in kernels.values():
        for block in kernel.blocks.values():
            for ins in block.instrs:
                parity.lower(ins)
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(source)))
    launches = parity.bind(source, kernels, symbols, decls, spec)
    return vc.verify_launches(spec, [(kernels[l.entry], (l.grid,), (l.block,), l.args) for l in launches],
                              timeout=30, types=parity.buffer_types(launches),
                              scratch=parity.scratch_shapes(launches))


def assert_proved(test, reps):
    """Every claim derived by Bend and every integer check passed (as run_parity requires)."""
    for rep in reps:
        test.assertTrue(rep.result)
        for name, result, _, _ in rep.result:
            test.assertTrue(result.ok and result.claim, f"{name}: {result.reason}")
        for name, _, ok in rep.int_checks:
            test.assertTrue(ok, name)


# --- attention_pool: three phases of shared arrays ------------------------------------------

POOL = (ROOT / "examples/proposals/codex/attention_pool.cu").read_text()
POOL_FUSED = (ROOT / "examples/proposals/fused/attention_pool.cu").read_text()


def pool_spec():
    """ret[c] = sum_r softmax(x . query)[r] * x[r, c], the max-shifted softmax."""
    x = lambda r, k: Read("x", (r, k))
    q = lambda k: Read("query", (k, IConst(0)))
    n = iter(range(100))

    def score(r):
        k = f"k{next(n)}"
        return Sum(k, 4, Mul(x(r, IVar(k)), q(IVar(k))))

    def peak():
        m = f"m{next(n)}"
        return Max(m, 6, score(IVar(m)), score(IConst(0)))

    def weight(r):
        return Fn("exp", Add(score(r), Neg(peak())))
    w = f"w{next(n)}"
    total = Sum(w, 6, weight(IVar(w)))
    body = Mul(Mul(weight(IVar("r")), Fn("recip", total)), x(IVar("r"), IVar("c")))
    ret = core.Def("ret", ("c",), (4,), Sum("r", 6, body))
    return core.Program([core.Input("x", (6, 4)), core.Input("query", (4, 1))], [ret], ["ret"])


class AttentionPoolTest(unittest.TestCase):
    def test_both_proposals_prove_in_fast_mode(self):
        for source in (POOL, POOL_FUSED):
            r = measure(source, pool_spec(), fast=True)
            self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))

    def test_the_claim_reads_named_intermediates(self):
        rep, = reports(POOL, pool_spec(), fast=True)
        assert_proved(self, [rep])
        # one definition per phase's store site (t0, t3, t5), the claim a few dozen terms
        self.assertEqual(len(rep.temps), 3)
        (_, _, _, got, _), = rep.float_vcs
        self.assertLess(vc._terms(got, {}), 100)
        self.assertTrue(all(vc._terms(d.body, {}) < vc.MAX_CLAIM_TERMS for d in rep.temps))
        self.assertIn("fold_sums.check", [why for _, why, _ in rep.int_checks])

    def test_named_intermediates_keep_the_writer_checks(self):
        # temps from the start: an element no thread stored (score[5]) is still refused
        unwritten = POOL_FUSED.replace("if (t < 6) {\n        float s = 0.0f;", "if (t < 5) {\n        float s = 0.0f;")
        self.assertNotEqual(unwritten, POOL_FUSED)
        with patch.object(vc, "verify", partial(vc.verify, shared_temps=True)):
            r = measure(unwritten, pool_spec(), fast=True)
            self.assertEqual(r.passed, 3)
            self.assertIn("no single thread stored in phase 0", r.reason)
            r = measure(POOL_FUSED, pool_spec(), fast=True)
            self.assertEqual((r.passed, r.cpu, r.claims), (4, "pass", 1))

    def test_mutants_are_refused(self):
        mutants = {
            "first barrier": (POOL.replace("t0[i] = score;\n    __syncthreads();", "t0[i] = score;"),
                              "is loaded and stored in phase 0"),
            "second barrier": (POOL.replace("t3[i] = expf(t0[i] - peak);\n    __syncthreads();",
                                            "t3[i] = expf(t0[i] - peak);"), "is loaded and stored in phase 1"),
            "t0": (POOL.replace("x[i * 4 + k] * query[k]", "x[i * 4 + k] * query[(k + 1) % 4]"), None),
            # (exp(t0[i] + peak) would prove: softmax is the same for any shift of its scores)
            "t3": (POOL.replace("expf(t0[i] - peak)", "expf(t0[(i + 1) % 6] - peak)"), None),
            "t5": (POOL.replace("t3[i] / total", "t3[(i + 1) % 6] / total"), None),
            "pool": (POOL.replace("t5[k] * x[k * 4 + i]", "t5[k] * x[k * 4 + (i + 1) % 4]"), None),
        }
        for label, (source, reason) in mutants.items():
            with self.subTest(label):
                self.assertNotEqual(source, POOL)
                r = measure(source, pool_spec(), fast=True)
                self.assertEqual((r.passed, r.claims), (3, 0), r.reason)
                if reason is None:
                    self.assertEqual(r.cpu, "fail")
                    self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim|eq_store_0)")
                else:
                    self.assertIn(reason, r.reason)


# --- rerolling written-out reductions ---------------------------------------------------------

def xs(*ks):
    return [Read("x", (IConst(k),)) for k in ks]


def add_all(terms):
    out = Const(0.0)
    for t in terms:
        out = Add(out, t)
    return out


def max_chain(init, terms):
    out = init
    for t in terms:
        out = Max(symbolic.MAX_VAR, 1, t, out)
    return out


class RerollTest(unittest.TestCase):
    def roll(self, e):
        return vc._reroll(e, vc._fresh_names(e))

    def test_a_written_out_sum_and_maximum_roll(self):
        e = Fn("exp", add_all(xs(3, 0, 2, 1)))
        got = self.roll(e)
        self.assertIsInstance(got.a, Sum)
        self.assertEqual((got.a.size, got.a.body), (4, Read("x", (IVar(got.a.var),))))
        m = self.roll(max_chain(Read("x", (IConst(0),)), xs(0, 1, 2, 3, 4, 5)))
        self.assertIsInstance(m, Max)
        self.assertEqual((m.size, m.init), (6, Read("x", (IConst(0),))))

    def test_whatever_rolls_is_the_same_real(self):
        # a near miss either stays as it is or rolls into a sum of exactly its terms (fit may
        # find a body for x0 + x1 + x1 + x2: x[(k + 1) // 2]); either way the same value
        x = np.random.default_rng(1).standard_normal(8)
        value = lambda e: float(core.evaluate(core.Def("o", (), (), e), {"x": x}))
        for terms in (xs(0, 1, 3), xs(0, 1, 1, 2), xs(0, 2, 4, 5), xs(5, 0, 7), xs(0, 0)):
            e = Fn("exp", add_all(terms))
            got = self.roll(e)
            self.assertAlmostEqual(value(got), value(e), places=12)
            if isinstance(got.a, Sum):
                self.assertEqual(got.a.size, len(terms))
            else:
                self.assertEqual(sorted(map(repr, vc.fold_sums.leaves(got.a))),
                                 sorted(map(repr, vc.fold_sums.leaves(e.a))))
        # a term set that is no one body's instances never becomes one
        self.assertFalse(isinstance(self.roll(Fn("exp", add_all(xs(0, 1) + [Read("y", (IConst(0),))]))).a, Sum))

    def test_bound_names_do_not_keep_equal_terms_apart(self):
        inner = lambda name, k: Sum(name, 4, Mul(Read("y", (IConst(k), IVar(name))), Read("x", (IConst(k),))))
        e = add_all([inner("a", 0), inner("b", 1), inner("c", 2)])
        got = self.roll(e)
        self.assertIsInstance(got, Sum)
        self.assertIsInstance(got.body, Sum)

    def test_index_constants_are_gathered_only_to_compare(self):
        # 16 * j, 16 * j + 1, 16 * j + 1 + 1: one sum, its body without a `+ 0`
        j = IVar("j")
        at = lambda k: j if k == 0 else IBin("+", at(k - 1) if k > 1 else IBin("*", IConst(16), j), IConst(1))
        idx = [IBin("*", IConst(16), j)]
        for _ in range(3):
            idx.append(IBin("+", idx[-1], IConst(1)))
        got = self.roll(add_all([Read("x", (i,)) for i in idx]))
        self.assertIsInstance(got, Sum)
        self.assertEqual(got.body, Read("x", (IBin("+", IBin("*", IConst(16), j), IVar(got.var)),)))


# --- an output read back by the launch that writes it ------------------------------------------

READBACK = """// lemma: launch two grid GRID block BLOCK
__global__ void two(float* y, float* z, const float* x) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    y[i] = x[i] * 3.0f;
    BARRIER
    z[i] = y[READ] + 1.0f;
}
"""


def readback(grid=1, block=32, barrier="__syncthreads();", read="(i + 1) % 32"):
    return (READBACK.replace("GRID", str(grid)).replace("BLOCK", str(block))
            .replace("BARRIER", barrier).replace("READ", read))


def readback_spec(at=None):
    i = IVar("i")
    at = IBin("%", IBin("+", i, IConst(1)), IConst(32)) if at is None else at
    y = core.Def("y", ("i",), (32,), Mul(Read("x", (i,)), Const(3.0)))
    z = core.Def("z", ("i",), (32,), Add(Read("y", (at,)), Const(1.0)))
    return core.Program([core.Input("x", (32,))], [y, z], ["y", "z"])


class GlobalReadBackTest(unittest.TestCase):
    def test_one_cta_reads_back_across_a_barrier(self):
        r = measure(readback(), readback_spec())
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 2, ""))

    def test_several_ctas_are_refused(self):
        # each CTA reads only what it wrote itself: still no barrier orders it across CTAs
        own = IBin("+", IBin("*", IBin("//", IVar("i"), IConst(16)), IConst(16)),
                   IBin("%", IBin("+", IVar("i"), IConst(1)), IConst(16)))
        r = measure(readback(grid=2, block=16, read="blockIdx.x * 16 + (threadIdx.x + 1) % 16"),
                    readback_spec(own))
        self.assertEqual((r.passed, r.cpu), (3, "pass"))
        self.assertIn("y is read and written by the kernel", r.reason)

    def test_a_missing_barrier_is_refused(self):
        r = measure(readback(barrier=""), readback_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("y is loaded and stored in phase 0 (no barrier between a store and a load)", r.reason)

    def test_a_read_before_the_store_is_refused(self):
        source = """// lemma: launch two grid 1 block 32
__global__ void two(float* y, float* z, const float* x) {
    int i = threadIdx.x;
    z[i] = y[(i + 1) % 32] + 1.0f;
    __syncthreads();
    y[i] = x[i] * 3.0f;
}
"""
        r = measure(source, readback_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("no earlier phase stores it (an uninitialized read)", r.reason)

    def test_a_wrong_read_is_refused(self):
        r = measure(readback(read="(i + 2) % 32"), readback_spec())
        self.assertEqual((r.passed, r.cpu, r.claims), (3, "fail", 0))
        self.assertRegex(r.reason, "store_1: (bend rejected|Bend returned no derived claim)")

    def test_a_non_coherent_load_is_refused(self):
        text, symbols = compile_text(readback())
        loads = [line for line in text.splitlines() if "ld.global" in line]
        self.assertEqual(len(loads), 2)          # x[i], then y[(i + 1) % 32]
        nc = text.replace(loads[1], loads[1].replace("ld.global.", "ld.global.nc."))
        r = measure(readback(), readback_spec(), ptx_text=nc, symbols=symbols)
        self.assertEqual(r.passed, 3)
        self.assertIn("non-coherent", r.reason)


# --- shared memory after a loop, and a store by the one thread a guard admits -----------------

AFTER_LOOP = """// lemma: launch after grid 1 block 32
__global__ void after(float* y, const float* x) {
    __shared__ float s[32];
    __shared__ float t[1];
    int i = threadIdx.x;
    float acc = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 64; k++) acc += x[i * 64 + k];
    s[i] = acc;
    __syncthreads();
    if (GUARD) t[0] = s[0] * 0.5f;
    BARRIER
    y[i] = s[READ] + t[0];
}
"""


def after_loop(guard="i == 0", barrier="__syncthreads();", read="(i + 1) % 32"):
    return AFTER_LOOP.replace("GUARD", guard).replace("BARRIER", barrier).replace("READ", read)


def after_spec():
    i = IVar("i")
    row = lambda r, k: Sum(k, 64, Read("x", (r, IVar(k))))
    at = IBin("%", IBin("+", i, IConst(1)), IConst(32))
    # (s[0] * 2.0f, which nvcc writes s[0] + s[0], stops lemma/normal.py's `blocks` with an
    # IndexError against the spec's sum * 2: a prover bug of its own, not of the staging)
    y = core.Def("y", ("i",), (32,), Add(row(at, "k"), Mul(row(IConst(0), "j"), Const(0.5))))
    return core.Program([core.Input("x", (32, 64))], [y], ["y"])


class AfterLoopTest(unittest.TestCase):
    def test_contents_after_a_loop_are_derived(self):
        text, _ = compile_text(after_loop())
        kernel, = ptx.read_module(text).values()
        self.assertTrue(vc._cycle_heads(kernel))          # the loop is a loop in the PTX
        r = measure(after_loop(), after_spec())
        # the loop's entry and step, and y stored by thread 0 and by the others
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 4, ""))

    def test_mutants_are_refused(self):
        for label, source, reason in (
                ("barrier", after_loop(barrier=""), "is loaded and stored in phase 1"),
                ("two writers", after_loop(guard="i < 2"), "duplicate writers"),
                ("read", after_loop(read="(i + 2) % 32"), None)):
            with self.subTest(label):
                r = measure(source, after_spec())
                self.assertEqual((r.passed, r.claims), (3, 0), r.reason)
                if reason:
                    self.assertIn(reason, r.reason)
                else:
                    self.assertEqual(r.cpu, "fail")


# --- binary32 immediates ----------------------------------------------------------------------

def f32(bits):
    return float(np.uint32(bits).view(np.float32))


class FaithfulLiteralTest(unittest.TestCase):
    def test_a_spec_decimal_reads_as_the_binary32_it_stores(self):
        for bits, decimal in ((0x358637BD, 1e-06), (0x322BCC77, 1e-08), (0xBDCCCCCD, -0.1),
                              (0x3A83126F, 0.001), (0x3E800000, 0.25)):
            self.assertEqual(vc._faithful(Const(decimal)), Const(f32(bits)))

    def test_a_decimal_of_another_binary32_is_not_used(self):
        # 0.00098 is stored as its own binary32, not as 2^-10 (exactly a bfloat16); 2^-10 and
        # FLT_MIN are binary32 values and read as themselves
        self.assertNotEqual(vc._faithful(Const(0.00098)), Const(f32(0x3A800000)))
        for bits in (0x3A800000, 0x00800000):
            v = f32(bits)
            self.assertEqual(vc._faithful(Const(v)), Const(v))
        # a double is the binary32 Lemma runs it as
        self.assertEqual(vc._faithful(Const(1 / 3)), Const(float(np.float32(1 / 3))))

    def test_distinct_binary32_constants_stay_distinct(self):
        rng = np.random.default_rng(0)
        bits = rng.integers(0x00800000, 0x7F000000, 2000, dtype=np.uint32)
        vals = [float(b.view(np.float32)) for b in bits]
        out = {vc._faithful(Const(v)).value: v for v in vals}
        self.assertEqual(len(out), len(set(vals)))
        for r, v in out.items():
            self.assertEqual(float(np.float32(r)), v)

    def test_a_binary32_immediate_proves_against_its_decimal(self):
        from test_parity import PTX, SOURCE

        def scale(bits, k):
            i = IVar("i")
            y = core.Def("y", ("i",), (2,), Mul(Read("x", (i,)), Const(k)))
            spec = core.Program([core.Input("x", (2,))], [y], ["y"])
            return measure(SOURCE, spec, ptx_text=PTX.replace("0f3F000000", bits), symbols={"scale": "scale"})
        r = scale("0f358637BD", 1e-06)                 # the f32 of 1e-6 against the spec's 1e-06
        self.assertEqual((r.passed, r.cpu, r.claims), (4, "pass", 1), r.reason)
        r = scale("0f3A800000", 0.00098)               # 2^-10 is not 0.00098: still refused
        self.assertEqual((r.passed, r.claims), (3, 0))
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")
        r = scale("0f3A800000", 0.0009765625)          # 2^-10 against itself
        self.assertEqual((r.passed, r.claims), (4, 1), r.reason)

    def test_exp_and_log_still_read_the_exact_constants(self):
        # the kernel's log2(e) keeps its exact value (the spec reading never reaches it), so the
        # bit-exact tests of symbolic.Terms still recognize it; a nearby constant is refused
        self.assertEqual(symbolic.fast_exp(Mul(Read("x", ()), Const(symbolic.LOG2E))), Fn("exp", Read("x", ())))
        self.assertEqual(vc._faithful(Const(symbolic.LOG2E)), Const(symbolic.LOG2E))
        with self.assertRaises(vc.Unknown):
            symbolic.fast_exp(Mul(Read("x", ()), Const(float(np.nextafter(np.float32(symbolic.LOG2E), np.float32(2))))))


if __name__ == "__main__":
    unittest.main()
