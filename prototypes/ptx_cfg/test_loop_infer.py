"""Loop invariants proposed by `infer_loops` (untrusted) and checked by `vc.verify` exactly as
hand-written ones. The positives prove the row sum, the 8 running sums and the tiled product
with no hand-written invariant. The negatives are refused by `vc.verify` or by Bend, not by
the proposer: a wrong kernel gets its honest (true) invariant and fails the store claims or
coverage, and a lying proposer's invariant for a correct kernel fails the checks."""
import dataclasses
import os
import unittest
import unittest.mock
from pathlib import Path

os.environ.setdefault("LEMMA_LLM", "0")

from lemma import core
from lemma.core import Def, IBin, IConst, IVar, Input, Max, Mul, Program, Read, Sum
import infer_loops
import ptx
import uop
import vc
from ints import Unknown, const, var

HERE = Path(__file__).resolve().parent
J, T, C = IVar("j"), IVar("t"), IVar("c")

ROWSUM = Program([Input("x", (8, 784))],
                 [Def("ret", ("b",), (8,), Sum("j", 784, Read("x", (IVar("b"), J))))], ["ret"])
ROWSUM_NAMES = {"rowsum_param_0": "ret", "rowsum_param_1": "x"}
CUMSUM = Program([Input("x", (1000, 256))],
                 [Def("ret", ("t", "c"), (1000, 256), Sum("j", IBin("+", T, IConst(1)), Read("x", (J, C))))], ["ret"])
CUMSUM_NAMES = {"cumsum_param_0": "ret", "cumsum_param_1": "x"}
I_, K = IVar("i"), IVar("k")
MM = Program([Input("A", (256, 256)), Input("B", (256, 256))],
             [Def("C", ("i", "j"), (256, 256), Sum("k", 256, Mul(Read("A", (I_, K)), Read("B", (K, J)))))], ["C"])
MM_NAMES = {"mm_param_0": "C", "mm_param_1": "A", "mm_param_2": "B"}


def kernel(path, edit=None, every=False):
    text = (HERE / path).read_text()
    if edit:
        old, new = edit
        assert old in text, old
        text = text.replace(old, new, -1 if every else 1)
    return ptx.read(text)


def rowsum(edit=None, every=False):
    return kernel("k/rowsum.ptx", edit, every), ROWSUM, dict(grid=(2,), block=(4,), names=ROWSUM_NAMES)


def cumsum(path="k/cumsum.ptx"):
    return kernel(path), CUMSUM, dict(grid=(1,), block=(256,), names=CUMSUM_NAMES)


def mm(path="k/mm.ptx"):
    return kernel(path), MM, dict(grid=(16, 16), block=(256,), names=MM_NAMES)


def check(k, spec, launch, loops):
    """'proved', or why vc.verify (an integer check) or Bend (a float claim) refused."""
    try:
        rep = vc.verify(k, spec, loops=loops, timeout=120, **launch)
    except (Unknown, uop.Refused) as exc:
        return f"vc: {exc}"
    bad = [n for n, r, _, _ in rep.result if not (r.ok and r.claim)]
    return "proved" if not bad else f"bend: {bad}"


def proposed(k, spec, launch):
    return infer_loops.propose(k, spec, **launch)


class Proposals(unittest.TestCase):
    """What the proposer finds, against the invariants written by hand in run_*.py."""

    def test_row_sum_matches_the_hand_written_invariant(self):
        (lp,) = proposed(*rowsum())
        row = var("bx") * const(4 * 784 * 4) + var("tx") * const(4 * 784)
        self.assertEqual((lp.head, lp.trips, lp.post), ("$L__BB0_1", 49, "%after1"))
        self.assertEqual(lp.ints, {"%r37": const(16) * var("m"),
                                   "%rd9": var("@x") + row + const(32) + const(64) * var("m")})
        (acc,) = lp.floats.values()
        self.assertIsInstance(acc, Sum)
        self.assertEqual(acc.size, IBin("*", IConst(16), IVar("m")))

    def test_mid_trip_exit_reads_no_invariant_after_the_loop(self):
        # v7: 16 rows a trip, 8 on the last one, which leaves in the middle and runs to ret
        (lp,) = proposed(*cumsum("variants1000/v7.ptx"))
        self.assertEqual((lp.trips, lp.post), (63, None))
        self.assertEqual(lp.ints["%r33"], const(2) * var("m"))

    def test_tiled_product_shared_phase_invariants(self):
        (lp,) = proposed(*mm())
        self.assertEqual((lp.trips, sorted(lp.shared)), (16, [1]))
        a = lp.shared[1]["_ZZ2mmE1a"](IVar("tx"))
        # tile m of A: rows of this block's strip, columns 16 m ..
        self.assertEqual(a.tensor, "A")
        self.assertIn("m", str(a.idx[1]))

    def test_a_kernel_without_loops_is_not_asked(self):
        k = ptx.read(".entry f(.param .u64 f_param_0) {\nret;\n}")
        self.assertFalse(infer_loops.has_loop(k))
        self.assertEqual(vc._proposed_loops(k, ROWSUM, (1,), (1,), {}, {}), [])

    def test_no_proposal_keeps_the_cycle_refusal(self):
        # a running product: neither a sum nor a maximum, so nothing is proposed
        k, spec, launch = rowsum(("add.f32 \t%r38, %r35, %r36;", "mul.f32 \t%r38, %r35, %r36;"))
        with self.assertRaisesRegex(infer_loops.NoProposal, "neither a running sum nor a running maximum"):
            proposed(k, spec, launch)
        with self.assertRaisesRegex(Unknown, r"cycle at \$L__BB0_1 without a cutpoint invariant"):
            vc.verify_launches(spec, [(k, launch["grid"], launch["block"], launch["names"])])


class Proved(unittest.TestCase):
    """No hand-written invariant: the proposal, checked by vc.verify and Bend."""

    def test_row_sum(self):
        k, spec, launch = rowsum()
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")

    def test_all_eight_running_sums(self):
        for path in ["k/cumsum.ptx"] + [f"variants1000/v{i}.ptx" for i in range(8)]:
            with self.subTest(path=path):
                k, spec, launch = cumsum(path)
                self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")

    def test_tiled_product(self):
        k, spec, launch = mm()
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")


class WrongKernels(unittest.TestCase):
    """A wrong kernel: the proposer finds its true invariant, and the verifier refuses."""

    def assertRefused(self, verdict, *fragments):
        self.assertNotEqual(verdict, "proved")
        self.assertTrue(any(f in verdict for f in fragments), verdict)

    def test_store_before_add(self):
        k, spec, launch = cumsum("wrong/exclusive.ptx")
        self.assertRefused(check(k, spec, launch, proposed(k, spec, launch)), "bend: ['store_0'")

    def test_doubled_accumulation(self):
        k, spec, launch = cumsum("wrong/doubled.ptx")
        self.assertRefused(check(k, spec, launch, proposed(k, spec, launch)), "bend: ['store_0'")

    def test_short_trip_count_leaves_rows_unwritten(self):
        k, spec, launch = cumsum("wrong/short.ptx")
        (lp,) = proposed(k, spec, launch)
        self.assertEqual(lp.trips, 62)
        self.assertRefused(check(k, spec, launch, [lp]), "elements unwritten")

    def test_off_by_one_trip_count(self):
        k, spec, launch = rowsum(("setp.ne.b32 \t%p1, %r37, 784;", "setp.ne.b32 \t%p1, %r37, 768;"))
        (lp,) = proposed(k, spec, launch)
        self.assertEqual(lp.trips, 48)
        self.assertRefused(check(k, spec, launch, [lp]), "bend: ['store_0']")

    def test_wrong_reduction_op(self):
        # every add of the row loop a max: the honest proposal is a running maximum, and
        # its store claim against the spec's sum is refused
        k, spec, launch = rowsum(("add.f32", "max.f32"), every=True)
        (lp,) = proposed(k, spec, launch)
        (acc,) = lp.floats.values()
        self.assertIsInstance(acc, Max)
        self.assertRefused(check(k, spec, launch, [lp]), "'store_0'")

    def test_missing_barrier(self):
        k, spec, launch = mm("wrong/mm_one_barrier.ptx")
        self.assertRefused(check(k, spec, launch, proposed(k, spec, launch)), "loaded and stored in one phase")

    def test_transposed_tile_with_the_correct_kernels_invariant(self):
        # no honest proposal exists (no one sum); the correct kernel's is refused
        good = proposed(*mm())
        k, spec, launch = mm("wrong/mm_transposed_tile.ptx")
        with self.assertRaises(infer_loops.NoProposal):
            proposed(k, spec, launch)
        self.assertRefused(check(k, spec, launch, good), "vc:", "bend:")


class LyingProposer(unittest.TestCase):
    """A correct kernel with a wrong invariant: every lie is refused."""

    def setUp(self):
        self.k, self.spec, self.launch = cumsum()
        (self.lp,) = proposed(self.k, self.spec, self.launch)

    def lie(self, **changes):
        return check(self.k, self.spec, self.launch, [dataclasses.replace(self.lp, **changes)])

    def test_the_honest_invariant_proves(self):
        self.assertEqual(self.lie(), "proved")

    def test_one_trip_more_or_less(self):
        for trips in (self.lp.trips - 1, self.lp.trips + 1):
            with self.subTest(trips=trips):
                # one more trip also reads a row past the end: the bounds check comes first
                self.assertRegex(self.lie(trips=trips), r"vc: (the loop (goes round|leaves)|x: element .* outside)")

    def test_wrong_pointer_stride(self):
        ints = dict(self.lp.ints)
        r = next(r for r in ints if r.startswith("%rd"))
        ints[r] = ints[r] + var("m") * const(4)
        self.assertRegex(self.lie(ints=ints), r"vc: (entry|step): " + r)

    def test_wrong_counter(self):
        ints = dict(self.lp.ints)
        r = next(r for r in ints if r.startswith("%r") and not r.startswith("%rd"))
        ints[r] = ints[r] + const(1)
        self.assertRegex(self.lie(ints=ints), r"vc: entry: ")

    def test_one_term_too_many(self):
        (r, s), = self.lp.floats.items()
        bigger = dataclasses.replace(s, size=IBin("+", s.size, IConst(1)))
        self.assertRegex(self.lie(floats={r: bigger}), r"bend: \['entry_")

    def test_doubled_accumulator(self):
        (r, s), = self.lp.floats.items()
        self.assertRegex(self.lie(floats={r: core.Add(s, s)}), r"bend: \[.*step_")

    def test_maximum_for_a_sum(self):
        (r, s), = self.lp.floats.items()
        self.assertRegex(self.lie(floats={r: Max(s.var, s.size, s.body, core.Const(0.0))}), r"bend: ")

    def test_a_dropped_register(self):
        ints = dict(self.lp.ints)
        ints.pop(next(r for r in ints if r.startswith("%rd")))
        # the loop writes it, so without an invariant it holds nothing: its load is refused
        self.assertRegex(self.lie(ints=ints), r"vc: address base %rd")

    def test_swapped_shared_tiles(self):
        k, spec, launch = mm()
        (lp,) = proposed(k, spec, launch)
        a, b = lp.shared[1]["_ZZ2mmE1a"], lp.shared[1]["_ZZ2mmE1b"]
        swapped = dataclasses.replace(lp, shared={1: {"_ZZ2mmE1a": b, "_ZZ2mmE1b": a}})
        self.assertNotEqual(check(k, spec, launch, [swapped]), "proved")


class KnownGaps(unittest.TestCase):
    """Pinned: what is not proved, and the verifier gap that keeps shared invariants out of
    the automatic route."""

    def test_running_maximum_is_proposed_but_not_derived(self):
        k, _, launch = rowsum(("add.f32", "max.f32"), every=True)
        b = IVar("b")
        spec = Program([Input("x", (8, 784))],
                       [Def("ret", ("b",), (8,), Max("j", 784, Read("x", (b, J)), core.Const(0.0)))], ["ret"])
        (lp,) = proposed(k, spec, launch)
        # false negative: the store derives, the entry (an empty max) and the step do not
        self.assertEqual(check(k, spec, launch, [lp]), "bend: ['entry_r38', 'step_r38']")

    def test_the_automatic_route_takes_no_shared_invariant(self):
        k, spec, launch = mm()
        self.assertTrue(proposed(k, spec, launch)[0].shared)
        self.assertEqual(vc._proposed_loops(k, spec, launch["grid"], launch["block"], launch["names"], {}), [])

    @unittest.expectedFailure
    def test_a_phase_invariant_that_answers_by_syntax_is_refused(self):
        # The transposed-tile kernel with its own integer invariants, the correct kernel's
        # sum, and a phase invariant for A that gives the transposed value at the store's
        # element expression (`tx`) and the correct value at the loads' (16 (tx // 16) + u).
        # vc.verify proves it today: it never checks the callable is one function of the
        # element's value. Expected to fail until it does.
        (good,) = proposed(*mm())
        (acc,) = good.floats.values()
        k, spec, launch = mm("wrong/mm_transposed_tile.ptx")
        captured = {}
        real = infer_loops._shared_invariants

        def spy(*a, **kw):
            captured.update(real(*a, **kw))
            return captured
        with unittest.mock.patch.object(infer_loops, "_shared_invariants", spy), \
                unittest.mock.patch.object(infer_loops, "_fit_reduction", lambda kind, per, j: (acc.body, 16)):
            (own,) = proposed(k, spec, launch)
        stored, right = captured[1]["_ZZ2mmE1a"], good.shared[1]["_ZZ2mmE1a"]
        liar = dataclasses.replace(own, shared={1: {
            "_ZZ2mmE1a": lambda x: stored(x) if x == IVar("tx") else right(x),
            "_ZZ2mmE1b": own.shared[1]["_ZZ2mmE1b"]}})
        self.assertNotEqual(check(k, spec, launch, [liar]), "proved")


class Parity(unittest.TestCase):
    """Through run_parity, as the corpus runs: MATVEC (one loop, fma chain, store after it)."""

    def test_matvec_proves_in_the_harness(self):
        import sys
        import cupy
        import run_parity as parity
        sys.path.insert(0, str(HERE.parents[1] / "tests"))
        from parity_cases import fixture_cases
        case = next(c for c in fixture_cases() if c.name.endswith("::MATVEC"))
        options = ["--std=c++14", "--gpu-architecture=compute_120",
                   "-I" + str(Path(cupy.cuda.get_cuda_path()) / "include")]
        r = parity.measure(case, options, 60)
        self.assertEqual((r.passed, r.claims, r.reason), (4, 3, ""))


if __name__ == "__main__":
    unittest.main()
