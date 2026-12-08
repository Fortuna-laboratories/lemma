"""Loop invariants proposed by `infer_loops` (untrusted) and checked by `vc.verify` exactly as
hand-written ones. The positives prove the row sum, the 8 running sums and the tiled product
with no hand-written invariant. The negatives are refused by `vc.verify` or by Bend, not by
the proposer: a wrong kernel gets its honest (true) invariant and fails the store claims or
coverage, and a lying proposer's invariant for a correct kernel fails the checks.

The loop driver's paths: a loop only the threads below a guard reach (and no CTA barrier
in or after it), a loop no thread reaches, loops one after another, and integer trees over
few points (constants, short counters) evaluated exactly. Shared-memory phase invariants
are expressions over `vc.ELEM`: a function that answers by the syntax of the element
expression is refused."""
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
        a = lp.shared[1]["_ZZ2mmE1a"]
        # tile m of A at element ELEM: rows of this block's strip, columns 16 m .., an
        # expression over the element, the trip and the block only
        self.assertEqual(a.tensor, "A")
        self.assertIn("m", str(a.idx[1]))
        self.assertEqual(vc._index_vars(a), {vc.ELEM, "m", "by"})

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

    def test_tiled_product_through_the_automatic_route(self):
        # the phase invariants are expressions, so vc takes them from the proposer
        k, spec, launch = mm()
        (rep,) = vc.verify_launches(spec, [(k, launch["grid"], launch["block"], launch["names"])], timeout=120)
        self.assertTrue(all(r.ok and r.claim for _, r, _, _ in rep.result))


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
        self.assertRefused(check(k, spec, launch, [lp]), "elements unwritten", "stores for 256000 elements")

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
    """Pinned: what is not proved."""

    def test_running_maximum_is_proposed_but_not_derived(self):
        k, _, launch = rowsum(("add.f32", "max.f32"), every=True)
        b = IVar("b")
        spec = Program([Input("x", (8, 784))],
                       [Def("ret", ("b",), (8,), Max("j", 784, Read("x", (b, J)), core.Const(0.0)))], ["ret"])
        (lp,) = proposed(k, spec, launch)
        # false negative: the store derives, the entry (an empty max) and the step do not
        self.assertEqual(check(k, spec, launch, [lp]), "bend: ['entry_r38', 'step_r38']")

    def test_a_sum_split_across_two_loops_is_not_derived(self):
        # the first loop sums columns 0 .. 383, the second continues to 784: vc checks both
        # loops, and Lemma's prover does not derive the second one's step (its sum peeled
        # from 16 m + 400 back to 16 m + 384: the expression budget runs out)
        k, spec, launch = edited(("\tsetp.ne.b32 \t%p1, %r37, 784;\n\t@%p1 bra \t$L__BB0_1;\n",
                                  "\tsetp.ne.b32 \t%p1, %r37, 384;\n\t@%p1 bra \t$L__BB0_1;\n"
                                  + ROWSUM_LOOP.replace("$L__BB0_1", "$L__BB0_2")))
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "bend: ['step_r38']")


class SharedMemory(unittest.TestCase):
    """A shared-memory phase invariant is an expression over `vc.ELEM` that vc substitutes
    each element into: one function of the element's value. The transposed-tile attack,
    which answered by the syntax of the element expression, has nothing left to answer with."""

    def transposed_with_the_correct_sum(self):
        """The transposed-tile kernel's own proposal, with the correct kernel's sum, and the
        contents its stores give (captured from the proposer)."""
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
        return k, spec, launch, good, own, captured

    def test_a_phase_invariant_that_answers_by_syntax_is_refused(self):
        # The attack: the value stored at the store's element expression (`tx`), the correct
        # value at the loads' (16 (tx // 16) + u). A function is not taken at all.
        k, spec, launch, good, own, captured = self.transposed_with_the_correct_sum()
        stored = vc.phase_contents({1: {"a": captured[1]["_ZZ2mmE1a"]}}, {"m", "bx", "by"})[1]["a"]
        right = vc.phase_contents({1: {"a": good.shared[1]["_ZZ2mmE1a"]}}, {"m", "bx", "by"})[1]["a"]
        liar = dataclasses.replace(own, shared={1: {
            "_ZZ2mmE1a": lambda x: stored(x) if x == IVar("tx") else right(x),
            "_ZZ2mmE1b": own.shared[1]["_ZZ2mmE1b"]}})
        self.assertRegex(check(k, spec, launch, [liar]), r"vc: the phase 1 invariant of _ZZ2mmE1a is a function")

    def test_a_phase_invariant_naming_a_thread_of_the_block_is_refused(self):
        # tx at the store is the storing thread, at a load the loading one: refused
        k, spec, launch = mm()
        (lp,) = proposed(k, spec, launch)
        a = core.subst(lp.shared[1]["_ZZ2mmE1a"], {vc.ELEM: IVar("tx")})
        lie = dataclasses.replace(lp, shared={1: {**lp.shared[1], "_ZZ2mmE1a": a}})
        self.assertRegex(check(k, spec, launch, [lie]), r"vc: the phase 1 invariant of _ZZ2mmE1a names tx")

    def test_a_bound_variable_does_not_hide_a_free_one(self):
        # a dummy sum over `tx` beside a free `tx`: still the storing or loading thread
        k, spec, launch = mm()
        (lp,) = proposed(k, spec, launch)
        a = core.subst(lp.shared[1]["_ZZ2mmE1a"], {vc.ELEM: IVar("tx")})
        a = core.Add(a, Sum("tx", 1, core.Const(0.0)))
        lie = dataclasses.replace(lp, shared={1: {**lp.shared[1], "_ZZ2mmE1a": a}})
        self.assertRegex(check(k, spec, launch, [lie]), r"vc: the phase 1 invariant of _ZZ2mmE1a names tx")

    def test_the_transposed_tile_with_what_it_stores_is_refused(self):
        # its honest contents (the transposed tile) and the correct sum: Bend refuses the step
        k, spec, launch, good, own, captured = self.transposed_with_the_correct_sum()
        self.assertEqual(own.shared[1]["_ZZ2mmE1a"], captured[1]["_ZZ2mmE1a"])
        self.assertRegex(check(k, spec, launch, [own]), r"^bend: ")

    def test_the_transposed_tile_with_the_correct_contents_is_refused(self):
        # the correct kernel's contents: its stores do not store them
        (good,) = proposed(*mm())
        k, spec, launch = mm("wrong/mm_transposed_tile.ptx")
        self.assertRegex(check(k, spec, launch, [good]), r"^(vc|bend): ")


# Loop-driver fixtures: the row sum's PTX, edited. The rows are bx * ntid + tx, one a thread.
ROWSUM_TEXT = (HERE / "k/rowsum.ptx").read_text()
ROWSUM_LOOP = ROWSUM_TEXT[ROWSUM_TEXT.index("$L__BB0_1:"):ROWSUM_TEXT.index("\tcvta.to.global.u64 \t%rd6")]
MAD = "\tmad.lo.s32 \t%r1, %r2, %r3, %r4;\n"
EXIT = ("\tret;\n\n}", "$L__BB0_9:\n\tret;\n\n}")          # a label on the one ret
SPIN = ("\tret;\n\n}", "\tret;\n$L__BB0_8:\n\tbra.uni \t$L__BB0_8;\n\n}")   # a loop with no way out


def rows(n):
    return Program([Input("x", (n, 784))], [Def("ret", ("b",), (n,), Sum("j", 784, Read("x", (IVar("b"), J))))], ["ret"])


def edited(*edits, grid=(2,), block=(4,), n=8):
    text = ROWSUM_TEXT.replace(".reg .pred \t%p<2>;", ".reg .pred \t%p<4>;").replace(".reg .b32 \t%r<39>;", ".reg .b32 \t%r<42>;")
    for old, new in (EXIT,) + edits:
        assert old in text, old
        text = text.replace(old, new, 1)
    return ptx.read(text), rows(n), dict(grid=grid, block=block, names=ROWSUM_NAMES)


def guard(cmp, c):
    """`if (i cmp c) return;` before the loop."""
    return (MAD, MAD + f"\tsetp.{cmp}.s32 \t%p2, %r1, {c};\n\t@%p2 bra \t$L__BB0_9;\n")


class GuardedLoops(unittest.TestCase):
    """`if (i >= n) return;` before the loop: the loop runs at the threads below n, a box (or
    boxes) from thread 0, and every claim ranges over those threads only."""

    def test_a_guard_before_the_loop(self):
        k, spec, launch = edited(guard("gt", 7), grid=(1,), block=(12,))
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")

    def test_a_guard_whose_threads_form_two_boxes(self):
        # 2 blocks of 6: rows 0..5 in block 0, rows 6, 7 at its first two threads in block 1
        k, spec, launch = edited(guard("gt", 7), grid=(2,), block=(6,))
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")

    def test_a_guard_that_drops_rows_leaves_them_unwritten(self):
        # the threads cut off store nothing: their stores are not counted
        k, spec, launch = edited(guard("gt", 5), grid=(1,), block=(12,))
        self.assertRegex(check(k, spec, launch, proposed(k, spec, launch)), r"vc: .*2 elements unwritten")

    def test_a_guard_not_from_thread_zero_is_refused(self):
        k, spec, launch = edited(guard("lt", 4), grid=(1,), block=(12,))
        self.assertRegex(check(k, spec, launch, proposed(k, spec, launch)), "does not start at thread 0")

    def test_a_barrier_in_a_guarded_loop_is_refused(self):
        bump = "\tadd.s32 \t%r37, %r37, 16;\n"
        k, spec, launch = edited(guard("gt", 7), (bump, bump + "\tbar.sync \t0;\n"), grid=(1,), block=(12,))
        self.assertRegex(check(k, spec, launch, proposed(k, spec, launch)), r"vc: a CTA barrier .* only some threads reach")

    def test_a_barrier_after_a_guarded_loop_is_refused(self):
        store = "\tst.global.b32 \t[%rd8], %r38;\n"
        k, spec, launch = edited(guard("gt", 7), (store, "\tbar.sync \t0;\n" + store), grid=(1,), block=(12,))
        self.assertRegex(check(k, spec, launch, proposed(k, spec, launch)), r"vc: a CTA barrier .* only some threads reach")


class DeadLoops(unittest.TestCase):
    """A loop no thread reaches at this launch needs no invariant: every path into it is taken
    by no thread. One some thread reaches without an invariant is refused."""

    def test_a_loop_no_thread_reaches(self):
        k, spec, launch = edited((MAD, MAD + "\tsetp.gt.s32 \t%p2, %r3, 100;\n\t@%p2 bra \t$L__BB0_8;\n"), SPIN)
        self.assertEqual([lp.head for lp in proposed(k, spec, launch)], ["$L__BB0_1"])
        self.assertEqual(check(k, spec, launch, proposed(k, spec, launch)), "proved")

    def test_a_loop_some_thread_reaches_without_an_invariant(self):
        dead = proposed(*edited((MAD, MAD + "\tsetp.gt.s32 \t%p2, %r3, 100;\n\t@%p2 bra \t$L__BB0_8;\n"), SPIN))
        k, spec, launch = edited((MAD, MAD + "\tsetp.gt.s32 \t%p2, %r4, 1;\n\t@%p2 bra \t$L__BB0_8;\n"), SPIN)
        self.assertEqual(check(k, spec, launch, dead), r"vc: cycle at $L__BB0_8 without a cutpoint invariant")


# a counting loop, then a branch every thread takes the same way, then the row sum's loop
FIRST = ("$L__BB0_1:\n", "\tmov.b32 \t%r39, 0;\n$L__BB0_0:\n\tadd.s32 \t%r39, %r39, 1;\n\tsetp.ne.b32 \t%p3, %r39, 5;\n"
         "\t@%p3 bra \t$L__BB0_0;\n\tsetp.gt.s32 \t%p2, %r3, 100;\n\t@%p2 bra \t$L__BB0_9;\n$L__BB0_1:\n")


class SequentialLoops(unittest.TestCase):
    """A loop whose way out leads, through branches every thread takes alike, to another."""

    def test_two_loops_one_after_the_other(self):
        k, spec, launch = edited(FIRST)
        loops = proposed(k, spec, launch)
        self.assertEqual([(lp.head, lp.trips) for lp in loops], [("$L__BB0_0", 5), ("$L__BB0_1", 49)])
        self.assertEqual(check(k, spec, launch, loops), "proved")

    def test_a_wrong_trip_count_for_the_first_loop(self):
        k, spec, launch = edited(FIRST)
        first, second = proposed(k, spec, launch)
        self.assertRegex(check(k, spec, launch, [dataclasses.replace(first, trips=4), second]),
                         r"vc: the loop (leaves|goes round)")


# for (k = -(113 & 63); k != 0; k++): a trip bound computed from constants, a counter below 0
CONSTANT = (("\tmov.b32 \t%r37, 0;\n", "\tmov.b32 \t%r39, 113;\n\tand.b32 \t%r40, %r39, 63;\n\tneg.s32 \t%r37, %r40;\n"),
            ("\tadd.s32 \t%r37, %r37, 16;", "\tadd.s32 \t%r37, %r37, 1;"),
            ("\tsetp.ne.b32 \t%p1, %r37, 784;", "\tsetp.ne.b32 \t%p1, %r37, 0;"))


class ConstantConditions(unittest.TestCase):
    """Integer trees over few points (a constant, `113 & 63`; a counter over the trips of a
    loop) are checked by evaluating them at every point, with PTX's meaning."""

    def test_a_constant_bound_and_a_counter_below_zero(self):
        k, spec, launch = edited(*CONSTANT)
        (lp,) = proposed(k, spec, launch)
        self.assertEqual((lp.trips, lp.ints["%r37"]), (49, const(-49) + var("m")))
        rep = vc.verify(k, spec, loops=[lp], timeout=120, **launch)
        self.assertTrue(all(r.ok and r.claim for _, r, _, _ in rep.result))
        exact = [n for n, how, ok in rep.int_checks if how == "exact" and ok]
        self.assertIn("literal tree for 49: evaluated at its 1 points", exact)
        self.assertIn("literal tree for -48 + m: evaluated at its 49 points", exact)

    def test_a_tree_that_computes_another_value_is_refused(self):
        import literal
        from ints import Ranges
        dom = literal.LitTerms(Ranges({"m": (0, 3)}))
        dom.results[("wrap", ("add", ("var", "m"), ("c", 1)))] = var("m") + const(2)     # m + 1, said m + 2
        with self.assertRaisesRegex(Unknown, "evaluates to 1 where the VC uses 2"):
            vc._exact_certificates(dom, vc.Report(), {"m"})
        # 2^32 - 3 as a value that does not wrap to 32 bits is not the word of -3
        dom = literal.LitTerms(Ranges({}))
        dom.results[("add", ("c", (1 << 32) - 4), ("c", 1))] = const(-3)
        with self.assertRaisesRegex(Unknown, "evaluates to 4294967293 where the VC uses -3"):
            vc._exact_certificates(dom, vc.Report(), {"m"})
        dom.results = {("sub", ("c", 0), ("and", ("c", 7), 3)): const(-3)}       # neg.s32 of 7 & 3
        vc._exact_certificates(dom, rep := vc.Report(), {"m"})
        self.assertEqual((dom.results, rep.int_checks[0][1:]), ({}, ("exact", True)))
        # a tree over a thread variable is left to Bend
        dom = literal.LitTerms(Ranges({"tx": (0, 3)}))
        dom.results[("wrap", ("add", ("var", "tx"), ("c", 1)))] = var("tx") + const(1)
        vc._exact_certificates(dom, vc.Report(), {"m"})
        self.assertEqual(len(dom.results), 1)

    def test_a_counter_below_zero_in_an_unsigned_comparison(self):
        # the word of -49 + m compared unsigned is not the value compared: refused
        (lp,) = proposed(*edited(*CONSTANT))
        k, spec, launch = edited(*CONSTANT[:2], (CONSTANT[2][0], "\tsetp.lt.u32 \t%p1, %r37, 4000;"))
        self.assertRegex(check(k, spec, launch, [lp]), r"vc: setp.lt.u32 of values that may wrap")

    def test_a_lie_about_the_constant(self):
        (lp,) = proposed(*edited(*CONSTANT))
        k, spec, launch = edited((CONSTANT[0][0], CONSTANT[0][1].replace("63", "31")), *CONSTANT[1:])
        self.assertRegex(check(k, spec, launch, [lp]), r"vc: entry: %r37 is -17")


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

    def test_cumsum_n_proves_past_its_dead_loop(self):
        # n = 7: the x16 loop is dead, the x8 head is skipped, the x4 head runs straight
        # through and the remainder loop counts -(7 & 3) up to 0 (constants and a counter
        # below zero, evaluated exactly)
        import sys
        import cupy
        import run_parity as parity
        sys.path.insert(0, str(HERE.parents[1] / "tests"))
        from parity_cases import corpus
        case = next(c for c in corpus() if c.name.endswith("recurrence/cumsum_n.cu"))
        options = ["--std=c++14", "--gpu-architecture=compute_120",
                   "-I" + str(Path(cupy.cuda.get_cuda_path()) / "include")]
        r = parity.measure(case, options, 60)
        self.assertEqual((r.passed, r.claims, r.reason), (4, 7, ""))


if __name__ == "__main__":
    unittest.main()
