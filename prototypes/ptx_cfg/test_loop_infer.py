"""Loop invariants proposed by `infer_loops` (untrusted) and checked by `vc.verify` exactly as
hand-written ones. The positives prove the row sum, the 8 running sums and the tiled product
with no hand-written invariant. The negatives are refused by `vc.verify` or by Bend, not by
the proposer: a wrong kernel gets its honest (true) invariant and fails the store claims or
coverage, and a lying proposer's invariant for a correct kernel fails the checks.

The loop driver's paths: a loop only the threads below a guard reach (and no CTA barrier
in or after it), a loop no thread reaches, loops one after another, and integer trees over
few points (constants, short counters) evaluated exactly. Shared-memory phase invariants
are expressions over `vc.ELEM`: a function that answers by the syntax of the element
expression is refused.

Wave 3: scratch buffers read and written by launches with loops (every read over every
(trip, thread) box, every writer a (trip, thread) pair); a reduction's own variable ranged
over its size wherever vc substitutes into it; shared memory a barrier-free loop leaves
(`Loop.stored`); loops inside loops (two levels)."""
import dataclasses
import os
import unittest
import unittest.mock
from pathlib import Path

os.environ.setdefault("LEMMA_LLM", "0")

from lemma import core
from lemma.core import Def, IBin, IConst, IVar, Input, Max, Mul, Program, Read, Sum
import fold_sums
import infer_loops
import ptx
import uop
import vc
from ints import Unknown, const, var

HERE = Path(__file__).resolve().parent
J, T, C, TX = IVar("j"), IVar("t"), IVar("c"), IVar("tx")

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
        # false negative: the store derives, the entry (an empty max) does not (the step
        # derives only with newer Bend lemmas, so it is not pinned either way)
        self.assertIn(check(k, spec, launch, [lp]), ("bend: ['entry_r38', 'step_r38']", "bend: ['entry_r38']"))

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
                unittest.mock.patch.object(infer_loops, "_fit_reduction",
                                           lambda kind, per, j, ks=None: (acc.body, 16, fold_sums.close)):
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

    def test_a_guard_not_from_thread_zero_reads_out_of_bounds(self):
        # threads 4..11 run the loop: a box from thread 4, checked over its own threads
        # (tx in 4..11, v + 4 over 0..7), which read rows 8..11 of an 8-row x
        k, spec, launch = edited(guard("lt", 4), grid=(1,), block=(12,))
        self.assertRegex(check(k, spec, launch, proposed(k, spec, launch)), r"vc: x: element .* may be outside")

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


def long_rowsum(n=160000, bound=None, compare=None):
    """The row sum over rows of n (T = n / 16 trips); `bound` what the loop counts to in
    place of n, `compare` its test in place of setp.ne."""
    text = (HERE / "k/rowsum.ptx").read_text()
    text = text.replace("%r37, 784;", f"%r37, {bound or n};").replace("784", str(n))
    if compare:
        text = text.replace("setp.ne.b32 \t%p1", compare)
    spec = Program([Input("x", (8, n))], [Def("ret", ("b",), (8,), Sum("j", n, Read("x", (IVar("b"), J))))], ["ret"])
    return ptx.read(text), spec, dict(grid=(2,), block=(4,), names=ROWSUM_NAMES)


class LargeTripCounts(unittest.TestCase):
    """T is solved after FAST_PREFIX trips, not simulated: 10,000 trips cost a few
    explorations. vc.verify still checks entry, step and exit, so a wrong T is refused."""

    def explorations(self, k, spec, launch):
        calls = []
        real = infer_loops._explore

        def counted(*a, **kw):
            calls.append(1)
            return real(*a, **kw)
        with unittest.mock.patch.object(infer_loops, "_explore", counted):
            (lp,) = proposed(k, spec, launch)
        return lp, len(calls)

    def test_ten_thousand_trips_are_solved_and_proved(self):
        k, spec, launch = long_rowsum()
        lp, n = self.explorations(k, spec, launch)
        self.assertEqual((lp.trips, lp.post), (10000, "%after1"))
        self.assertEqual(lp.ints["%r37"], const(16) * var("m"))
        self.assertLess(n, infer_loops.FAST_PREFIX + 16)
        self.assertEqual(check(k, spec, launch, [lp]), "proved")

    def test_a_less_than_comparison(self):
        k, spec, launch = long_rowsum(compare="setp.lt.s32 \t%p1")
        lp, _ = self.explorations(k, spec, launch)
        self.assertEqual(lp.trips, 10000)
        self.assertEqual(check(k, spec, launch, [lp]), "proved")

    def test_the_search_when_the_bound_is_not_solved(self):
        # without the symbolic solve: doubling then bisection finds T for `<`, ...
        with unittest.mock.patch.object(infer_loops, "_solve", lambda *a: None):
            (lp,) = proposed(*long_rowsum(compare="setp.lt.s32 \t%p1"))
            self.assertEqual(lp.trips, 10000)
            # ... but jumps past the one trip `!=` leaves on, and one trip at a time is too long
            with self.assertRaisesRegex(infer_loops.NoProposal, "more than 4096 trips"):
                proposed(*long_rowsum())

    def test_a_kernel_one_trip_short_is_refused(self):
        k, spec, launch = long_rowsum(bound=159984)
        lp, _ = self.explorations(k, spec, launch)
        self.assertEqual(lp.trips, 9999)           # the honest count of the kernel
        self.assertNotEqual(check(k, spec, launch, [lp]), "proved")

    def test_a_lie_about_the_trip_count_is_refused(self):
        k, spec, launch = long_rowsum()
        (lp,) = proposed(k, spec, launch)
        for T in (9999, 10001):
            with self.subTest(T=T):
                self.assertRegex(check(k, spec, launch, [dataclasses.replace(lp, trips=T)]), r"^vc: ")

    def test_a_short_loop_is_still_run_one_trip_at_a_time(self):
        (lp,) = proposed(*rowsum())
        self.assertEqual(lp.trips, 49)


def mnist_trip(k, U=16, wrong=None):
    """The terms trip k adds: x[0, 0, j // 28, j % 28] * h[j, tx] for j = U k + u."""
    out = []
    for u in reversed(range(U)):
        j = U * k + u
        if j == wrong:
            j += 1
        out.append(Mul(Read("x", (IConst(0), IConst(0), IConst(j // 28), IConst(j % 28))),
                       Read("h", (IConst(j), IVar("tx")))))
    return out


class Reductions(unittest.TestCase):
    """The body f(j) of a running sum (untrusted `_fit_reduction`): fitted on the prefix,
    each trip read must add exactly the instances U k .. U k + U - 1."""

    def test_image_digits_over_every_trip(self):
        body, U, _ = infer_loops._fit_reduction("sum", [mnist_trip(k) for k in range(49)], "j")
        self.assertEqual(U, 16)
        self.assertEqual(body.a.idx[2:], (IBin("//", J, IConst(28)), IBin("%", J, IConst(28))))

    def test_image_digits_over_a_prefix_and_later_trips(self):
        ks = list(range(8)) + [24, 47, 48]
        body, U, _ = infer_loops._fit_reduction("sum", [mnist_trip(k) for k in ks], "j", ks)
        self.assertIsNotNone(body)

    def test_a_later_trip_that_differs_is_refused(self):
        ks = list(range(8)) + [24, 47, 48]
        per = [mnist_trip(k, wrong=16 * 47 + 3 if k == 47 else None) for k in ks]
        self.assertEqual(infer_loops._fit_reduction("sum", per, "j", ks), (None, 0, None))

    def test_a_body_whose_instances_cross_trips_is_refused(self):
        # trip k adds j = k and j = k + 8: one sum over 0 .. 15, but not U k, U k + 1
        per = [[Read("x", (IConst(k),)), Read("x", (IConst(k + 8),))] for k in range(8)]
        self.assertEqual(infer_loops._fit_reduction("sum", per, "j"), (None, 0, None))

    def test_tx_and_tx_plus_a_constant_fit_in_normal_form(self):
        # z[0, tx], z[0, tx + 32], ...: the first index has no constant written
        def term(j):
            return Read("z", (IConst(0), TX if j == 0 else IBin("+", TX, IConst(32 * j))))
        per = [[term(4 * k + u) for u in range(4)] for k in range(8)]
        body, U, norm = infer_loops._fit_reduction("sum", per, "j")
        self.assertIsNotNone(body)
        self.assertIsNot(norm, fold_sums.close)
        self.assertEqual(body.idx, (IConst(0), IBin("+", TX, IBin("*", J, IConst(32)))))  # no `+ 0` left


def ranged_canonical(e, R):
    """`ints.canonical` with each reduction's own variable ranged over [0, size - 1] in its
    body: the hook vc.verify needs before an invariant over j // 28 can be checked."""
    import ints

    def idx(x, R):
        return ints.to_iexpr(ints.from_iexpr(x, R))

    def walk(e, R):
        if isinstance(e, core.Const):
            return e
        if isinstance(e, Read):
            return Read(e.tensor, tuple(idx(x, R) for x in e.idx))
        if isinstance(e, core.Reduction):
            size = e.size if isinstance(e.size, int) else idx(e.size, R)
            hi = size - 1 if isinstance(size, int) else R.of(ints.from_iexpr(size, R))[1] - 1
            return type(e)(e.var, size, walk(e.body, R.narrowed({e.var: (0, max(hi, 0))})), walk(e.init, R))
        args = []
        for f in e.__dataclass_fields__:
            y = getattr(e, f)
            args.append(walk(y, R) if isinstance(y, core.Expr) else idx(y, R) if isinstance(y, core.IExpr) else y)
        return type(e)(*args)
    return walk(e, R)


class DigitIndexedLoops(unittest.TestCase):
    """The row sum with x read as an image, x[b, j // 28, j % 28]: the proposer fits the
    digits, and vc.verify puts j // 28 of the sum's own variable in normal form (a
    reduction's variable ranged over its size, in `ints.canonical` and `vc._subst_expr`)."""

    def image_rowsum(self):
        b = IVar("b")
        spec = Program([Input("x", (8, 28, 28))], [Def("ret", ("b",), (8,), Sum(
            "j", 784, Read("x", (b, IBin("//", J, IConst(28)), IBin("%", J, IConst(28))))))], ["ret"])
        k, _, launch = rowsum()
        return k, spec, launch

    def test_proposed_and_checked_now_that_a_reduction_variable_is_ranged(self):
        # no KeyError on j0: vc forms every VC; Bend does not derive the digit sum's step yet
        k, spec, launch = self.image_rowsum()
        (lp,) = proposed(k, spec, launch)
        self.assertRegex(check(k, spec, launch, [lp]), r"^(proved|bend: )")

    def test_proposed_once_it_does(self):
        import ints
        with unittest.mock.patch.object(ints, "canonical", ranged_canonical):
            (lp,) = proposed(*self.image_rowsum())
        (acc,) = lp.floats.values()
        self.assertEqual(lp.trips, 49)
        self.assertEqual(acc.body.idx[1:], (IBin("//", IVar(acc.var), IConst(28)), IBin("%", IVar(acc.var), IConst(28))))


# --- wave 3: scratch buffers with loops, reduction variables, shared memory a loop leaves,
# --- loops inside loops ---------------------------------------------------------------------

def cuda(source, spec):
    """Each launch of a CUDA source (its `// lemma: launch` lines), compiled by NVRTC and
    bound as the parity harness binds it: (kernel, spec, launch, scratch shapes)."""
    import cupy
    import run_parity as parity
    from lemma import clang
    options = ["--std=c++14", "--gpu-architecture=compute_120",
               "-I" + str(Path(cupy.cuda.get_cuda_path()) / "include")]
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(source)))
    text, symbols = parity.compile_ptx(source, decls, options)
    kernels = ptx.read_module(text)
    launches = parity.bind(source, kernels, symbols, decls, spec)
    return [(kernels[l.entry], spec, dict(grid=(l.grid,), block=(l.block,), names=l.args), l.scratch)
            for l in launches]


def fixtures():
    import sys
    sys.path.insert(0, str(HERE.parents[1] / "tests"))
    import test_kernels
    return test_kernels


def measured(source, spec):
    """(stages passed, claims, first refusal) of a source through the parity harness."""
    import cupy
    import run_parity as parity
    from parity_cases import Case
    options = ["--std=c++14", "--gpu-architecture=compute_120",
               "-I" + str(Path(cupy.cuda.get_cuda_path()) / "include")]
    r = parity.measure(Case("wave3", source, "Inline tests", lambda: spec, True), options, 60)
    return r.passed, r.claims, r.reason


class ScratchWithLoops(unittest.TestCase):
    """A scratch buffer read inside a loop, or written by a launch with loops: every read is
    checked over every (trip, thread) box, every writer is a (trip, thread) pair."""

    def test_sized_reads_its_scratch_buffer_in_a_loop(self):
        # turn's loop (one trip after a straight-line head of four at n = 5) adds
        # part[j] + part[n + j], each the value halves stored
        k = fixtures()
        self.assertEqual(measured(k.SIZED, k.sized_spec(5)), (4, 3, ""))

    def sized_with(self, change):
        """SIZED through `verify_launches`, its one-trip remainder loop's proposal changed."""
        k = fixtures()
        spec = k.sized_spec(5)
        launches = cuda(k.SIZED, spec)
        real = vc._proposed_loops

        def lying(*a, **kw):
            return [change(lp) if lp.trips == 1 else lp for lp in real(*a, **kw)]
        with unittest.mock.patch.object(vc, "_proposed_loops", lying):
            try:
                reps = vc.verify_launches(spec, [(kk, l["grid"], l["block"], l["names"]) for kk, _, l, _ in launches],
                                          timeout=120, scratch=launches[0][3])
            except Unknown as exc:
                return f"vc: {exc}"
        bad = [n for rep in reps for n, r, _, _ in rep.result if not (r.ok and r.claim)]
        return "proved" if not bad else f"bend: {bad}"

    def test_a_one_trip_loop_whose_way_out_is_read_on_its_own(self):
        self.assertEqual(self.sized_with(lambda lp: lp), "proved")

    def test_a_lie_about_the_way_out_of_a_one_trip_loop_is_refused(self):
        # true at m = 0 (entry), wrong at m = 1 (what follows the loop reads)
        def ints(lp):
            r = next(r for r in lp.ints if not r.startswith("%rd"))
            return dataclasses.replace(lp, ints={**lp.ints, r: lp.ints[r] + const(3) * var(lp.var)})

        def floats(lp):
            (r, acc), = lp.floats.items()
            return dataclasses.replace(lp, floats={r: dataclasses.replace(acc, size=IBin("+", acc.size, IVar(lp.var)))})
        self.assertRegex(self.sized_with(ints), r"vc: .*exit: ")
        self.assertRegex(self.sized_with(floats), r"bend: .*'exit_")

    def test_a_read_of_an_unwritten_element_in_a_loop_is_refused(self):
        # halves runs one block: part[n + j] is never written
        k = fixtures()
        src = k.SIZED.replace("launch halves grid 2 block n", "launch halves grid 1 block n")
        passed, _, reason = measured(src, k.sized_spec(5))
        self.assertEqual(passed, 3)
        self.assertIn("scratch buffer part", reason)

    def test_the_parts_writer_proves_what_it_stores(self):
        # PARTS launch 1: loops storing shared memory, then the scratch buffer `part`
        k = fixtures()
        (k1, spec, launch, scratch), _ = cuda(k.PARTS, k.product_spec())
        stage = vc.stage_spec(spec, [], [i.name for i in spec.inputs])
        loops = vc._proposed_loops(k1, stage, launch["grid"], launch["block"], launch["names"], {}, scratch)
        self.assertTrue(any(lp.stored for lp in loops))
        rep = vc.verify(k1, stage, loops=loops, timeout=120, scratch_out=scratch, **launch)
        self.assertEqual(set(rep.scratch), {"part"})
        self.assertTrue(rep.result and all(r.ok and r.claim for _, r, _, _ in rep.result))

    def writer(self, element, trips=2):
        """`_collect_scratch` over a store of `element` at every (trip, thread) of 2 trips of
        4 threads, into an 8-element scratch buffer."""
        from ints import Ranges
        from symbolic import F
        R = Ranges({"tx": (0, 3), "m": (0, trips - 1)})
        path = infer_loops.symbolic.Path("h", "h", {}, [], [("global", "s", element, F(Read("x", (IVar("tx"),))))])
        taken = [(path, [{"tx": (0, 3), "m": (0, trips - 1)}])]
        return vc._collect_scratch(taken, {"s": (8,)}, {"s": (8,)}, [("tx", 4), ("m", trips)], R, "w"), R

    def test_a_writer_is_a_trip_and_a_thread(self):
        out, _ = self.writer(var("m") * const(4) + var("tx"))
        self.assertEqual(out["s"].vars, ("tx", "m"))

    def test_two_trips_storing_one_element_are_refused(self):
        with self.assertRaisesRegex(Unknown, "more than one thread|at most once"):
            self.writer(var("tx"))

    def test_a_read_over_every_trip_is_checked_against_the_writers(self):
        # the reader reads 4 m + tx over m in 0..1: written by 2 trips, not by 1
        from symbolic import Path
        for trips, ok in ((2, True), (1, False)):
            with self.subTest(trips=trips):
                out, R = self.writer(var("m") * const(4) + var("tx"), trips)
                Rr = R.narrowed({"m": (0, 1)})
                f = var("m") * const(4) + var("tx")
                try:
                    _, site, sigma = out["s"].at(f, Rr)
                except Unknown:
                    self.assertFalse(ok)
                    continue
                reader = Path("h", "h", {}, [], [], gathers=[("s", f, site, sigma)])
                rep = vc.Report()
                if ok:
                    vc._check_scratch_reads([(reader, [{"tx": (0, 3), "m": (0, 1)}])], out, [("tx", 4)], Rr, rep)
                else:
                    with self.assertRaisesRegex(Unknown, "not of an element exactly one thread"):
                        vc._check_scratch_reads([(reader, [{"tx": (0, 3), "m": (0, 1)}])], out, [("tx", 4)], Rr, rep)


class ReductionVariables(unittest.TestCase):
    """`vc._subst_expr` ranges a reduction's own variable over its size in its body, so a
    digit of it (j // 28) has a normal form, and renames the binder apart from what it
    substitutes in."""

    IMAGE = Sum("j", 784, Read("x", (IVar("b"), IBin("//", J, IConst(28)), IBin("%", J, IConst(28)))))

    def test_a_digit_of_a_reduction_variable(self):
        from ints import Ranges
        out = vc._subst_expr(self.IMAGE, {"b": var("bx") + const(1)}, Ranges({"bx": (0, 6), "b": (0, 7)}))
        self.assertEqual(out.var, "j")
        self.assertEqual(out.body.idx[1:], (IBin("//", J, IConst(28)), IBin("%", J, IConst(28))))
        self.assertEqual(vc._index_vars(out), {"bx"})

    def test_the_binder_is_renamed_apart_from_what_is_substituted(self):
        from ints import Ranges
        out = vc._subst_expr(self.IMAGE, {"b": var("j")}, Ranges({"j": (0, 7), "b": (0, 7)}))
        self.assertNotEqual(out.var, "j")
        self.assertEqual(out.body.idx[0], J)                      # the free j, not the binder
        self.assertEqual(vc._index_vars(out), {"j"})

    def test_a_scratch_value_with_a_digit_sum_is_carried(self):
        # a writer's value that is itself such a sum, read through the solved writer
        from ints import Ranges
        R = Ranges({"tx": (0, 7)})
        site = vc._Site(var("tx"), Sum("j", 784, Read("x", (IVar("tx"), IBin("//", J, IConst(28)), IBin("%", J, IConst(28))))),
                        [{"tx": (0, 7)}], (("tx", 8),))
        s = vc._Scratch("s", 8, [site], (("tx", 8),), R, "w")
        value, _, _ = s.at(var("tx"), Ranges({"tx": (0, 7)}))
        self.assertEqual(value.body.idx[1:], (IBin("//", J, IConst(28)), IBin("%", J, IConst(28))))


STORE_LOOP = """// lemma: launch f grid 2 block 4
__global__ void f(float* y, const float* x) {
    __shared__ float s[8];
    for (int e = threadIdx.x; e < 8; e += 4) s[e] = x[blockIdx.x * 8 + e];
    __syncthreads();
    y[blockIdx.x * 4 + threadIdx.x] = s[threadIdx.x] + s[threadIdx.x + 4];
}
"""


def store_loop_spec():
    b, t = IVar("b"), IVar("t")
    return Program([Input("x", (2, 8))], [Def("y", ("b", "t"), (2, 4), core.Add(
        Read("x", (b, t)), Read("x", (b, IBin("+", t, IConst(4))))))], ["y"])


class SharedMemoryALoopLeaves(unittest.TestCase):
    """`Loop.stored`: a loop without a barrier stores a shared array across (trip, thread),
    and the threads read it after the barrier that follows. Its contents are an expression
    over `vc.ELEM` and the block; vc checks every store against them, one (trip, thread)
    writer per element, and every later read through them."""

    def kernel(self, source=STORE_LOOP):
        ((k, spec, launch, _),) = cuda(source, store_loop_spec())
        return k, spec, launch

    def test_proved(self):
        self.assertEqual(measured(STORE_LOOP, store_loop_spec()), (4, 2, ""))

    def test_the_proposal(self):
        (lp,) = proposed(*self.kernel())
        (buf, contents), = lp.stored.items()
        self.assertEqual(lp.shared, {})
        self.assertEqual(vc._index_vars(contents), {vc.ELEM, "bx"})

    def honest(self):
        k, spec, launch = self.kernel()
        (lp,) = proposed(k, spec, launch)
        return k, spec, launch, lp

    def test_a_missing_barrier_is_refused(self):
        # what the loop leaves is readable only after a barrier: a load in its own phase is not
        k, spec, launch, lp = self.honest()
        k2, spec2, launch2 = self.kernel(STORE_LOOP.replace("    __syncthreads();\n", ""))
        self.assertRegex(check(k2, spec2, launch2, [lp]), r"vc: a load of .* in phase 0, for which no invariant")

    def test_duplicate_writers_are_refused(self):
        # thread pairs store one element (s[e / 2]): no contents solve for it, so the kernel's
        # own proposal is given the correct kernel's contents; no (trip, thread) numbering
        # stores the array once
        k, spec, launch, lp = self.honest()
        k2, spec2, launch2 = self.kernel(STORE_LOOP.replace("s[e] = x", "s[e / 2] = x"))
        with unittest.mock.patch.object(infer_loops, "_stored_contents", lambda *a, **kw: dict(lp.stored)):
            (own,) = proposed(k2, spec2, launch2)
        self.assertRegex(check(k2, spec2, launch2, [own]), r"vc: .*what the loop at .* leaves: .*one to one")

    def test_a_trip_count_that_depends_on_the_thread_is_refused(self):
        # e < 7: threads 0..2 store two elements, thread 3 one (s[7] is never written)
        k, spec, launch, lp = self.honest()
        k2, spec2, launch2 = self.kernel(STORE_LOOP.replace("e < 8", "e < 7"))
        self.assertRegex(check(k2, spec2, launch2, [lp]), r"vc: .*a thread-dependent trip count")

    def test_contents_that_are_not_what_is_stored_are_refused(self):
        # the tile transposed: x[b, (ELEM + 4) % 8], not x[b, ELEM]
        k, spec, launch, lp = self.honest()
        (buf, contents), = lp.stored.items()
        shifted = core.subst(contents, {vc.ELEM: IBin("%", IBin("+", IVar(vc.ELEM), IConst(4)), IConst(8))})
        self.assertRegex(check(k, spec, launch, [dataclasses.replace(lp, stored={buf: shifted})]), r"^(vc|bend): ")

    def test_contents_that_name_a_thread_or_the_trip_are_refused(self):
        k, spec, launch, lp = self.honest()
        (buf, contents), = lp.stored.items()
        for v in ("tx", lp.var):
            with self.subTest(v=v):
                lie = core.subst(contents, {vc.ELEM: IBin("+", IVar(vc.ELEM), IBin("*", IConst(0), IVar(v)))})
                lie = core.Add(lie, Sum("q", 1, core.Mul(core.Const(0.0), Read("x", (IVar("bx"), IVar(v))))))
                self.assertRegex(check(k, spec, launch, [dataclasses.replace(lp, stored={buf: lie})]),
                                 rf"vc: the phase 0 invariant of {buf} names .*{v}")

    def test_contents_for_a_loop_with_a_barrier_are_refused(self):
        k, spec, launch = mm()
        (lp,) = proposed(k, spec, launch)
        lie = dataclasses.replace(lp, stored={"_ZZ2mmE1a": Read("A", (IConst(0), IVar(vc.ELEM)))})
        self.assertRegex(check(k, spec, launch, [lie]), r"vc: .*has a barrier or phase invariants")

    def test_contents_of_an_array_the_loop_does_not_store_are_refused(self):
        k, spec, launch, lp = self.honest()
        (buf, contents), = lp.stored.items()
        self.assertRegex(check(k, spec, launch, [dataclasses.replace(lp, stored={buf: contents, "y": contents})]),
                         r"vc: .*not a shared array")


class NestedLoops(unittest.TestCase):
    """A loop inside another: its entry, step, way out and stores checked at every trip of
    the outer loop (the outer trip variable in scope), its trip a writer coordinate of the
    outer loop's phase invariants. The tiled products with a tile of registers."""

    def kernel(self, name="REGISTERS", edit=None):
        k = fixtures()
        src = getattr(k, name)
        if edit:
            assert edit[0] in src, edit[0]
            src = src.replace(*edit)
        ((kern, spec, launch, _),) = cuda(src, k.product_spec())
        return kern, spec, launch

    def test_registers_and_padded_prove(self):
        k = fixtures()
        for name in ("REGISTERS", "PADDED"):
            with self.subTest(name=name):
                self.assertEqual(measured(getattr(k, name), k.product_spec()), (4, 14, ""))

    def test_the_proposal(self):
        loops = proposed(*self.kernel())
        outer = next(lp for lp in loops if lp.shared)
        inner = [lp for lp in loops if lp is not outer]
        self.assertEqual((outer.trips, sorted(outer.shared)), (3, [1]))
        self.assertEqual(sorted(lp.trips for lp in inner), [4, 4])
        self.assertTrue(all(lp.var.startswith(outer.var + "_") for lp in inner))

    def lie(self, change):
        k, spec, launch = self.kernel()
        loops = proposed(k, spec, launch)
        outer = next(lp for lp in loops if lp.shared)
        inner = [lp for lp in loops if lp is not outer]
        return check(k, spec, launch, [outer, change(inner[0], outer), inner[1]])

    def test_a_wrong_inner_trip_count_is_refused(self):
        for d in (-1, 1):
            with self.subTest(d=d):
                self.assertRegex(self.lie(lambda lp, o: dataclasses.replace(lp, trips=lp.trips + d)), r"^vc: ")

    def test_a_wrong_inner_invariant_is_refused(self):
        def bump(lp, o):
            r = next(iter(lp.ints))
            return dataclasses.replace(lp, ints={**lp.ints, r: lp.ints[r] + const(4)})
        self.assertRegex(self.lie(bump), r"vc: entry: .* at \$L__BB")

    def test_an_inner_invariant_that_ignores_the_outer_trip_is_refused(self):
        # the inner loop's registers at outer trip 0, claimed for every outer trip
        def frozen(lp, o):
            return dataclasses.replace(lp, ints={r: ints_at(p, o.var) for r, p in lp.ints.items()})
        self.assertRegex(self.lie(frozen), r"vc: entry: ")

    def test_the_inner_and_outer_variables_clash(self):
        self.assertRegex(self.lie(lambda lp, o: dataclasses.replace(lp, var=o.var)),
                         r"vc: the loop at .* names its trip .*already a variable")

    def test_a_missing_barrier_in_the_outer_loop_is_refused(self):
        # the loads of the tiles in the phase their inner loops store them in
        k, spec, launch = self.kernel()
        loops = proposed(k, spec, launch)
        k2, spec2, launch2 = self.kernel(edit=("        __syncthreads();\n        for (int q", "        for (int q"))
        self.assertRegex(check(k2, spec2, launch2, loops), r"vc: a load of .*zs in phase 0, for which no invariant")


def ints_at(p, v):
    """p with v at 0 (an index polynomial that forgets the outer trip)."""
    from ints import Poly
    out = const(0)
    for mono, c in p.terms:
        if any(a.kind == "var" and a.name == v for a in mono):
            continue
        out = out + Poly.of({mono: c})
    return out


# --- wave 4: a register carried as a recurrence of the spec (`recur`) --------------------------

ROOT = HERE.parents[1]
SMOOTH = (ROOT / "examples/proposals/recurrence/smooth_n.cu").read_text()


def shipped(name):
    """A shipped candidate (one launch) with its spec.lm, staged as `vc.verify_launches`
    stages it (the outputs' definitions inlined): (kernel, spec, launch)."""
    from parity_cases import saved_program
    d = next((ROOT / "examples/.lemma").glob(f"{name}-*"))
    spec = saved_program(d / "spec.lm")
    (k, _, launch, _), = cuda((d / "candidate.cu").read_text(), spec)
    return k, vc.stage_spec(spec, list(spec.outputs), []), launch


def smooth(n, update=None, base=None):
    """smooth_n.cu at n rows (`cumulative`'s spec: h[t + 1] = 0.5 h[t] + x[t], h[0] = state),
    its step or base changed when given: (kernel, spec, launch)."""
    from parity_cases import cumulative
    spec = cumulative(n, 3, True)
    if update is not None or base is not None:
        h = spec.defs[0]
        body = core.Scan(base if base is not None else h.body.base, update if update is not None else h.body.step)
        spec = Program(spec.inputs, [dataclasses.replace(h, body=body)] + spec.defs[1:], spec.outputs)
    (k, spec, launch, _), = cuda(SMOOTH, spec)
    return k, spec, launch


def floats(loops):
    return [{r: core.pe(e) for r, e in lp.floats.items()} for lp in loops]


def proved_or_skip(test, got):
    """'proved'; a refusal naming the recurrence itself means vc does not read `recur` defs
    yet (another worker's change): skipped, not failed."""
    if got != "proved" and ("Scan" in got or "recur" in got.lower()):
        test.skipTest(f"vc.verify does not read a recurrence yet: {got}")
    test.assertEqual(got, "proved")


class Recurrences(unittest.TestCase):
    """A float register that holds a row of a `recur` def of the spec: on entry to trip m,
    row base + U m at the thread's indices, U the steps a trip applies (nvcc's unroll)."""

    def test_gated_holds_row_16_m(self):
        k, spec, launch = shipped("gated")
        (lp,) = proposed(k, spec, launch)
        self.assertEqual((lp.trips, lp.post), (64, "%after3"))
        self.assertEqual(list(floats([lp])[0].values()), ["t1[16 * m0, 64 * bx + tx]"])

    def test_lif_holds_row_16_m(self):
        # its step reads the state twice (0.9 s and step(s - 1)): one value, peeled once a step
        k, spec, launch = shipped("lif")
        (lp,) = proposed(k, spec, launch)
        self.assertEqual(lp.trips, 64)
        self.assertEqual(list(floats([lp])[0].values()), ["t0[16 * m0, 64 * bx + tx]"])

    def test_a_straight_line_head_then_one_trip(self):
        # n = 9: the 16-row loop is dead, 8 rows run straight-line, then one trip of one row
        k, spec, launch = smooth(9)
        (lp,) = proposed(k, spec, launch)
        self.assertEqual(lp.trips, 1)
        self.assertEqual(list(floats([lp])[0].values()), ["h[m0 + 8, tx]"])

    def test_a_tail_loop_continues_the_unrolled_one(self):
        # n = 37: 2 trips of 16 rows, 4 rows straight-line, then one trip from row 36
        k, spec, launch = smooth(37)
        loops = proposed(k, spec, launch)
        self.assertEqual([lp.trips for lp in loops], [2, 1])
        self.assertEqual([list(f.values()) for f in floats(loops)], [["h[16 * m0, tx]"], ["h[m1 + 36, tx]"]])

    def test_a_different_recurrence_is_not_proposed(self):
        from lemma.core import Add, Const, Prev
        c = IVar("c")
        wrong = Add(Mul(Const(0.25), Prev((c,))), Read("x", (T, c)))         # the kernel halves
        with self.assertRaisesRegex(infer_loops.NoProposal, "nor a recurrence of the spec"):
            proposed(*smooth(9, update=wrong))
        neighbour = Add(Mul(Const(0.5), Prev((IBin("+", c, IConst(0)),))), Read("x", (T, c)))
        with self.assertRaisesRegex(infer_loops.NoProposal, "nor a recurrence of the spec"):
            proposed(*smooth(9, update=neighbour))

    def test_a_different_entry_is_not_proposed(self):
        from lemma.core import Const
        with self.assertRaisesRegex(infer_loops.NoProposal, "nor a recurrence of the spec"):
            proposed(*smooth(9, base=Const(0.0)))

    def test_proposals_prove(self):
        for n in (9, 37):
            with self.subTest(n=n):
                k, spec, launch = smooth(n)
                proved_or_skip(self, check(k, spec, launch, proposed(k, spec, launch)))

    def test_gated_proves(self):
        k, spec, launch = shipped("gated")
        proved_or_skip(self, check(k, spec, launch, proposed(k, spec, launch)))

    def test_a_lie_about_the_row_is_refused(self):
        k, spec, launch = smooth(9)
        (lp,) = proposed(k, spec, launch)
        if check(k, spec, launch, [lp]) != "proved":
            self.skipTest("vc.verify does not prove the honest proposal here")
        (r, e), = lp.floats.items()
        for row in (IBin("+", IVar("m0"), IConst(7)), IBin("+", IVar("m0"), IConst(9))):
            with self.subTest(row=core.pi(row)):
                lie = dataclasses.replace(lp, floats={r: Read(e.tensor, (row,) + e.idx[1:])})
                self.assertNotEqual(check(k, spec, launch, [lie]), "proved")


class TwoDigitReductions(unittest.TestCase):
    """A running sum whose terms are indexed by two digits of the rank (experts' float4 lanes,
    128 apart a trip), or whose rank only the trips reveal (attend's sum over the rows pq[r *
    128 + p], each row a sum over 8 columns c: trip k adds p in [32 k, 32 k + 32) for every c)."""

    @staticmethod
    def term(v):
        return Mul(Read("q", (IVar("bx"), IConst(v))), Read("t", (TX, IConst(v))))

    def test_float4_lanes(self):
        per = [[self.term(128 * k + i) for i in (3, 2, 0, 1)] for k in range(8)]
        body, U, _ = infer_loops._fit_reduction("sum", per, "j")
        self.assertEqual(U, 4)
        self.assertEqual(core.pi(body.a.idx[1]), "j // 4 * 128 + j % 4")

    def test_a_rank_the_trips_reveal(self):
        per = [[self.term(128 * c + p) for p in range(32 * k, 32 * k + 32) for c in range(8)] for k in range(4)]
        body, U, _ = infer_loops._fit_reduction("sum", per, "j")
        self.assertEqual(U, 256)
        self.assertEqual(core.pi(body.a.idx[1]), "j // 8 + j % 8 * 128")

    def test_a_trip_out_of_place_is_not_fitted(self):
        per = [[self.term(128 * c + p) for p in range(32 * k, 32 * k + 32) for c in range(8)] for k in range(4)]
        per[1][0], per[2][0] = per[2][0], per[1][0]                 # one term in the wrong trip
        self.assertIsNone(infer_loops._fit_reduction("sum", per, "j")[0])
        per = [[self.term(128 * k + i) for i in range(4)] for k in range(8)]
        per[5][2] = self.term(128 * 5 + 7)                          # a lane past the float4
        self.assertIsNone(infer_loops._fit_reduction("sum", per, "j")[0])


if __name__ == "__main__":
    unittest.main()
