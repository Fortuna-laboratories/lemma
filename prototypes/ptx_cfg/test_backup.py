"""Scacchi's backup kernel: reading, lowering and the first proved slices.

Unit contracts for the new pieces (d|p destinations, the `_` sink, warp collectives,
popc, float-to-integer conversion, f64 comparisons, byte loads, float predicates and
selections over the reals, short diamonds), then Bend: the float-comparison kernels of
k/select.cu and the stage-2 fragment of backup_kernel<9>, with PTX and spec mutations.
"""
import os
import unittest

os.environ["LEMMA_LLM"] = "0"

from lemma.core import Add, Const, Fn, IConst, IVar, Max, Mul, Neg, Read, Select

import backup_cases as bc
import fragment
import ints
import ptx
import run_backup as rb
import sem
import symbolic
import vc
from bounded import Words
from lower_ptx import lower
from symbolic import F, FP, I, P
from uop import Bits, Op, Refused, UOp

BACKUP = rb.read(bc.BACKUP_PTX)
SELECT = rb.read(rb.SELECT_PTX)
x, y = Read("x", ()), Read("y", ())


def decode(text):
    return lower(ptx.read_instruction(text))


def k9_text(old, new):
    """The module with one exact replacement inside backup_kernel<9>'s entry."""
    start = BACKUP.index(".entry", BACKUP.index(bc.K9) - 200)
    end = BACKUP.index("\n}\n", start)
    body = BACKUP[start:end]
    if body.count(old) != 1:
        raise AssertionError(f"{old!r} occurs {body.count(old)} times in backup_kernel<9>")
    return BACKUP[:start] + body.replace(old, new) + BACKUP[end:]


def select_text(old, new):
    if SELECT.count(old) != 1:
        raise AssertionError(f"{old!r} occurs {SELECT.count(old)} times in k/select.ptx")
    return SELECT.replace(old, new)


class ReaderTest(unittest.TestCase):
    def test_pair_destination_and_sink(self):
        ins = ptx.read_instruction("shfl.sync.bfly.b32 %r1020|%p85, %r1018, 16, 31, -1")
        self.assertEqual(ins.args[0], ptx.Pair("%r1020", "%p85"))
        self.assertEqual(ptx.read_instruction("mov.b64 {%r105, _}, %rd12").args[0], ptx.Vector(("%r105", "_")))
        for bad in ("add.s32 %r1, %r2|%p1, 3",               # a pair is a destination only
                    "mov.b64 %rd1, {%r1, _}",                # the sink is never a source
                    "st.shared.v2.b32 [%r1], {%r2, _}",
                    "ld.shared.v2.b32 {%r1, _}, [%r2]"):     # only mov's destination may sink
            with self.subTest(bad=bad), self.assertRaises(ptx.Unreadable):
                ptx.read_instruction(bad)

    def test_the_backup_module_reads(self):
        kernels = ptx.read_module(BACKUP)
        self.assertEqual(len(kernels), 3)
        k = bc.entry(kernels)
        self.assertEqual(k.maxntid, (256,))
        self.assertEqual(sorted(v for v, _ in k.aggregates.values()), [24, 80])     # Dims, Offsets
        self.assertEqual(list(k.extern_shared.values()), [16])


class LoweringTest(unittest.TestCase):
    def test_every_instruction_of_every_entry_lowers(self):
        for name, k in ptx.read_module(BACKUP).items():
            for b in k.blocks.values():
                for ins in b.instrs:
                    if ins.op[0] not in ("bra", "ret"):
                        lower(ins)                       # raises Refused on any unknown spelling

    def test_new_forms(self):
        s = decode("shfl.sync.down.b32 %r1|%p1, %r2, 4, 31, -1")
        self.assertEqual((s.dst, s.value), (ptx.Pair("%r1", "%p1"), UOp(Op.SHFL, "b32", ("%r2", 4, 31, -1), ("down",))))
        self.assertEqual(decode("shfl.sync.idx.b32 %r1, %r2, 0, 31, -1").value.arg, ("idx",))
        self.assertEqual(decode("vote.sync.ballot.b32 %r1, %p2, -1").value, UOp(Op.VOTE, "b32", ("%p2", -1), ("ballot",)))
        self.assertEqual(decode("vote.sync.any.pred %p1, %p2, -1").value.dtype, "pred")
        warp = decode("bar.warp.sync -1").value
        self.assertEqual(warp.op, Op.WARP_SYNC)              # never the CTA barrier (Op.BARRIER)
        self.assertEqual(decode("popc.b32 %r1, %r2").value, UOp(Op.POPC, "b32", ("%r2",)))
        self.assertEqual(decode("cvt.rzi.s32.f32 %r1, %r2").value, UOp(Op.CAST, "s32", ("%r2",), ("f32", "rzi")))
        self.assertEqual(decode("setp.leu.f64 %p1, %rd1, %rd2").value, UOp(Op.CMP, "pred", ("%rd1", "%rd2"), ("f64", "leu")))
        self.assertEqual(decode("ld.global.nc.b8 %rs1, [%rd1]").value.dtype, "b8")
        for bad in ("shfl.sync.bfly.b64 %rd1, %rd2, 1, 31, -1", "shfl.sync.xor.b32 %r1, %r2, 1, 31, -1",
                    "shfl.bfly.b32 %r1, %r2, 1, 31", "popc.b64 %r1, %rd2", "setp.lt.ftz.f64 %p1, %rd1, %rd2",
                    "setp.lt.f16 %p1, %rs1, %rs2", "cvt.rzi.ftz.s32.f64 %r1, %rd2", "cvt.rzi.f16.f32 %rs1, %r2",
                    "cvt.rni.f32.s32 %r1, %r2", "mov.b8 %rs1, %rs2", "selp.b8 %rs1, %rs2, %rs3, %p1",
                    "vote.sync.ballot.pred %p1, %p2, -1"):
            with self.subTest(bad=bad), self.assertRaises(Refused):
                decode(bad)


class SingleLaneDomainsTest(unittest.TestCase):
    def test_collectives_need_a_warp(self):
        for text in ("shfl.sync.bfly.b32 %r1|%p1, %r2, 16, 31, -1", "vote.sync.ballot.b32 %r1, %p2, -1",
                     "bar.warp.sync -1"):
            for dom in (Bits(), Words(), symbolic.Terms(ints.Ranges({}))):
                with self.subTest(text=text, dom=type(dom).__name__), self.assertRaisesRegex(Refused, "warp rendezvous"):
                    sem.execute(decode(text), {"%r2": 1, "%p2": 1}, dom, None)

    def test_concrete_popc_and_float_to_integer(self):
        regs = {"%r2": 0xF0F0_0001}
        sem.execute(decode("popc.b32 %r1, %r2"), regs, Bits(), None)
        self.assertEqual(regs["%r1"], 9)
        for value, want in ((2.75, 2), (-2.75, 0xFFFFFFFE), (float("nan"), 0), (3e9, 0x7FFFFFFF), (-3e9, 0x80000000)):
            regs = {"%r2": Bits.bits(value)}
            sem.execute(decode("cvt.rzi.s32.f32 %r1, %r2"), regs, Bits(), None)
            self.assertEqual(regs["%r1"], want, value)
        regs = {"%r2": Bits.bits(2.5)}
        sem.execute(decode("cvt.rni.u32.f32 %r1, %r2"), regs, Bits(), None)
        self.assertEqual(regs["%r1"], 2)                     # to nearest, ties to even

    def test_the_word_domain_refuses_what_it_has_no_law_for(self):
        for text, regs in (("popc.b32 %r1, %r2", {"%r2": 3}),
                           ("cvt.rzi.s32.f32 %r1, %r2", {"%r2": Bits.bits(2.5)}),
                           ("setp.lt.f64 %p1, %rd1, %rd2", {"%rd1": 0, "%rd2": 0}),
                           ("selp.b32 %r1, %r2, %r3, %p1", {"%r2": 1, "%r3": 2, "%p1": Words().term("byte-zero", "obs", 0)})):
            with self.subTest(text=text), self.assertRaises(Refused):
                sem.execute(decode(text), regs, Words(), None)

    def test_byte_loads_are_refused_by_memories_without_bytes(self):
        k = ptx.read(SELECT, "fire")
        R = ints.Ranges({"@x": (1 << 32, 1 << 44)})
        mem = symbolic._Mem(k, {}, {}, {"x": (8,)}, R, symbolic.Terms(R))
        with self.assertRaises(Refused):
            sem.execute(decode("ld.global.nc.b8 %rs1, [%rd1]"), {"%rd1": I(ints.var("@x"), 64)}, mem.dom, mem)


class WarpSemanticsTest(unittest.TestCase):
    def test_shfl_modes(self):
        a = list(range(100, 132))
        self.assertEqual(sem.shfl_sync("bfly", a, 16, 31)[3], (119, 1))
        self.assertEqual(sem.shfl_sync("down", a, 4, 31)[30], (130, 0))     # out of range: own value, p = 0
        self.assertEqual(sem.shfl_sync("down", a, 4, 31)[2], (106, 1))
        self.assertEqual(sem.shfl_sync("up", a, 1, 0)[0], (100, 0))
        self.assertEqual(sem.shfl_sync("up", a, 1, 0)[5], (104, 1))
        self.assertEqual({d for d, _ in sem.shfl_sync("idx", a, 0, 31)}, {100})
        # width 8 (c = (32 - 8) << 8 | 31): each segment of 8 lanes reads its own lane 2
        seg = sem.shfl_sync("idx", a, 2, (24 << 8) | 31)
        self.assertEqual([d for d, _ in seg[::8]], [102, 110, 118, 126])

    def test_warp_sum_tree(self):
        # backup_lane.cuh's warp_sum: five butterfly steps leave the total in every lane
        v = list(range(32))
        for d in (16, 8, 4, 2, 1):
            v = [x + o for x, (o, _) in zip(v, sem.shfl_sync("bfly", v, d, 31))]
        self.assertEqual(set(v), {sum(range(32))})

    def test_ballot_and_partial_warps(self):
        self.assertEqual(sem.vote_ballot([lane % 3 == 0 for lane in range(32)])[7], sum(1 << l for l in range(0, 32, 3)))
        with self.assertRaises(Refused):
            sem.shfl_sync("bfly", list(range(32)), 1, 31, membermask=0xFFFF)
        with self.assertRaises(Refused):
            sem.vote_ballot([1] * 16)


class RealReadingTest(unittest.TestCase):
    def setUp(self):
        self.dom = symbolic.Terms(ints.Ranges({"tx": (0, 7)}))

    def test_float_predicates(self):
        step = lambda e: Fn("step", e)
        d, r = Add(x, Neg(y)), Add(y, Neg(x))
        one = Const(1.0)
        for cmp, want in (("gt", step(d)), ("lt", step(r)), ("ge", Add(one, Neg(step(r)))),
                          ("le", Add(one, Neg(step(d)))), ("leu", Add(one, Neg(step(d)))), ("gtu", step(d))):
            self.assertEqual(self.dom.setp(cmp, "f32", F(x), F(y)), FP(want), cmp)
        eq = Mul(Add(one, Neg(step(d))), Add(one, Neg(step(r))))
        self.assertEqual(self.dom.setp("eq", "f64", F(x), F(y)), FP(eq))
        self.assertEqual(self.dom.setp("ne", "f32", F(x), F(y)), FP(Add(one, Neg(eq))))
        self.assertEqual(self.dom.setp("gt", "f32", F(x), self.dom.fconst(0)), FP(step(x)))
        self.assertEqual(self.dom.setp_flags("gt", "f32", F(x), F(y), ("ftz",)), FP(step(d)))
        with self.assertRaises(ints.Unknown):
            self.dom.setp_flags("gt", "f32", F(x), F(y), ("approx",))

    def test_selections(self):
        dom = self.dom
        p = dom.setp("gt", "f32", F(x), F(y))
        a, b = Read("a", ()), Read("b", ())
        self.assertEqual(dom.select(p, F(a), F(b)).e, Add(b, Mul(p.ind, Add(a, Neg(b)))))
        one, zero = dom.fconst(0x3F800000), dom.fconst(0)
        self.assertEqual(dom.select(p, one, zero).e, p.ind)                  # x > y ? 1 : 0 is step(x - y)
        q = dom.pred("not", p)                                                # 1 - step: the arms swap
        self.assertEqual(dom.select(q, F(a), F(b)).e, Add(a, Mul(p.ind, Add(b, Neg(a)))))
        both = dom.pred("and", p, dom.setp("lt", "f32", F(x), F(a)))
        self.assertIsInstance(both, FP)
        with self.assertRaisesRegex(ints.Unknown, "integer chosen"):
            dom.select(p, I(ints.var("tx"), 32), I(ints.const(0), 32))       # a computed integer
        tx = I(ints.var("tx"), 32)
        self.assertEqual(dom.select(P("lt", tx, I(ints.const(8), 32)), F(a), F(b)), F(a))     # decided by ranges
        self.assertEqual(dom.select(P("ge", tx, I(ints.const(8), 32)), F(a), F(b)), F(b))
        three = I(ints.const(3), 32)
        self.assertEqual(dom.select(P("eq", tx, three), F(a), F(b)).e, Select(IVar("tx"), IConst(3), a, b))
        self.assertEqual(dom.select(P("eq", tx, three, neg=True), F(a), F(b)).e, Select(IVar("tx"), IConst(3), b, a))
        with self.assertRaises(ints.Unknown):
            dom.select(P("lt", tx, three), F(a), F(b))
        with self.assertRaises(ints.Unknown):
            dom.pred("and", p, P("lt", tx, three))
        self.assertEqual(dom.pred("not", I(ints.const(0), 1)), I(ints.const(1), 1))    # mov.pred %p, 0; not
        with self.assertRaises(ints.Unknown):
            dom.pred("not", F(a))

    def test_exact_reciprocals_and_constant_integers(self):
        self.assertEqual(self.dom.fop("rcp", [F(Const(4.0))], ("rn",)).e, Const(0.25))
        self.assertEqual(self.dom.fop("rcp", [F(Const(3.0))], ("rn",)).e, Fn("recip", Const(3.0)))
        with self.assertRaises(ints.Unknown):                               # integer to real: fragment.Lane only
            self.dom.cvt("f32", "u32", I(ints.const(100), 32), ("rn",))
        self.assertEqual(fragment.Lane().cvt("f32", "u32", I(ints.const(100), 32), ("rn",)).e, Const(100.0))
        self.assertEqual(self.dom.fop("max", [F(Const(2.0)), F(Const(1.0))]).e, Const(2.0))


DIAMOND_ARM_STORES = """
.version 9.3
.target sm_120a
.address_size 64
.visible .entry d(.param .u64 .ptr .align 1 d_param_0, .param .u64 .ptr .align 1 d_param_1)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<8>;
	.reg .b64 	%rd<8>;
	ld.param.b64 	%rd1, [d_param_0];
	ld.param.b64 	%rd2, [d_param_1];
	cvta.to.global.u64 	%rd3, %rd1;
	cvta.to.global.u64 	%rd4, %rd2;
	mov.u32 	%r1, %tid.x;
	mul.wide.s32 	%rd5, %r1, 4;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.b32 	%r2, [%rd6];
	add.s64 	%rd7, %rd3, %rd5;
	mov.b32 	%r3, 0f00000000;
	setp.leu.f32 	%p1, %r2, 0f00000000;
	@%p1 bra 	$L__BB0_2;
	st.global.b32 	[%rd7], %r2;
$L__BB0_2:
	st.global.b32 	[%rd7], %r3;
	ret;
}
"""


class DiamondTest(unittest.TestCase):
    def test_float_conditions_never_reach_path_conditions(self):
        for name in ("normalise", "select_gt", "select_eq"):
            k = ptx.read(SELECT, name)
            R = ints.Ranges({"tx": (0, 3), "bx": (0, 1), **{"@" + n: (1 << 32, 1 << 44) for n in bc.NAMES[name]}})
            ids = {"%ctaid.x": I(ints.var("bx"), 32), "%ntid.x": I(ints.const(4), 32), "%tid.x": I(ints.var("tx"), 32)}
            params = {p: I(ints.var("@" + n), 64) for (p, _), n in zip(k.params, bc.NAMES[name])}
            shapes = {n: (8,) if n not in ("tot", "uniform") else (1,) for n in bc.NAMES[name]}
            paths = symbolic.explore(k, k.entry, {}, set(),
                                     lambda: symbolic._Mem(k, ids, params, shapes, R, symbolic.Terms(R)))
            self.assertEqual(len(paths), 1, name)                # the diamond joined: one path to ret
            self.assertTrue(all(isinstance(p, P) for path in paths for p, _ in path.conds))

    def test_an_arm_with_a_store_refuses(self):
        k = ptx.read(DIAMOND_ARM_STORES)
        spec = bc.Program([bc.Input("x", (4,))], [bc.Def("ret", ("i",), (4,), Fn("relu", bc.at("x", bc.i)))], ["ret"])
        with self.assertRaisesRegex(ints.Unknown, "side with an effect"):
            vc.verify(k, spec, grid=(1,), block=(4,), names={"d_param_0": "ret", "d_param_1": "x"}, loops=[])

    def test_a_side_with_a_second_entry_refuses(self):
        # the fall-through side is also the target of an integer branch earlier on: it is
        # not the diamond's own block, so its registers cannot be joined as a selection
        text = DIAMOND_ARM_STORES.replace(
            "\tmov.b32 \t%r3, 0f00000000;\n",
            "\tmov.b32 \t%r3, 0f00000000;\n\tsetp.eq.s32 \t%p0, %r1, 99;\n\t@%p0 bra \t$L__BB0_9;\n").replace(
            "\tst.global.b32 \t[%rd7], %r2;\n$L__BB0_2:", "$L__BB0_9:\n\tadd.f32 \t%r3, %r2, %r2;\n$L__BB0_2:")
        k = ptx.read(text)
        spec = bc.Program([bc.Input("x", (4,))], [bc.Def("ret", ("i",), (4,), bc.at("x", bc.i))], ["ret"])
        with self.assertRaisesRegex(ints.Unknown, "is not one block into"):
            vc.verify(k, spec, grid=(1,), block=(4,), names={"d_param_0": "ret", "d_param_1": "x"}, loops=[])


class SelectKernelsTest(unittest.TestCase):
    """k/select.cu through vc.verify and Bend: the right specs prove, wrong ones and wrong
    PTX refuse."""

    def proved(self, text, name, spec):
        return rb.verify_select(ptx.read_module(text)[name], spec)[0]

    def test_specs(self):
        self.assertTrue(rb.run_select())

    def test_ptx_mutations(self):
        for name, old, new, spec in (
            ("select_gt", "setp.leu.f32 \t%p1, %r5, %r6", "setp.ltu.f32 \t%p1, %r5, %r6", bc.select_spec()),   # x >= y
            ("select_gt", "@%p1 bra \t$L__BB0_2;", "@!%p1 bra \t$L__BB0_2;", bc.select_spec()),              # arms swapped
            ("fire", "setp.gt.f32 \t%p1, %r6", "setp.ge.f32 \t%p1, %r6", bc.fire_spec()),
            ("fire", "selp.f32 \t%r7, 0f3F800000, 0f00000000", "selp.f32 \t%r7, 0f00000000, 0f3F800000", bc.fire_spec()),
            ("fire", "0fBF800000", "0fBF000000", bc.fire_spec()),                                         # threshold 0.5
            ("normalise", "0f00800000", "0f00000000", bc.normalise_spec()),                              # max(t, 0)
            ("normalise", "sqrt.rn.f32", "neg.f32", bc.normalise_spec()),
        ):
            with self.subTest(name=name, old=old):
                self.assertTrue(self.proved(SELECT, name, spec))
                self.assertFalse(self.proved(select_text(old, new), name, spec))


class BackupFragmentTest(unittest.TestCase):
    """backup_kernel<9>'s stage-2 normalisation (compute_policy_lane, FAST = false), all 32
    lanes from the max.f64 after the f64 warp reduction to the next bar.warp.sync."""

    def test_proves_and_runs_both_loops(self):
        k = bc.entry(ptx.read_module(BACKUP))
        A, nv = 128, 100
        vlist = [a for a in range(A) if a % 5 != 4][:nv]
        lanes, _ = rb.stage2_lanes(k, nv, A, vlist)
        ran = set().union(*(m.blocks for m in lanes))
        self.assertTrue({"$L__BB0_126", "$L__BB0_130"} <= ran)    # the remainder loop and the 4x unrolled one
        ok, msg = rb.run_stage2(nv, A, vlist)
        self.assertTrue(ok, msg)
        for nv in (1, 2, 33):
            ok, msg = rb.run_stage2(nv, nv)
            self.assertTrue(ok, msg)

    def test_spec_mutations(self):
        for kw in ({"swap": True}, {"tiny": 0.0}):
            ok, msg = rb.run_stage2(5, 5, values=bc.normalise_values(5, **kw))
            self.assertFalse(ok, kw)
        wrong = bc.normalise_values(5)
        wrong[3] = bc.normalise_values(5)[2]                     # wv[2] where wv[3] belongs
        self.assertFalse(rb.run_stage2(5, 5, values=wrong)[0])

    def test_hypothesis_mutations(self):
        ok, msg = rb.run_stage2(5, 5, vlist=[0, 1, 1, 3, 4])     # two legal actions with one slot
        self.assertFalse(ok)
        self.assertIn("stored by lanes", msg)

    def test_ptx_mutations(self):
        for old, new, why in (
            ("setp.leu.f64 \t%p96, %rd10, 0d0000000000000000", "setp.lt.f64 \t%p96, %rd10, 0d0000000000000000", "Bend"),
            ("max.f64 \t%rd11, %rd10, 0d3810000000000000", "max.f64 \t%rd11, %rd10, 0d0000000000000000", "Bend"),
            ("div.rn.f64 \t%rd56, %rd55, %rd11", "mul.rn.f64 \t%rd56, %rd55, %rd11", "Bend"),
            ("st.shared.b32 \t[%r87], %r2309", "st.shared.b32 \t[%r87+4], %r2309", "store"),
            ("@%p96 bra \t$L__BB0_128;", "@!%p96 bra \t$L__BB0_128;", "Bend"),
        ):
            with self.subTest(old=old):
                ok, msg = rb.run_stage2(5, 5, text=k9_text(old, new))
                self.assertFalse(ok, msg)

    def test_the_whole_kernel_refuses_cleanly(self):
        k = bc.entry(ptx.read_module(BACKUP))
        with self.assertRaisesRegex(ints.Unknown, "aggregate parameters and dynamic shared memory"):
            vc.verify(k, bc.select_spec(), grid=(1,), block=(32,), names={}, loops=[])


if __name__ == "__main__":
    unittest.main()
