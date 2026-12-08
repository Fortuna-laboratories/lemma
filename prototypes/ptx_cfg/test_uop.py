"""Instruction-level contracts at the PTX / canonical IR boundary."""
import unittest

from lemma.core import Add, Const, Fn, Max, Mul, Read
import ints
import ptx
import sem
import symbolic
from lower_ptx import lower
from uop import Bits, Op, Refused, UOp


def decode(spelling, *args):
    return lower(ptx.Instr(tuple(spelling.split(".")), args, text=spelling))


class LoweringTest(unittest.TestCase):
    def test_integer_product(self):
        stmt = decode("mad.lo.s32", "%r", "%r", 3, 5)
        mul = UOp(Op.MUL, "s32", ("%r", 3))
        self.assertEqual((stmt.dst, stmt.value), ("%r", UOp(Op.ADD, "s32", (mul, 5))))
        for stmt, expected in (
            (stmt, 2),
            (decode("mul.wide.s16", "%r", "%r", 2), 0xfffffffe),
            (decode("mul.wide.u16", "%r", "%r", 2), 0x1fffe),
            (decode("mul.hi.u16", "%r", "%r", 2), 1),
            (decode("mul.hi.s16", "%r", "%r", 2), 0xffff),
        ):
            regs = {"%r": 0xffffffff}
            sem.execute(stmt, regs, Bits(), None)
            self.assertEqual(regs["%r"], expected)

    def test_effects_and_rounding(self):
        addr = ptx.Mem("%rd", 16)
        load = decode("ld.global.nc.b16", "%h", addr)
        self.assertEqual(load.value, UOp(Op.LOAD, "b16", (addr,), ("global", "nc")))
        fma = decode("fma.rn.f32", "%d", "%a", "%b", "%c")
        self.assertEqual(fma.value, UOp(Op.FMA, "f32", ("%a", "%b", "%c"), ("rn",)))
        v = ptx.Vector(("%a", "%b", "%c", "%d"))
        for spelling, args, kind in (
            ("bar.sync", (0,), Op.BARRIER),
            ("cp.async.cg.shared.global", (addr, addr, 16, "%r"), Op.ASYNC_COPY),
            ("cp.async.commit_group", (), Op.ASYNC_COMMIT),
            ("cp.async.wait_group", (1,), Op.ASYNC_WAIT),
            ("ldmatrix.sync.aligned.m8n8.x4.shared.b16", (v, addr), Op.LDMATRIX),
            ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
             (v, v, ptx.Vector(("%b0", "%b1")), v), Op.MMA),
        ):
            self.assertEqual(decode(spelling, *args).value.op, kind)

    def test_refusals(self):
        cases = (("mystery.s32", 2), ("mad.foo.s32", 3), ("add.sat.s32", 2),
                 ("add.rn.ftz.f32", 2), ("neg.approx.f32", 1))
        for spelling, arity in cases:
            with self.subTest(spelling=spelling), self.assertRaises(Refused):
                decode(spelling, "%d", *("%a", "%b", "%c")[:arity])
        with self.assertRaises(Refused):
            decode("ld.global.volatile.b32", "%r", ptx.Mem("%rd", 0))


    def test_float_modifiers_stay_in_the_micro_op(self):
        # .ftz and .approx are not erased by lowering: bit-exact domains still see them
        self.assertEqual(decode("add.ftz.f32", "%d", "%a", "%b").value,
                         UOp(Op.ADD, "f32", ("%a", "%b"), ("ftz",)))
        self.assertEqual(decode("ex2.approx.ftz.f32", "%d", "%a").value,
                         UOp(Op.UNARY, "f32", ("%a",), ("ex2", "approx", "ftz")))
        self.assertEqual(decode("mul.f16", "%d", "%a", "%b").value, UOp(Op.MUL, "f16", ("%a", "%b")))
        self.assertEqual(decode("cvt.rn.f16.f32", "%h", "%a").value, UOp(Op.CAST, "f16", ("%a",), ("f32", "rn")))
        self.assertEqual(decode("setp.leu.ftz.f32", "%p", "%a", "%b").value,
                         UOp(Op.CMP, "pred", ("%a", "%b"), ("f32", "leu", "ftz")))
        # rintf and the fast-math cast round a float to an integer: lowered with the mode
        self.assertEqual(decode("cvt.rni.f32.f32", "%d", "%a").value, UOp(Op.CAST, "f32", ("%a",), ("f32", "rni")))
        self.assertEqual(decode("cvt.rzi.ftz.s32.f32", "%d", "%a").value,
                         UOp(Op.CAST, "s32", ("%a",), ("f32", "rzi", "ftz")))
        for spelling, arity in (("add.ftz.rn.f32", 2), ("add.ftz.f16", 2), ("ex2.approx.f16", 1),
                                ("div.rn.f16", 2), ("cvt.rni.f16.f32", 1), ("cvt.rni.ftz.f64.f64", 1),
                                ("cvt.ftz.rzi.s32.f32", 1), ("cvt.rni.f32.s32", 1),
                                ("setp.leu.s32", 2), ("setp.lt.f16", 2), ("tanh.approx.f32", 1)):
            with self.subTest(spelling=spelling), self.assertRaises(Refused):
                decode(spelling, "%d", *("%a", "%b", "%c")[:arity])

    def test_concrete_ftz_and_unordered_comparisons(self):
        tiny = 0x00000001                      # the smallest subnormal
        regs = {"%a": tiny, "%b": 0}
        sem.execute(decode("add.ftz.f32", "%d", "%a", "%b"), regs, Bits(), None)
        self.assertEqual(regs["%d"], 0)
        sem.execute(decode("add.f32", "%d", "%a", "%b"), regs, Bits(), None)
        self.assertEqual(regs["%d"], tiny)
        nan = 0x7FC00000
        for spelling, a, b, want in (("setp.leu.f32", nan, 0, 1), ("setp.le.f32", nan, 0, 0),
                                     ("setp.gtu.f32", Bits.bits(1.0), Bits.bits(2.0), 0),
                                     ("setp.lt.ftz.f32", tiny, 0, 0)):
            regs = {"%a": a, "%b": b}
            sem.execute(decode(spelling, "%p", "%a", "%b"), regs, Bits(), None)
            self.assertEqual(regs["%p"], want, spelling)
        # half and bfloat16: round to nearest even, ties to the even pattern
        for spelling, a, want in (("cvt.rn.f16.f32", Bits.bits(1 + 2 ** -11), 0x3C00),       # tie: down to even
                                  ("cvt.rn.f16.f32", Bits.bits(1 + 3 * 2 ** -11), 0x3C02),   # tie: up to even
                                  ("cvt.rn.bf16.f32", 0x3F808000, 0x3F80),
                                  ("cvt.rn.bf16.f32", 0x3F818000, 0x3F82),
                                  ("cvt.f32.f16", 0x3C01, Bits.bits(1 + 2 ** -10)),
                                  ("cvt.f32.bf16", 0x3F81, 0x3F810000)):
            regs = {"%a": a}
            sem.execute(decode(spelling, "%d", "%a"), regs, Bits(), None)
            self.assertEqual(regs["%d"], want, spelling)
        regs = {"%a": 0x3C00, "%b": 0x3C01}                    # 1 + (1 + 2^-10) in f16
        sem.execute(decode("add.f16", "%d", "%a", "%b"), regs, Bits(), None)
        self.assertEqual(regs["%d"], 0x4000)                   # 2 + 2^-10 is a tie: even is 2
        for spelling, arity in (("mul.f64", 2), ("fma.rn.f16", 3), ("cvt.rz.f16.f32", 1)):
            with self.subTest(spelling=spelling), self.assertRaises(Refused):
                sem.execute(decode(spelling, "%d", *("%a", "%b", "%c")[:arity]), {"%a": 0, "%b": 0, "%c": 0},
                            Bits(), None)


class WordDomainTest(unittest.TestCase):
    def test_the_bit_exact_word_domain_refuses_the_new_float_forms(self):
        from bounded import Words
        for spelling, arity in (("setp.gt.ftz.f32", 2), ("setp.leu.f32", 2), ("cvt.rn.f16.f32", 1),
                                ("cvt.f32.f16", 1), ("mul.f16", 2), ("add.f64", 2)):
            with self.subTest(spelling=spelling), self.assertRaises(Refused):
                sem.execute(decode(spelling, "%d", *("%a", "%b")[:arity]),
                            {"%a": 0x3F800000, "%b": 0x40000000}, Words(), None)


class RealReadingTest(unittest.TestCase):
    """The symbolic domain reads every floating type and modifier as the real operation."""

    def run_one(self, spelling, *args, regs=None):
        dom = symbolic.Terms(ints.Ranges({}))
        x, y, z = (symbolic.F(Read(n, ())) for n in "xyz")
        regs = {"%a": x, "%b": y, "%c": z, **(regs or {})}
        sem.execute(decode(spelling, "%d", *args), regs, dom, None)
        return regs["%d"].e

    def test_types_and_modifiers_are_reals(self):
        x, y, z = (Read(n, ()) for n in "xyz")
        for spelling in ("add.f32", "add.ftz.f32", "add.f16", "add.rn.bf16", "add.f64"):
            self.assertEqual(self.run_one(spelling, "%a", "%b"), Add(x, y))
        self.assertEqual(self.run_one("fma.rn.ftz.f32", "%a", "%b", "%c"), Add(Mul(x, y), z))
        self.assertEqual(self.run_one("sqrt.approx.ftz.f32", "%a"), Fn("sqrt", x))
        self.assertEqual(self.run_one("rsqrt.approx.ftz.f32", "%a"), Fn("recip", Fn("sqrt", x)))
        self.assertEqual(self.run_one("div.approx.ftz.f32", "%a", "%b"), Mul(x, Fn("recip", y)))
        self.assertEqual(self.run_one("cvt.rn.f16.f32", "%a"), x)
        self.assertEqual(self.run_one("cvt.f32.bf16", "%a"), x)
        self.assertEqual(self.run_one("mul.f32", "%a", ("f32", 0x3F000000)), Mul(x, Const(0.5)))
        # a constant bit pattern moved through an integer register is the float it encodes
        half_bits = {"%k": symbolic.I(ints.const(0x3F000000), 32)}
        self.assertEqual(self.run_one("cvt.rn.bf16.f32", "%k", regs=half_bits), Const(0.5))
        self.assertEqual(self.run_one("mul.f32", "%a", "%k", regs=half_bits), Mul(x, Const(0.5)))
        # max(a, b): a one-term Max with a as its start, as a spec writes it; relu against a zero
        for spelling in ("max.f32", "max.ftz.f32"):
            self.assertEqual(self.run_one(spelling, "%a", "%b"), Max(symbolic.MAX_VAR, 1, y, x))
        self.assertEqual(self.run_one("max.f32", "%a", ("f32", 0)), Fn("relu", x))
        self.assertEqual(self.run_one("max.ftz.f32", ("f32", 0), "%a"), Fn("relu", x))

    def test_a_flushed_comparison_is_the_real_comparison(self):
        # setp.*.ftz.f32 reads as the plain real comparison, as add.ftz reads as the real sum
        x, y = (Read(n, ()) for n in "xy")
        regs = {"%a": symbolic.F(x), "%b": symbolic.F(y)}
        dom = symbolic.Terms(ints.Ranges({}))
        for cmp in ("gt", "lt", "ge", "le", "eq", "ne", "leu", "gtu"):
            flushed, plain = dict(regs), dict(regs)
            sem.execute(decode(f"setp.{cmp}.ftz.f32", "%p", "%a", "%b"), flushed, dom, None)
            sem.execute(decode(f"setp.{cmp}.f32", "%p", "%a", "%b"), plain, dom, None)
            self.assertEqual(flushed["%p"], plain["%p"], cmp)
        # only .ftz, only on f32: other modifiers are refused
        for flags, ty in ((("ftz", "ftz"), "f32"), (("approx",), "f32"), (("ftz",), "f64")):
            with self.subTest(flags=flags, ty=ty), self.assertRaises(ints.Unknown):
                dom.setp_flags("gt", ty, regs["%a"], regs["%b"], flags)

    def test_what_has_no_real_reading_refuses(self):
        integer = symbolic.I(ints.const(3), 32)
        for spelling, args, regs in (
            ("ex2.approx.ftz.f32", ("%a",), None),            # no base-2 exponential in Lemma
            ("lg2.approx.ftz.f32", ("%a",), None),
            ("add.rz.f32", ("%a", "%b"), None),               # directed rounding
            ("cvt.rz.f32.f32", ("%a",), None),
            ("cvt.sat.f32.f32", ("%a",), None),               # a clamp, not the identity
            ("cvt.rn.f32.s32", ("%a",), {"%a": integer}),     # integer to real
            ("cvt.rn.f16.f32", ("%a",), {"%a": symbolic.I(ints.var("tx"), 32)}),  # computed integer bits
            ("add.ftz.f32", ("%a", "%b"), {"%b": symbolic.I(ints.var("tx"), 32)}),   # a float bit trick
            ("add.f32", ("%a", "%b"), {"%b": symbolic.I(ints.const(0x7F800000), 32)}),  # infinity
            ("add.f32", ("%a", "%b"), {"%b": symbolic.I(ints.const(1), 64)}),           # wrong width
            ("cvt.rni.f32.f32", ("%a",), None),               # rintf: rounding to an integer
            ("cvt.rzi.ftz.s32.f32", ("%a",), None),
        ):
            with self.subTest(spelling=spelling), self.assertRaises((ints.Unknown, Refused)):
                self.run_one(spelling, *args, regs=regs)


if __name__ == "__main__":
    unittest.main()
