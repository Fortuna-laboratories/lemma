"""Instruction-level contracts at the PTX / canonical IR boundary."""
import unittest

import ptx
import sem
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


if __name__ == "__main__":
    unittest.main()
