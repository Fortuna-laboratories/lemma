"""Exercise the actual entry, including PTX mutations, through the same proof driver."""
import subprocess
import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile

import ints
import ptx
import sem
import symbolic
from bounded import Words
from run_stem import PTX, verify


class StemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PTX.read_text()
        cls.kernel = ptx.read(cls.text)

    def mutate(self, old, new):
        self.assertEqual(self.text.count(old), 1, old)
        return ptx.read(self.text.replace(old, new))

    def test_bf16_launch(self):
        reached = verify(self.kernel)
        self.assertEqual(len(reached), 23)
        self.assertEqual(len(self.kernel.blocks), 52)
        self.assertFalse({"$L__BB9_22", "$L__BB9_36"} & reached)

    def test_equivalent_high_byte_guard(self):
        kernel = self.mutate("setp.lt.u32 \t%p45, %r42, 16777216;",
                             "and.b32 %r540, %r42, -16777216;\nsetp.eq.b32 %p45, %r540, 0;")
        verify(kernel)

    def test_grid_stride_under_sm_cap(self):
        verify(self.kernel, grid_x=4)
        kernel = self.mutate("%r650, %r649, 4", "%r650, %r649, 5")
        with self.assertRaisesRegex(sem.Refused, "2176 bf16 elements unwritten"):
            verify(kernel, grid_x=4)

    def test_magic_division_premises(self):
        # Connect the literal arithmetic in StemDiv36.bend to each emitted pair.
        sites = 0
        width = 1 << 16
        for block in self.kernel.blocks.values():
            for i, mul in enumerate(block.instrs):
                if mul.op != ("mul", "hi", "u16"):
                    continue
                shift = block.instrs[i + 1]
                self.assertEqual(shift.op, ("shr", "u16"))
                self.assertEqual(shift.args[1:], (mul.args[0], 5))
                scale = width * (1 << shift.args[2])
                multiplier = mul.args[2] % width
                self.assertEqual(multiplier * 36, scale + 28)
                self.assertLessEqual(width * 28, scale)
                self.assertGreater(scale, 0)
                sites += 1
        self.assertEqual(sites, 5)

    def test_bend_divisor(self):
        law = PTX.parent.parent / "bend/StemDiv36.bend"
        bend = Path.home() / ".bend/bin/bend"
        good = subprocess.run([bend, law, "--check-only"], text=True, capture_output=True, check=True)
        self.assertIn("ALL PROOFS CHECK", good.stdout)
        old = "== io(0n, i, 36n) : Nat}"
        text = law.read_text()
        self.assertEqual(text.count(old), 1)
        with NamedTemporaryFile(mode="w", dir=law.parent, suffix=".bend") as wrong:
            wrong.write(text.replace(old, "== io(0n, i, 35n) : Nat}"))
            wrong.flush()
            bad = subprocess.run([bend, wrong.name, "--check-only"], text=True, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("SOME PROOFS FAIL", bad.stdout + bad.stderr)

    def test_symbolic_narrowing(self):
        x = symbolic.I(ints.var("i"), 32)
        safe = symbolic.Terms(ints.Ranges({"i": (0, 65535)}))
        self.assertEqual(safe.cvt("u16", "u32", x), symbolic.I(x.p, 16))
        wide = symbolic.Terms(ints.Ranges({"i": (0, 65536)}))
        with self.assertRaises(ints.Unknown):
            wide.cvt("u16", "u32", x)

    def test_byte_predicates(self):
        dom = Words()
        word = dom.term("bytes", "obs", 12)
        for c in range(4):
            mask = 255 << (8 * c)
            masked = dom.iop("and", "b32", [word, mask])
            self.assertIs(dom.setp("eq", "b32", masked, 0), dom.term("byte-zero", "obs", 12 + c))
            for value in range(256):
                others = 0xffffffff ^ mask
                packed = others | (value << (8 * c))
                self.assertEqual((packed & mask) == 0, value == 0)
                if c == 3:
                    self.assertEqual(packed < (1 << 24), value == 0)
        self.assertIs(dom.setp("lt", "u32", word, 1 << 24), dom.term("byte-zero", "obs", 15))

    def test_wrong_kernels(self):
        cases = [
            ("wrong magic shift", "%rs9, %rs8, 5", "%rs9, %rs8, 6", "out-of-bounds"),
            ("wrong weight", "%rs6, [%rd10]", "%rs6, [%rd10+2]", "shared tile differs"),
            ("missing barrier", "bar.sync \t0;", "", "before CTA barrier"),
            ("divergent barrier", "bar.sync \t0;",
             "setp.eq.b32 %p3, %r1, 0;\n@%p3 bra $L__BB9_49;\nbar.sync 0;", "same barrier"),
            ("wrong cell", "%rd59, %r539, 4", "%rd59, %r539, 8", "xo.*differs"),
            ("wrong obs byte", "%r540, %r42, 255", "%r540, %r42, 65280", "xo.*differs"),
            ("reversed predicate", "@%p42 bra", "@!%p42 bra", "xo.*differs"),
            ("wrong shared word", "[%r663+-1008]", "[%r663+-1024]", "xo.*differs"),
            ("dropped rounding", "%r576, %r575, %r5", "%r576, %r673, %r5", "xo.*differs"),
            ("wrong batch norm", "%r623, %r577, %r6", "%r623, %r577, %r5", "zo.*differs"),
            ("swapped packing", "{%rs140, %rs145}", "{%rs145, %rs140}", "xo.*differs"),
            ("two writers", "st.global.v4.b32 \t[%rd67], {%r639, %r640, %r637, %r638};",
             "st.global.v4.b32 [%rd67], {%r639, %r640, %r637, %r638};\n"
             "st.global.v4.b32 [%rd67], {%r639, %r640, %r637, %r638};", "second writer"),
            ("missing last row", "%p6, %r662, %r659", "%p6, %r662, 80", "128 bf16 elements unwritten"),
        ]
        for name, old, new, reason in cases:
            with self.subTest(name=name), self.assertRaisesRegex(sem.Refused, reason):
                verify(self.mutate(old, new))

    def test_unsupported_forms(self):
        cases = [
            ("misaligned vector", "[%r663+-1008]", "[%r663+-1004]", "misaligned"),
            ("out of bounds", "%rd59, %r539, 4", "%rd59, %r539, 400", "out-of-bounds"),
            ("counted barrier", "bar.sync \t0;", "bar.sync 0, 32;", "unsupported instruction"),
            ("rounding modifier", "cvt.rn.bf16.f32 %rs138", "cvt.rz.bf16.f32 %rs138", "unsupported instruction"),
            ("partial byte", "%r540, %r42, 255", "%r540, %r42, 1", "symbolic operand of and"),
            ("null dereference", "@%p1 bra", "@!%p1 bra", "cvta.to.global"),
            ("wrong state space", "ld.global.nc.b16 \t%rs6", "ld.shared.b16 %rs6", "unsupported instruction"),
            ("bad register width", "%rs6, [%rd10]", "%r129, [%rd10]", "operand 1"),
            ("side effect under symbolic guard", "add.f32 \t%r673, %r541, %r673;",
             "st.shared.b32 [%r663], %r541;", "side effect"),
        ]
        for name, old, new, reason in cases:
            with self.subTest(name=name), self.assertRaisesRegex(sem.Refused, reason):
                verify(self.mutate(old, new))

    def test_reader_refusals(self):
        for text in (self.text + self.text, self.text.replace(".address_size 64", ".address_size 32"),
                     self.text.replace("{ cvt.f32.bf16", "{ .reg .b32 %private; cvt.f32.bf16"),
                     self.text.replace("ret;", "@%p2 ret;")):
            with self.assertRaises(ptx.Unreadable):
                ptx.read(text)
        with self.assertRaisesRegex(ptx.Unreadable, "maxntid"):
            verify(self.mutate(".maxntid 256", ".maxntid 128"))


if __name__ == "__main__":
    unittest.main()
