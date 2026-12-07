"""Exercise the actual entry, including PTX mutations, through the same proof driver."""
import hashlib
import re
import subprocess
import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

import bitproof
import ints
import ptx
import sem
import symbolic
import stem_claim
import wordproof
import run_stem
import vc
from lemma import core
from bounded import Words
from run_stem import PTX, verify, verify_claim


class StemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PTX.read_text()
        cls.kernel = ptx.read(cls.text)

    def mutate(self, old, new):
        self.assertEqual(self.text.count(old), 1, old)
        return ptx.read(self.text.replace(old, new))

    def test_bf16_launch(self):
        source = PTX.read_bytes()
        verdict = verify_claim(source)
        reached = verdict.reached
        self.assertEqual(verdict.ptx_sha256, hashlib.sha256(source).hexdigest())
        self.assertEqual(verdict.launch, (6, 256))
        self.assertTrue(verdict.result.ok)
        self.assertIn("law same0", verdict.result.claim)
        self.assertIn("law same1", verdict.result.claim)
        self.assertGreater(verdict.word_laws, 0)
        self.assertEqual(verdict.stencil_laws, 81 * 36)
        self.assertEqual(stem_claim.trace().input("obs").bound, 2)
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

    def test_required_division_certificate(self):
        text = wordproof.DIV36.read_text()
        with TemporaryDirectory() as directory:
            cert = Path(directory) / "StemDiv36.bend"
            with self.assertRaisesRegex(sem.Refused, "missing division certificate"):
                verify(self.kernel, div36=cert)
            cert.write_text(text.replace("M, 35n, s", "M, 34n, s"))
            with self.assertRaisesRegex(sem.Refused, "Bend rejected.*SOME PROOFS FAIL"):
                verify(self.kernel, div36=cert)
            # Valid reflexive theorem with the right name but the wrong conclusion.
            # Only the independently typed consumer distinguishes it from the promised law.
            head, definition = text.split("def stem_div36(")
            lhs = "io(0n, io(0n, Nat.mul(i, M), W), 32n)"
            head = head.replace(f"{lhs} == io(0n, i, 36n)", f"{lhs} == {lhs}")
            cert.write_text(head + "def stem_div36(" + definition.split(":\n", 1)[0] + ":\n  {==}\n")
            with self.assertRaisesRegex(sem.Refused, "Bend rejected.*SOME PROOFS FAIL"):
                verify(self.kernel, div36=cert)
            cert.write_text("import Base\n")
            with self.assertRaisesRegex(sem.Refused, "missing or invalid division proof definition"):
                verify(self.kernel, div36=cert)

    def test_broken_fold_certificate(self):
        read = bitproof.libraries
        def broken(*names):
            files = read(*names)
            if "StemFold.bend" in files:
                head, body = files["StemFold.bend"].split("def S.fold(")
                files["StemFold.bend"] = head + "def S.fold(" + body.split(":\n", 1)[0] + ":\n  {==}\n"
            return files
        with patch.object(bitproof, "libraries", broken):
            with self.assertRaisesRegex(sem.Refused, r"(?s)certificate.*SOME PROOFS FAIL"):
                verify(self.kernel)

    def test_wrong_traced_spec_reaches_bend(self):
        def wrong_stem(obs, w, vec):
            xo, zo = stem_claim.stem(obs, w, vec)
            return xo, zo + 1
        with self.assertRaisesRegex(sem.Refused, r"(?s)tensor claim: bend rejected.*SOME PROOFS FAIL"):
            verify(self.kernel, tensor_spec=wrong_stem)

    def test_wrong_ptx_and_matching_word_witness(self):
        # Even a word-level witness that agrees with this wrong PTX cannot
        # supply the candidate to the tensor gate. It must lift the stored value.
        text, changes = re.subn(r"max\.f32\s+(%r\d+), (%r\d+), 0f00000000;",
                                r"mov.b32 \1, \2;", self.text)
        self.assertGreaterEqual(changes, 8)
        ordered = run_stem.output
        def unclamped(term, row, n):
            xo, zo = ordered(term, row, n)
            return xo, term("cvt.rn.bf16.f32", zo.args[0].args[0])
        with patch.object(run_stem, "output", unclamped):
            with self.assertRaisesRegex(sem.Refused, r"(?s)tensor claim: bend rejected.*SOME PROOFS FAIL"):
                verify(ptx.read(text))

    def test_wrong_stencil_refuses_even_when_both_irs_agree(self):
        # Remove the right-edge zero guard from both tensor programs. Their
        # equality still holds. The origin at the actual PTX store disproves it.
        padded = stem_claim._padded
        def wrong_padding(*args):
            return padded(*args).b
        with patch.object(stem_claim, "_padded", wrong_padding):
            with self.assertRaisesRegex(sem.Refused, r"(?s)stencil certificate.*SOME PROOFS FAIL"):
                verify(self.kernel)

    def test_incorrect_word_certificate(self):
        # Flip the proposed result of a widening of zero. Registers, addresses
        # and both output DAGs still hold the correctly executed PTX values.
        record = wordproof.Replay.word
        def wrong(self, op, args, value):
            recorded = 1 if op == ("cvt", "u32", "u16") and args == (0,) else value
            record(self, op, args, recorded)
            return value
        with patch.object(wordproof.Replay, "word", wrong):
            with self.assertRaisesRegex(sem.Refused, r"(?s)word certificate.*SOME PROOFS FAIL"):
                verify(self.kernel)

    def test_missing_symbolic_bit_proof(self):
        # The normal Floyd VC driver must propagate failure before returning a report.
        text = """
.entry zeros(.param .u64 out) {
.reg .b32 %r<4>;
.reg .b64 %rd<3>;
ld.param.b64 %rd0, [out];
mov.u32 %r0, %tid.x;
shl.b32 %r1, %r0, 2;
cvt.u64.u32 %rd1, %r1;
add.s64 %rd2, %rd0, %rd1;
st.global.f32 [%rd2], 0f00000000;
ret;
}
"""
        kernel = ptx.read(text)
        spec = core.Program([], [core.Def("z", ("i",), (4,), core.ZERO)], ["z"])
        kwargs = dict(grid=(1,), block=(4,), names={"out": "z"}, loops=[])
        self.assertTrue(vc.verify(kernel, spec, **kwargs).bit_laws)
        generate = bitproof.law
        def omit(name, term, bounds):
            _, plain, writer = generate(name, term, bounds)
            return "import Base", plain, writer
        with patch.object(bitproof, "law", omit):
            with self.assertRaisesRegex(ints.Unknown, "missing or mismatched bit certificate"):
                vc.verify(kernel, spec, **kwargs)

        def assume(name, term, bounds):
            _, plain, writer = generate(name, term, bounds)
            writer.fact("fake", "{0n == 1n : Nat}", True)
            goal, params = bitproof._statement(name, term, plain, writer, bounds)
            return goal + f"def {name}({', '.join(params)}):\n  {{==}}\n", plain, writer
        with patch.object(bitproof, "law", assume):
            with self.assertRaisesRegex(ints.Unknown, "unrecognized bit certificate premise"):
                vc.verify(kernel, spec, **kwargs)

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
