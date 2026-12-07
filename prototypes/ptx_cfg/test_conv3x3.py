"""Mutation tests on the extracted entry, executed through the normal verifier."""
import unittest

import ptx
from run_conv3x3 import PTX, verify
from sem import Refused


class Conv3x3(unittest.TestCase):
    source = PTX.read_text()

    def change(self, before, after):
        self.assertIn(before, self.source)
        return ptx.read(self.source.replace(before, after, 1))

    def test_scacchi(self):
        for residual in (False, True):
            with self.subTest(residual=residual):
                verify(ptx.read(self.source), residual)

    def test_stronger_wait(self):
        verify(self.change("wait_group 1;", "wait_group 0;"), False)

    def test_pipeline(self):
        for before, after, reason in (
            ("cp.async.wait_group 1;", "", "shared read before completion"),
            ("bar.sync \t0;", "", "shared read before completion"),
            ("[%r70], [%rd30]", "[%r65], [%rd30]", "async overwrite"),
            ("cp.async.commit_group;", "", "shared read before completion"),
            ("@%p10 bra", "@%p9 bra", "divergence across"),
            ("16, 0, %p9", "16, 16, %p9", "mma A fragment"),
            ("%r112, %r98, %r104", "%r112, %r98, %r105", "swizzled row address|access alignment"),
        ):
            with self.subTest(before=before), self.assertRaisesRegex(Refused, reason):
                verify(self.change(before, after), False)

    def test_fragments(self):
        for before, after, reason in (
            ("%r144}, {%r145, %r146}", "%r144}, {%r146, %r145}", "mma B fragment"),
            ("%r142, %r143, %r144}, [", "%r143, %r142, %r144}, [", "mma A fragment"),
            ("%r145, %r146}, {%r161, %r162", "%r145, %r146}, {%r162, %r161", "mma C prefix"),
        ):
            with self.subTest(before=before), self.assertRaisesRegex(Refused, reason):
                verify(self.change(before, after), False)

    def test_outputs(self):
        for before, after, residual, reason in (
            ("%r237, %r233, %r236", "%r237, %r233, %r233", True, r"x\[0,0\] expression"),
            ("%r961, %r1097, %r955", "%r961, %r1097, %r956", False, r"z\[0,0\] expression"),
            ("bar.sync \t0;\n$L__BB2_89:", "\n$L__BB2_89:", True, "shared overwrite before barrier"),
        ):
            with self.subTest(before=before), self.assertRaisesRegex(Refused, reason):
                verify(self.change(before, after), residual)

    def test_contract(self):
        for before, after, reason in (
            ("_param_2+4]", "_param_2+2]", "operand"),
            ("_param_3+64]", "_param_3+72]", "operand"),
            (".align 128 .b8", ".align 16 .b8", "dynamic shared ABI"),
            ("bar.sync \t0;", "bar.sync 1;", "unsupported instruction"),
            ("m8n8.x4.shared", "m8n8.x4.trans.shared", "unsupported instruction"),
            ("%r22, %r1042, 2", "%r22, %r1042, 3", "shared read before completion"),
        ):
            with self.subTest(before=before), self.assertRaisesRegex(Refused, reason):
                verify(self.change(before, after), False)


if __name__ == "__main__":
    unittest.main()
