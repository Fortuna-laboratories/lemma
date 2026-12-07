"""Regressions for admission versus diagnostics and numerical replay."""
import unittest
from unittest.mock import patch

from lemma import core
from lemma import prove
import run_parity as parity

# Supply fixed compiler output to exercise each stage independently of the NVRTC version.
SOURCE = """// lemma: launch scale grid 1 block 2
__global__ void scale(float* y, const float* x) { int i = threadIdx.x; y[i] = x[i] * 0.5f; }
"""
PTX = """
.entry scale(.param .u64 out, .param .u64 data) {
.reg .b32 %r<4>;
.reg .b64 %rd<6>;
ld.param.b64 %rd0, [out];
ld.param.b64 %rd1, [data];
mov.u32 %r0, %tid.x;
mul.wide.u32 %rd2, %r0, 4;
add.s64 %rd3, %rd0, %rd2;
add.s64 %rd4, %rd1, %rd2;
ld.global.b32 %r1, [%rd4];
mul.f32 %r2, %r1, 0f3F000000;
st.global.b32 [%rd3], %r2;
ret;
}
"""


def score(text):
    i = core.IVar("i")
    y = core.Def("y", ("i",), (2,), core.Mul(core.Read("x", (i,)), core.Const(0.5)))
    spec = core.Program([core.Input("x", (2,))], [y], ["y"])
    case = parity.Case("scale", SOURCE, "test", lambda: spec, True)
    with patch.object(parity, "compile_ptx", return_value=(text, {"scale": "scale"})):
        return parity.measure(case, (), 30)


class ParityTest(unittest.TestCase):
    def test_instruction_census_cannot_admit_a_multi_entry_module(self):
        r = score(PTX + ".entry other() {\nrsqrt.approx.f32 %r0, %r0;\nret;\n}\n")
        self.assertEqual((r.passed, r.cpu, r.reason), (1, "—", "expected one supported .entry"))
        self.assertEqual(r.entries["scale"], "")
        self.assertEqual(r.missing, {"rsqrt.approx.f32": 1})

    def test_every_output_needs_a_reference_match_and_derived_claim(self):
        good = score(PTX)
        self.assertEqual((good.passed, good.cpu, good.claims), (4, "pass", 1))
        wrong = score(PTX.replace("0f3F000000", "0f3F400000"))
        self.assertEqual((wrong.passed, wrong.cpu, wrong.claims), (3, "fail", 0))

    def test_a_numerical_match_and_an_ok_flag_cannot_supply_a_missing_claim(self):
        with patch.object(prove, "check", return_value=prove.Result(True, "checked")):
            r = score(PTX)
        self.assertEqual((r.passed, r.cpu, r.reason), (3, "pass", "store_0: Bend returned no derived claim"))

    def test_loop_without_a_cutpoint_refuses_on_the_visited_path(self):
        import ptx
        import symbolic
        import ints
        kernel = ptx.read(".entry forever() {\n$again:\nbra $again;\n}")
        with self.assertRaisesRegex(ints.Unknown, r"cycle at \$again without a cutpoint"):
            symbolic.explore(kernel, kernel.entry, {}, set(), lambda: None)


if __name__ == "__main__":
    unittest.main()
