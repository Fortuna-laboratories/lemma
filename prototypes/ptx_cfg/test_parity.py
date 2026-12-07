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
    def test_an_unlowerable_second_entry_stops_the_module_before_lower(self):
        r = score(PTX + ".entry other() {\ncvt.rni.f32.f32 %r0, %r0;\nret;\n}\n")
        self.assertEqual((r.passed, r.cpu, r.reason),
                         (2, "—", "other: %entry: unsupported instruction cvt.rni.f32.f32 %r0, %r0"))
        self.assertEqual(r.entries["scale"], "")
        self.assertEqual(r.missing, {"cvt.rni.f32.f32": 1})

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


# Two launches: `first` writes the spec's intermediate t, `second` reads it.
TWO_SOURCE = """// lemma: launch first grid 1 block 2
__global__ void first(float* t, const float* x) { int i = threadIdx.x; t[i] = x[i] * 0.5f; }
// lemma: launch second grid 1 block 2
__global__ void second(float* y, const float* t) { int i = threadIdx.x; y[i] = t[i] * 0.5f; }
"""


def two_ptx(first="0f3F000000", second="0f3F000000"):
    return (".version 9.5\n.target sm_120\n.address_size 64\n"
            + PTX.replace("scale", "first").replace("0f3F000000", first)
            + PTX.replace("scale", "second").replace("0f3F000000", second))


def two_spec(output_t=False):
    i = core.IVar("i")
    t = core.Def("t", ("i",), (2,), core.Mul(core.Read("x", (i,)), core.Const(0.5)))
    y = core.Def("y", ("i",), (2,), core.Mul(core.Read("t", (i,)), core.Const(0.5)))
    return core.Program([core.Input("x", (2,))], [t, y], ["t", "y"] if output_t else ["y"])


def score_two(text, source=TWO_SOURCE, spec=None):
    spec = spec or two_spec()
    case = parity.Case("two", source, "test", lambda: spec, True)
    with patch.object(parity, "compile_ptx", return_value=(text, {"first": "first", "second": "second"})):
        return parity.measure(case, (), 30)


class ModuleTest(unittest.TestCase):
    """Multi-entry modules: every launch proved in order, each reading only what earlier
    launches proved and wrote."""

    def test_two_launches_compose(self):
        r = score_two(two_ptx())
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 2, ""))
        r = score_two(two_ptx(), spec=two_spec(output_t=True))     # the intermediate is an output too
        self.assertEqual((r.passed, r.cpu, r.claims), (4, "pass", 2))

    def test_a_wrong_launch_fails_the_module(self):
        for first, second in (("0f3F400000", "0f3F000000"), ("0f3F000000", "0f3F400000")):
            r = score_two(two_ptx(first, second))
            self.assertEqual((r.passed, r.cpu), (3, "fail"))
            self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_launch_order_and_single_writers(self):
        swapped = TWO_SOURCE.replace("launch first", "launch FIRST").replace("launch second", "launch first") \
                            .replace("launch FIRST", "launch second")
        r = score_two(two_ptx(), source=swapped)                   # second reads t before first writes it
        self.assertEqual(r.passed, 3)
        self.assertIn("is read and written", r.reason)
        twice = TWO_SOURCE + "// lemma: launch first grid 1 block 2\n"
        r = score_two(two_ptx(), source=twice)                     # t written by two launches
        self.assertEqual(r.passed, 3)
        self.assertIn("writes no buffer", r.reason)
        only_first = TWO_SOURCE.replace("// lemma: launch second grid 1 block 2\n", "")
        r = score_two(two_ptx(), source=only_first)                # the output is never written
        self.assertEqual(r.passed, 3)
        self.assertIn("no launch writes y", r.reason)

    def test_a_buffer_the_spec_does_not_define_is_refused(self):
        import ints
        import ptx
        import vc
        kernels = ptx.read_module(two_ptx())
        launches = [(kernels["first"], (1,), (2,), {"out": "scratch", "data": "x"})]
        with self.assertRaisesRegex(ints.Unknown, "scratch has no definition"):
            vc.verify_launches(two_spec(), launches, timeout=30)

    def test_inlining_intermediates_avoids_capture(self):
        import numpy as np
        import vc
        v0, v1 = core.IVar("v0"), core.IVar("v1")
        # t1 binds v1 inside; y substitutes its own bound v1 for t1's free v0
        t1 = core.Def("t1", ("v0",), (3,), core.Sum("v1", 4, core.Mul(core.Read("x", (v0, v1)), core.Read("x", (v1, v1)))))
        y = core.Def("y", ("v0",), (3,), core.Sum("v1", 3, core.Mul(core.Read("t1", (v1,)), core.Read("x", (v0, v1)))))
        spec = core.Program([core.Input("x", (4, 4))], [t1, y], ["y"])
        stage = vc.stage_spec(spec, ["y"], ["x"])
        self.assertEqual([d.name for d in stage.defs], ["y"])
        self.assertNotIn("t1", core.reads_of(stage.defs[0].body))
        x = np.random.default_rng(0).standard_normal((4, 4)).astype(np.float32)
        env = {"x": x}
        env["t1"] = core.evaluate(t1, env)
        np.testing.assert_allclose(core.evaluate(stage.defs[0], {"x": x}), core.evaluate(y, env), rtol=1e-5)
        held = vc.stage_spec(spec, ["y"], ["t1"])             # a held intermediate stays a read
        self.assertIn("t1", core.reads_of(held.defs[0].body))
        self.assertIn("t1", [i.name for i in held.inputs])

    def test_read_keeps_single_entry_callers_and_selects_by_name(self):
        import ptx
        with self.assertRaisesRegex(ptx.Unreadable, "expected one supported .entry"):
            ptx.read(two_ptx())
        self.assertEqual(ptx.read(two_ptx(), "second").name, "second")
        self.assertEqual(list(ptx.read_module(two_ptx())), ["first", "second"])
        with self.assertRaisesRegex(ptx.Unreadable, "duplicate entry"):
            ptx.read_module(two_ptx().replace(".entry second", ".entry first"))
        with self.assertRaisesRegex(ptx.Unreadable, "unsupported module text"):
            ptx.read_module(two_ptx().replace(".entry second", ".global .b32 g;\n.entry second"))


# A size parameter and a bounds guard: four threads, three elements.
GUARDED = """
.entry scale(.param .u64 out, .param .u64 data, .param .u32 n) {
.reg .pred %p<2>;
.reg .b32 %r<4>;
.reg .b64 %rd<6>;
ld.param.b64 %rd0, [out];
ld.param.b64 %rd1, [data];
ld.param.u32 %r3, [n];
mov.u32 %r0, %tid.x;
STORE_BEFORE
setp.ge.s32 %p1, %r0, %r3;
@%p1 bra $done;
mul.wide.u32 %rd2, %r0, 4;
add.s64 %rd3, %rd0, %rd2;
add.s64 %rd4, %rd1, %rd2;
ld.global.b32 %r1, [%rd4];
mul.f32 %r2, %r1, 0f3F000000;
st.global.b32 [%rd3], %r2;
$done:
ret;
}
"""


def guarded(**edits):
    import ptx
    text = GUARDED.replace("STORE_BEFORE", edits.pop("before", ""))
    for old, new in edits.items():
        text = text.replace(old, new)
    return ptx.read(text)


def half_spec(n=3):
    i = core.IVar("i")
    y = core.Def("y", ("i",), (n,), core.Mul(core.Read("x", (i,)), core.Const(0.5)))
    return core.Program([core.Input("x", (n,))], [y], ["y"])


def verify_guarded(kernel, n=3, block=4, grid=1):
    import vc
    report = vc.verify(kernel, half_spec(), grid=(grid,), block=(block,),
                       names={"out": "y", "data": "x", "n": n}, loops=[], timeout=30)
    return [(name, result.ok, bool(result.claim)) for name, result, _, _ in report.result]


class GuardTest(unittest.TestCase):
    """Thread-dependent bounds guards and by-value sizes: exact threads, or a refusal."""

    def test_the_guard_proves_for_exactly_the_in_bounds_threads(self):
        self.assertEqual(verify_guarded(guarded()), [("store_0", True, True)])
        # several blocks, i = ctaid * ntid + tid: a full block and part of the next
        multi = guarded(**{"mov.u32 %r0, %tid.x;": "mov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\n"
                           "mov.u32 %r0, %tid.x;\nmad.lo.s32 %r0, %r1, %r2, %r0;"})
        self.assertEqual({(ok, claim) for _, ok, claim in verify_guarded(multi, block=2, grid=2)}, {(True, True)})

    def test_broken_guards_are_refused(self):
        import ints
        cases = {
            "too loose": guarded(**{"setp.ge.s32": "setp.gt.s32"}),          # thread 3 stores y[3]
            "inverted": guarded(**{"@%p1": "@!%p1"}),                       # only thread 3 stores
            "too tight": guarded(**{"setp.ge.s32 %p1, %r0, %r3": "setp.ge.s32 %p1, %r0, 2"}),  # y[2] unwritten
            "every block writes the same elements": None,
            "store before the guard": guarded(before="mul.wide.u32 %rd5, %r0, 4;\nadd.s64 %rd5, %rd0, %rd5;\n"
                                                     "st.global.b32 [%rd5], %r0;"),
        }
        for name, kernel in cases.items():
            with self.subTest(name), self.assertRaises(ints.Unknown):
                if kernel is None:
                    verify_guarded(guarded(), block=2, grid=2)              # i = tid only
                verify_guarded(kernel)
        with self.subTest("size bound too large"), self.assertRaisesRegex(ints.Unknown, "outside"):
            verify_guarded(guarded(), n=4)                                  # x and y have 3 elements

    def test_a_size_parameter_is_read_at_its_declared_width(self):
        import ints
        wide = guarded(**{"ld.param.u32 %r3, [n]": "ld.param.u64 %rd5, [n]"})
        with self.assertRaisesRegex(ints.Unknown, "read as 8 bytes"):
            verify_guarded(wide)
        for bad in (-1, 1 << 32):
            with self.subTest(bad), self.assertRaises(ints.Unknown):
                verify_guarded(guarded(), n=bad)


if __name__ == "__main__":
    unittest.main()
