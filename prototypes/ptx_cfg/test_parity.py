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


def nvrtc_options():
    from pathlib import Path
    import cupy
    options = ["--std=c++14", "--gpu-architecture=compute_120"]
    if cupy.cuda.get_cuda_path():
        options.append("-I" + str(Path(cupy.cuda.get_cuda_path()) / "include"))
    return options


def nvrtc_ptx(source):
    from lemma import clang
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(source)))
    return parity.compile_ptx(source, decls, nvrtc_options())[0]


def compiled(source, spec, name="case"):
    """The whole pipeline on NVRTC's PTX for `source`: compile, parse, lower, prove, replay."""
    return parity.measure(parity.Case(name, source, "test", lambda: spec, True), nvrtc_options(), 30)


# A gather through a bounded index tensor: y[r, c] = table[tokens[r], c].
GATHER = """// lemma: launch gather grid 1 block 12
__global__ void gather(float* y, const float* table, const TOKENS* tokens) {
    unsigned i = threadIdx.x;
    y[i] = table[tokens[i / 4] * 4 + COLUMN];
}
"""


def gather_spec(bound=8):
    r, c = core.IVar("r"), core.IVar("c")
    y = core.Def("y", ("r", "c"), (3, 4), core.Read("table", (core.IRead("tokens", (r,)), c)))
    return core.Program([core.Input("table", (8, 4)), core.Input("tokens", (3,), "index", bound)], [y], ["y"])


def gather(tokens="int", column="i % 4"):
    return GATHER.replace("TOKENS", tokens).replace("COLUMN", column)


class IndexMemoryTest(unittest.TestCase):
    """Integer index tensors: a load is a natural below the spec's bound, read back as
    `IRead`; the bound must keep every gather in bounds, and the types must match."""

    def test_a_bounded_gather_proves(self):
        r = compiled(gather(), gather_spec())
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))

    def test_an_index_bound_past_the_table_is_refused(self):
        r = compiled(gather(), gather_spec(bound=9))      # tokens may name row 8 of 8
        self.assertEqual(r.passed, 3)
        self.assertRegex(r.reason, r"table: element .* may be outside \[0, 32\)")

    def test_a_wrong_gather_index_is_refused(self):
        r = compiled(gather(column="(i + 1) % 4"), gather_spec())
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_a_wrong_buffer_type_is_refused(self):
        r = compiled(gather(tokens="unsigned"), gather_spec())    # an index tensor as unsigned memory
        self.assertEqual(r.passed, 3)
        self.assertIn("no typed tensor contract for tokens (unsigned)", r.reason)
        spec = gather_spec()                                       # int memory for a real input
        spec.inputs[0] = core.Input("table", (8, 4), "index", 8)
        r = compiled(gather(), spec)
        self.assertEqual(r.passed, 3)
        self.assertIn("no typed tensor contract for table (float)", r.reason)

    def test_a_scatter_through_an_index_is_refused(self):
        source = GATHER.replace("TOKENS", "int").replace("y[i] = table[tokens[i / 4] * 4 + COLUMN];",
                                                          "y[(tokens[i / 4] & 1) * 4 + i % 4] = table[i];")
        r = compiled(source, gather_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("depends on loaded index data (a scatter)", r.reason)

    def test_a_box_reads_the_value_before_it_shifts(self):
        import ints
        import vc
        # threads 8..15 as the box tx + 8, tx in 0..7: tx // 8 there is 1, not 0
        R = ints.Ranges({"tx": (0, 15)})
        R.data_var("tokens", ints.const(0), 8)                    # a data atom, as in a gather
        Rb = R.narrowed({"tx": (0, 7)})
        e = core.Read("table", (core.IBin("//", core.IVar("tx"), core.IConst(8)),))
        got = vc._subst_expr(e, {"tx": ints.var("tx") + ints.const(8)}, R, Rb)
        self.assertEqual(got, core.Read("table", (core.IConst(1),)))

    def test_a_split_gather_proves_only_its_own_columns(self):
        source = """// lemma: launch g grid 1 block 16
__global__ void g(float* y, float* z, const float* table, const int* tokens) {
    unsigned i = threadIdx.x;
    y[i] = table[tokens[0] * 4 + i / 8];
    if (i >= 8) z[i % 8] = table[tokens[0] * 4 + 3];
}
"""
        def spec(column):
            v = core.IVar("v")
            tok = core.IRead("tokens", (core.IConst(0),))
            y = core.Def("y", ("v",), (16,), core.Read("table", (tok, column(v))))
            z = core.Def("z", ("v",), (8,), core.Read("table", (tok, core.IConst(3))))
            return core.Program([core.Input("table", (8, 4)), core.Input("tokens", (1,), "index", 8)], [y, z], ["y", "z"])
        r = compiled(source, spec(lambda v: core.IBin("//", v, core.IConst(8))))
        self.assertEqual((r.passed, r.cpu, r.reason), (4, "pass", ""))
        r = compiled(source, spec(lambda v: core.IConst(0)))     # threads 8..15 read column 1
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        self.assertRegex(r.reason, "store_[0-9]+: (bend rejected|Bend returned no derived claim)")

    def test_the_verifier_checks_the_types_itself(self):
        import ints
        import ptx
        import run_parity
        import vc
        from lemma import clang
        source = gather()
        decls = dict(run_parity.SIGNATURE.findall(clang.strip_comments(source)))
        text, symbols = run_parity.compile_ptx(source, decls, nvrtc_options())
        kernel = ptx.read(text)
        p = [name for name, _ in kernel.params]
        names = {p[0]: "y", p[1]: "table", p[2]: "tokens"}
        launch = [(kernel, (1,), (12,), names)]
        with self.assertRaisesRegex(ints.Unknown, "tokens is passed as float"):
            vc.verify_launches(gather_spec(), launch, timeout=30, types={"y": "float", "table": "float", "tokens": "float"})
        with self.assertRaisesRegex(ints.Unknown, "no bound"):
            vc.verify_launches(gather_spec(bound=None), launch, timeout=30)
        # an index tensor loaded as a float is refused at the load
        floaty = kernel_from(text.replace("ld.global.b32 \t%r", "ld.global.f32 \t%r", 1))
        with self.assertRaisesRegex(ints.Unknown, "tokens holds 32-bit integers .* loaded as f32"):
            vc.verify_launches(gather_spec(), [(floaty, (1,), (12,), names)], timeout=30)


def kernel_from(text):
    import ptx
    return ptx.read(text)


# Shared memory across one barrier: the contents are derived from the stores before it.
SHARED = """// lemma: launch roll grid 1 block 32
__global__ void roll(float* y, const float* x) {
    __shared__ float s[32];
    int i = threadIdx.x;
    WRITE
    BARRIER
    y[i] = s[READ];
}
"""


def shared(write="s[i] = x[i] * 3.0f;", barrier="__syncthreads();", read="(i + 1) % 32"):
    return SHARED.replace("WRITE", write).replace("BARRIER", barrier).replace("READ", read)


def roll_spec(step=1, n=32):
    i = core.IVar("i")
    at = core.IBin("%", core.IBin("+", i, core.IConst(step)), core.IConst(n))
    y = core.Def("y", ("i",), (32,), core.Mul(core.Read("x", (at,)), core.Const(3.0)))
    return core.Program([core.Input("x", (32,))], [y], ["y"])


class SharedPhaseTest(unittest.TestCase):
    """Shared arrays without a hand-written invariant: what a phase reads is what the one
    thread that stored each element in the phase before stored."""

    def test_derived_contents_prove(self):
        r = compiled(shared(), roll_spec())
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))
        # a guarded writer: half the threads store, every thread reads
        r = compiled(shared(write="if (i < 16) s[i] = x[i] * 3.0f;", read="i % 16"), half_roll_spec())
        self.assertEqual((r.passed, r.cpu, r.reason), (4, "pass", ""))

    def test_a_missing_barrier_is_refused(self):
        r = compiled(shared(barrier=""), roll_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("is loaded and stored in phase 0", r.reason)

    def test_an_unwritten_element_is_refused(self):
        r = compiled(shared(write="if (i < 31) s[i] = x[i] * 3.0f;"), roll_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("no single thread stored in phase 0", r.reason)

    def test_a_duplicate_writer_is_refused(self):
        r = compiled(shared(write="s[i % 16] = x[i] * 3.0f;", read="i % 16"), half_roll_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("stored by more than one thread in phase 0 (duplicate writers)", r.reason)
        r = compiled(shared(write="s[0] = x[0];"), roll_spec())          # 32 writers of s[0]
        self.assertEqual(r.passed, 3)
        self.assertIn("duplicate writers", r.reason)

    def test_a_wrong_read_is_refused(self):
        r = compiled(shared(read="(i + 2) % 32"), roll_spec())
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_a_read_of_an_array_never_stored_is_refused(self):
        # nvcc drops a load of shared memory nothing stores; delete the store from the PTX
        source = shared()
        text = nvrtc_ptx(source)
        store = next(line for line in text.splitlines() if "st.shared" in line)
        case = parity.Case("roll", source, "test", lambda: roll_spec(), True)
        with patch.object(parity, "compile_ptx", return_value=(text.replace(store, ""), {"_Z4rollPfPKf": "roll"})):
            r = parity.measure(case, (), 30)
        self.assertEqual(r.passed, 3)
        self.assertIn("no earlier phase stores it (an uninitialized read)", r.reason)

    def test_a_barrier_under_a_thread_dependent_branch_is_refused(self):
        source = shared(write="s[i] = x[i] * 3.0f; if (i < 16) __syncthreads();", barrier="")
        r = compiled(source, roll_spec())
        self.assertEqual(r.passed, 3)
        self.assertIn("different barriers", r.reason)


def half_roll_spec():
    i = core.IVar("i")
    at = core.IBin("%", i, core.IConst(16))
    y = core.Def("y", ("i",), (32,), core.Mul(core.Read("x", (at,)), core.Const(3.0)))
    return core.Program([core.Input("x", (32,))], [y], ["y"])


# The shipped `embed` pairs at 2 rows: for `int i`, nvcc writes i / 896 as mul.hi.s32 by the
# negative immediate -1840700269, the dividend added back, shr.s32 9 plus the sign bit, and
# i / 1024 in the sign-shift form; i % d is i - (i / d) d (with and.b32 -1024 for 1024).
EMBED = """// lemma: launch embed grid GRID block 256
__global__ void embed(float* y, const float* table, const int* tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = table[tokens[i / DIVISOR] * ROW + i % MODULUS];
}
"""


def embed(d=896, w=None, m=None):
    w = w or d
    return (EMBED.replace("GRID", str(2 * w // 256)).replace("DIVISOR", str(d)).replace("ROW", str(w))
            .replace("MODULUS", str(m or d)))


def embed_spec(w=896):
    r, c = core.IVar("r"), core.IVar("c")
    y = core.Def("y", ("r", "c"), (2, w), core.Read("table", (core.IRead("tokens", (r,)), c)))
    return core.Program([core.Input("table", (4, w)), core.Input("tokens", (2,), "index", 4)], [y], ["y"])


def edited(source, spec, old, new):
    """The pipeline on NVRTC's PTX for `source` with one instruction text replaced."""
    from lemma import clang
    decls = dict(parity.SIGNATURE.findall(clang.strip_comments(source)))
    text, symbols = parity.compile_ptx(source, decls, nvrtc_options())
    assert text.count(old) == 1, old
    with patch.object(parity, "compile_ptx", return_value=(text.replace(old, new), symbols)):
        return parity.measure(parity.Case("case", source, "test", lambda: spec, True), (), 30)


class SignedDivisionTest(unittest.TestCase):
    """bitproof.py proves nvcc's signed division and remainder by a constant in Bend
    (f_mulhis, f_sub, Magic.bend); a wrong divisor or multiplier is refused."""

    def test_division_by_896_through_a_negative_multiplier_proves(self):
        self.assertIn("mul.hi.s32", nvrtc_ptx(embed()))
        r = compiled(embed(), embed_spec())
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))

    def test_division_by_1024_in_the_sign_shift_form_proves(self):
        self.assertIn("and.b32", nvrtc_ptx(embed(1024)))
        r = compiled(embed(1024), embed_spec(1024))
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))

    def test_a_wrong_divisor_is_refused(self):
        r = compiled(embed(895, 896), embed_spec())             # i / 895 and i % 895 for rows of 896
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        self.assertIn("tokens: element (256*bx + tx // 895) may be outside [0, 2)", r.reason)
        r = compiled(embed(897, 896, 896), embed_spec())        # in bounds, the wrong row at i = 896
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        self.assertRegex(r.reason, "store_0: (bend rejected|Bend returned no derived claim)")

    def test_a_wrong_multiplier_is_refused(self):
        r = edited(embed(), embed_spec(), "-1840700269", "-1840700270")    # wrong from i = 896
        self.assertEqual((r.passed, r.cpu), (3, "fail"))
        # no magic law for it, so i / 896 stays (i m // 2^32) // 512 and i % 896 no remainder
        self.assertIn("negative coefficient", r.reason)

    def test_a_high_word_without_the_add_back_is_refused(self):
        source = embed()
        text = nvrtc_ptx(source)
        add = next(line.strip() for line in text.splitlines() if line.strip().startswith("add.s32"))
        dest, high, _ = add.removeprefix("add.s32").replace(";", "").replace(",", " ").split()
        r = edited(source, embed_spec(), add, f"add.s32 {dest}, {high}, 0;")
        self.assertEqual(r.passed, 3)
        self.assertIn("negative immediate", r.reason)


if __name__ == "__main__":
    unittest.main()
