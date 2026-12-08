"""Typed tensor memory, vector accesses, `setp.*.ftz`, `rintf` and the fast-math `expf`/`logf`.

Each feature has positive cases and the refusals that keep it fail-closed: an access of
another width (type punning), a misaligned element or vector, an index type that cannot
hold the spec's bound, a sign-extending load of a natural past the sign bit, and any
base-2 exp/log other than the exact shapes `--use_fast_math` gives `expf` and `logf`.
"""
import unittest

import numpy as np

from lemma import core
from lemma.core import Fn, Neg, Read
import ints
from ints import Unknown, const, var
import machine
import ptx
import sem
import symbolic
from lower_ptx import lower
from uop import Bits, Refused


def decode(spelling, *args):
    return lower(ptx.Instr(tuple(spelling.split(".")), args, text=spelling))


V4 = ptx.Vector(("%a", "%b", "%c", "%d"))
V2 = ptx.Vector(("%a", "%b"))


# -- setp.*.ftz -----------------------------------------------------------------------------

class FlushedComparisonTest(unittest.TestCase):
    def test_the_real_domain_reads_ftz_as_the_plain_comparison(self):
        dom = symbolic.Terms(ints.Ranges({}))
        x, y = symbolic.F(Read("x", ())), symbolic.F(Read("y", ()))
        for cmp in ("gt", "lt", "ge", "le", "eq", "ne", "gtu", "leu"):
            a, b = {"%a": x, "%b": y}, {"%a": x, "%b": y}
            sem.execute(decode(f"setp.{cmp}.ftz.f32", "%p", "%a", "%b"), a, dom, None)
            sem.execute(decode(f"setp.{cmp}.f32", "%p", "%a", "%b"), b, dom, None)
            self.assertEqual(a["%p"], b["%p"], cmp)
        for flags, ty in ((("ftz",), "f64"), (("approx",), "f32"), (("ftz", "ftz"), "f32")):
            with self.subTest(flags=flags, ty=ty), self.assertRaises(Unknown):
                dom.setp_flags("gt", ty, x, y, flags)

    def test_the_concrete_domain_still_flushes(self):
        regs = {"%a": 1, "%b": 0}                              # the smallest subnormal against 0
        sem.execute(decode("setp.gt.ftz.f32", "%p", "%a", "%b"), regs, Bits(), None)
        self.assertEqual(regs["%p"], 0)
        sem.execute(decode("setp.gt.f32", "%p", "%a", "%b"), regs, Bits(), None)
        self.assertEqual(regs["%p"], 1)


# -- buffer contracts -----------------------------------------------------------------------

class BufferContractTest(unittest.TestCase):
    def test_every_supported_element_type(self):
        c = symbolic.buffer_contract
        for ty, (n, fmt) in {"float": (4, "f32"), "__half": (2, "f16"), "half": (2, "f16"),
                             "__nv_bfloat16": (2, "bf16"), "double": (8, "f64")}.items():
            self.assertEqual(c("x", ty, False), symbolic.Element("real", n, fmt))
        for ty, (n, signed, top) in {"int": (4, True, 1 << 31), "signed char": (1, True, 128),
                                     "unsigned char": (1, False, 256), "short": (2, True, 1 << 15),
                                     "unsigned short": (2, False, 1 << 16)}.items():
            self.assertEqual(c("t", ty, True, top), symbolic.Element("index", n, signed=signed))
            with self.subTest(ty=ty), self.assertRaisesRegex(Unknown, "no bound that fits"):
                c("t", ty, True, top + 1)                     # a natural the type cannot hold
        self.assertEqual(c("x", None, False), symbolic.FLOAT_ELEMENT)     # legacy: no declared types
        self.assertEqual(c("t", None, True, 8), symbolic.INT_ELEMENT)

    def test_no_contract_for_other_types_or_kinds(self):
        for ty, index in (("unsigned", True), ("char", True), ("long", True), ("float", True),
                          ("__half", True), ("int", False), ("unsigned char", False), ("float4", False)):
            with self.subTest(ty=ty, index=index), self.assertRaisesRegex(
                    Unknown, rf"no typed tensor contract for b \({ty}\)"):
                symbolic.buffer_contract("b", ty, index, 8)
        with self.assertRaisesRegex(Unknown, "no bound"):
            symbolic.buffer_contract("t", "int", True, None)


# -- symbolic typed memory ------------------------------------------------------------------

class _Kernel:
    shared = {}
    params = []
    aggregates = ()


# Buffers of every other width, so an access of any width passes sem's width gate and
# reaches the element check in `_split`.
PADS = {"h_pad": "__half", "d_pad": "double", "f_pad": "float"}


def memory(elements, shapes, index=None, pad=True):
    if pad:
        elements = {**PADS, **elements}
        shapes = {**{b: (4,) for b in PADS}, **shapes}
    R = ints.Ranges({"tx": (0, 3), **{"@" + b: (1 << 32, 1 << 44) for b in shapes}})
    m = symbolic.Memory(_Kernel(), {}, {}, shapes, R, symbolic.Terms(R))
    m.elements = {b: symbolic.buffer_contract(b, ty, b in (index or {}), (index or {}).get(b))
                  for b, ty in elements.items()}
    m.index_bounds = dict(index or {})
    return m


def at(buf, nbytes, offset=0):
    return symbolic.I(var("@" + buf) + var("tx") * const(nbytes) + const(offset), 64)


def run(m, spelling, *args, regs=None):
    regs = dict(regs or {})
    sem.execute(decode(spelling, *args), regs, m.dom, m)
    return regs


class TypedMemoryTest(unittest.TestCase):
    tx = core.IVar("tx")

    def test_each_real_width_reads_its_element(self):
        for ty, spelling, n in (("__half", "ld.global.b16", 2), ("__nv_bfloat16", "ld.global.nc.b16", 2),
                                ("float", "ld.global.f32", 4), ("double", "ld.global.b64", 8)):
            m = memory({"x": ty}, {"x": (4,)})
            regs = run(m, spelling, "%v", ptx.Mem("%p", 0), regs={"%p": at("x", n)})
            self.assertEqual(regs["%v"], symbolic.F(Read("x", (self.tx,))), ty)

    def test_another_width_or_a_misaligned_element_is_refused(self):
        for ty, spelling, n, off, why in (
            ("__half", "ld.global.b32", 2, 0, "2-byte elements, accessed as b32"),   # two halves as a float
            ("float", "ld.global.b16", 4, 0, "4-byte elements, accessed as b16"),    # half a float
            ("double", "ld.global.f32", 8, 0, "8-byte elements, accessed as f32"),
            ("__half", "ld.global.b16", 2, 1, "not a multiple of 2"),                 # odd byte
            ("double", "ld.global.b64", 8, 4, "not a multiple of 8"),
        ):
            m = memory({"x": ty}, {"x": (8,)})
            with self.subTest(ty=ty, spelling=spelling), self.assertRaisesRegex(Unknown, why):
                run(m, spelling, "%v", ptx.Mem("%p", off), regs={"%p": at("x", n)})
        # a width no buffer of the launch has is refused before the memory is asked
        m = memory({"x": "float"}, {"x": (8,)}, pad=False)
        with self.assertRaisesRegex(Refused, "access width in ld.global.b16"):
            run(m, "ld.global.b16", "%v", ptx.Mem("%p", 0), regs={"%p": at("x", 4)})

    def test_a_store_moves_one_element_of_the_buffer_width(self):
        m = memory({"y": "__half"}, {"y": (4,)})
        h = symbolic.F(Read("x", ()))
        run(m, "st.global.b16", ptx.Mem("%p", 0), "%h", regs={"%p": at("y", 2), "%h": h})
        self.assertEqual(m.stores, [("global", "y", var("tx"), h)])
        with self.assertRaisesRegex(Unknown, "accessed as b32"):
            run(memory({"y": "__half"}, {"y": (4,)}), "st.global.b32", ptx.Mem("%p", 0), "%h",
                regs={"%p": at("y", 2), "%h": h})
        # a constant bit pattern stored to half memory is the half it encodes
        m = memory({"y": "__half"}, {"y": (4,)})
        run(m, "st.global.b16", ptx.Mem("%p", 0), "%h", regs={"%p": at("y", 2), "%h": symbolic.I(const(0x3800), 16)})
        self.assertEqual(m.stores[0][3], symbolic.F(core.Const(0.5)))

    def test_narrow_index_elements_are_bounded_naturals(self):
        for ty, spelling, n in (("signed char", "ld.global.s8", 1), ("unsigned char", "ld.global.b8", 1),
                                ("unsigned char", "ld.global.u8", 1), ("short", "ld.global.b16", 2),
                                ("unsigned short", "ld.global.u16", 2), ("int", "ld.global.b32", 4)):
            m = memory({"t": ty}, {"t": (4,)}, index={"t": 10})
            v = run(m, spelling, "%v", ptx.Mem("%p", 0), regs={"%p": at("t", n)})["%v"]
            self.assertIsInstance(v, symbolic.I, ty)
            self.assertEqual(m.R.of(v.p), (0, 9), ty)

    def test_index_refusals(self):
        cases = (
            ("unsigned char", 200, "ld.global.s8", 1, "sign-extending s8 load of naturals below 200"),
            ("unsigned short", 40000, "ld.global.s16", 2, "sign-extending s16"),
            ("short", 10, "ld.global.b32", 2, "2-byte elements, accessed as b32"),
            ("int", 10, "ld.global.b16", 4, "4-byte elements, accessed as b16"),
            ("int", 10, "ld.global.f32", 4, "holds 32-bit integers .* loaded as f32"),
            ("unsigned char", 10, "ld.global.f16", 1, "1-byte elements, accessed as f16"),
        )
        for ty, bound, spelling, n, why in cases:
            m = memory({"t": ty}, {"t": (4,)}, index={"t": bound})
            with self.subTest(ty=ty, spelling=spelling), self.assertRaisesRegex(Unknown, why):
                run(m, spelling, "%v", ptx.Mem("%p", 0), regs={"%p": at("t", n)})
        m = memory({"t": "short"}, {"t": (4,)}, index={"t": 10})
        with self.assertRaisesRegex(Unknown, "holds integers"):
            run(m, "st.global.b16", ptx.Mem("%p", 0), "%h",
                regs={"%p": at("t", 2), "%h": symbolic.F(Read("x", ()))})

    def test_without_declared_types_the_legacy_word_contract_holds(self):
        R = ints.Ranges({"tx": (0, 3), "@x": (1 << 32, 1 << 44)})
        m = symbolic.Memory(_Kernel(), {}, {}, {"x": (4,)}, R, symbolic.Terms(R))
        self.assertEqual(run(m, "ld.global.b32", "%v", ptx.Mem("%p", 0), regs={"%p": at("x", 4)})["%v"],
                         symbolic.F(Read("x", (self.tx,))))
        with self.assertRaisesRegex(Refused, "access width in ld.global.b16"):
            run(m, "ld.global.b16", "%v", ptx.Mem("%p", 0), regs={"%p": at("x", 4)})
        self.assertIs(m.fork().elements, m.elements)


class VectorMemoryTest(unittest.TestCase):
    def test_lanes_are_consecutive_elements(self):
        m = memory({"x": "float"}, {"x": (16,)})
        regs = run(m, "ld.global.v4.b32", V4, ptx.Mem("%p", 0), regs={"%p": at("x", 16)})
        got = [regs[r].e for r in V4.regs]
        want = [Read("x", (ints.to_iexpr(var("tx") * const(4) + const(k)),)) for k in range(4)]
        self.assertEqual(got, want)
        self.assertEqual(len(set(want)), 4)
        # v2 of halves at 4-byte steps; v4 of halves at 8-byte steps
        m = memory({"h": "__half"}, {"h": (8,)})
        regs = run(m, "ld.global.v2.b16", V2, ptx.Mem("%p", 0), regs={"%p": at("h", 4)})
        self.assertEqual(regs["%b"].e, Read("h", (ints.to_iexpr(var("tx") * const(2) + const(1)),)))
        m = memory({"h": "__half"}, {"h": (16,)})
        regs = run(m, "ld.global.nc.v4.b16", V4, ptx.Mem("%p", 0), regs={"%p": at("h", 8)})
        self.assertEqual(regs["%d"].e, Read("h", (ints.to_iexpr(var("tx") * const(4) + const(3)),)))

    def test_a_vector_store_is_its_lanes(self):
        m = memory({"y": "float"}, {"y": (16,)})
        vals = {r: symbolic.F(Read("x", (core.IConst(i),))) for i, r in enumerate(V4.regs)}
        run(m, "st.global.v4.f32", ptx.Mem("%p", 16), V4, regs={"%p": at("y", 16), **vals})
        self.assertEqual([(s[2], s[3]) for s in m.stores],
                         [(var("tx") * const(4) + const(4 + k), vals[r]) for k, r in enumerate(V4.regs)])

    def test_misaligned_or_mismatched_vectors_are_refused(self):
        for ty, spelling, vec, stride, off, why in (
            ("float", "ld.global.v4.b32", V4, 4, 0, "16-byte vector access .* misaligned"),    # x + tx
            ("float", "ld.global.v4.b32", V4, 16, 8, "misaligned"),                          # x + 4 tx + 2
            ("float", "ld.global.v2.b32", V2, 4, 0, "8-byte vector access"),
            ("__half", "ld.global.v4.b32", V4, 16, 0, "2-byte elements, accessed as b32"),   # 8 halves as 4 floats
            ("float", "ld.global.v2.b64", V2, 16, 0, "4-byte elements, accessed as b64"),
        ):
            m = memory({"x": ty}, {"x": (64,)})
            with self.subTest(ty=ty, spelling=spelling, stride=stride, off=off), self.assertRaisesRegex(Unknown, why):
                run(m, spelling, vec, ptx.Mem("%p", off), regs={"%p": at("x", stride)})

    def test_a_shared_vector_needs_the_declared_alignment(self):
        for align, ok in ((16, True), (32, True), (8, False), (4, False), (None, False)):
            k = _Kernel()
            k.shared, k.shared_align = {"s": 64}, ({} if align is None else {"s": align})
            R = ints.Ranges({"tx": (0, 3), "&s": (0, 1 << 16)})
            m = symbolic.Memory(k, {}, {}, {"s": (16,)}, R, symbolic.Terms(R))
            m.derive = set()                    # shared contents not derived here: opaque values
            regs = {"%p": symbolic.I(var("&s") + var("tx") * const(16), 32)}
            if ok:
                run(m, "ld.shared.v4.f32", V4, ptx.Mem("%p", 0), regs=regs)
                self.assertEqual(m.derive, {(0, "s")})
            else:
                with self.subTest(align=align), self.assertRaisesRegex(Unknown, f"declared .align {align}"):
                    run(m, "ld.shared.v4.f32", V4, ptx.Mem("%p", 0), regs=regs)

    def test_every_lane_is_bounds_checked(self):
        m = memory({"x": "float"}, {"x": (14,)})            # lanes 12..15 of thread 3: 14, 15 outside
        run(m, "ld.global.v4.b32", V4, ptx.Mem("%p", 0), regs={"%p": at("x", 16)})
        bad = [(b, e, n) for b, e, n in m.bounds if m.R.of(e)[1] >= n]
        self.assertEqual(len(bad), 2)
        for b, e, n in bad:
            with self.assertRaisesRegex(Unknown, "may be outside"):
                symbolic.in_bounds(m.R, b, e, n)


# -- the concrete machine -------------------------------------------------------------------

def nvrtc(source, fast=False):
    import run_parity
    from lemma import clang
    from test_parity import nvrtc_options
    decls = dict(run_parity.SIGNATURE.findall(clang.strip_comments(source)))
    text, _ = run_parity.compile_ptx(source, decls, [*nvrtc_options(), *(["--use_fast_math"] if fast else [])])
    return ptx.read(text)


class MachineTest(unittest.TestCase):
    def test_typed_buffers_replay(self):
        rng = np.random.default_rng(0)
        for ty, dtype in (("signed char", np.int8), ("unsigned char", np.uint8), ("short", np.int16),
                          ("unsigned short", np.uint16), ("int", np.int32)):
            src = ('extern "C" __global__ void f(float* y, const float* t, const %s* ids) '
                   '{ int i = threadIdx.x; y[i] = t[ids[i / 4] * 4 + i %% 4]; }' % ty)
            t = rng.standard_normal(40).astype(np.float32)
            ids = np.array([9, 0, 7], dtype)
            y = np.full(12, np.nan, np.float32)
            machine.launch(nvrtc(src), (1,), (12,), {"f_param_0": y, "f_param_1": t, "f_param_2": ids})
            np.testing.assert_array_equal(y, t.reshape(10, 4)[ids.astype(int)].reshape(-1), ty)
        # a negative signed char is sign-extended by the load, as on the GPU
        src = 'extern "C" __global__ void f(int* y, const signed char* x) { y[threadIdx.x] = x[threadIdx.x]; }'
        y = np.zeros(2, np.int32)
        machine.launch(nvrtc(src), (1,), (2,), {"f_param_0": y, "f_param_1": np.array([-3, 5], np.int8)})
        self.assertEqual(y.tolist(), [-3, 5])

    def test_half_bfloat16_and_double_replay(self):
        src = """#include <cuda_fp16.h>
#include <cuda_bf16.h>
extern "C" __global__ void f(__half* a, const __half* x, __nv_bfloat16* b, const __nv_bfloat16* w,
                             double* d, const double* z) {
    int i = threadIdx.x;
    a[i] = __hmul(x[i], __float2half(0.5f));
    b[i] = __float2bfloat16(__bfloat162float(w[i]) * 2.0f);
    d[i] = z[i] / 4.0 + 1.0;
}"""
        x = np.array([1, -2.5, 3.25, 0.125], np.float16)
        w = (np.array([1.5, -4, 0.25, 8], np.float32).view(np.uint32) >> 16).astype(np.uint16)
        z = np.array([1, 2, 3, 1e-3])
        a, b, d = np.zeros(4, np.float16), np.zeros(4, np.uint16), np.zeros(4)
        machine.launch(nvrtc(src), (1,), (4,), dict(zip((f"f_param_{k}" for k in range(6)), (a, x, b, w, d, z))))
        np.testing.assert_array_equal(a, x * np.float16(0.5))
        np.testing.assert_array_equal((b.astype(np.uint32) << 16).view(np.float32), [3, -8, 0.5, 16])
        np.testing.assert_array_equal(d, z / 4 + 1)

    def test_vectors_replay_and_misalignment_refuses(self):
        good = ('extern "C" __global__ void f(float* y, const float* x) { int i = threadIdx.x; '
                'float4 v = *(const float4*)(x + 4 * i); y[i] = v.x + 2 * v.y + 3 * v.z + 4 * v.w; }')
        x = np.arange(16, dtype=np.float32)
        y = np.zeros(4, np.float32)
        machine.launch(nvrtc(good), (1,), (4,), {"f_param_0": y, "f_param_1": x})
        np.testing.assert_array_equal(y, x.reshape(4, 4) @ np.float32([1, 2, 3, 4]))
        store = ('extern "C" __global__ void f(float* y, const float* x) { int i = threadIdx.x; '
                 '*(float4*)(y + 4 * i) = make_float4(x[i], x[i] + 1.0f, x[i] * 2.0f, x[i] * 3.0f); }')
        y = np.zeros(16, np.float32)
        machine.launch(nvrtc(store), (1,), (4,), {"f_param_0": y, "f_param_1": x})
        np.testing.assert_array_equal(y.reshape(4, 4), [[k, k + 1, 2 * k, 3 * k] for k in range(4)])
        bad = good.replace("x + 4 * i", "x + 4 * i + 1")
        with self.assertRaisesRegex(Refused, "misaligned"):
            machine.launch(nvrtc(bad), (1,), (4,), {"f_param_0": np.zeros(4, np.float32), "f_param_1": x})

    def test_type_punning_refuses(self):
        src = ('#include <cuda_fp16.h>\nextern "C" __global__ void f(float* y, const __half* x) '
               '{ int i = threadIdx.x; y[i] = ((const float*)x)[i]; }')
        with self.assertRaisesRegex(Refused, "another type's bytes"):
            machine.launch(nvrtc(src), (1,), (2,), {"f_param_0": np.zeros(2, np.float32),
                                                     "f_param_1": np.zeros(4, np.float16)})


# -- rintf: cvt.rni.f32.f32 -----------------------------------------------------------------

class RoundToIntegerTest(unittest.TestCase):
    def test_concrete_rounding_modes(self):
        f = Bits.bits
        for spelling, x, want in (("cvt.rni.f32.f32", 2.5, 2.0), ("cvt.rni.f32.f32", 3.5, 4.0),
                                  ("cvt.rni.f32.f32", -2.5, -2.0), ("cvt.rni.f32.f32", 1.4999, 1.0),
                                  ("cvt.rzi.f32.f32", -1.7, -1.0), ("cvt.rmi.f32.f32", -1.2, -2.0),
                                  ("cvt.rpi.f32.f32", 1.2, 2.0), ("cvt.rn.f32.f32", 1.2, 1.2)):
            regs = {"%a": f(x)}
            sem.execute(decode(spelling, "%d", "%a"), regs, Bits(), None)
            self.assertEqual(regs["%d"], f(want), spelling)
        # .ftz flushes a subnormal before rounding: ceil of the smallest subnormal is 0, not 1
        for spelling, want in (("cvt.rpi.ftz.s32.f32", 0), ("cvt.rpi.s32.f32", 1), ("cvt.rpi.ftz.f32.f32", 0),
                               ("cvt.rpi.f32.f32", f(1.0))):
            regs = {"%a": 1}
            sem.execute(decode(spelling, "%d", "%a"), regs, Bits(), None)
            self.assertEqual(regs["%d"], want, spelling)

    def test_the_real_reading_refuses_rounding_to_an_integer(self):
        dom = symbolic.Terms(ints.Ranges({}))
        for spelling in ("cvt.rni.f32.f32", "cvt.rzi.ftz.s32.f32", "cvt.rmi.f32.f32"):
            with self.subTest(spelling=spelling), self.assertRaises(Unknown):
                sem.execute(decode(spelling, "%d", "%a"), {"%a": symbolic.F(Read("x", ()))}, dom, None)

    def test_the_runtime_as_index_kernel_lowers(self):
        import run_parity
        from lemma.gpu import _AS_INDEX
        for fast in (False, True):
            k = nvrtc(_AS_INDEX, fast)
            for block in k.blocks.values():
                for ins in block.instrs:
                    run_parity.lower(ins)
        # and replays as rintf, clamped to [0, bound), in both builds
        x = np.array([-1.5, 0.4, 2.5, 3.5, 7.6, 1e30], np.float32)
        for fast in (False, True):
            out = np.zeros(6, np.int32)
            machine.launch(nvrtc(_AS_INDEX, fast), (1,), (8,), {
                "lemma_as_index_param_0": out, "lemma_as_index_param_1": x,
                "lemma_as_index_param_2": 6, "lemma_as_index_param_3": 7})
            self.assertEqual(out.tolist(), [0, 0, 2, 4, 6, 6], fast)


# -- expf / logf under --use_fast_math ------------------------------------------------------

LOG2E, LN2 = ("f32", 0x3FB8AA3B), ("f32", 0x3F317218)


class FastMathTest(unittest.TestCase):
    def run_two(self, first, second, k, swap=False):
        dom = symbolic.Terms(ints.Ranges({}))
        regs = {"%a": symbolic.F(Read("x", ()))}
        args = ("%a", k) if not swap else (k, "%a")
        if first.startswith("mul"):
            sem.execute(decode(first, "%t", *args), regs, dom, None)
            sem.execute(decode(second, "%d", "%t"), regs, dom, None)
        else:
            sem.execute(decode(first, "%t", "%a"), regs, dom, None)
            sem.execute(decode(second, "%d", *(("%t", k) if not swap else (k, "%t"))), regs, dom, None)
        return regs["%d"].e

    def test_expf_and_logf(self):
        x = Read("x", ())
        for swap in (False, True):
            self.assertEqual(self.run_two("mul.ftz.f32", "ex2.approx.ftz.f32", LOG2E, swap), Fn("exp", x))
            self.assertEqual(self.run_two("mul.ftz.f32", "ex2.approx.ftz.f32", ("f32", 0xBFB8AA3B), swap),
                             Fn("exp", Neg(x)))                                     # expf(-x)
            self.assertEqual(self.run_two("lg2.approx.ftz.f32", "mul.ftz.f32", LN2, swap), Fn("log", x))
        self.assertEqual(self.run_two("mul.f32", "ex2.approx.f32", LOG2E), Fn("exp", x))
        self.assertEqual(self.run_two("lg2.approx.f32", "mul.rn.f32", LN2), Fn("log", x))

    def test_other_base_2_forms_are_refused(self):
        for first, second, k in (("mul.ftz.f32", "ex2.approx.ftz.f32", ("f32", 0x3FB8AA3C)),   # off by one ulp
                                 ("mul.ftz.f32", "ex2.approx.ftz.f32", LN2),
                                 ("lg2.approx.ftz.f32", "mul.ftz.f32", ("f32", 0x3F317219)),
                                 ("lg2.approx.ftz.f32", "mul.ftz.f32", LOG2E),
                                 ("lg2.approx.ftz.f32", "add.ftz.f32", LN2),              # lg2 x + ln 2
                                 ("lg2.approx.ftz.f32", "mul.rz.f32", LN2)):
            with self.subTest(first=first, second=second, k=k), self.assertRaisesRegex(Unknown, "base-2 exp or log"):
                self.run_two(first, second, k)
        dom = symbolic.Terms(ints.Ranges({}))
        regs = {"%a": symbolic.F(Read("x", ()))}
        with self.assertRaisesRegex(Unknown, "base-2 exp or log"):
            sem.execute(decode("ex2.approx.ftz.f32", "%d", "%a"), dict(regs), dom, None)
        sem.execute(decode("lg2.approx.ftz.f32", "%t", "%a"), regs, dom, None)      # kept apart ...
        with self.assertRaisesRegex(Unknown, "base-2 exp or log"):
            regs["%t"].e                                                         # ... and read by nothing else
        R = ints.Ranges({"tx": (0, 3), "@y": (1 << 32, 1 << 44)})
        m = symbolic.Memory(_Kernel(), {}, {}, {"y": (4,)}, R, dom)
        with self.assertRaisesRegex(Unknown, "base-2 exp or log"):
            sem.execute(decode("st.global.f32", ptx.Mem("%p", 0), "%t"),
                        {**regs, "%p": symbolic.I(var("@y") + var("tx") * const(4), 64)}, dom, m)

    def test_nvrtc_fast_math_probes_read_as_exp_and_log(self):
        for fn, want in (("expf", "exp"), ("logf", "log"), ("expf(-", "exp")):
            arg = "-x[0])" if fn.endswith("(-") else "x[0])"
            src = f'extern "C" __global__ void f(float* y, const float* x) {{ y[0] = {fn.rstrip("(-")}({arg}; }}'
            k = nvrtc(src, fast=True)
            R = ints.Ranges({"@y": (1 << 32, 1 << 44), "@x": (1 << 32, 1 << 44)})
            dom = symbolic.Terms(R)
            params = {p: symbolic.I(var("@" + b), 64) for (p, _), b in zip(k.params, "yx")}
            m = symbolic.Memory(k, {}, params, {"y": (1,), "x": (1,)}, R, dom)
            paths = symbolic.explore(k, k.entry, {}, set(), lambda: m)
            (path,) = paths
            (store,) = path.stores
            x = Read("x", (core.IConst(0),))
            self.assertEqual(store[3].e, Fn(want, Neg(x) if fn.endswith("(-") else x), fn)

    def test_default_mode_expf_stays_refused(self):
        k = nvrtc('extern "C" __global__ void f(float* y, const float* x) { y[0] = expf(x[0]); }')
        R = ints.Ranges({"@y": (1 << 32, 1 << 44), "@x": (1 << 32, 1 << 44)})
        dom = symbolic.Terms(R)
        params = {p: symbolic.I(var("@" + b), 64) for (p, _), b in zip(k.params, "yx")}
        m = symbolic.Memory(k, {}, params, {"y": (1,), "x": (1,)}, R, dom)
        with self.assertRaises(Unknown):                  # cvt.sat, fma.rm and shl on float bits
            symbolic.explore(k, k.entry, {}, set(), lambda: m)


# -- the parity pipeline --------------------------------------------------------------------

def vc_has_typed_memory():
    """Whether vc.verify builds typed memory (calls symbolic.buffer_contract)."""
    import vc
    return "buffer_contract" in vc.verify.__code__.co_names


class ParityTest(unittest.TestCase):
    """The shipped dtype and float4 fixtures through compile, lower, replay and (with the vc
    hook that passes `elements` to the memory) Bend."""

    def measure(self, label):
        import sys
        import parity_cases
        import run_parity
        from test_parity import nvrtc_options
        if str(parity_cases.ROOT / "tests") not in sys.path:
            sys.path.insert(0, str(parity_cases.ROOT / "tests"))
        case, = (c for c in parity_cases.fixture_cases() if c.name.endswith("::" + label))
        return run_parity.measure(case, nvrtc_options(), 60)

    def test_float4_dot_proves(self):
        r = self.measure("DOT")
        self.assertEqual((r.passed, r.cpu, r.claims, r.reason), (4, "pass", 1, ""))

    def test_wrong_float4_products_are_refused(self):
        # DOT is symmetric under some lane permutations, so its proof alone cannot show the
        # lanes are in order: each wrong variant must fail the proof
        import parity_cases
        import run_parity
        import test_float4 as f4
        from test_parity import nvrtc_options
        for what, (old, new) in f4.WRONG.items():
            with self.subTest(what=what):
                case = parity_cases.Case(what, f4.DOT.replace(old, new), "test", f4.dot_spec, True)
                r = run_parity.measure(case, nvrtc_options(), 60)
                # refused by the proof, or earlier: a lane left unused gets a `.pragma
                # "used_bytes_mask"` the PTX reader does not read
                self.assertEqual(r.claims, 0, r.reason)
                self.assertEqual(r.passed, 1 if "used_bytes_mask" in r.reason else 3, r.reason)

    def test_typed_fixtures_replay_and_pass_the_contract(self):
        for label in ("HALF_DOT", "LOOKUP[unsigned char]", "LOOKUP[short]",
                      "test_conversions_between_floating_types_are_the_identity[5]"):
            with self.subTest(label=label):
                r = self.measure(label)
                self.assertEqual(r.cpu, "pass", r.cpu_reason)
                self.assertNotIn("no typed tensor contract", r.reason)
                if vc_has_typed_memory():
                    self.assertEqual((r.passed, r.claims), (4, 1), r.reason)


if __name__ == "__main__":
    unittest.main()
