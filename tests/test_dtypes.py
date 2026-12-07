"""Every floating type holds reals.

The proof is about real numbers, so float, half, bfloat16 and double CUDA, and f32, f16, bf16
and FP8 StableHLO, are read as the same reals, and a conversion between two of them is the
identity: the rounding it does is not what the proof is about. What stays typed is memory: a
buffer is never read as another type's bytes, one buffer holds one element type in every
kernel that takes it, and a literal is read only as the number it is. Integers are unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from lemma import clang, core, gpu, kernels, prove
from lemma.core import Const, Def, IRead, IVar, Input, Mul, Program, Read

sys.path.insert(0, str(Path(__file__).parent))
from test_float4 import SCALAR, dot_spec  # noqa: E402

needs_clang = pytest.mark.skipif(not clang.available(), reason="libclang is not installed")
needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")


# -- CUDA ------------------------------------------------------------------------------------

HALF_DOT = """\
#include <cuda_fp16.h>
#include <cuda_bf16.h>
// lemma: launch f grid 3 block 2
__device__ __half mul(__half a, __half b) { return __hmul(a, b); }
__global__ void f(float* ret, const __half* x, const __nv_bfloat16* w) {
    int o = blockIdx.x;
    int t = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 2; c++) {
        __half acc = __float2half(0.0f);
        for (int k = 0; k < 4; k++) {
            acc = __hadd(acc, mul(x[t * 8 + c * 4 + k], __float2half(__bfloat162float(w[o * 8 + c * 4 + k]))));
        }
        s += __half2float(acc);
    }
    ret[t * 3 + o] = s;
}
"""


def half_spec():
    i = IVar("i")
    return Program([Input("x", (8,))], [Def("ret", ("i",), (8,), Mul(Read("x", (i,)), Const(0.5)))], ["ret"])


def lift_one(body: str, head: str = "#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"):
    return kernels.lift(head + "// lemma: launch f grid 1 block 8\n" + body, half_spec())


@needs_clang
def test_a_half_and_bfloat16_kernel_computes_the_float_kernels_reals():
    spec = dot_spec()
    half, plan = kernels.lift(HALF_DOT, spec)
    one, _ = kernels.lift(SCALAR, spec)
    assert plan.elements == {"ret": "float", "x": "half", "w": "bfloat16"}
    rng = np.random.default_rng(0)
    data = {"x": rng.normal(size=(2, 8)), "w": rng.normal(size=(3, 8))}
    np.testing.assert_allclose(core.run(half, data)["ret"], core.run(one, data)["ret"], rtol=1e-6)


@needs_clang
@needs_bend
def test_a_half_and_bfloat16_kernel_is_proved_against_the_float_spec(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = dot_spec()
    cand, _ = kernels.lift(HALF_DOT, spec)
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason


@needs_clang
@pytest.mark.parametrize("body", [
    "__global__ void f(float* ret, const float* x) { int i = threadIdx.x; ret[i] = x[i] * 0.5f; }",
    "__global__ void f(__half* ret, const __half* x) { int i = threadIdx.x; ret[i] = x[i] * __float2half(0.5f); }",
    "__global__ void f(float* ret, const float* x) { int i = threadIdx.x; "
    "ret[i] = __half2float(__float2half_rn(x[i])) * 0.5f; }",
    "__global__ void f(float* ret, const float* x) { int i = threadIdx.x; "
    "ret[i] = __bfloat162float(__float2bfloat16(x[i])) * __bfloat162float(__float2bfloat16_rn(0.5f)); }",
    "__global__ void f(float* ret, const __nv_bfloat16* x) { int i = threadIdx.x; ret[i] = (float)x[i] * 0.5f; }",
    "__global__ void f(double* ret, const double* x) { int i = threadIdx.x; ret[i] = x[i] / 2.0; }",
    "__global__ void f(float* ret, const half* x) { int i = threadIdx.x; double d = x[i]; ret[i] = d * 0.5; }",
    "__global__ void f(float* ret, const float* x) { int i = threadIdx.x; __half h = x[i]; "
    "ret[i] = __half2float(__hmul(h, __float2half(0.5f))); }",
])
def test_conversions_between_floating_types_are_the_identity(body):
    prog, _ = lift_one(body)
    assert prog.text() == half_spec().text()


@needs_clang
def test_half_arithmetic_is_the_float_arithmetic_it_rounds():
    body = ("__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; "
            "__half a = __hsub(__hfma(x[i], x[i], x[i]), __hneg(x[i])); "
            "ret[i] = __half2float(__hdiv(__hmax(a, __hmin(a, hsqrt(hexp(hlog(a))))), x[i])); }")
    prog, _ = lift_one(body)
    ref, _ = lift_one("__global__ void f(float* ret, const float* x) { int i = threadIdx.x; "
                      "float a = fmaf(x[i], x[i], x[i]) - -x[i]; "
                      "ret[i] = fmaxf(a, fminf(a, sqrtf(expf(logf(a))))) / x[i]; }")
    assert prog.text().replace("ret", "_") == ref.text().replace("ret", "_")


@needs_clang
@pytest.mark.parametrize("body, why", [
    # another type's bytes
    ("__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; ret[i] = ((const float*)x)[i] * 0.5f; }",
     "conversion"),
    ("__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; "
     "float4 v = *(const float4*)(x + 0); ret[i] = v.x * 0.5f; }", "float4"),
    # NVRTC also sees the header's hcos(__half), an exact match that clang is not shown
    ("__device__ float hcos(float a) { return a; }\n"
     "__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; ret[i] = hcos(x[i]) * 0.5f; }",
     "own type"),
    # clang's own names for the types are not CUDA's
    ("__global__ void f(float* ret, const __fp16* x) { int i = threadIdx.x; ret[i] = x[i] * 0.5f; }", "reserved"),
    # floats are still not indices, nor indices floats
    ("__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; int k = (int)x[i]; ret[i] = x[i] * 0.5f; }",
     "FloatingToIntegral"),
])
def test_what_is_not_the_same_reals_is_refused(body, why):
    with pytest.raises(clang.Reject, match=why):
        lift_one(body)


@needs_clang
def test_only_the_half_and_bfloat16_headers_are_included():
    body = "__global__ void f(float* ret, const float* x) { int i = threadIdx.x; ret[i] = x[i] * 0.5f; }"
    with pytest.raises(clang.Reject, match="preprocessor"):
        lift_one(body, head="#include <stdio.h>\n")
    with pytest.raises(clang.Reject, match="preprocessor"):
        lift_one(body, head="#include <cuda_fp16.h> /*\n*/ #define X 1\n")
    with pytest.raises(clang.Reject, match="reserved"):
        lift_one(body, head="#define half float\n")


@needs_clang
def test_one_buffer_holds_one_element_type():
    two = """\
#include <cuda_bf16.h>
// lemma: launch g grid 1 block 8
// lemma: launch f grid 1 block 8
__global__ void g(__nv_bfloat16* t, const float* x) { int i = threadIdx.x; t[i] = __float2bfloat16(x[i]); }
__global__ void f(float* ret, const T* t) { int i = threadIdx.x; ret[i] = (float)t[i] * 0.5f; }
"""
    with pytest.raises(clang.Reject, match="holds bfloat16 elements"):
        kernels.lift(two.replace("T*", "float*"), half_spec())
    prog, plan = kernels.lift(two.replace("T*", "__nv_bfloat16*"), half_spec())
    assert plan.elements == {"t": "bfloat16", "x": "float", "ret": "float"}


@needs_clang
def test_the_launcher_refuses_buffers_it_does_not_allocate():
    pytest.importorskip("cupy")
    src = ("#include <cuda_fp16.h>\n// lemma: launch f grid 1 block 8\n"
           "__global__ void f(float* ret, const __half* x) { int i = threadIdx.x; ret[i] = __half2float(x[i]) * 0.5f; }")
    prog, plan = kernels.lift(src, half_spec())
    with pytest.raises(NotImplementedError, match="x as half"):
        gpu.GpuProgram(src, prog, plan=plan)


# -- StableHLO --------------------------------------------------------------------------------

def _xla():
    jax = pytest.importorskip("jax")
    from lemma import stablehlo, xla
    return jax, jax.numpy, stablehlo, xla


def test_stablehlo_of_any_floating_type_is_the_f32_programs_reals():
    jax, jnp, stablehlo, xla = _xla()

    def f(x, w):
        return jax.nn.relu(x @ w) * 0.5

    def low(x, w):
        h = x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)
        h = jax.nn.relu(h.astype(jnp.float16)).astype(jnp.float8_e4m3fn)
        return h.astype(jnp.float32) * 0.5

    def read(fn, dtype):
        s = [jax.ShapeDtypeStruct((4, 8), dtype), jax.ShapeDtypeStruct((8, 3), dtype)]
        with jax.default_matmul_precision("highest"):
            return xla.read_reference(jax.jit(fn).lower(*s).as_text())[0].text()

    assert read(f, jnp.float32) == read(low, jnp.float32) == read(f, jnp.bfloat16) == read(f, jnp.float16)


def test_stablehlo_integers_of_any_width_are_indices():
    jax, jnp, stablehlo, xla = _xla()

    def lookup(table, ids):
        return jnp.take(table, ids, axis=0) * 2.0

    def read(dtype, bound):
        s = [jax.ShapeDtypeStruct((10, 4), jnp.float32), jax.ShapeDtypeStruct((6,), dtype)]
        return xla.read_reference(jax.jit(lookup).lower(*s).as_text(), {"arg1": bound})[0].text()

    assert read(jnp.int8, 10) == read(jnp.uint8, 10) == read(jnp.int16, 10) == read(jnp.int32, 10)
    with pytest.raises(stablehlo.Reject, match="does not hold every index below 200"):
        read(jnp.int8, 200)
    # an index that may pass its type's top wraps around to another element
    s = [jax.ShapeDtypeStruct((300,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.int8)]
    with pytest.raises(stablehlo.Reject, match="wraps around"):
        text = jax.jit(lambda table, ids: jnp.take(table, ids * 3)).lower(*s).as_text()
        xla.read_reference(text, {"arg1": 100})
    # integers are still not turned into numbers
    s = [jax.ShapeDtypeStruct((4,), jnp.int8)]
    with pytest.raises(stablehlo.Reject, match="indices into numbers"):
        xla.read_reference(jax.jit(lambda i: i.astype(jnp.float32)).lower(*s).as_text(), {"arg0": 4})


@needs_bend
def test_a_bfloat16_candidate_is_proved_equal_to_an_f32_reference():
    jax, jnp, _, xla = _xla()

    def ref(x, w):
        return (x @ w).sum(axis=0) / 4.0

    def cand(x, w):
        y = (x.astype(jnp.bfloat16) @ w.astype(jnp.float16).astype(jnp.bfloat16)).sum(axis=0)
        return (y * jnp.bfloat16(0.25)).astype(jnp.float32)

    pair = xla.prove_pair(ref, cand, {"x": ((4, 8), "real"), "w": ((8, 3), "real")})
    assert pair.result.ok and pair.result.claim is not None


def test_jit_at_other_floating_types_stays_jax_jit():
    jax, jnp, _, _ = _xla()
    import lemma.jax as ljax

    def f(x):
        return x * 2.0

    fast = ljax.jit(f)
    x = jnp.ones((4,), jnp.bfloat16)
    with pytest.warns(UserWarning, match="bfloat16"):
        out = fast(x)
    assert out.dtype == jnp.bfloat16 and float(out[0]) == 2.0


def test_jit_reads_numpy_float64_arguments_as_jax_does():
    jax, jnp, _, _ = _xla()
    import warnings
    import lemma.jax as ljax

    fast = ljax.jit(lambda x: x * 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = fast(np.ones(4))                  # float32 to JAX, with x64 off
    assert out.dtype == jnp.float32
    assert "float32 only" not in next(iter(fast.specs.values())).note


@needs_bend
def test_a_candidate_that_returns_bfloat16_is_proved_but_not_run():
    jax, jnp, _, xla = _xla()
    from lemma import verify
    spec = Program([Input("x", (4,))], [Def("out", ("i",), (4,), Mul(Read("x", (IVar("i"),)), Const(2.0)))],
                   ["out"])
    with pytest.raises(verify.Rejected, match="returns tensor<4xbf16>"):
        xla.prove(spec, lambda x: (x * 2.0).astype(jnp.bfloat16), ["x"])
    assert xla.prove(spec, lambda x: (x.astype(jnp.bfloat16) * 2.0).astype(jnp.float32), ["x"]).result.ok


def test_python_tensors_of_any_floating_type_are_reals():
    import lemma as lm
    for dtype in (np.float16, np.float32):
        t = lm.tensor(np.array([1.5, -2.0], dtype=dtype))
        assert t.numpy().dtype == core.real_dtype()
        np.testing.assert_array_equal(t.numpy(), [1.5, -2.0])


# -- integers of other widths, the older CUDA form, lemma equiv --------------------------------

def lookup_spec(bound):
    return Program([Input("t", (10, 4)), Input("ids", (6,), "index", bound)],
                   [Def("ret", ("i", "j"), (6, 4), Read("t", (IRead("ids", (IVar("i"),)), IVar("j"))))], ["ret"])


LOOKUP = ("// lemma: launch f grid 6 block 4\n__global__ void f(float* ret, const float* t, const T* ids) "
          "{ int i = blockIdx.x; int j = threadIdx.x; ret[i * 4 + j] = t[ids[i] * 4 + j]; }")


@needs_clang
@pytest.mark.parametrize("ctype, element", [("signed char", "int8"), ("unsigned char", "uint8"),
                                            ("short", "int16"), ("unsigned short", "uint16")])
def test_an_index_buffer_of_another_integer_width_reads_the_same_indices(ctype, element):
    prog, plan = kernels.lift(LOOKUP.replace("T*", ctype + "*"), lookup_spec(10))
    same, _ = kernels.lift(LOOKUP.replace("T*", "int*"), lookup_spec(10))
    assert prog.text() == same.text() and plan.elements["ids"] == element


@needs_clang
def test_narrow_integers_are_only_read_from_buffers_that_hold_every_index():
    with pytest.raises(clang.Reject, match="int8 elements do not hold every index"):
        kernels.lift(LOOKUP.replace("T*", "signed char*"), lookup_spec(200))
    for body in ("signed char k = ids[i];", "int k = (signed char)i;"):
        with pytest.raises(clang.Reject):
            kernels.lift(LOOKUP.replace("T*", "int*").replace("int j = threadIdx.x;", "int j = threadIdx.x; " + body),
                         lookup_spec(10))


OLD = ("__global__ void ret(float* out, const float* x) {\n int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
       " if (i >= 8) return;\n out[i] = BODY;\n}\n")


@pytest.mark.parametrize("src", [
    OLD.replace("BODY", "x[i] * 0.5"),
    "#include <cuda_fp16.h>\n" + OLD.replace("const float* x", "const __half* x").replace("float* out", "__half* out")
    .replace("BODY", "__float2half(__half2float(x[i]) * 0.5f)"),
    "#include <cuda_bf16.h>\n" + OLD.replace("const float* x", "const __nv_bfloat16* x")
    .replace("BODY", "__bfloat162float(__hmul(x[i], __float2bfloat16(0.5f)))"),
])
def test_the_older_cuda_form_reads_every_floating_type_as_reals(src):
    from lemma import cuda
    assert cuda.lift(src, half_spec()).text() == half_spec().text()


def test_the_older_cuda_form_keeps_the_preprocessor_and_buffers_exact():
    from lemma import cuda
    with pytest.raises(cuda.Reject, match="no preprocessor"):
        cuda.lift("#include <stdio.h>\n" + OLD.replace("BODY", "x[i] * 0.5f"), half_spec())
    two = OLD.replace("BODY", "x[i] * 0.5f") + OLD.replace("ret(", "r2(").replace("const float* x", "const __half* x")
    with pytest.raises(cuda.Reject, match="holds float elements"):
        cuda.elements("#include <cuda_fp16.h>\n" + two)


def test_lemma_equiv_takes_inputs_of_any_type():
    from lemma import cli
    assert cli._inputs(["x=bf16[2,3]", "y=f32[4]", "z=f8e4m3fn[1]", "w=float16[2]", "ids=i32[3]<7"]) == {
        "x": ((2, 3), "real", "bfloat16"), "y": ((4,), "real"), "z": ((1,), "real", "float8_e4m3fn"),
        "w": ((2,), "real", "float16"), "ids": ((3,), "index", 7)}
    assert cli._inputs(["q=i8[4]", "ids=u8[3]<7"]) == {"q": ((4,), "real", "int8"), "ids": ((3,), "index", 7, "uint8")}
    for bad in ("x=q7[2]", "x=f8[2]"):         # NumPy reads f8 as an 8-byte float: only full names
        with pytest.raises(ValueError, match="not a floating or integer type"):
            cli._inputs([bad])
    with pytest.raises(ValueError, match="only an index"):
        cli._inputs(["x=bf16[2]<4"])


@needs_bend
def test_two_functions_lowered_at_bfloat16_inputs_are_proved_equal():
    jax, jnp, _, xla = _xla()
    pair = xla.prove_pair(lambda x: x.sum(axis=-1) / 4.0, lambda x: x.sum(axis=-1) * 0.25,
                          {"x": ((3, 4), "real", "bfloat16")})
    assert "bf16" in pair.reference_text and pair.result.ok



# -- integers that hold numbers ----------------------------------------------------------------

@needs_bend
def test_int8_weights_dequantized_are_proved_equal_to_the_float_form():
    jax, jnp, _, xla = _xla()

    def ref(x, q):
        return x @ ((q.astype(jnp.float32) + 128.0) * 0.5)

    def cand(x, q):
        w = (q.astype(jnp.int32) - jnp.int32(-128)).astype(jnp.bfloat16) * jnp.bfloat16(0.5)
        return (x.astype(jnp.bfloat16) @ w).astype(jnp.float32)

    pair = xla.prove_pair(ref, cand, {"x": ((2, 4), "real"), "q": ((4, 3), "real", "int8")})
    assert "i8" in pair.reference_text and pair.result.ok


@pytest.mark.parametrize("fn, why", [
    (lambda q: (q // 2).astype("float32"), "divide of integers that hold numbers"),
    (lambda q: (q >> 1).astype("float32"), "shift_right_arithmetic is not read"),
    (lambda q: jnp_take(q), "--bound"),
    (lambda q: q.astype("float32").astype("int32").astype("float32"), "rounded to an integer"),
])
def test_what_integers_that_hold_numbers_do_not_mean_is_refused(fn, why):
    jax, jnp, stablehlo, xla = _xla()
    text = jax.jit(fn).lower(jax.ShapeDtypeStruct((4,), jnp.int8)).as_text()
    with pytest.raises(stablehlo.Reject, match=why):
        xla.read_reference(text)


def jnp_take(q):
    import jax.numpy as jnp
    return jnp.take(jnp.ones((8,), jnp.float32), q)


def test_a_negative_integer_constant_is_a_number():
    jax, jnp, _, xla = _xla()
    text = jax.jit(lambda q: (q + jnp.int8(-3)).astype(jnp.float32)).lower(jax.ShapeDtypeStruct((4,), jnp.int8)).as_text()
    assert "-3" in xla.read_reference(text)[0].text()


def test_what_runs_takes_and_returns_float32_numbers():
    jax, jnp, _, xla = _xla()
    from lemma import verify
    spec = Program([Input("q", (4,))], [Def("out", ("i",), (4,), Mul(Read("q", (IVar("i"),)), Const(2.0)))], ["out"])
    # proved over the reals, but `lower` passes float32 arrays where the text takes int8
    text = jax.jit(lambda q: q.astype(jnp.float32) * 2.0).lower(jax.ShapeDtypeStruct((4,), jnp.int8)).as_text()
    with pytest.raises(verify.Rejected, match="xi8"):
        xla._runs_at_float32(text, "candidate", spec, ["q"])
    ids = Program([Input("q", (4,), "index", 8)], spec.defs, ["out"])
    xla._runs_at_float32(text.replace("xi8", "xi32"), "candidate", ids, ["q"])   # indices may be integers


@needs_bend
def test_jax_x64_mode_is_read_too():
    jax, jnp, _, xla = _xla()
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        from jax.experimental import enable_x64

    def ref(table, ids):
        return jnp.take(table, ids, axis=0).sum(axis=-1) / 4.0

    def cand(table, ids):
        return table.sum(axis=-1)[ids] * 0.25

    with enable_x64():                       # indices are int64 here, and iota too
        pair = xla.prove_pair(ref, cand, {"table": ((10, 4), "real"), "ids": ((6,), "index", 10)})
    assert pair.result.ok



# -- constants -----------------------------------------------------------------------------------

def test_a_constant_is_the_number_the_program_stores():
    from lemma.core import real_literal as literal
    tenth = float(np.float32(0.1))                       # float's 0.1, which Lemma runs with
    assert literal(0.1) == literal(tenth) == tenth       # a double is read as float, as it runs
    assert literal(0.10009765625) == 0.10009765625       # bfloat16's 0.1: another number
    assert literal(float(np.float16(0.1))) == float(np.float16(0.1)) != tenth
    assert literal(1 - 0.999) == float(np.float32(1 - 0.999)) and literal(0.125) == 0.125
    assert core.literal_text(tenth) == "0.1" and core.literal_text(literal(1e-6)) == "1e-06"
    for v in (0.1, 1 / 3, 1e-8, -128.0, 3.0, 1e40):
        assert literal(literal(v)) == literal(v)


@needs_clang
def test_a_literal_without_the_f_is_the_same_real():
    tenth = Program([Input("x", (8,))], [Def("ret", ("i",), (8,), Mul(Read("x", (IVar("i"),)), Const(0.1)))], ["ret"])
    for lit in ("0.1", "0.1f", "1e-1", "0.100000001f"):
        prog, _ = kernels.lift("// lemma: launch f grid 1 block 8\n__global__ void f(float* ret, const float* x) "
                               f"{{ int i = threadIdx.x; ret[i] = x[i] * {lit}; }}", tenth)
        assert prog.text() == core.normalize(tenth).text()


@pytest.mark.parametrize("scale,rounded", [(1 / 1024, 0.00098), (1 / 64, 0.0156),
                                         (-1 / 32, -0.0312), (4096, 4100)])
def test_exact_binary_scales_keep_their_value(scale, rounded):
    assert core.real_literal(scale) == core.real_literal(float(np.float32(scale))) == scale
    assert core.real_literal(float(np.float32(rounded))) != scale


@pytest.mark.parametrize("value,shortest", [(768, 770), (1536, 1540), (3072, 3070), (11008, 11000),
                                            (3 / 1024, 0.00293), (1.0078125, 1.01), (1 / 1024, 0.00098)])
def test_a_constant_is_not_the_bfloat16_decimal_it_happens_to_equal(value, shortest):
    """Each value is a bfloat16 number, and `shortest` the shortest decimal that rounds to it
    in bfloat16: read as such, a scale by 770 was the same constant as a scale by 768."""
    assert core.real_literal(value) == value
    assert core.real_literal(shortest) != value


def test_every_float_reads_back_as_itself():
    rng = np.random.default_rng(0)
    bits = rng.integers(0x00800000, 0x7F000000, size=4000, dtype=np.uint32)
    floats = [float(x) for x in np.concatenate([bits, bits | 0x80000000]).view(np.float32)]
    assert all(core.real_literal(v) == v for v in floats)
    texts = [core.literal_text(v) for v in floats]
    assert len(set(texts)) == len(set(floats))
    assert all(core.real_literal(float(t)) == v for t, v in zip(texts, floats))


@pytest.mark.parametrize("rounding", [core._bfloat16, lambda v: float(np.float16(v))])
def test_a_narrow_constant_is_its_exact_value(rounding):
    rng = np.random.default_rng(1)
    for v in rng.normal(scale=100, size=2000):
        stored = rounding(float(v))
        assert core.real_literal(stored) == stored


@needs_clang
@needs_bend
@pytest.mark.parametrize("scale,written,wrong", [(1 / 1024, "0.0009765625", "0.00098"),
                                                 (768.0, "768.0", "770.0")])
def test_a_rounded_coefficient_is_rejected(scale, written, wrong, monkeypatch):
    """Granite's RMS scale, and a width whose shortest bfloat16 decimal is another float."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = core.normalize(Program([Input("x", (8,))], [
        Def("ret", ("i",), (8,), Mul(Read("x", (IVar("i"),)), Const(scale)))], ["ret"]))
    def lifted(text):
        src = ("// lemma: launch f grid 1 block 8\n__global__ void f(float* ret, const float* x) "
               f"{{ int i = threadIdx.x; ret[i] = x[i] * {text}f; }}")
        return kernels.lift(src, spec)[0]
    accepted = prove.check(spec, lifted(written))
    assert accepted.ok and accepted.claim
    assert not prove.check(spec, lifted(wrong)).ok


def test_stablehlo_constants_are_the_numbers_they_store():
    jax, jnp, _, xla = _xla()
    def read(dtype, c):
        f = jax.jit(lambda x: (x.astype(dtype) * dtype(c)).astype(jnp.float32))
        return xla.read_reference(f.lower(jax.ShapeDtypeStruct((4,), jnp.float32)).as_text())[0].text()
    assert "* 0.1\n" in read(jnp.float32, 0.1)
    assert "* 0.100097656\n" in read(jnp.bfloat16, 0.1)      # bfloat16 stores 0.10009765625
    for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
        assert "* 768.0\n" in read(dtype, 768.0)
