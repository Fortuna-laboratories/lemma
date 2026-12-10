"""Two classes the review of vllm-rotary found the reader read only in the spelling the kernel used
(Fortuna-laboratories/lemma#52), each with the variants no benchmark kernel writes.

1. `__restrict__` on a pointer parameter, whatever the pointee type. The reader once knew it on
   `float*`, `int*` and `int64_t*` of a helper whose return type was void, float or int. The text
   stage (`clang.without_compiler_hints`) now blanks the word where it follows the `*` of a
   parameter of any `__global__` or `__device__` head and does not look at the type; clang says what
   the parameter is, and the reader accepts it only as a pointer to a type it reads (a floating
   type, an integer type, a struct). The check on each call (`kernels._Kernel._restrict_arguments`:
   every pointer argument is into a buffer of the kernel, and a buffer reached by two pointer
   parameters of which one is `__restrict__` and one not const is refused) holds for all of them.
2. An index buffer of any C integer type: `long`, `unsigned long`, `unsigned int` and
   `unsigned long long` join `int`, the narrow types and `long long`. `long` and `unsigned long`
   are 64 bits wide with NVRTC on Linux and the plan carries the `sizeof(long) == 8` assumption;
   an unsigned element is read as the natural numbers, and what C++ would wrap on it (a difference
   that may go below zero, a minus, a negative integer converted to it) is refused.

Each faithful text is proved end to end against its spec, each mutant one token away is refused
(stage and message asserted) or left unproved, and every text compiles under NVRTC where it is
installed.
"""
import importlib.util
import pathlib
import re
import sys

import pytest

from lemma import clang, gpu, prove, verify
from lemma.core import Const, Def, IBin, IConst, Input, IRead, IVar, Mul, Program, Read

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_vllm_rotary_reader import doubled, gate, gathered, kernel, strict  # noqa: E402,F401

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HALF = "#include <cuda_fp16.h>\n"
BF16 = "#include <cuda_bf16.h>\n"
V = IVar("v0")
CALL = "    h(o, x, i);\n"


def next_of(n):
    """o[v] = 2 * x[(idx[v] + 1) % n]."""
    at = IBin("%", IBin("+", IRead("idx", (V,)), IConst(1)), IConst(n))
    return Program([Input("x", (n,)), Input("idx", (n,), "index", n)],
                   [Def("o", ("v0",), (n,), Mul(Read("x", (at,)), Const(2.0)))], ["o"])


def scale(out, inn, expr, r="__restrict__", head="__device__ void", name="h"):
    return f"{head} {name}({out}* {r} out, const {inn}* {r} in, int i) {{\n    out[i] = {expr};\n}}\n"


def pick(t, r="__restrict__", head="__device__ void", body="out[i] = in[ix[i]] * 2.0f;", name="h"):
    """A helper that gathers through an index buffer of type `t`."""
    return (f"{head} {name}(float* {r} out, const float* {r} in, const {t}* {r} ix, int i) {{\n    {body}\n}}\n")


def picks(t, before="", params=None, **kw):
    return kernel("    h(o, x, idx, i);\n", before + pick(t, **kw),
                  params=params or f"float* o, const float* x, const {t}* idx")


def idx_kernel(t, body, before=""):
    return kernel(body, before, params=f"float* o, const float* x, const {t}* idx")


GATHER = "    o[i] = x[idx[i]] * 2.0f;\n"
H2 = ("__device__ void h(float2* __restrict__ out, const float2* __restrict__ in) {\n"
      "    out->x = in->x * 2.0f;\n    out->y = in->y * 2.0f;\n}\n")
H2_CALL = "    h(reinterpret_cast<float2*>(o + 2 * i), reinterpret_cast<const float2*>(%s + 2 * i));\n"
HP = ("struct P { float a; float b; };\n"
      "__device__ void h(P* __restrict__ out, const P* __restrict__ in) {\n"
      "    out->a = in->a * 2.0f;\n    out->b = in->b * 2.0f;\n}\n")
HP_CALL = "    h(reinterpret_cast<P*>(o + 2 * i), reinterpret_cast<const P*>(%s + 2 * i));\n"

# -- __restrict__ on the pointers of a helper or a kernel: any pointee type, any spelling ----------

RESTRICT_FAITHFUL = {
    "double read": (kernel(CALL, scale("float", "double", "in[i] * 2.0f"), params="float* o, const double* x"), doubled(4)),
    "double written": (kernel(CALL, scale("double", "float", "in[i] * 2.0f"), params="double* o, const float* x"), doubled(4)),
    "__half read": (kernel(CALL, HALF + scale("float", "__half", "__half2float(in[i]) * 2.0f"),
                           params="float* o, const __half* x"), doubled(4)),
    "half read": (kernel(CALL, HALF + scale("float", "half", "__half2float(in[i]) * 2.0f"),
                         params="float* o, const half* x"), doubled(4)),
    "__half written": (kernel(CALL, HALF + scale("__half", "float", "__float2half(in[i] * 2.0f)"),
                              params="__half* o, const float* x"), doubled(4)),
    "bfloat16 read": (kernel(CALL, BF16 + scale("float", "__nv_bfloat16", "__bfloat162float(in[i]) * 2.0f"),
                             params="float* o, const __nv_bfloat16* x"), doubled(4)),
    "long long indices": (picks("long long"), gathered(4)),
    "long indices": (picks("long"), gathered(4)),
    "unsigned long long indices": (picks("unsigned long long"), gathered(4)),
    "unsigned long indices": (picks("unsigned long"), gathered(4)),
    "unsigned indices": (picks("unsigned"), gathered(4)),
    "unsigned short indices": (picks("unsigned short"), gathered(4)),
    "signed char indices": (picks("signed char"), gathered(4)),
    "int indices": (picks("int"), gathered(4)),
    "a typedef of long long": (picks("int64_t", "typedef long long int64_t;\n"), gathered(4)),
    "a typedef of long": (picks("int64_t", "typedef long int64_t;\n"), gathered(4)),
    "a using of unsigned long long": (picks("u64", "using u64 = unsigned long long;\n"), gathered(4)),
    "a typedef of float": (kernel(CALL, "typedef float real;\n" + scale("real", "real", "in[i] * 2.0f"),
                                  params="float* o, const float* x"), doubled(4)),
    "the pointer itself const": (kernel(CALL, scale("float", "float", "in[i] * 2.0f").replace(
        "float* __restrict__ out, const float* __restrict__ in",
        "float* const __restrict__ out, const float* __restrict__ const in")), doubled(4)),
    "a float2 pointee": (kernel(H2_CALL % "x", H2), doubled(8)),
    "a struct pointee": (kernel(HP_CALL % "x", HP), doubled(8)),
    "a float2 and a float of another buffer": (
        kernel("    h(reinterpret_cast<float2*>(o + 2 * i), x + 2 * i);\n",
               "__device__ void h(float2* __restrict__ out, const float* __restrict__ in) {\n"
               "    out->x = in[0] * 2.0f;\n    out->y = in[1] * 2.0f;\n}\n"), doubled(8)),
    "a helper that returns long long": (
        kernel("    o[i] = x[f(idx, i)] * 2.0f;\n", "__device__ long long f(const long long* __restrict__ p, int i) {\n"
               "    return p[i];\n}\n", params="float* o, const float* x, const long long* idx"), gathered(4)),
    "a helper that returns unsigned": (
        kernel("    o[i] = x[f(idx, i)] * 2.0f;\n", "__device__ unsigned f(const unsigned* __restrict__ p, int i) {\n"
               "    return p[i];\n}\n", params="float* o, const float* x, const unsigned* idx"), gathered(4)),
    "a helper that returns __half": (
        kernel("    o[i] = __half2float(f(x, i)) * 2.0f;\n", HALF + "__device__ __half f(const __half* __restrict__ p, "
               "int i) {\n    return p[i];\n}\n", params="float* o, const __half* x"), doubled(4)),
    "static __forceinline__ __device__": (kernel(CALL, scale("float", "float", "in[i] * 2.0f",
                                                           head="static __forceinline__ __device__ void")), doubled(4)),
    "__host__ __device__": (kernel(CALL, scale("float", "float", "in[i] * 2.0f", head="__host__ __device__ void")),
                            doubled(4)),
    "a parameter list over several lines": (kernel(CALL, "__device__ void h(\n    float* __restrict__ out,\n"
                                                         "    const float* __restrict__ in,\n    int i) {\n"
                                                         "    out[i] = in[i] * 2.0f;\n}\n"), doubled(4)),
    "a kernel with double and long long": (
        kernel(GATHER, params="float* __restrict__ o, const double* __restrict__ x, const long long* __restrict__ idx"),
        gathered(4)),
    "a kernel with __launch_bounds__": (
        kernel(GATHER, params="float* __restrict__ o, const float* __restrict__ x, const unsigned long long* __restrict__ "
                              "idx").replace("__global__ void k", "__global__ void __launch_bounds__(32) k"), gathered(4)),
}

RESTRICT_WRONG = {
    "double: another constant": (kernel(CALL, scale("float", "double", "in[i] * 3.0f"),
                                        params="float* o, const double* x"), doubled(4)),
    "unsigned long long indices: the next element": (picks("unsigned long long", body="out[i] = in[(ix[i] + 1) % 4] * 2.0f;"),
                                                     gathered(4)),
    "long indices: another constant": (picks("long", body="out[i] = in[ix[i]] * 3.0f;"), gathered(4)),
}

ALIAS = "all reach o, one of them __restrict__ and one that may write it"
RESTRICT_REFUSED = {
    # the check on each call, for each pointee type
    "float, one buffer written and read": (kernel("    h(o, o, i);\n", scale("float", "float", "in[i] * 2.0f")),
                                           doubled(4), f"h: its pointer parameters out and in {ALIAS}"),
    "double, one buffer written and read": (kernel("    h(o, o, i);\n", scale("double", "double", "in[i] * 2.0f"),
                                                   params="double* o, const float* x"), doubled(4),
                                            f"h: its pointer parameters out and in {ALIAS}"),
    "__half, one buffer written and read": (
        kernel("    h(o, o, i);\n", HALF + scale("__half", "__half", "__float2half(__half2float(in[i]) * 2.0f)"),
               params="__half* o, const float* x"), doubled(4), f"h: its pointer parameters out and in {ALIAS}"),
    "float2, one buffer written and read": (kernel(H2_CALL % "o", H2), doubled(8),
                                            f"h: its pointer parameters out and in {ALIAS}"),
    "a struct, one buffer written and read": (kernel(HP_CALL % "o", HP), doubled(8),
                                              f"h: its pointer parameters out and in {ALIAS}"),
    "a float2 and a float into one buffer": (
        kernel("    h(reinterpret_cast<float2*>(o + 2 * i), o + 2 * i);\n",
               "__device__ void h(float2* __restrict__ out, const float* __restrict__ in) {\n"
               "    out->x = in[0] * 2.0f;\n    out->y = in[1] * 2.0f;\n}\n"), doubled(8),
        f"h: its pointer parameters out and in {ALIAS}"),
    # a pointee type the reader does not read
    "a const char pointer": (
        kernel("    h(o, x, (const char*)x, i);\n", "__device__ void h(float* __restrict__ out, const float* __restrict__ in,"
               " const char* __restrict__ c, int i) {\n    out[i] = in[i] * 2.0f;\n}\n"), doubled(4),
        "unsupported type `const char \\*`; the parameter is `__restrict__`"),
    "a bool pointer on a kernel": (
        kernel(CALL.replace("h(o, x, i);", "o[i] = x[i] * 2.0f;"), params="float* o, const float* x, const bool* __restrict__ b"),
        doubled(4), "unsupported type `const bool \\*`; the parameter is `__restrict__`"),
    "a char pointer on a kernel": (
        kernel(CALL.replace("h(o, x, i);", "o[i] = x[i] * 2.0f;"),
               params="float* o, const float* x, const char* __restrict__ b"), doubled(4),
        "unsupported type `const char \\*`; the parameter is `__restrict__`"),
    # the word anywhere but the pointer of a parameter
    "on a local pointer": (kernel("    float* __restrict__ p = o;\n    p[i] = x[i] * 2.0f;\n"), doubled(4),
                           "'__restrict__' is reserved"),
    "on a pointer to a pointer": (kernel("    float* z = o;\n    h(o, x, &z, i);\n",
                                         "__device__ void h(float* out, const float* in, float* __restrict__ * r, int i) {\n"
                                         "    out[i] = in[i] * 2.0f;\n}\n"), doubled(4), "'__restrict__' is reserved"),
    "twice on one parameter": (kernel(CALL, scale("float", "float", "in[i] * 2.0f").replace(
        "const float* __restrict__ in", "const float* __restrict__ __restrict__ in")), doubled(4),
        "'__restrict__' is reserved"),
    "through a macro": (kernel(CALL, "#define R __restrict__\n" + scale("float", "float", "in[i] * 2.0f", r="R")),
                        doubled(4), "'__restrict__' is reserved"),
    "through a typedef of a pointer": (kernel(CALL, "typedef float* fp;\n__device__ void h(fp __restrict__ out, "
                                                    "const float* in, int i) {\n    out[i] = in[i] * 2.0f;\n}\n"),
                                       doubled(4), "'__restrict__' is reserved"),
}

# -- an index buffer of any C integer type ------------------------------------------------------

INDEX_TYPES = ["long", "long int", "unsigned long", "unsigned long long", "unsigned long long int", "unsigned int",
               "unsigned", "long long", "unsigned short", "signed char"]
INDEX_FAITHFUL = {
    **{f"{t}": (idx_kernel(t, GATHER), gathered(4)) for t in INDEX_TYPES},
    "a typedef of long": (kernel(GATHER, "typedef long int64_t;\n", params="float* o, const float* x, const int64_t* idx"),
                          gathered(4)),
    "a using of unsigned long long": (kernel(GATHER, "using u64 = unsigned long long;\n",
                                             params="float* o, const float* x, const u64* idx"), gathered(4)),
    "unsigned long long, in a local": (idx_kernel("unsigned long long", "    unsigned long long p = idx[i];\n"
                                                  "    o[i] = x[p] * 2.0f;\n"), gathered(4)),
    "unsigned long long, added to": (idx_kernel("unsigned long long", "    unsigned long long p = idx[i];\n    p += 0;\n"
                                                "    o[i] = x[p] * 2.0f;\n"), gathered(4)),
    "unsigned long long, summed with a long": (
        idx_kernel("unsigned long long", "    long j = i;\n    o[i] = x[idx[i] + j - j] * 2.0f;\n"), gathered(4)),
    "unsigned int, in an int": (idx_kernel("unsigned", "    int p = idx[i];\n    o[i] = x[p] * 2.0f;\n"), gathered(4)),
    "long, a difference and its sum": (idx_kernel("long", "    o[i] = x[idx[i] - 1 + 1] * 2.0f;\n"), gathered(4)),
    "long long, a difference and its sum": (idx_kernel("long long", "    o[i] = x[idx[i] - 1 + 1] * 2.0f;\n"), gathered(4)),
    "unsigned long long, a successor": (idx_kernel("unsigned long long", "    o[i] = x[(idx[i] + 1) % 4] * 2.0f;\n"),
                                        next_of(4)),
    "long, a successor": (idx_kernel("long", "    o[i] = x[(idx[i] + 1) % 4] * 2.0f;\n"), next_of(4)),
    "unsigned int, a successor": (idx_kernel("unsigned", "    o[i] = x[(idx[i] + 1) % 4] * 2.0f;\n"), next_of(4)),
}

INDEX_WRONG = {
    **{f"{t}: the successor of an index the spec does not take": (
        idx_kernel(t, "    o[i] = x[(idx[i] + 1) % 4] * 2.0f;\n"), gathered(4))
       for t in ("long", "unsigned long long", "unsigned")},
    "unsigned long long: another constant": (idx_kernel("unsigned long long", "    o[i] = x[idx[i]] * 3.0f;\n"), gathered(4)),
    "long: another constant": (idx_kernel("long", "    o[i] = x[idx[i]] * 3.0f;\n"), gathered(4)),
}

HUGE = Program([Input("x", (4,)), Input("idx", (4,), "index", 2 ** 40)],
               [Def("o", ("v0",), (4,), Mul(Read("x", (IBin("%", IRead("idx", (V,)), IConst(4)),)), Const(2.0)))], ["o"])
BELOW_ZERO = "a subtraction may go below zero"
UNSIGNED = "an integer that does is not converted to an unsigned integer or a float"
TWO_LAUNCHES = ("// lemma: launch a grid 2 block 2\n// lemma: launch b grid 2 block 2\n"
                "__global__ void a(float* t, const float* x, const unsigned long long* idx) {\n"
                "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    t[i] = x[idx[i]];\n}\n"
                "__global__ void b(float* o, const float* t, const %s* idx) {\n"
                "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    o[i] = t[i] * 2.0f;\n}\n")
INDEX_REFUSED = {
    # what C++ wraps on an unsigned integer, which the reader does not read
    **{f"{t}: a difference that may go below zero": (idx_kernel(t, "    o[i] = x[idx[i] - 1 + 1] * 2.0f;\n"),
                                                    gathered(4), BELOW_ZERO)
       for t in ("unsigned long long", "unsigned long", "unsigned int")},
    "unsigned long long: a minus": (idx_kernel("unsigned long long", "    o[i] = x[-idx[i]] * 2.0f;\n"), gathered(4),
                                    "integers are natural numbers: no unary minus"),
    "unsigned long long: a local that goes below zero": (
        idx_kernel("unsigned long long", "    unsigned long long p = idx[i];\n    p -= 1;\n    o[i] = x[p] * 2.0f;\n"),
        gathered(4), BELOW_ZERO),
    "unsigned long long: summed with a long that may be negative": (
        idx_kernel("unsigned long long", "    long j = i;\n    o[i] = x[idx[i] + (j - 3) + 3] * 2.0f;\n"), gathered(4), UNSIGNED),
    "unsigned int: compared with an int that may be negative": (
        idx_kernel("unsigned", "    int j = i - 1;\n    o[i] = (idx[i] < j ? x[0] : x[idx[i]]) * 2.0f;\n"), gathered(4),
        UNSIGNED),
    # the bound and the width
    "long: past the buffer": (idx_kernel("long", "    o[i] = x[idx[i] + 1] * 2.0f;\n"), gathered(4), "reading x: index may reach"),
    "unsigned long long: past the buffer": (idx_kernel("unsigned long long", "    o[i] = x[idx[i] + 1] * 2.0f;\n"), gathered(4),
                                            "reading x: index may reach"),
    "unsigned long long: cut to an int": (idx_kernel("unsigned long long", "    int p = idx[i];\n    o[i] = x[p % 4] * 2.0f;\n"),
                                          HUGE, "integer arithmetic may overflow int"),
    "long: cut to an int": (idx_kernel("long", "    int p = idx[i];\n    o[i] = x[p % 4] * 2.0f;\n"), HUGE,
                            "integer arithmetic may overflow int"),
    "unsigned int: indices that it does not hold": (idx_kernel("unsigned", "    o[i] = x[idx[i] % 4] * 2.0f;\n"), HUGE,
                                                    "uint32 elements do not hold every index"),
    # a pointer to one integer type is not a pointer to another
    "long: a C cast to a pointer to long long": (
        idx_kernel("long", "    const long long* q = (const long long*)idx;\n    o[i] = x[q[i]] * 2.0f;\n"), gathered(4),
        "unsupported conversion Unknown\\(const long \\* to const long long \\*\\)"),
    "unsigned long long: a C cast to a pointer to int": (
        idx_kernel("unsigned long long", "    const int* q = (const int*)idx;\n    o[i] = x[q[i]] * 2.0f;\n"), gathered(4),
        "unsupported conversion Unknown\\(const unsigned long long \\* to const int \\*\\)"),
    "unsigned long long: a pointer to long long": (
        idx_kernel("unsigned long long", "    const long long* q = (const long long*)idx;\n    o[i] = x[q[i]] * 2.0f;\n"),
        gathered(4), "unsupported conversion Unknown\\(const unsigned long long \\* to const long long \\*\\)"),
    "long long: a reinterpret_cast to unsigned long long": (
        idx_kernel("long long", "    const unsigned long long* q = reinterpret_cast<const unsigned long long*>(idx);\n"
                   "    o[i] = x[q[i]] * 2.0f;\n"), gathered(4), "reinterpret_cast is from a pointer to float or to a struct"),
    "unsigned long long: read as float": (
        idx_kernel("unsigned long long", "    const float* q = reinterpret_cast<const float*>(idx);\n    o[i] = q[i] * 2.0f;\n"),
        gathered(4), "reinterpret_cast is from a pointer to float or to a struct"),
    "a buffer taken as two element types": (TWO_LAUNCHES % "long", gathered(4),
                                            "buffer idx holds uint64 elements, and this kernel takes it as int64"),
    "a buffer taken as long long and unsigned long long": (
        TWO_LAUNCHES % "long long", gathered(4), "buffer idx holds uint64 elements, and this kernel takes it as int64"),
    # not an index type
    "a plain char": (idx_kernel("char", GATHER), gathered(4), "unsupported type `const char \\*`"),
    "a bool": (idx_kernel("bool", GATHER), gathered(4), "unsupported type `const bool \\*`"),
    "int64_t from a header": ("#include <cuda/std/cstdint>\n" + idx_kernel("cuda::std::int64_t", GATHER), gathered(4),
                              "the only preprocessor directive is an object-like"),
    "stored to": ("// lemma: launch k grid 2 block 2\n__global__ void k(float* o, const float* x, unsigned long long* idx) {\n"
                  "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    idx[i] = 1;\n    o[i] = x[i] * 2.0f;\n}\n",
                  gathered(4), "parameter idx has type int\\*; parameters are float\\* or int\\* buffers"),
}


@pytest.mark.parametrize("name", RESTRICT_FAITHFUL)
def test_restrict_on_any_pointee_type_is_proved(name):
    src, spec = RESTRICT_FAITHFUL[name]
    v = gate(src, spec)
    assert v.ok and v.stage == "proved" and v.claim, (v.stage, v.detail)


@pytest.mark.parametrize("name", INDEX_FAITHFUL)
def test_an_index_buffer_of_any_integer_type_is_proved(name):
    src, spec = INDEX_FAITHFUL[name]
    v = gate(src, spec)
    assert v.ok and v.stage == "proved" and v.claim, (v.stage, v.detail)


@pytest.mark.parametrize("table", [RESTRICT_WRONG, INDEX_WRONG], ids=["restrict", "index"])
def test_a_kernel_that_computes_something_else_is_not_proved(table):
    for name, (src, spec) in table.items():
        v = gate(src, spec)
        assert not v.ok and v.stage == "prove" and v.claim is None, (name, v.stage, v.detail)


@pytest.mark.parametrize("table", [RESTRICT_REFUSED, INDEX_REFUSED], ids=["restrict", "index"])
def test_what_is_not_read_is_refused_with_its_reason(table):
    for name, (src, spec, why) in table.items():
        v = gate(src, spec)
        assert not v.ok and v.stage == "front-end", (name, v.stage, v.detail)
        assert re.search(why, v.detail), (name, v.detail)


# -- what the plan says of the elements -------------------------------------------------------

ELEMENTS = {"long": "int64", "long long": "int64", "unsigned long long": "uint64", "unsigned long": "uint64",
            "unsigned int": "uint32", "unsigned short": "uint16", "int": "int"}
LONG = 'static_assert(sizeof(long) == 8, "lemma: long is 64 bits");'


@pytest.mark.parametrize("t", ELEMENTS)
def test_the_plan_says_how_wide_the_elements_are(t):
    v = gate(idx_kernel(t, GATHER), gathered(4))
    assert v.ok and v.plan.elements["idx"] == ELEMENTS[t], v.plan.elements
    assert (LONG in v.plan.assumes) == (t in ("long", "unsigned long")), v.plan.assumes


@pytest.mark.parametrize("name", ["long", "unsigned long", "a typedef of long"])
def test_a_text_with_a_pointer_to_long_is_launched_only_where_long_is_64_bits(name):
    text, spec = INDEX_FAITHFUL[name] if name in INDEX_FAITHFUL else INDEX_FAITHFUL["unsigned long"]
    v = gate(text, spec)
    assert v.ok and LONG in v.plan.assumes, v.plan.assumes
    nvrtc = _nvrtc()
    agreed = gpu.agreed(text, v.plan)
    assert text in agreed and nvrtc.compile_cuda(agreed)[0]
    ok, log, _ = nvrtc.compile_cuda(agreed.replace("sizeof(long) == 8", "sizeof(long) == 4"))
    assert not ok and "long is 64 bits" in log, log


def test_a_plan_with_eight_byte_elements_is_one_the_launcher_does_not_allocate():
    """The launcher holds float and int buffers only (`gpu.Launcher` raises NotImplementedError for the others):
    a plan that says eight bytes is stopped there, never read as four."""
    v = gate(idx_kernel("unsigned long long", GATHER), gathered(4))
    assert v.ok and {b: t for b, t in v.plan.elements.items() if t not in ("float", "int")} == {"idx": "uint64"}


# -- the text stage, on its own -----------------------------------------------------------------

HEADS = {
    "void": "__device__ void f(float* __restrict__ a, const float* __restrict__ b)",
    "inline": "inline __device__ void f(float* __restrict__ a, const float* __restrict__ b)",
    "static forceinline": "static __forceinline__ __device__ void f(float* __restrict__ a, const float* __restrict__ b)",
    "double": "__device__ double f(float* __restrict__ a, const float* __restrict__ b)",
    "a struct": "__device__ float2 f(float* __restrict__ a, const float* __restrict__ b)",
    "unsigned long long": "__device__ unsigned long long f(float* __restrict__ a, const float* __restrict__ b)",
    "a namespaced name": "__device__ cuda::std::size_t f(float* __restrict__ a, const float* __restrict__ b)",
    "const after the star": "__device__ void f(float* const __restrict__ a, const float* __restrict__ const b)",
    "spaces": "__device__   void   f ( float * __restrict__  a ,\n   const float *\n __restrict__ b )",
}


@pytest.mark.parametrize("name", HEADS)
def test_the_text_stage_finds_a_restrict_parameter_whatever_the_head_is_spelled(name):
    src = HEADS[name] + " {\n}\n"
    assert clang.device_restricts(src) == {"f": ("a", "b")}
    assert clang.kernel_restricts(src) == {}
    read = clang.without_compiler_hints(src)
    assert "__restrict__" not in read and len(read) == len(src) and read.count("\n") == src.count("\n")


@pytest.mark.parametrize("types", [("float", "double"), ("long long", "unsigned"), ("__half", "float2"), ("int64_t", "T")])
def test_the_text_stage_does_not_look_at_the_pointee_type(types):
    a, b = types
    src = f"__global__ void k({a}* __restrict__ p, const {b}* __restrict__ q) {{\n}}\n"
    assert clang.kernel_restricts(src) == {"k": ("p", "q")} and clang.device_restricts(src) == {}


@pytest.mark.parametrize("src", [
    "__device__ void f(float* a, int __restrict__ n) {\n}\n",
    "__device__ void f(float& __restrict__ a) {\n}\n",
    "__device__ void f(float* __restrict__ * a) {\n}\n",
    "__device__ void f(float* __restrict__ a = nullptr) {\n}\n",
    "__device__ void f(float* __restrict__ __restrict__ a) {\n}\n",
    "__device__ void f(float __restrict__ * a) {\n}\n",
    "// __restrict__ in a comment, and in a body\n__device__ void f(float* a) {\n    float* __restrict__ p = a;\n}\n",
])
def test_the_word_anywhere_but_the_pointer_of_a_parameter_is_left_for_the_screen(src):
    assert clang.device_restricts(src) == {} and clang.kernel_restricts(src) == {}
    assert "__restrict__" in clang.without_compiler_hints(src)


def test_a_text_of_nothing_but_device_words_is_read_in_linear_time():
    import time
    start = time.time()
    assert clang.device_restricts("__device__ " * 20000 + "x") == {}
    assert time.time() - start < 10


def test_a_head_that_is_too_long_for_the_text_stage_keeps_its_word_and_is_refused():
    src = "__device__ void " + " " * 400 + "f(float* __restrict__ a) {\n}\n"
    assert clang.device_restricts(src) == {}
    with pytest.raises(clang.Reject, match="'__restrict__' is reserved"):
        clang.parse(src + "__global__ void k(float* o) {\n}\n")


def test_a_restrict_parameter_of_a_name_that_is_no_such_function_as_written_is_refused():
    with pytest.raises(clang.Reject, match="not the name of a `__device__` function as written"):
        clang.parse("#define f g\n__device__ void f(float* __restrict__ a) {\n}\n"
                    "__global__ void k(float* o) {\n}\n")


# -- every text compiles under NVRTC --------------------------------------------------------------

def _nvrtc():
    spec = importlib.util.spec_from_file_location(
        "nvrtc_check", pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production" / "nvrtc_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.library() is None:
        pytest.skip("NVRTC is not installed")
    return module


def test_every_text_compiles_under_nvrtc():
    nvrtc = _nvrtc()
    for table in (RESTRICT_FAITHFUL, RESTRICT_WRONG, RESTRICT_REFUSED, INDEX_FAITHFUL, INDEX_WRONG, INDEX_REFUSED):
        for name, entry in table.items():
            if name == "int64_t from a header":          # the header is NVRTC's own, which the reader does not read
                continue
            ok, log, _ = nvrtc.compile_cuda(entry[0])
            assert ok, (name, log)


def test_the_word_restrict_changes_what_nvrtc_does_with_a_helper_that_reaches_one_buffer_twice():
    """The reason a call that reaches the buffer it writes through two pointers is refused, whatever the pointee
    type: with `__restrict__` NVRTC loads `in[i]` once across the store to `out[i]`, without it twice."""
    nvrtc = _nvrtc()
    for ty in ("float", "double"):
        src = ("// lemma: launch k grid 2 block 2\n"
               f"__device__ void h({ty}* __restrict__ out, const {ty}* __restrict__ in, int i) {{\n"
               f"    {ty} t = in[i];\n    out[i] = t;\n    {ty} u = in[i];\n    out[i + 2] = u;\n}}\n"
               f"__global__ void k({ty}* o, const {ty}* x) {{\n    h(o + 2 * threadIdx.x, o + threadIdx.x, 0);\n}}\n")
        with_ = nvrtc.compile_cuda(src)[2]
        without = nvrtc.compile_cuda(src.replace("__restrict__ ", ""))[2]
        loads = lambda ptx: len(re.findall(r"ld\.global", ptx))      # noqa: E731
        assert with_ and without and loads(with_) == 1 and loads(without) == 2, (ty, loads(with_), loads(without))
