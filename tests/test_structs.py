"""Structs, vector moves, references, names for types and `__ldg` (Fortuna-laboratories/lemma#52).

Each construct comes as a faithful kernel that is proved end to end against its spec, and
as mutants of it, one token away, that compute something else on the GPU. A mutant is
refused by the reader or left unproved, and its test says which. Every text here compiles
under NVRTC (`test_every_text_compiles_under_nvrtc`, where NVRTC is installed): a kernel
NVRTC rejects would show nothing.
"""
import importlib.util
import os
import re

import pytest

from lemma import clang, prove, verify
from lemma.core import Const, Def, Input, IVar, Mul, Program, Read

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]


def doubled(n):
    """o[v] = 2 * x[v]."""
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Mul(Read("x", (IVar("v0"),)), Const(2.0)))], ["o"])


def copied(n):
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Read("x", (IVar("v0"),)))], ["o"])


def kernel(body, before="", block=2):
    return (f"// lemma: launch k grid 2 block {block}\n{before}__global__ void k(float* o, const float* x) {{\n"
            f"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n{body}}}\n")


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")      # proved means: Bend derived the claim itself
    yield
    verify._PROVED.clear()


def gate(src, spec):
    return verify.prove_text(spec, None, src, [])


# -- the texts -----------------------------------------------------------------------------

# a float2 read and written at once through a pointer of its type
PAIR = """    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);
    v.x = v.x * 2.0f;
    v.y = v.y * 2.0f;
    *reinterpret_cast<float2*>(o + 2 * i) = v;
"""

# 16 bytes moved as an int4, read with __ldg, into and out of a struct passed by reference
QUAD_BEFORE = """struct alignas(16) V { float2 e[2]; };
__device__ void ld(V& v, const V* p) {
    *reinterpret_cast<int4*>(&v) = __ldg(reinterpret_cast<const int4*>(p));
}
__device__ void st(V& v, V* p) {
    *reinterpret_cast<int4*>(p) = *reinterpret_cast<int4*>(&v);
}
"""
QUAD = """    V v;
    ld(v, reinterpret_cast<const V*>(x) + i);
    for (int j = 0; j < 2; j++) {
        v.e[j].x = v.e[j].x * 2.0f;
        v.e[j].y = v.e[j].y * 2.0f;
    }
    st(v, reinterpret_cast<V*>(o) + i);
"""

# a struct changed by the function it is passed to, by reference and through a pointer
TWICE = "__device__ void twice(float2& v) {\n    v.x = v.x * 2.0f;\n    v.y = v.y * 2.0f;\n}\n"
BY_REFERENCE = """    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);
    twice(v);
    *reinterpret_cast<float2*>(o + 2 * i) = v;
"""
THROUGH_POINTER = """    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);
    float2* p = &v;
    p->x = p->x * 2.0f;
    p->y = v.y * 2.0f;
    *reinterpret_cast<float2*>(o + 2 * i) = *p;
"""

# a struct written through one reference from what another holds
MIX = "__device__ void mix(float2& a, const float2& b) {\n    a.x = b.x * 2.0f;\n    a.y = b.y * 2.0f;\n}\n"
OUT_PARAMETER = """    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);
    float2 w = v;
    w.x = 0.0f;
    w.y = 0.0f;
    mix(w, v);
    *reinterpret_cast<float2*>(o + 2 * i) = w;
"""

# a struct returned by value, built from a const reference
DBL = """__device__ float2 dbl(const float2& a) {
    float2 r = a;
    r.x = r.x * 2.0f;
    r.y = a.y * 2.0f;
    return float2(r);
}
"""
BY_VALUE = """    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);
    v = dbl(v);
    *reinterpret_cast<float2*>(o + 2 * i) = v;
"""

# a struct of the program's own, its fields in declaration order, and a constant of a struct
FIELDS_BEFORE = "struct alignas(8) P { static constexpr int N = 2; float a; float b; };\n"
FIELDS = """    float2 w = *reinterpret_cast<const float2*>(x + 2 * i);
    P v;
    v.a = w.x * 2.0f;
    v.b = w.y * 2.0f;
    *reinterpret_cast<P*>(o + P::N * i) = v;
"""

# names for types, and an integer wider than int
NAMES_BEFORE = "typedef long long i64;\nusing real = float;\n"
NAMES = """    const i64 t = blockIdx.x;
    real v = x[t * 2 + threadIdx.x];
    o[t * 2 + threadIdx.x] = v * 2.0f;
"""

LDG = "    o[i] = __ldg(x + i) * 2.0f;\n"

FAITHFUL = {
    "float2": (kernel(PAIR), doubled(8)),
    "int4 and __ldg": (kernel(QUAD, QUAD_BEFORE), doubled(16)),
    "by reference": (kernel(BY_REFERENCE, TWICE), doubled(8)),
    "through a pointer": (kernel(THROUGH_POINTER), doubled(8)),
    "an out-parameter": (kernel(OUT_PARAMETER, MIX), doubled(8)),
    "by value": (kernel(BY_VALUE, DBL), doubled(8)),
    "fields": (kernel(FIELDS, FIELDS_BEFORE), doubled(8)),
    "names": (kernel(NAMES, NAMES_BEFORE), doubled(4)),
    "__ldg": (kernel(LDG), doubled(4)),
}

# what lifts, as another program: left unproved
WRONG = {
    "float2: y from x": (kernel(PAIR.replace("v.y = v.y", "v.y = v.x")), doubled(8)),
    "float2: another constant": (kernel(PAIR.replace("v.y * 2.0f", "v.y * 3.0f")), doubled(8)),
    "int4: a cell of the other pair": (kernel(QUAD.replace("v.e[j].y = v.e[j].y", "v.e[j].y = v.e[1 - j].y"),
                                              QUAD_BEFORE), doubled(16)),
    "int4: half the loop": (kernel(QUAD.replace("j < 2", "j < 1"), QUAD_BEFORE), doubled(16)),
    # the callee changes its own copy: the struct the kernel stores is untouched
    "by value in place of by reference": (kernel(BY_REFERENCE, TWICE.replace("float2& v", "float2 v")), doubled(8)),
    "through a pointer: y from x": (kernel(THROUGH_POINTER.replace("p->y = v.y", "p->y = v.x")), doubled(8)),
    "an out-parameter: the arguments in the other order": (kernel(OUT_PARAMETER.replace("mix(w, v)", "mix(v, w)"), MIX),
                                                           doubled(8)),
    "fields: in the other order": (kernel(FIELDS.replace("v.a = w.x", "v.a = w.y").replace("v.b = w.y", "v.b = w.x"),
                                          FIELDS_BEFORE), doubled(8)),
    "fields: declared in the other order": (kernel(FIELDS, FIELDS_BEFORE.replace("float a; float b;", "float b; float a;")),
                                            doubled(8)),
    "names: the other block": (kernel(NAMES.replace("x[t * 2 + threadIdx.x]", "x[(t + 1) % 2 * 2 + threadIdx.x]"),
                                      NAMES_BEFORE), doubled(4)),
}

# what the reader does not read, and why
REFUSED = {
    # an address that the type's alignment does not divide: the GPU faults on it, or C++ leaves it undefined
    "float2: one float further": (kernel(PAIR.replace("x + 2 * i)", "x + 2 * i + 1)")), doubled(8),
                                  "float2 is used at an address that is not known to be a multiple of 8 bytes"),
    "float2: every float": (kernel(PAIR.replace("o + 2 * i)", "o + i)")), doubled(8),
                            "float2 is used at an address that is not known to be a multiple of 8 bytes"),
    "int4: one float further": (kernel("    int4 w = __ldg(reinterpret_cast<const int4*>(x + 1) + i);\n"
                                       "    *reinterpret_cast<int4*>(o + 4 * i) = w;\n"), copied(16),
                                "int4 is used at an address that is not known to be a multiple of 16 bytes"),
    "a float2 inside a float array": (kernel("    float a[2];\n    a[0] = x[2 * i];\n    a[1] = x[2 * i + 1];\n"
                                             "    *reinterpret_cast<float2*>(o + 2 * i) = *reinterpret_cast<float2*>(a);\n"),
                                      copied(8), "unsupported|not known to be a multiple of 8 bytes"),
    # past the end
    "int4: the next vector": (kernel(QUAD.replace("(x) + i)", "(x) + i + 1)"), QUAD_BEFORE), doubled(16),
                              "reading x: index may reach 16, past the end"),
    "an element past the array": (kernel(QUAD.replace("v.e[j].y = v.e[j].y", "v.e[j + 1].y = v.e[j].y"), QUAD_BEFORE),
                                  doubled(16), "of 4 cells is used up to cell"),
    # an integer is never read from a float's bits, nor stored into a cell
    "an int field read": (kernel("    int4 w = __ldg(reinterpret_cast<const int4*>(x) + i);\n"
                                 "    *reinterpret_cast<int4*>(o + 4 * i) = w;\n    float t = (float)w.x;\n"), copied(16),
                          "a int is read from memory that holds floats"),
    "an int field stored": (kernel("    int4 w = __ldg(reinterpret_cast<const int4*>(x) + i);\n    w.x = 0;\n"
                                   "    *reinterpret_cast<int4*>(o + 4 * i) = w;\n"), copied(16),
                            "only a float is stored in one"),
    # 16 bytes of another element type are not four floats
    "halves moved as an int4": ("#include <cuda_fp16.h>\n// lemma: launch k grid 2 block 2\n"
                                "__global__ void k(float* o, const __half* x) {\n"
                                "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                                "    int4 w = __ldg(reinterpret_cast<const int4*>(x) + i);\n"
                                "    *reinterpret_cast<int4*>(o + 4 * i) = w;\n}\n", copied(16),
                                "reinterpret_cast is from a pointer to float or to a struct"),
    "an int buffer read as a struct": ("// lemma: launch k grid 2 block 2\n"
                                       "__global__ void k(float* o, const float* x, const int* idx) {\n"
                                       "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                                       "    int4 w = __ldg(reinterpret_cast<const int4*>(idx) + i);\n"
                                       "    *reinterpret_cast<int4*>(o + 4 * i) = w;\n}\n", copied(16),
                                       "reinterpret_cast is from a pointer to float or to a struct"),
    # __ldg is a load of memory the launch does not write
    "__ldg of what the launch wrote": (kernel("    o[i] = x[i];\n    __syncthreads();\n    float v = __ldg(o + i);\n"
                                              "    o[i] = v * 2.0f;\n"), doubled(4),
                                       "o is read with __ldg and written by the same launch"),
    "__ldg of shared memory": (kernel("    __shared__ float s[2];\n    s[threadIdx.x] = x[i];\n    __syncthreads();\n"
                                      "    o[i] = __ldg(s + threadIdx.x) * 2.0f;\n"), doubled(4),
                               "__ldg reads a buffer, not __shared__ memory"),
    # a struct read before it holds a value
    "a field never written": (kernel(FIELDS.replace("    v.b = w.y * 2.0f;\n", ""), FIELDS_BEFORE), doubled(8),
                              "read before it is written"),
    # the order in which C++ evaluates the operands is not the reader's to choose
    "a call that writes its argument, inside an expression": (
        kernel("    float2 v = *reinterpret_cast<const float2*>(x + 2 * i);\n    float t = bump(v) + v.x;\n"
               "    v.x = t;\n    v.y = v.y * 2.0f;\n    *reinterpret_cast<float2*>(o + 2 * i) = v;\n",
               "__device__ float bump(float2& v) {\n    v.x = v.x * 2.0f;\n    return 0.0f;\n}\n"), doubled(8),
        "it is passed a struct it can write, so it is a statement of its own"),
    # layouts the reader does not model
    "padding inside": (kernel(PAIR, "struct Q { float a; float2 b; };\n"), doubled(8), "struct Q: padding before field b"),
    "padding at the end": (kernel(PAIR, "struct alignas(16) Q { float a; float b; };\n"), doubled(8),
                           "struct Q: it is empty, or has padding at its end"),
    "a method": (kernel(PAIR, "struct Q { float a; __device__ float get() { return a; } };\n"), doubled(8),
                 "struct Q: a struct holds plain fields"),
    "a bit-field": (kernel(PAIR, "struct Q { int a : 3; int b : 29; };\n"), doubled(8), "struct Q: a struct holds plain fields"),
    "a member with a value": (kernel(PAIR, "struct Q { float a = 2.0f; };\n"), doubled(8),
                              "struct Q: a struct holds plain fields"),
    "a union": (kernel(PAIR, "union U { float f; int n; };\n"), doubled(8), "may appear at the top level"),
    # other ways to a struct's memory
    "a C cast to a struct": (kernel(PAIR.replace("*reinterpret_cast<const float2*>(x + 2 * i)", "*(const float2*)(x + 2 * i)")),
                             doubled(8), "unsupported conversion"),
    "a reference to a float": (kernel("    float v = x[i];\n    dbl(v);\n    o[i] = v;\n",
                                      "__device__ void dbl(float& v) {\n    v = v * 2.0f;\n}\n"), doubled(4),
                               "unsupported type `float &`"),
    "a reference returned": (kernel(BY_REFERENCE.replace("twice(v);", "twice(v);\n    pick(v).x = 0.0f;"),
                                    TWICE + "__device__ float2& pick(float2& a) {\n    return a;\n}\n"), doubled(8),
                             "a function returns a value, not a reference"),
    "a local reference": (kernel(BY_REFERENCE.replace("twice(v);", "float2& r = v;\n    twice(r);"), TWICE), doubled(8),
                          "unsupported type for r"),
    "a struct as a kernel's buffer": ("// lemma: launch k grid 2 block 2\n__global__ void k(float2* o, const float2* x) {\n"
                                      "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    o[i] = x[i];\n}\n", copied(8),
                                      "parameters are float\\* or int\\* buffers"),
    # names for types
    "a name for a pointer": (kernel("    fp q = o;\n    q[i] = x[i] * 2.0f;\n", "typedef float* fp;\n"), doubled(4),
                             "a typedef or `using` names a scalar type or a struct"),
}


@pytest.mark.parametrize("name", FAITHFUL)
def test_the_faithful_kernel_is_proved(name):
    src, spec = FAITHFUL[name]
    v = gate(src, spec)
    assert v.ok and v.stage == "proved" and v.claim, v.detail


@pytest.mark.parametrize("name", WRONG)
def test_a_kernel_that_computes_something_else_is_not_proved(name):
    src, spec = WRONG[name]
    v = gate(src, spec)
    assert not v.ok and v.stage == "prove" and v.claim is None, (v.stage, v.detail)


@pytest.mark.parametrize("name", REFUSED)
def test_what_is_not_read_is_refused(name):
    src, spec, why = REFUSED[name]
    v = gate(src, spec)
    assert not v.ok and v.stage == "front-end", (v.stage, v.detail)
    assert re.search(why, v.detail), v.detail


def test_a_vector_store_is_one_value_for_each_lane():
    """What the reader makes of a store of two cells: lane 0 holds x, lane 1 holds y."""
    v = gate(kernel(PAIR), doubled(8))
    assert v.cand.text().splitlines()[-2] == (
        "def o[v0:8] = select(v0 % 2 == 0, x[v0 // 2 * 2] * 2.0, x[v0 // 2 * 2 + 1] * 2.0)")


def test_two_references_to_one_struct_see_each_other():
    """`both(v, v)`: the write through a is read through b, as on the GPU."""
    before = "__device__ void both(float2& a, const float2& b) {\n    a.x = a.x * 2.0f;\n    a.y = a.y + b.x;\n}\n"
    src = kernel(BY_REFERENCE.replace("twice(v);", "both(v, v);"), before)
    v = gate(src, doubled(8))
    assert not v.ok and v.stage == "prove"
    assert "x[v0 // 2 * 2 + 1] + x[v0 // 2 * 2] * 2.0" in v.cand.text()


def test_a_copy_of_a_struct_is_its_own():
    src = kernel(BY_REFERENCE.replace("twice(v);", "float2 w = v;\n    twice(v);\n    w.x = 0.0f;"), TWICE)
    assert gate(src, doubled(8)).ok
    stale = kernel(BY_REFERENCE.replace("twice(v);", "float2 w = v;\n    twice(v);").replace("= v;\n}", "= w;\n}"), TWICE)
    stale = stale.replace("(o + 2 * i) = v;", "(o + 2 * i) = w;")
    v = gate(stale, doubled(8))
    assert not v.ok and v.stage == "prove"


def test_the_claim_states_that_a_remainder_is_below_its_divisor_where_lanes_are_chosen_by_it():
    """`ml_b` (prove.py, G4): y % b is below b. Stated for a candidate that chooses a value
    by a remainder by b, with the divisor the program's own, and not for one that does not."""
    v = gate(kernel(PAIR), doubled(8))
    assert v.ok
    (stated,) = re.findall(r"for ~ml_2: (.*)", v.claim)
    two, = set(re.findall(r"for ~lit_2: \{(n\(\d+n\)) == 2n : Nat\}", v.claim))
    assert stated == f"@y: Nat -> {{Nat.is_lt(io(1n, y, {two}), {two}) == True{{}} : Bool}}"
    plain = gate(kernel(LDG), doubled(4))
    assert plain.ok and "ml_" not in plain.claim


def _texts():
    return {**{k: v[0] for k, v in FAITHFUL.items()}, **{k: v[0] for k, v in WRONG.items()},
            **{k: v[0] for k, v in REFUSED.items()}}


@pytest.mark.parametrize("name", _texts())
def test_the_clang_program_reads_each_text_as_the_library_does(name, monkeypatch):
    """`libclang_tree` rebuilds the clang program's tree for the declarations and expressions
    of this file too: both give the same `Unit`, or both are refused."""
    import test_libclang
    if test_libclang.PROGRAM is None:
        pytest.skip("needs the clang program")
    test_libclang._same(_texts()[name], monkeypatch)


# -- NVRTC: the ground truth ---------------------------------------------------------------

def _nvrtc():
    path = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "production", "nvrtc_check.py")
    spec = importlib.util.spec_from_file_location("nvrtc_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.library() is None:
        pytest.skip("NVRTC is not installed")
    return module


def test_every_text_compiles_under_nvrtc():
    nvrtc = _nvrtc()
    for name, src in _texts().items():
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)


def test_nvrtc_lays_the_vector_types_out_as_the_prelude_does():
    """float2 is two floats aligned to 8 bytes and int4 four ints aligned to 16: what
    `clang.PRELUDE` declares, and what the reader's cells stand for."""
    nvrtc = _nvrtc()
    facts = ["sizeof(float2) == 8", "alignof(float2) == 8", "sizeof(int4) == 16", "alignof(int4) == 16",
             "sizeof(int) == 4", "sizeof(float) == 4", "sizeof(long long) == 8"]
    body = "__global__ void k(float2* p, int4* q) { p->y = 1.0f; q->y = 1; q->z = 2; q->w = 3; }\n"
    ok, log, ptx = nvrtc.compile_cuda("".join(f'static_assert({f}, "");\n' for f in facts) + body)
    assert ok, log
    # the fields in declaration order, four bytes each: y at 4, z at 8, w at 12. NVRTC may
    # store two neighbouring ints as one 64-bit number, the lower address in the low half.
    held = {reg: int(value) for reg, value in re.findall(r"mov\.u\d+\s+(%\w+), (\d+);", ptx)}
    stored = []
    for width, at, reg in re.findall(r"st\.global\.u(\d+)\s+\[%rd\d+\+(\d+)\], (%\w+);", ptx):
        for k in range(int(width) // 32):
            stored.append((int(at) + 4 * k, held[reg] >> (32 * k) & 0xFFFFFFFF))
    assert sorted(stored) == [(4, 1), (4, 0x3F800000), (8, 2), (12, 3)], ptx
    ok, _, _ = nvrtc.compile_cuda('static_assert(alignof(float2) == 4, "");\n' + body)
    assert not ok                       # the check has teeth
    body = "__global__ void k(float* o) { o[0] = 0.0f; }\n"
    prelude = clang.parse("// lemma: launch k grid 1 block 1\n" + body).records
    assert [(r.name, len(r.cells), r.align) for r in prelude.values()] == [("float2", 2, 8), ("int4", 4, 16)]


def test_nvrtc_reloads_memory_after_a_store_through_another_type():
    """The reader takes a store through a pointer of one type to be seen by a load through a
    pointer of another (a PackedVec moved as an int4). NVRTC compiles it so: after the second
    store, each function loads its result again instead of returning the 1.0f it stored."""
    nvrtc = _nvrtc()
    src = """struct P { float a; float b; };
__device__ __noinline__ float f(float* a, int* b) { *a = 1.0f; *b = 0; return *a; }
__device__ __noinline__ float g(P* p, float2* q) { p->a = 1.0f; q->x = 2.0f; return p->a; }
__device__ __noinline__ float h(float2* p, int4* q) { p->x = 1.0f; q->x = 2; return p->x; }
__global__ void k(float* o, float* q) {
    o[1] = f(o, reinterpret_cast<int*>(q));
    o[2] = g(reinterpret_cast<P*>(o), reinterpret_cast<float2*>(q));
    o[3] = h(reinterpret_cast<float2*>(o), reinterpret_cast<int4*>(q));
}
"""
    ok, log, ptx = nvrtc.compile_cuda(src)
    assert ok, log
    bodies = [part.split("ret;")[0] for part in ptx.split(".func")[1:] if "_param_" in part]
    assert len(bodies) == 3
    for text in bodies:
        stores = [m.start() for m in re.finditer(r"st\.global", text)]
        assert len(stores) == 2 and "ld.global.f32" in text[stores[1]:], text


def test_nvrtc_checks_the_layouts_the_reading_used():
    """`Plan.assumes`: the launcher gives NVRTC the size and alignment of every struct the
    reading used, after the text (`gpu.agreed`). A reading that took another layout for
    NVRTC's types is then not built."""
    from lemma import gpu, kernels
    nvrtc = _nvrtc()
    src, spec = FAITHFUL["int4 and __ldg"]
    _, plan = kernels.lift(src, spec)
    assert plan.assumes == (
        'static_assert(sizeof(float) == 4 && sizeof(int) == 4 && sizeof(unsigned int) == 4, "lemma: a cell is four bytes");',
        'static_assert(sizeof(V) == 16 && alignof(V) == 16, "lemma: the layout of V");',
        'static_assert(sizeof(float2) == 8 && alignof(float2) == 8, "lemma: the layout of float2");',
        'static_assert(sizeof(int4) == 16 && alignof(int4) == 16, "lemma: the layout of int4");')
    text = gpu.agreed(src, plan)
    assert text.startswith(src) and text[len(src):].startswith("\n\nnamespace lemma_agree {\nstatic_assert(")
    ok, log, _ = nvrtc.compile_cuda(text)
    assert ok, log
    misjudged = text.replace("alignof(float2) == 8", "alignof(float2) == 4")
    ok, log, _ = nvrtc.compile_cuda(misjudged)
    assert not ok and "lemma: the layout of float2" in log
    # a kernel without structs is compiled as it stands
    plain, spec = FAITHFUL["__ldg"]
    _, plan = kernels.lift(plain, spec)
    assert plan.assumes == () and gpu.agreed(plain, plan) == plain
    for name, (src, spec) in FAITHFUL.items():
        ok, log, _ = nvrtc.compile_cuda(gpu.agreed(src, kernels.lift(src, spec)[1]))
        assert ok, (name, log)
