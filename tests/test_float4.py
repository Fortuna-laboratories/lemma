"""Four floats read at once: `float4 v = *(const float4*)(p + i);`.

The reader reads it as four reads, v.x = p[i] up to v.w = p[i + 3], from a `const float*`
parameter of the kernel: a buffer no launch writes while it reads it. A kernel written that
way spells a dot product as four terms at consecutive positions; the proof writer gathers
them into a sum of four (`normal.gather`, with the values of the literals 1 to 4), and three
sums nested over a chunk, a lane and the four floats merge into one (`normal.deeper`).

The kernels are written by hand, so they are read and proved on the CPU only, apart from
one launch through `GpuProgram` that checks the buffers start at 16-byte boundaries.
"""
import numpy as np
import pytest

from lemma import clang, core, kernels, prove
from lemma.core import Add, Def, IBin, IConst, IVar, Input, Mul, Program, Read, Sum

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")


def dot_spec(rows=2, cols=3, k=8):
    """ret[t, o] = sum over k of x[t, k] * w[o, k]"""
    t, o, j = IVar("t"), IVar("o"), IVar("k")
    return Program([Input("x", (rows, k)), Input("w", (cols, k))],
                   [Def("ret", ("t", "o"), (rows, cols), Sum("k", k, Mul(Read("x", (t, j)), Read("w", (o, j)))))],
                   ["ret"])


DOT = """\
// lemma: launch f grid 3 block 2
__global__ void f(float* ret, const float* x, const float* w) {
    int o = blockIdx.x;
    int t = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 2; c++) {
        float4 a = *(const float4*)(x + t * 8 + c * 4);
        float4 b = *(const float4*)(w + o * 8 + c * 4);
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    ret[t * 3 + o] = s;
}
"""

SCALAR = """\
// lemma: launch f grid 3 block 2
__global__ void f(float* ret, const float* x, const float* w) {
    int o = blockIdx.x;
    int t = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 2; c++) {
        s += x[t * 8 + c * 4] * w[o * 8 + c * 4] + x[t * 8 + c * 4 + 1] * w[o * 8 + c * 4 + 1]
             + x[t * 8 + c * 4 + 2] * w[o * 8 + c * 4 + 2] + x[t * 8 + c * 4 + 3] * w[o * 8 + c * 4 + 3];
    }
    ret[t * 3 + o] = s;
}
"""


def test_a_float4_is_read_as_its_four_floats():
    spec = dot_spec()
    four, _ = kernels.lift(DOT, spec)
    one, _ = kernels.lift(SCALAR, spec)
    assert four.text() == one.text()
    rng = np.random.default_rng(0)
    data = {"x": rng.normal(size=(2, 8)), "w": rng.normal(size=(3, 8))}
    np.testing.assert_allclose(core.run(four, data)["ret"], data["x"] @ data["w"].T, rtol=1e-12)


@needs_bend
def test_four_terms_at_consecutive_positions_are_a_sum_of_four(strict):
    spec = dot_spec()
    cand, _ = kernels.lift(DOT, spec)
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason


WRONG = {
    "a term read twice": ("a.z * b.z", "a.y * b.y"),
    "a float of the next row": ("float4 b = *(const float4*)(w + o * 8 + c * 4);",
                                "float4 b = *(const float4*)(w + (o + 1) % 3 * 8 + c * 4);"),
    "the parts crossed": ("a.w * b.w", "a.w * b.z"),
    "the chunks overlap": ("x + t * 8 + c * 4)", "x + t * 8 + c * 2)"),
}


@needs_bend
@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_float4_dot_product_is_refused(what, strict):
    old, new = WRONG[what]
    assert DOT.count(old) == 1
    spec = dot_spec()
    cand, _ = kernels.lift(DOT.replace(old, new), spec)
    rng = np.random.default_rng(0)
    data = {"x": rng.normal(size=(2, 8)), "w": rng.normal(size=(3, 8))}
    assert np.abs(core.run(cand, data)["ret"] - data["x"] @ data["w"].T).max() > 1e-3
    r = prove.check(spec, cand)
    assert not r.ok and r.claim is None


REFUSED = {
    "a part assigned": ("        s += a.x", "        a.x = 0.0f;\n        s += a.x"),
    "a float4 copied whole": ("        s += a.x", "        float4 e = a;\n        s += e.x"),
    "read from an output": ("float4 a = *(const float4*)(x + t * 8 + c * 4);",
                            "float4 a = *(const float4*)(ret + t * 8 + c * 4);"),
    "read from shared memory": ("    float s = 0.0f;\n", "    __shared__ float sh[8];\n    sh[t] = 0.0f;\n    float s = 0.0f;\n"
                                "    float4 z = *(const float4*)(sh + 0);\n    s += z.x;\n"),
    "read through a local pointer": ("    float s = 0.0f;\n", "    const float* q = x;\n    float s = 0.0f;\n    float4 z = *(const float4*)(q + 0);\n    s += z.x;\n"),
    "read from int memory": ("const float* w)", "const float* w, const int* n)"),
}


@pytest.mark.parametrize("what", REFUSED)
def test_other_uses_of_float4_are_refused(what):
    old, new = REFUSED[what]
    text = DOT.replace(old, new)
    if what == "read from int memory":
        text = text.replace("        s += a.x", "        float4 z = *(const float4*)(n + 0);\n        s += a.x")
    assert text != DOT
    with pytest.raises(clang.Reject):
        kernels.lift(text, dot_spec())


def test_a_float4_in_a_device_function_is_refused():
    """A function's const float* parameter may be bound to shared memory the kernel writes."""
    text = DOT.replace("__global__ void f", "__device__ float first(const float* p) {\n"
                       "    float4 v = *(const float4*)(p + 0);\n    return v.x;\n}\n__global__ void f")
    with pytest.raises(clang.Reject):
        kernels.lift(text, dot_spec())


@needs_bend
@pytest.mark.parametrize("chunks, lanes", [(2, 2), (7, 32)])
def test_a_warp_whose_lanes_read_four_floats_of_every_chunk_is_proved(chunks, lanes, strict):
    """sum over lanes p of sum over chunks c of the four terms at c * 4P + p * 4 + i: the
    positions are three digits, the lane's in the middle. Exchanged and merged, one sum."""
    k = chunks * lanes * 4
    t, u, p, c = IVar("t"), IVar("u"), IVar("p"), IVar("c")

    def at(i):
        pos = IBin("+", IBin("*", p, IConst(4)), IBin("*", c, IConst(4 * lanes)))
        return pos if i == 0 else IBin("+", pos, IConst(i))

    def term(i):
        return Mul(Read("w", (u, at(i))), Read("x", (t, at(i))))

    four = Add(Add(Add(term(0), term(1)), term(2)), term(3))
    inputs = [Input("x", (3, k)), Input("w", (2, k))]
    spec = Program(inputs, [Def("ret", ("t", "u"), (3, 2), Sum("k", k, Mul(Read("w", (u, IVar("k"))), Read("x", (t, IVar("k"))))))],
                   ["ret"])
    cand = Program(inputs, [Def("part", ("u", "p", "t"), (2, lanes, 3), Sum("c", chunks, four)),
                            Def("ret", ("t", "u"), (3, 2), Sum("q", lanes, Read("part", (u, IVar("q"), t))))], ["ret"])
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason


def test_every_buffer_starts_at_a_multiple_of_sixteen_bytes():
    from lemma import gpu
    if not gpu.available():
        pytest.skip("no CUDA device")
    import cupy as cp
    pack = gpu._Packed(cp, {"a": 3, "b": 5, "c": 8, "d": 1}, np.float32)
    assert all(off % 4 == 0 for off in pack.offset.values()) and pack.total % 4 == 0


def test_the_gpu_reads_four_floats_where_the_reader_reads_them(monkeypatch):
    """Inputs of 3 and 8 elements side by side: the second starts 16 bytes in, not 12."""
    from lemma import gpu
    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    text = """\
// lemma: launch f grid 1 block 2
__global__ void f(float* ret, const float* a, const float* w) {
    int t = threadIdx.x;
    float4 v = *(const float4*)(w + t * 4);
    ret[t] = a[t] + v.x + v.y * 2.0f + v.z * 3.0f + v.w * 4.0f;
}
"""
    i, j = IVar("i"), IVar("j")
    spec = Program([Input("a", (3,)), Input("w", (8,))], [Def("ret", ("i",), (2,), Read("a", (i,)))], ["ret"])
    cand, plan = kernels.lift(text, spec)
    data = {"a": np.array([1.0, 2.0, 3.0], np.float32), "w": np.arange(8, dtype=np.float32)}
    want = core.run(cand, data)["ret"]
    program = gpu.GpuProgram(text, cand, plan=plan)
    np.testing.assert_allclose(program(data)["ret"], want, rtol=1e-6)


@needs_bend
def test_a_position_after_an_offset_is_joined_from_its_digits(strict):
    """(a + (y / 4) * 4) + y % 4 is a + y: a column of a head written from a warp's digits."""
    from lemma.core import IBin
    v0, v1 = IVar("v0"), IVar("v1")
    a = IBin("*", v0, IConst(8))
    digits = IBin("+", IBin("+", a, IBin("*", IBin("//", v1, IConst(4)), IConst(4))), IBin("%", v1, IConst(4)))
    inputs = [Input("w", (16,))]
    spec = Program(inputs, [Def("ret", ("v0", "v1"), (2, 8), Read("w", (IBin("+", a, v1),)))], ["ret"])
    cand = Program(inputs, [Def("ret", ("v0", "v1"), (2, 8), Read("w", (digits,)))], ["ret"])
    r = prove.check(spec, cand)
    assert r.ok and r.claim, r.reason
