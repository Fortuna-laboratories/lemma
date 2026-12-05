"""CUDA the reader once read differently from the GPU (Francesco215/lemma#14).

Each kernel here compiles under NVRTC and once lifted, and was proved, as a program other
than the one the GPU runs. The reader now either refuses it or lifts what the GPU computes.
"""
import numpy as np
import pytest

from lemma import clang, cuda, gpu, kernels
from lemma.core import Def, IBin, IConst, Input, IVar, Program, Read, Sum

pytestmark = pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang")


def ident(n=4, rows=4):
    return Program([Input("x", (n,))], [Def("o", ("v0",), (rows,), Read("x", (IVar("v0"),)))], ["o"])


def body(text, grid=1, block=4, before=""):
    return f"{before}// lemma: launch f grid {grid} block {block}\n__global__ void f(float* o, const float* x) {{\n{text}}}\n"


BUMP = "__device__ int bump(float* acc, float v) {\n    acc[0] += v;\n    return %d;\n}\n"


PRAGMA_THEN_RETURN = """    int t = threadIdx.x;
    #pragma unroll /*
    // */ /*
    o[t] = x[t];
    return;
    // */
    for (int k = 0; k < 1; k++) {
        o[t] = 0.0f;
    }
"""


@pytest.mark.parametrize("text", [
    PRAGMA_THEN_RETURN,
    # one directive to the preprocessor: the store is the pragma's operand, not code
    "    int t = threadIdx.x;\n    o[t] = x[t];\n    #pragma unroll /*\n    */ o[t] = 0.0f;\n",
    "    int t = threadIdx.x;\n    /* a\n    */ #pragma unroll\n    o[t] = x[t];\n",
])
def test_a_pragma_line_that_a_longer_comment_crosses_is_refused(text):
    with pytest.raises(cuda.Reject, match="preprocessor"):
        kernels.lift(body(text), ident())


@pytest.mark.parametrize("line", ["    #pragma unroll 16 // fine\n", "    #pragma unroll /* 4 */\n",
                                  "    /* a */ #pragma unroll 4 /* b */ // c\n"])
def test_only_the_pragma_is_blanked_and_comments_stay_where_they_are(line):
    def comments(s):            # the text of every comment, where it stands, as a C scan finds them
        return "".join(a if a != b else " " for a, b in zip(s, clang._blank_comments(s)))

    read = clang.without_compiler_hints(line)
    assert "pragma" not in read and len(read) == len(line)
    assert comments(read) == comments(line)
    assert not clang._blank_comments(read).strip()


@pytest.mark.parametrize("text", [
    "    int big = 4294967295u;\n    int d = big / 2147483647;\n    o[t] = x[t + d];\n",
    "    float v = x[t];\n    for (int k = (int)4294967295u; k < 1; k++) {\n        v = 0.0f;\n    }\n    o[t] = v;\n",
    "    int big = 4294967295u;\n    o[t] = x[big % 4];\n",
    "    unsigned int big = 2147483648u;\n    o[t] = x[big % 4];\n",
])
def test_integers_past_int_max_are_refused(text):
    with pytest.raises(cuda.Reject, match="INT_MAX"):
        kernels.lift(body("    int t = threadIdx.x;\n" + text), ident(6))


@pytest.mark.parametrize("cond", ["t < 1", "t < 2", "t >= 2"])
def test_a_branch_inside_a_sum_leaves_the_terms_already_summed_alone(cond):
    spec = Program([Input("x", (4, 4))], [Def("o", ("v0",), (4,), Sum("v1", 4, Read("x", (IConst(0), IVar("v1")))))],
                   ["o"])
    src = body(f"""    int t = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < 4; k++) {{
        s += x[t * 4 + k];
        if ({cond}) {{
            float d = 0.0f;
        }}
    }}
    o[t] = s;
""")
    got = kernels.lift(src, spec)[0].defs[-1].body
    assert isinstance(got, Sum) and got.body == Read("x", (IVar("v0"), IVar(got.var))), got


def test_a_loop_over_the_thread_inside_a_loop_with_barriers_leaves_the_sums_alone():
    src = body("""    __shared__ float sh[4];
    int t = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < 4; k++) {
        s += x[t * 4 + k];
        for (int j = t; j < 4; j += 4) {
            sh[j] = 0.0f;
        }
        __syncthreads();
    }
    o[t] = s;
""")
    got = kernels.lift(src, ident(16))[0].defs[-1].body
    position = IBin("+", IBin("*", IVar("v0"), IConst(4)), IVar(got.var))
    assert isinstance(got, Sum) and got.body == Read("x", (position,)), got


def test_a_call_in_a_loop_start_read_again_after_a_split_is_refused():
    src = BUMP % 0 + """// lemma: launch f grid 2 block 4
__global__ void f(float* o, const float* x) {
    float acc[1];
    acc[0] = 0.0f;
    for (int j = bump(acc, x[blockIdx.x * 4 + threadIdx.x]) + threadIdx.x; j < 4; j += 4) {
        o[blockIdx.x * 4 + j] = acc[0];
    }
}
"""
    with pytest.raises(cuda.Reject, match="calls a function"):
        kernels.lift(src, ident(8, 8))


def test_a_call_in_a_condition_read_again_after_a_split_is_refused():
    src = body("""    int b = blockIdx.x;
    int t = threadIdx.x;
    float acc[1];
    acc[0] = 0.0f;
    if (b < bump(acc, x[b * 4 + t])) {
        float d = 0.0f;
    }
    o[b * 4 + t] = acc[0];
""", grid=2, before=BUMP % 1)
    with pytest.raises(cuda.Reject, match="calls a function"):
        kernels.lift(src, ident(8, 8))


def test_a_call_in_a_float4_address_is_refused():
    src = ("__device__ int bump(float* acc, float v) {\n    acc[0] += v;\n    return 0;\n}\n"
           "// lemma: launch f grid 1 block 1\n__global__ void f(float* o, const float* x) {\n"
           "    float acc[1];\n    acc[0] = 0.0f;\n    float4 v = *(const float4*)(x + bump(acc, x[0]));\n"
           "    o[0] = acc[0] + v.x;\n}\n")
    spec = Program([Input("x", (4,))], [Def("o", ("v0",), (1,), Read("x", (IConst(0),)))], ["o"])
    with pytest.raises(cuda.Reject, match="float4"):
        kernels.lift(src, spec)


# -- indices left on the device ------------------------------------------------------------------

class _Indices(gpu.ResidentIndex):
    """Indices as `as_index` leaves them, kept on the host for the test."""
    __slots__ = ("values",)

    def __init__(self, values, bound):
        super().__init__(None, 0, len(values), None, bound)
        self.values = np.asarray(values)

    def download(self, shape, dtype):
        return self.values.reshape(shape)


def test_resident_indices_are_checked_against_the_bound_the_proof_assumes():
    inp = ("y", "index", 3, 4)
    gpu._admit(inp, _Indices([0, 3, 1], 4))             # made for this axis: nothing to check
    gpu._admit(inp, _Indices([0, 3, 1], 9))             # made for a longer axis, but inside this one
    with pytest.raises(IndexError):
        gpu._admit(inp, _Indices([0, 8, 1], 9))
    with pytest.raises(ValueError):
        gpu._admit(inp, _Indices([0, 1], 4))
    with pytest.raises(TypeError):
        gpu._admit(("x", "real", 3, None), _Indices([0, 1, 2], 4))
