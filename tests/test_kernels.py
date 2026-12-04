"""kernels.py: CUDA with its own launches, read through clang into the core calculus.

Ground truth for a lifted launch is the equation written by hand here. The
second half is the other direction: programs that compile and run, and that
the front-end must refuse because it cannot account for what they compute.
"""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import clang, core, cuda, kernels, prove
from lemma.core import Const, Def, Input, Program

from conftest import HAVE_BEND

pytestmark = pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang")

PROPOSALS = Path(__file__).resolve().parents[1] / "examples/proposals"
FUSED = PROPOSALS / "fused"          # written by hand, to find out what the front-end and the prover needed
CODEX = PROPOSALS / "codex"          # replies of the Codex CLI to `llm.propose`, kept as received


def spec(outs: dict, output=None):
    """Fixed inputs and outputs of the given shapes (lift only reads the interface)."""
    inputs = [Input("a", (4, 128)), Input("b", (128,)), Input("m", (3, 5)), Input("sc", ()),
              Input("y", (4,), "index", 128), Input("u", (4,), "index", None)]
    defs = [Def(n, tuple(f"v{k}" for k in range(len(s))), s, Const(0.0)) for n, s in outs.items()]
    return Program(inputs, defs, [output or list(outs)[-1]])


def lifted(src, outs=None, output=None):
    return kernels.lift(src, spec(outs or {"o": (4,)}, output))


def text(prog):
    return [core.print_def(d) for d in prog.defs]


def rejected(src, why, outs=None):
    with pytest.raises(cuda.Reject, match=why):
        lifted(src, outs)


ALL = "float* o, const float* a, const float* b, const int* y, const int* u"


def one(body, block=4, grid=1, params="float* o, const float* a, const float* b", before=""):
    return (f"{before}// lemma: launch f grid {grid} block {block}\n"
            f"__global__ void f({params}) {{\n{body}\n}}\n")


# -- what a launch computes ----------------------------------------------------------------

MATVEC = one("""    int t = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < 128; k++) s += a[t * 128 + k] * b[k];
    o[t] = s;""")


def test_one_thread_per_element():
    prog, plan = lifted(MATVEC)
    assert text(prog) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]
    assert plan.launches == (kernels.Launch("f", 1, 4, ("o", "a", "b")),)
    assert plan.buffers == {"o": 4}


def test_a_scalar_output_keeps_the_spec_shape():
    """One element stored at position 0 is the 0-d output the spec asks for, not a [1] tensor."""
    prog, _ = lifted(one("""    float s = 0.0f;
    for (int k = 0; k < 128; k++) s += b[k];
    o[0] = s;""", block=1), {"o": ()})
    assert prog.defs[-1].shape == () and text(prog) == ["def o[] = sum[v0:128](b[v0])"]


def test_the_older_prologue_reads_the_same_way():
    src = one("""    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s = 0.0f;
    for (int k = 0; k < 128; k++) s += a[i * 128 + k] * b[k];
    o[i] = s;""", block=3, grid=2)
    assert text(lifted(src)[0]) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]


def test_an_accumulator_may_start_anywhere():
    src = one("""    int t = threadIdx.x;
    float s = b[t];
    for (int k = 0; k < 128; k++) s += a[t * 128 + k] * b[k];
    o[t] = s;""")
    assert text(lifted(src)[0]) == ["def o[v0:4] = b[v0] + sum[v1:128](a[v0, v1] * b[v1])"]


def test_a_loop_striding_from_the_thread_covers_every_element():
    src = one("""    for (int j = threadIdx.x; j < 128; j += blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < 4; r++) s += a[r * 128 + j];
        o[j] = s * b[j];
    }""", block=32)
    assert text(lifted(src, {"o": (128,)})[0]) == ["def o[v0:128] = sum[v1:4](a[v1, v0]) * b[v0]"]


def test_shared_memory_and_a_barrier_give_two_tensors():
    src = one("""    __shared__ float h[128];
    int t = threadIdx.x;
    h[t] = fmaxf(b[t], 0.0f);
    __syncthreads();
    if (t < 4) {
        float s = 0.0f;
        for (int k = 0; k < 128; k++) s += a[t * 128 + k] * h[k];
        o[t] = s;
    }""", block=128)
    prog, plan = lifted(src)
    assert text(prog) == ["def h[v0:128] = relu(b[v0])", "def o[v0:4] = sum[v1:128](a[v0, v1] * h[v1])"]
    assert plan.buffers == {"o": 4}            # shared memory is the kernel's own


def test_a_declared_shape_gives_private_memory_its_axes():
    src = one("""    __shared__ float h[15];
    int t = threadIdx.x;
    if (t < 15) h[t] = m[t] * m[t];
    __syncthreads();
    if (t < 3) {
        float s = 0.0f;
        for (int k = 0; k < 5; k++) s += h[t * 5 + k];
        o[t] = s;
    }""", block=16, params="float* o, const float* m", before="// lemma: shape h 3 5\n")
    assert text(lifted(src, {"o": (3,)})[0]) == ["def h[v0:3, v1:5] = m[v0, v1] * m[v0, v1]",
                                                 "def o[v0:3] = sum[v1:5](h[v0, v1])"]


def test_device_functions_and_pointer_offsets_are_read_in_place():
    src = """__device__ float dot(const float* row, const float* w, int n) {
    float s = 0.0f;
    for (int k = 0; k < n; k++) s += row[k] * w[k];
    return s;
}
// lemma: launch f grid 1 block 4
__global__ void f(float* o, const float* a, const float* b) {
    o[threadIdx.x] = dot(a + threadIdx.x * 128, b, 128);
}
"""
    assert text(lifted(src)[0]) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]


def test_two_launches_pass_a_private_buffer():
    src = """// lemma: launch first grid 1 block 128
__global__ void first(float* sq, const float* b) {
    sq[threadIdx.x] = b[threadIdx.x] * b[threadIdx.x];
}
// lemma: launch second grid 2 block 2
__global__ void second(float* o, const float* a, const float* sq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < 128; k++) s += a[i * 128 + k] * sq[k];
    o[i] = s;
}
"""
    prog, plan = lifted(src)
    assert text(prog) == ["def sq[v0:128] = b[v0] * b[v0]", "def o[v0:4] = sum[v1:128](a[v0, v1] * sq[v1])"]
    assert plan.buffers == {"sq": 128, "o": 4}
    assert [(l.kernel, l.grid, l.block) for l in plan.launches] == [("first", 1, 128), ("second", 2, 2)]


def test_maximum_minimum_and_the_other_conditional_forms():
    src = one("""    int t = threadIdx.x;
    float x = b[t];
    float big = b[0];
    for (int k = 0; k < 128; k++) big = fmaxf(big, b[k]);
    float r = x > 0.0f ? x : 0.0f;
    float st = x > 0.0f ? 1.0f : 0.0f;
    o[t] = big + r * st + (t == y[t] ? x : 0.0f) + fminf(x, big);""", params=ALL)
    assert text(lifted(src)[0]) == [
        "def o[v0:4] = max[v1:128](init=b[0], b[v1]) + relu(b[v0]) * step(b[v0]) + select(v0 == y[v0], b[v0], 0.0) "
        "+ (b[v0] - relu(b[v0] - max[v2:128](init=b[0], b[v2])))"]


def test_a_short_loop_that_is_not_a_sum_is_executed():
    src = one("""    int t = threadIdx.x;
    float acc[2];
    for (int r = 0; r < 2; r++) acc[r] = b[t * 2 + r];
    float p = 1.0f;
    for (int r = 0; r < 2; r++) p = p * acc[r];
    o[t] = p;""")
    assert text(lifted(src)[0]) == ["def o[v0:4] = b[v0 * 2] * b[v0 * 2 + 1]"]


def test_an_array_keeps_its_identity_under_another_name():
    """A loop that writes an array through a pointer, or inside a helper, is executed
    iteration by iteration after a first reading is abandoned. The array must be the same one."""
    through_pointer = one("""    int t = threadIdx.x;
    float acc[2];
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    float* p = acc;
    for (int r = 0; r < 2; r++) p[r] = b[t * 2 + r];
    o[t] = acc[0] + acc[1];""")
    assert text(lifted(through_pointer)[0]) == ["def o[v0:4] = b[v0 * 2] + b[v0 * 2 + 1]"]
    in_a_helper = """__device__ void fill(float* p, const float* b, int t) {
    for (int r = 0; r < 2; r++) p[r] = b[t * 2 + r];
}
// lemma: launch f grid 1 block 4
__global__ void f(float* o, const float* b) {
    int t = threadIdx.x;
    float acc[2];
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    fill(acc, b, t);
    o[t] = acc[0] + acc[1];
}
"""
    assert text(lifted(in_a_helper)[0]) == ["def o[v0:4] = b[v0 * 2] + b[v0 * 2 + 1]"]


def test_macros_are_expanded_by_clang():
    src = "#define WIDTH 128\n" + one("""    int t = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < WIDTH; k++) s += a[t * WIDTH + k];
    o[t] = s;""")
    assert text(lifted(src)[0]) == ["def o[v0:4] = sum[v1:128](a[v0, v1])"]


# -- what must be refused -------------------------------------------------------------------

READ = "    int t = threadIdx.x;\n"


@pytest.mark.parametrize(("body", "why"), [
    ("    o[0] = b[threadIdx.x];", "several threads or iterations write the same element"),
    (READ + "    if (t < 2) o[2 * t] = b[t];", "skips or repeats elements"),
    (READ + "    o[t] = b[t];\n    o[t] = a[t];", "two stores write the same elements"),
    (READ + "    if (t < 2) o[t] = b[t];", "no launch computes all of o|written once, whole"),
    (READ + "    o[t] = b[t + 125];", "index may reach 128"),
    (READ + "    o[t + 1] = b[t];", "past the end of a buffer of 4"),
    (READ + "    o[t] = b[t - 1];", "may go below zero"),
    (READ + "    o[t] = b[t] * 0.5;", "f suffix"),
    (READ + "    float s = 0.0f;\n    float u = 0.0f;\n    for (int k = 0; k < 128; k++) {\n"
            "        float w = s;\n        s = u + b[k];\n        u = w * 0.5f;\n    }\n    o[t] = s;",
     "read each other"),
    (READ + "    float s = 0.0f;\n    for (int k = 0; k < 128; k++) { s += b[k]; k++; }\n    o[t] = s;",
     "changed inside the loop"),
    (READ + "    int n = 100;\n    float s = 0.0f;\n    for (int k = 0; k < n; k++) { s += b[k]; n = 50; }\n    o[t] = s;",
     "changed inside the loop"),
    (READ + "    float s = 0.0f;\n    for (int k = 0; k < t; k += 2) s += b[k];\n    o[t] = s;", "runs between constants"),
    (READ + "    o[t] = b[t] > a[t] ? 1.0f : 2.0f;", "maximum, a minimum, relu or step"),
    (READ + "    o[t] = b[t] >= 0.0f ? 1.0f : 0.0f;", "maximum, a minimum, relu or step"),
    (READ + "    while (t < 4) { o[t] = b[t]; }", "unsupported statement"),
])
def test_refused_single_phase(body, why):
    rejected(one(body), why)


def test_a_loop_up_to_the_thread_is_a_sum_of_as_many_terms():
    """Thread t adds its first t terms, thread 0 none (tests/test_varying_sums.py has the rest)."""
    prog, _ = lifted(one(READ + "    float s = 0.0f;\n    for (int k = 0; k < t; k++) s += b[k];\n    o[t] = s;"))
    assert text(prog) == ["def o[v0:4] = sum[v1:v0](b[v1])"]


@pytest.mark.parametrize(("body", "why"), [
    # a thread reads what another thread writes between the same two barriers
    ("    __shared__ float h[4];\n" + READ + "    h[t] = b[t];\n    o[t] = h[3 - 0];", "not one tensor written before"),
    ("    __shared__ float h[4];\n" + READ + "    h[t] = b[t];\n    __syncthreads();\n"
     "    o[t] = h[(t + 1) % 4];\n    h[t] = a[t];", "read and written between the same two barriers"),
    # a barrier some threads do not reach
    ("    __shared__ float h[4];\n" + READ + "    h[t] = b[t];\n    if (t < 2) { __syncthreads(); }\n    o[t] = h[t];",
     "must be reached by every thread"),
    ("    __shared__ float h[4];\n" + READ + "    if (t >= 2) return;\n    h[t] = b[t];\n    __syncthreads();\n    o[t] = h[t];",
     "must be reached by every thread"),
    # memory a loop with barriers rewrites holds only its last iteration afterwards
    ("    __shared__ float h[4];\n" + READ + "    for (int r = 0; r < 2; r++) { h[t] = b[t]; __syncthreads(); }\n    o[t] = h[t];",
     "used only inside that loop"),
    # memory never written
    ("    __shared__ float h[4];\n" + READ + "    o[t] = h[t];", "not one tensor written before"),
    ("    __shared__ float h[4];\n" + READ + "    h[t + 1] = b[t];\n    __syncthreads();\n    o[t] = b[t];",
     "past the end of a buffer of 4"),
])
def test_refused_phases(body, why):
    rejected(one(body), why)


def test_an_index_tensor_without_a_bound_is_not_an_index():
    rejected(one(READ + "    o[t] = b[u[t]];", params=ALL), "no known bound")
    assert text(lifted(one(READ + "    o[t] = b[y[t]];", params=ALL))[0]) == ["def o[v0:4] = b[y[v0]]"]


def test_code_after_a_return_every_thread_takes_is_not_run():
    src = one(READ + "    o[t] = b[t];\n    return;\n    o[t] = a[t];")
    assert text(lifted(src)[0]) == ["def o[v0:4] = b[v0]"]


def test_lanes_of_a_block_take_different_roles():
    """Two blocks of four lanes. Every lane squares one element of its block's row of m;
    after the barrier lanes 0 and 1 each add two of the squares."""
    body = """    __shared__ float h[4];
    int lane = threadIdx.x;
    int row = blockIdx.x;
    h[lane] = m[row * 5 + lane] * m[row * 5 + lane];
    __syncthreads();
    if (lane < 2) o[row * 2 + lane] = h[lane * 2] + h[lane * 2 + 1];"""
    src = one(body, block=4, grid=2, params="float* o, const float* m", before="// lemma: shape h 2 4\n")
    assert text(lifted(src, {"o": (2, 2)})[0]) == [
        "def h[v0:2, v1:4] = m[v0, v1] * m[v0, v1]",
        "def o[v0:2, v1:2] = h[v0, v1 * 2] + h[v0, v1 * 2 + 1]"]


def test_the_thread_index_follows_a_branch_on_it():
    """Inside `if (t < 2)` and its else, threadIdx.x is the narrowed index too."""
    src = one(READ + "    if (t < 2) s[threadIdx.x] = b[t]; else s[threadIdx.x] = a[t];\n    o[t] = b[t];",
              params="float* o, float* s, const float* a, const float* b")
    prog, plan = lifted(src)
    assert text(prog) == ["def s[v0:2] = b[v0]", "def s_2[v0:2] = a[0, v0 + 2]", "def o[v0:4] = b[v0]"]
    assert plan.buffers == {"o": 4, "s": 4}


def test_blocks_do_not_wait_for_each_other():
    src = one("""    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[i] = b[i];
    __syncthreads();
    o[i] = s[(i + 1) % 4];""", block=2, grid=2, params="float* o, float* s, const float* b")
    rejected(src, "blocks do not wait for each other")


READ_THEN_WRITE = """// lemma: shape tmp 128
// lemma: launch first grid 2 block 64
// lemma: launch second grid GRID block BLOCK
__global__ void first(float* tmp, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tmp[i] = 2.0f * b[i];
}
__global__ void second(float* o, float* tmp, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = tmp[100];
    __syncthreads();
    tmp[i] = 0.0f;
    o[i] = b[i] + v;
}
"""

WRITTEN_TWICE = """// lemma: shape tmp 128
// lemma: launch only grid GRID block BLOCK
// lemma: launch out grid 1 block 128
__global__ void only(float* tmp, const float* b) {
BODY
}
__global__ void out(float* o, const float* tmp) {
    o[threadIdx.x] = tmp[threadIdx.x];
}
"""
EACH_ITS_OWN = """    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tmp[i] = 0.0f;
    __syncthreads();
    tmp[i] = 2.0f * b[i];"""
ONE_BLOCK_THEN_THE_OTHER = """    if (blockIdx.x < 1) {
        tmp[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if (blockIdx.x < 1) {
    } else {
        tmp[threadIdx.x] = 2.0f * b[threadIdx.x];
    }"""


def _launched(src, grid, block, body=""):
    return src.replace("GRID", str(grid)).replace("BLOCK", str(block)).replace("BODY", body)


def test_a_barrier_does_not_hold_back_another_block():
    """`__syncthreads()` waits for the threads of one block. In a launch of several blocks,
    one block can be past the barrier while another has not reached it. So global memory
    that a phase read is not overwritten by a later phase: here block 1 could clear
    tmp[100] before block 0 reads it. With a single block the barrier orders every thread,
    and the same text is read."""
    outs = {"o": (128,)}
    rejected(_launched(READ_THEN_WRITE, 2, 64), "read before a barrier and written after it", outs)
    prog, _ = lifted(_launched(READ_THEN_WRITE, 1, 128), outs)
    assert text(prog)[-1] == "def o[v0:128] = b[v0] + tmp[100]"


@pytest.mark.parametrize("body", [EACH_ITS_OWN, ONE_BLOCK_THEN_THE_OTHER], ids=["its own element", "another block's"])
def test_two_phases_of_several_blocks_do_not_write_the_same_memory(body):
    """Which store lands last depends on which block runs last: block 1 can finish both of
    its phases before block 0 starts. The reader does not tell a thread rewriting its own
    element from one rewriting another block's, and refuses both."""
    outs = {"o": (128,)}
    rejected(_launched(WRITTEN_TWICE, 2, 64 if body is EACH_ITS_OWN else 128, body), "written twice in a launch of 2 blocks", outs)


def test_one_block_may_write_the_same_memory_in_two_phases():
    prog, _ = lifted(_launched(WRITTEN_TWICE, 1, 128, EACH_ITS_OWN), {"o": (128,)})
    assert text(prog)[-1] == "def o[v0:128] = tmp_2[v0]"


def test_every_block_has_its_own_shared_memory():
    """Two blocks of two lanes: each block squares its row of m, then sums what it holds."""
    body = """    __shared__ float h[2];
    int row = blockIdx.x;
    int lane = threadIdx.x;
    h[lane] = m[row * 5 + lane] * m[row * 5 + lane];
    __syncthreads();
    o[row * 2 + lane] = h[0] + h[1] + m[row * 5 + lane];"""
    src = one(body, block=2, grid=2, params="float* o, const float* m", before="// lemma: shape h 2 2\n")
    assert text(lifted(src, {"o": (2, 2)})[0]) == [
        "def h[v0:2, v1:2] = m[v0, v1] * m[v0, v1]",
        "def o[v0:2, v1:2] = h[v0, 0] + h[v0, 1] + m[v0, v1]"]
    # a lane cannot reach past its block's copy into the next one
    rejected(one(body.replace("h[0] + h[1]", "h[lane + 1]"), block=2, grid=2, params="float* o, const float* m"),
             "past the end of a buffer of 2", {"o": (2, 2)})


def test_a_block_fills_rows_of_its_own_memory():
    """A loop over rows around a store at `row * lanes + lane`: the lane and the block enter
    the position separately, so it is read as those two variables without a condition asking."""
    body = """    __shared__ float h[6];
    int row = blockIdx.x;
    int lane = threadIdx.x;
    for (int t = 0; t < 3; t++) h[t * 2 + lane] = m[t * 5 + row * 2 + lane];
    __syncthreads();
    o[row * 2 + lane] = h[lane] + h[2 + lane] + h[4 + lane];"""
    src = one(body, block=2, grid=2, params="float* o, const float* m", before="// lemma: shape h 2 3 2\n")
    assert text(lifted(src, {"o": (2, 2)})[0]) == [
        "def h[v0:2, v1:3, v2:2] = m[v1, v0 * 2 + v2]",
        "def o[v0:2, v1:2] = h[v0, 0, v1] + h[v0, 1, v1] + h[v0, 2, v1]"]
    # two lanes of a block writing one element is still refused
    rejected(one(body.replace("h[t * 2 + lane]", "h[t * 2]"), block=2, grid=2, params="float* o, const float* m"),
             "write the same element|row-major", {"o": (2, 2)})


def test_division_of_a_mixed_radix_number_agrees_with_integers():
    """`ipoly.divide` with ranges: floor((S * d + T) / (c * d)) is floor(S / c) when T stays below
    d. Checked against integer division at every point of small ranges."""
    import itertools
    import random

    from lemma import ipoly
    from lemma.core import IBin, IConst, IVar

    def value(e, env):
        if isinstance(e, IVar):
            return env[e.name]
        if isinstance(e, IConst):
            return e.value
        a, b = value(e.a, env), value(e.b, env)
        return a + b if e.op == "+" else a * b if e.op == "*" else a // b if e.op == "//" else a % b

    rng = random.Random(7)
    simplified = 0
    for _ in range(400):
        names = ["x", "y", "z"][:rng.randint(1, 3)]
        ranges = {n: rng.choice([2, 3, 4, 5, 8, 16]) for n in names}
        p = {(IVar(n),): rng.choice([1, 2, 3, 4, 6, 8, 12, 16, 32]) for n in names}
        if rng.random() < 0.3:
            p[()] = rng.randint(1, 9)
        c = rng.choice([2, 3, 4, 6, 8, 16, 32])

        def hi(atom):
            if isinstance(atom, IVar):
                return ranges[atom.name] - 1
            inner = ipoly.upper(ipoly.poly(atom.a), hi)
            return inner // atom.b.value if atom.op == "//" else min(inner, atom.b.value - 1)

        q, r = ipoly.divide(p, c, hi)
        simplified += (q, r) != ipoly.divide(p, c)
        for point in itertools.product(*(range(ranges[n]) for n in names)):
            env = dict(zip(names, point))
            n = value(ipoly.expr(p), env)
            assert (value(ipoly.expr(q), env), value(ipoly.expr(r), env)) == (n // c, n % c), (p, c, env)
    assert simplified > 50          # the ranges were used


def test_the_digits_of_a_lane_and_a_block_are_coordinates():
    """Four blocks of four lanes as a 2 x 2 grid of 2 x 2 tiles: the kernel takes the block and
    the lane apart with / and %, and each thread writes the element at (tile row, tile column,
    row, column). The position is read in those four digits, so the store covers the output."""
    body = """    int I = blockIdx.x / 2;
    int J = blockIdx.x % 2;
    int row = threadIdx.x / 2;
    int col = threadIdx.x % 2;
    o[(I * 2 + row) * 4 + J * 2 + col] = a[(I * 2 + row) * 128 + J * 2 + col] * b[J * 2 + col];"""
    src = one(body, block=4, grid=4)
    assert text(lifted(src, {"o": (4, 4)})[0]) == ["def o[v0:4, v1:4] = a[v0, v1] * b[v1]"]
    # the same digits with one left out leave elements unwritten and others written twice
    rejected(one(body.replace("J * 2 + col] =", "J * 2 + row] ="), block=4, grid=4), "same element|row-major",
             {"o": (4, 4)})
    # parts that are not the digits of one number (3 does not divide the 4 lanes) are not coordinates
    rejected(one(body.replace("threadIdx.x / 2", "threadIdx.x / 3"), block=4, grid=4), "row-major|same element",
             {"o": (4, 4)})


def test_a_stored_value_is_read_once():
    """A transposed store makes the position be read as block and lane after the target was
    first read. The value, here a helper that adds into the thread's own array, is read once."""
    src = """__device__ float bump(float* acc, float x) {
    acc[0] += x;
    return acc[0];
}
// lemma: launch f grid 2 block 2
__global__ void f(float* o, const float* m) {
    float acc[1];
    acc[0] = 0.0f;
    o[threadIdx.x * 2 + blockIdx.x] = bump(acc, m[blockIdx.x * 5 + threadIdx.x]);
}
"""
    assert text(lifted(src, {"o": (2, 2)})[0]) == ["def o[v0:2, v1:2] = m[v1, v0]"]


@pytest.mark.parametrize(("src", "why"), [
    ("#ifdef __clang__\n" + MATVEC + "#endif\n", "preprocessor"),
    ("#include <math.h>\n" + MATVEC, "preprocessor|string|digraph"),
    ("#define SQ(x) ((x) * (x))\n" + MATVEC, "preprocessor"),
    (MATVEC.replace("float s = 0.0f;", "float s = 0.0f; int __v = 0;"), "reserved"),
    (MATVEC.replace("__global__ void f", "__device__ float expf(float x) { return x; }\n__global__ void f"),
     "redefines a built-in|clang"),
    (MATVEC.replace("__global__ void f", "static float table[4];\n__global__ void f"), "top level"),
    (MATVEC.replace("// lemma: launch f grid 1 block 4", "// lemma: launch g grid 1 block 4"), "no such"),
    (MATVEC.replace("block 4", "block 2000"), "launch geometry"),
    (MATVEC.replace("const float* a", "float* a"), "an input is read through a const pointer"),
    (MATVEC.replace("o[t] = s;", "o[t] = sinf(s);"), "clang"),
    (MATVEC.replace("o[t] = s;", "o[t] = (float)t;"), "constant integer"),
])
def test_refused_text(src, why):
    rejected(src, why)


def test_without_launch_lines_the_older_front_end_reads_it():
    assert not kernels.has_launches("__global__ void o(float* out) {}")
    assert kernels.has_launches(MATVEC)
    with pytest.raises(cuda.Reject, match="no `// lemma: launch"):
        lifted(MATVEC.replace("// lemma: launch f grid 1 block 4\n", ""))


# -- whole functions in one launch, proved and run ----------------------------------------------

def _cases(directory=FUSED):
    from examples.historical_architectures import cases as historical
    from examples.small_architectures import cases as small
    return [pytest.param(case, directory, id=f"{directory.name}-{case.name}")
            for case in (*historical(), *small()) if (directory / f"{case.name}.cu").exists()]


def test_private_memory_takes_the_layout_its_value_uses():
    """No shape line: the value takes the index apart as (i / 5, i % 5), so those are the axes."""
    src = one("""    __shared__ float h[15];
    int t = threadIdx.x;
    if (t < 15) h[t] = m[(t / 5) * 5 + t % 5] * 2.0f;
    __syncthreads();
    if (t < 3) o[t] = h[t * 5] + h[t * 5 + 4];""", block=16, params="float* o, const float* m")
    assert text(lifted(src, {"o": (3,)})[0]) == ["def h[v0:3, v1:5] = m[v0, v1] * 2.0",
                                                 "def o[v0:3] = h[v0, 0] + h[v0, 4]"]


# -- a loop with barriers inside: the tiled matrix product ---------------------------------

# C = A B for an 8 x 12 and a 12 x 8 matrix. A block takes a strip of four output columns and
# its 32 lanes the elements (row, column) of the strip. Each iteration loads a tile of four
# columns of A and four rows of B into shared memory, then every lane adds its four products.
TILED = """// lemma: shape a 2 3 8 4
// lemma: shape b 2 3 4 4
// lemma: launch mm grid 2 block 32
__global__ void mm(float* C, const float* A, const float* B) {
    __shared__ float a[32];
    __shared__ float b[16];
    int J = blockIdx.x;
    int row = threadIdx.x / 4;
    int col = threadIdx.x % 4;
    float acc = 0.0f;
    for (int tile = 0; tile < 3; tile++) {
        a[threadIdx.x] = A[row * 12 + tile * 4 + col];
        if (row < 4) {
            b[threadIdx.x] = B[(tile * 4 + row) * 8 + J * 4 + col];
        }
        __syncthreads();
        for (int q = 0; q < 4; q++) acc += a[row * 4 + q] * b[q * 4 + col];
        __syncthreads();
    }
    C[row * 8 + J * 4 + col] = acc;
}
"""


# The same product over a two-dimensional grid of tiles: a block is the tile (I, J) of the output and
# its lanes the elements (row, column) of that tile. The shared tiles then have five axes.
TILED_2D = """// lemma: shape a 2 2 3 4 4
// lemma: shape b 2 2 3 4 4
// lemma: launch mm grid 4 block 16
__global__ void mm(float* C, const float* A, const float* B) {
    __shared__ float a[16];
    __shared__ float b[16];
    int I = blockIdx.x / 2;
    int J = blockIdx.x % 2;
    int row = threadIdx.x / 4;
    int col = threadIdx.x % 4;
    float acc = 0.0f;
    for (int tile = 0; tile < 3; tile++) {
        a[threadIdx.x] = A[(I * 4 + row) * 12 + tile * 4 + col];
        b[threadIdx.x] = B[(tile * 4 + row) * 8 + J * 4 + col];
        __syncthreads();
        for (int q = 0; q < 4; q++) acc += a[row * 4 + q] * b[q * 4 + col];
        __syncthreads();
    }
    C[(I * 4 + row) * 8 + J * 4 + col] = acc;
}
"""


def product_spec():
    from lemma.core import IVar, Mul, Read, Sum
    i, j, k = IVar("i"), IVar("j"), IVar("k")
    body = Sum("k", 12, Mul(Read("A", (i, k)), Read("B", (k, j))))
    return core.normalize(Program([Input("A", (8, 12)), Input("B", (12, 8))], [Def("C", ("i", "j"), (8, 8), body)],
                                  ["C"]))


def test_a_loop_over_tiles_with_barriers_is_a_sum_over_tiles():
    """Shared memory stored in the loop has the loop counter as an axis, as it has the block:
    here (strip, tile, row, q). The accumulator carried across the barriers is a sum over tiles."""
    cand, plan = kernels.lift(TILED, product_spec())
    assert text(cand) == [
        "def a[v0:2, v1:3, v2:8, v3:4] = A[v2, v1 * 4 + v3]",
        "def b[v0:2, v1:3, v2:4, v3:4] = B[v1 * 4 + v2, v0 * 4 + v3]",
        "def C[v0:8, v1:8] = sum[v2:3](sum[v3:4](a[v1 // 4, v2, v0, v3] * b[v1 // 4, v2, v3, v1 % 4]))"]
    assert [(launch.kernel, launch.grid, launch.block) for launch in plan.launches] == [("mm", 2, 32)]
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(8, 12)), rng.normal(size=(12, 8))
    np.testing.assert_allclose(core.run(cand, {"A": A, "B": B})["C"], A @ B, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
def test_the_tiled_matrix_product_derives_its_claim(monkeypatch):
    """Unfolding the tiles leaves sum over tiles of sum within a tile, read at tile * 4 + q, and a
    column index written as its quotient and remainder: one sum (`sum_split`) at one index (`qr_4`)."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = product_spec()
    cand, _ = kernels.lift(TILED, spec)
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    assert "sum_split" in result.certificate and "qr_4" in result.certificate
    # a tile that reads the wrong columns of A is the same program text to the reader, and no proof
    wrong, _ = kernels.lift(TILED.replace("A[row * 12 + tile * 4 + col]", "A[row * 12 + tile * 3 + col]"), spec)
    assert not prove.check(spec, wrong).ok


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
def test_a_product_tiled_in_both_directions_derives_its_claim(monkeypatch):
    """The textbook form. Block and lane are both taken apart into digits, and a shared tile is a
    tensor of five axes: tile row, tile column, tile, and its own two."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = product_spec()
    cand, plan = kernels.lift(TILED_2D, spec)
    assert text(cand) == [
        "def a[v0:2, v1:2, v2:3, v3:4, v4:4] = A[v0 * 4 + v3, v2 * 4 + v4]",
        "def b[v0:2, v1:2, v2:3, v3:4, v4:4] = B[v2 * 4 + v3, v1 * 4 + v4]",
        "def C[v0:8, v1:8] = sum[v2:3](sum[v3:4](a[v0 // 4, v1 // 4, v2, v0 % 4, v3] * "
        "b[v0 // 4, v1 // 4, v2, v3, v1 % 4]))"]
    assert [(launch.grid, launch.block) for launch in plan.launches] == [(4, 16)]
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    # a tile of B taken from the wrong tile column reads as another program, and has no proof
    wrong, _ = kernels.lift(TILED_2D.replace("B[(tile * 4 + row) * 8 + J * 4 + col]",
                                             "B[(tile * 4 + row) * 8 + I * 4 + col]"), spec)
    assert not prove.check(spec, wrong).ok


# -- several outputs per thread ----------------------------------------------------------------------

# C = A B again. A block is the tile (I, J) of 4 x 4 outputs and has four lanes (ti, tj); each lane
# keeps a 2 x 2 tile of outputs in its own array: rows a * 2 + ti, columns b * 2 + tj.
REGISTERS = """// lemma: shape zs 2 2 3 4 4
// lemma: shape ws 2 2 3 4 4
// lemma: launch mm grid 4 block 4
__global__ void mm(float* C, const float* A, const float* B) {
    __shared__ float zs[16];
    __shared__ float ws[16];
    int I = blockIdx.x / 2;
    int J = blockIdx.x % 2;
    int ti = threadIdx.x / 2;
    int tj = threadIdx.x % 2;
    float acc[4];
    for (int r = 0; r < 4; r++) acc[r] = 0.0f;
    for (int tile = 0; tile < 3; tile++) {
        for (int e = threadIdx.x; e < 16; e += 4) zs[e] = A[(I * 4 + e / 4) * 12 + tile * 4 + e % 4];
        for (int e = threadIdx.x; e < 16; e += 4) ws[e] = B[(tile * 4 + e / 4) * 8 + J * 4 + e % 4];
        __syncthreads();
        for (int q = 0; q < 4; q++) {
            float x[2];
            float y[2];
            for (int a = 0; a < 2; a++) x[a] = zs[(a * 2 + ti) * 4 + q];
            for (int b = 0; b < 2; b++) y[b] = ws[q * 4 + b * 2 + tj];
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) acc[a * 2 + b] += x[a] * y[b];
        }
        __syncthreads();
    }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) C[(I * 4 + a * 2 + ti) * 8 + J * 4 + b * 2 + tj] = acc[a * 2 + b];
}
"""

# The same tiles with rows of five floats for four terms. On a GPU the fifth is padding: with rows
# 33 floats apart, a warp that loads 32 neighbours from memory stores them in 32 banks of shared
# memory, and so does a warp that later reads one column. A slot that is never written is refused,
# so the fifth repeats the first, and the sums stop before it.
PADDED = """// lemma: shape zs 2 2 3 4 5
// lemma: shape ws 2 2 3 4 5
// lemma: launch mm grid 4 block 4
__global__ void mm(float* C, const float* A, const float* B) {
    __shared__ float zs[20];
    __shared__ float ws[20];
    int I = blockIdx.x / 2;
    int J = blockIdx.x % 2;
    int ti = threadIdx.x / 2;
    int tj = threadIdx.x % 2;
    float acc[4];
    for (int r = 0; r < 4; r++) acc[r] = 0.0f;
    for (int tile = 0; tile < 3; tile++) {
        for (int e = threadIdx.x; e < 20; e += 4) zs[e] = A[(I * 4 + e / 5) * 12 + tile * 4 + e % 5 % 4];
        for (int e = threadIdx.x; e < 20; e += 4) ws[e] = B[(tile * 4 + e % 5 % 4) * 8 + J * 4 + e / 5];
        __syncthreads();
        for (int q = 0; q < 4; q++) {
            float x[2];
            float y[2];
            for (int a = 0; a < 2; a++) x[a] = zs[(a * 2 + ti) * 5 + q];
            for (int b = 0; b < 2; b++) y[b] = ws[(b * 2 + tj) * 5 + q];
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) acc[a * 2 + b] += x[a] * y[b];
        }
        __syncthreads();
    }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) C[(I * 4 + a * 2 + ti) * 8 + J * 4 + b * 2 + tj] = acc[a * 2 + b];
}
"""

# The same with the 12 terms split over three blocks, each summing one part of four terms in two
# tiles of two, and a second launch that adds the parts.
PARTS = """// lemma: shape zs 3 2 2 2 4 2
// lemma: shape ws 3 2 2 2 2 4
// lemma: shape part 3 8 8
// lemma: launch mm grid 12 block 4
// lemma: launch mm_add grid 1 block 64
__global__ void mm(float* part, const float* A, const float* B) {
    __shared__ float zs[8];
    __shared__ float ws[8];
    int P = blockIdx.x / 4;
    int IJ = blockIdx.x % 4;
    int I = IJ / 2;
    int J = IJ % 2;
    int ti = threadIdx.x / 2;
    int tj = threadIdx.x % 2;
    float acc[4];
    for (int r = 0; r < 4; r++) acc[r] = 0.0f;
    for (int tile = 0; tile < 2; tile++) {
        for (int e = threadIdx.x; e < 8; e += 4) zs[e] = A[(I * 4 + e / 2) * 12 + P * 4 + tile * 2 + e % 2];
        for (int e = threadIdx.x; e < 8; e += 4) ws[e] = B[(P * 4 + tile * 2 + e / 4) * 8 + J * 4 + e % 4];
        __syncthreads();
        for (int q = 0; q < 2; q++) {
            float x[2];
            float y[2];
            for (int a = 0; a < 2; a++) x[a] = zs[(a * 2 + ti) * 2 + q];
            for (int b = 0; b < 2; b++) y[b] = ws[q * 4 + b * 2 + tj];
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) acc[a * 2 + b] += x[a] * y[b];
        }
        __syncthreads();
    }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) part[(P * 8 + I * 4 + a * 2 + ti) * 8 + J * 4 + b * 2 + tj] = acc[a * 2 + b];
}
__global__ void mm_add(float* C, const float* part) {
    int o = threadIdx.x;
    float s = 0.0f;
    for (int p = 0; p < 3; p++) s += part[p * 64 + o];
    C[o] = s;
}
"""


def product_kernel(body, grid=8, block=4, first="    int i = blockIdx.x;\n    int jj = threadIdx.x;\n"):
    return (f"// lemma: launch mm grid {grid} block {block}\n"
            f"__global__ void mm(float* C, const float* A, const float* B) {{\n{first}{body}}}\n")


# two columns of the output in each thread, with nothing in shared memory
TWO_COLUMNS = product_kernel("""    float acc[2];
    for (int b = 0; b < 2; b++) acc[b] = 0.0f;
    for (int k = 0; k < 12; k++) {
        float a = A[i * 12 + k];
        for (int b = 0; b < 2; b++) acc[b] += a * B[k * 8 + jj * 2 + b];
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = acc[b];
""")


def test_a_loop_that_writes_an_array_at_its_counter_is_read_for_any_element():
    """`acc[b] += ...` for every b, inside the loop over the terms: the array is one sum with b free,
    and the store at `... + b` has b as the last digit of the column."""
    cand, plan = kernels.lift(TWO_COLUMNS, product_spec())
    assert text(cand) == ["def C[v0:8, v1:8] = sum[v2:12](A[v0, v2] * B[v2, v1])"]
    assert [(launch.grid, launch.block) for launch in plan.launches] == [(8, 4)]


def test_sums_kept_in_an_array_at_fixed_positions_are_sums():
    """The array's elements accumulate as floats do. Read back with a choice, the equation says which
    element each column takes."""
    src = TWO_COLUMNS.replace("for (int b = 0; b < 2; b++) acc[b] += a * B[k * 8 + jj * 2 + b];",
                              "acc[0] += a * B[k * 8 + jj * 2];\n        acc[1] += a * B[k * 8 + jj * 2 + 1];")
    src = src.replace("= acc[b];", "= b == 0 ? acc[0] : acc[1];").replace(
        "for (int b = 0; b < 2; b++) acc[b] = 0.0f;", "acc[0] = 0.0f;\n    acc[1] = 0.0f;")
    cand, _ = kernels.lift(src, product_spec())
    assert text(cand) == ["def C[v0:8, v1:8] = select(v1 % 2 == 0, sum[v2:12](A[v0, v2] * B[v2, v1 // 2 * 2]), "
                          "sum[v3:12](A[v0, v3] * B[v3, v1 // 2 * 2 + 1]))"]
    rng = np.random.default_rng(6)
    A, B = rng.normal(size=(8, 12)), rng.normal(size=(12, 8))
    np.testing.assert_allclose(core.run(cand, {"A": A, "B": B})["C"], A @ B, rtol=1e-6, atol=1e-6)


def test_two_additions_into_one_array_inside_a_sum():
    """Both are terms of the same sum over the loop, the second with the counter taken apart."""
    src = TWO_COLUMNS.replace(
        "for (int b = 0; b < 2; b++) acc[b] += a * B[k * 8 + jj * 2 + b];",
        "for (int b = 0; b < 2; b++) acc[b] += a * B[k * 8 + jj * 2 + b];\n"
        "        for (int b = 0; b < 2; b++) acc[b] += A[i * 12 + k / 2] * B[(k / 2) * 8 + b];")
    assert src != TWO_COLUMNS
    cand, plan = kernels.lift(src, product_spec())
    rng = np.random.default_rng(10)
    inputs = {"A": rng.normal(size=(8, 12)).astype(np.float32), "B": rng.normal(size=(12, 8)).astype(np.float32)}
    A, B = inputs["A"], inputs["B"]
    half = np.arange(12) // 2
    extra = (A[:, half, None] * B[half][None, :, :2]).sum(1)            # for columns b = 0, 1 of every pair
    want = A @ B + np.tile(extra, (1, 4))
    np.testing.assert_allclose(core.run(cand, inputs)["C"], want, rtol=1e-5, atol=1e-5)
    from lemma import gpu
    if gpu.available():
        got = gpu.GpuProgram(src, cand, plan=plan)(inputs)["C"].reshape(8, 8)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_tiles_in_shared_memory_and_a_tile_of_outputs_in_each_thread():
    """The form fast matrix products take. It reads as the product tiled in both directions: the
    array's index and the lane are digits of the output's row and column."""
    cand, plan = kernels.lift(REGISTERS, product_spec())
    assert text(cand) == [
        "def zs[v0:2, v1:2, v2:3, v3:4, v4:4] = A[v0 * 4 + v3, v2 * 4 + v4]",
        "def ws[v0:2, v1:2, v2:3, v3:4, v4:4] = B[v2 * 4 + v3, v1 * 4 + v4]",
        "def C[v0:8, v1:8] = sum[v2:3](sum[v3:4](zs[v0 // 4, v1 // 4, v2, v0 % 4, v3] * "
        "ws[v0 // 4, v1 // 4, v2, v3, v1 % 4]))"]
    assert [(launch.grid, launch.block) for launch in plan.launches] == [(4, 4)]


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize("source", [TWO_COLUMNS, REGISTERS, PARTS], ids=["columns", "tiles", "parts"])
def test_several_outputs_per_thread_derive_their_claim(source, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = product_spec()
    cand, _ = kernels.lift(source, spec)
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    if source is PARTS:     # three levels of sums: parts, tiles, terms
        assert "add_assoc_nat" in result.certificate and result.certificate.count("sum_split") >= 2


def test_tiles_with_a_slot_of_padding_in_every_row():
    cand, plan = kernels.lift(PADDED, product_spec())
    assert text(cand) == [
        "def zs[v0:2, v1:2, v2:3, v3:4, v4:5] = A[v0 * 4 + v3, v2 * 4 + v4 % 4]",
        "def ws[v0:2, v1:2, v2:3, v3:4, v4:5] = B[v2 * 4 + v4 % 4, v1 * 4 + v3]",
        "def C[v0:8, v1:8] = sum[v2:3](sum[v3:4](zs[v0 // 4, v1 // 4, v2, v0 % 4, v3] * "
        "ws[v0 // 4, v1 // 4, v2, v1 % 4, v3]))"]
    # The claim may assume the block fact for 4 because of the padding. Tiles alone, whose indices
    # are taken apart into two digits, do not bring it.
    assert "dm_4" in prove.claim(product_spec(), cand).text
    assert "dm_" not in prove.claim(product_spec(), kernels.lift(REGISTERS, product_spec())[0]).text
    bare = PADDED.replace("for (int e = threadIdx.x; e < 20; e += 4) zs[e] = A[(I * 4 + e / 5) * 12 + tile * 4 + e % 5 % 4];",
                          "for (int e = threadIdx.x; e < 16; e += 4) zs[(e / 4) * 5 + e % 4] = A[(I * 4 + e / 4) * 12 + tile * 4 + e % 4];")
    assert bare != PADDED
    rejected_product(bare, "skips or repeats elements")      # a slot nobody writes is not a tensor


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
def test_padded_tiles_derive_their_claim(monkeypatch):
    """Unfolding a padded tile leaves a read at q % 4 under a sum over q < 4."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = product_spec()
    cand, _ = kernels.lift(PADDED, spec)
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    assert "dm_4(0n" in result.certificate or "lo_4(" in result.certificate   # r % 4 is r for r below 4


WRONG_PADDED = {
    "the sum runs into the padding": ("for (int q = 0; q < 4; q++)", "for (int q = 0; q < 5; q++)"),
    "the padding repeats after three terms, not four": ("tile * 4 + e % 5 % 4];", "tile * 4 + e % 5 % 3];"),
    "a row of the tile starts one term late": ("B[(tile * 4 + e % 5 % 4) * 8", "B[(tile * 4 + (e % 5 + 1) % 4) * 8"),
    "the columns of the padded tile read from the plain layout": ("y[b] = ws[(b * 2 + tj) * 5 + q];", "y[b] = ws[q * 4 + b * 2 + tj];"),
}


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize("why", WRONG_PADDED)
def test_a_wrong_padded_tile_has_no_proof(why):
    old, new = WRONG_PADDED[why]
    assert PADDED.count(old) == 1
    spec = product_spec()
    wrong, _ = kernels.lift(PADDED.replace(old, new), spec)
    rng = np.random.default_rng(8)
    A, B = rng.normal(size=(8, 12)), rng.normal(size=(12, 8))
    assert not np.allclose(core.run(wrong, {"A": A, "B": B})["C"], A @ B)
    assert not prove.check(spec, wrong).ok


WRONG_REGISTERS = {
    "the second column of a thread read from the first": ("acc[a * 2 + b] += x[a] * y[b];", "acc[a * 2 + b] += x[a] * y[0];"),
    "rows and columns of the array exchanged at the store": ("= acc[a * 2 + b];", "= acc[b * 2 + a];"),
    "the lane's column used for its row": ("x[a] = zs[(a * 2 + ti) * 4 + q];", "x[a] = zs[(a * 2 + tj) * 4 + q];"),
    "a tile of B from the wrong tile column": ("J * 4 + e % 4];", "I * 4 + e % 4];"),
}


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize("why", WRONG_REGISTERS)
def test_a_wrong_tile_of_outputs_is_read_and_has_no_proof(why):
    old, new = WRONG_REGISTERS[why]
    assert REGISTERS.count(old) == 1
    spec = product_spec()
    wrong, _ = kernels.lift(REGISTERS.replace(old, new), spec)
    rng = np.random.default_rng(8)
    A, B = rng.normal(size=(8, 12)), rng.normal(size=(12, 8))
    assert not np.allclose(core.run(wrong, {"A": A, "B": B})["C"], A @ B)
    assert not prove.check(spec, wrong).ok


# What the reading for any element must not be used for. Each kernel is valid CUDA, and the reader
# reads its loop over the array iteration by iteration. (Such an array is then held element by element,
# so the store picks its elements with a choice.)
DEPENDENT = {
    # an element that depends on the one before it: iterations are not independent
    "a running sum along the array": ("""    float c[4];
    c[0] = A[i * 12];
    for (int a = 1; a < 4; a++) c[a] = c[a - 1] + A[i * 12 + a];
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = b == 0 ? c[2] : c[3];
""", lambda A, B: np.repeat(np.stack([A[:, :3].sum(1), A[:, :4].sum(1)], 1)[:, None, :], 4, 1).reshape(8, 8)),
    # read before it is written, at the element the next iteration overwrites
    "an element read ahead of its write": ("""    float c[4];
    for (int a = 0; a < 4; a++) c[a] = A[i * 12 + a];
    for (int a = 0; a < 3; a++) c[a] = c[a + 1];
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = b == 0 ? c[0] : c[1];
""", lambda A, B: np.repeat(A[:, 1:3][:, None, :], 4, 1).reshape(8, 8)),
    # a float carried from one iteration to the next
    "a float that changes with the counter": ("""    float c[2];
    float t = 1.0f;
    for (int a = 0; a < 2; a++) {
        c[a] = t * A[i * 12 + a];
        t = t + 1.0f;
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = b == 0 ? c[0] : c[1];
""", lambda A, B: np.repeat((A[:, :2] * np.array([1.0, 2.0]))[:, None, :], 4, 1).reshape(8, 8)),
    # every iteration writes the same element: the last one stays
    "one element written by every iteration": ("""    float c[2];
    for (int a = 0; a < 2; a++) c[a] = 0.0f;
    for (int a = 0; a < 3; a++) c[0] = A[i * 12 + a];
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = (b == 0 ? c[0] : c[1]) + B[jj * 2 + b];
""", lambda A, B: (np.stack([A[:, 2], 0 * A[:, 2]], 1)[:, None, :] + B[0].reshape(4, 2)[None]).reshape(8, 8)),
    # a loop that writes half of the array
    "half of the array written at the counter": ("""    float c[4];
    for (int a = 0; a < 4; a++) c[a] = 1.0f;
    for (int a = 0; a < 2; a++) c[a] = A[i * 12 + a];
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = (b == 0 ? c[0] : c[1]) + (b == 0 ? c[2] : c[3]);
""", lambda A, B: np.repeat((A[:, :2] + 1.0)[:, None, :], 4, 1).reshape(8, 8)),
    # an array overwritten, not accumulated, inside the loop over the terms
    "an array overwritten in a loop that sums": ("""    float c[2];
    float s = 0.0f;
    for (int a = 0; a < 2; a++) c[a] = 0.0f;
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < 2; a++) c[a] = A[i * 12 + k + a];
        s += c[0];
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = c[b] + s;
""", lambda A, B: np.repeat((A[:, 2:4] + A[:, :3].sum(1, keepdims=True))[:, None, :], 4, 1).reshape(8, 8)),
}


def pairs(first, second):
    """C whose columns 2 * jj and 2 * jj + 1 hold `first` and `second`, functions of the row."""
    return np.repeat(np.stack([first, second], 1)[:, None, :], 4, 1).reshape(8, 8)


# The same array under another name. A loop is judged by the arrays it touches, not by their names.
DEPENDENT.update({
    "an array written through a pointer and read by its name": ("""    float acc[2];
    float* p = acc;
    float s = 0.0f;
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    for (int k = 0; k < 3; k++) {
        p[0] += A[i * 12 + k];
        s += acc[0];
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = s + (b == 0 ? acc[0] : acc[1]);
""", lambda A, B: pairs(4 * A[:, 0] + 3 * A[:, 1] + 2 * A[:, 2], 3 * A[:, 0] + 2 * A[:, 1] + A[:, 2])),
    "an array read by its name and then written through a pointer": ("""    float acc[2];
    float* p = acc;
    float s = 0.0f;
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    for (int k = 0; k < 3; k++) {
        s += acc[0];
        p[0] += A[i * 12 + k];
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = s + (b == 0 ? acc[0] : acc[1]);
""", lambda A, B: pairs(3 * A[:, 0] + 2 * A[:, 1] + A[:, 2], 2 * A[:, 0] + A[:, 1])),
    "an element written through a pointer from the one before it": ("""    float d[4];
    float* p = d;
    for (int a = 0; a < 4; a++) d[a] = A[i * 12 + a];
    for (int a = 1; a < 4; a++) p[a] = d[a - 1] + 1.0f;
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = b == 0 ? d[1] : d[3];
""", lambda A, B: pairs(A[:, 0] + 1.0, A[:, 0] + 3.0)),
})

# An array declared inside a loop belongs to one iteration: writing it at fixed positions there is
# straight-line code, in a sum as in a loop around stores.
LOCAL = {
    "an array of one iteration of a sum": ("""    float s = 0.0f;
    for (int k = 0; k < 12; k++) {
        float t[2];
        t[0] = A[i * 12 + k];
        t[1] = B[k * 8 + jj * 2];
        s += t[0] * t[1];
    }
    for (int b = 0; b < 2; b++) C[i * 8 + jj * 2 + b] = b == 0 ? s : s + 1.0f;
""", lambda A, B: np.repeat((A @ B)[:, 0::2], 2, 1) + np.tile([0.0, 1.0], 4)[None]),
    "an array of one execution of a store": ("""    for (int b = 0; b < 2; b++) {
        float t[2];
        t[0] = A[i * 12 + b];
        t[1] = 2.0f;
        C[i * 8 + jj * 2 + b] = t[0] * t[1];
    }
""", lambda A, B: pairs(2 * A[:, 0], 2 * A[:, 1])),
}
ONE_BY_ONE = {**DEPENDENT, **LOCAL}


@pytest.mark.parametrize("why", ONE_BY_ONE)
def test_iterations_that_depend_on_each_other_are_read_one_by_one(why):
    body, expected = ONE_BY_ONE[why]
    src = product_kernel(body)
    cand, plan = kernels.lift(src, product_spec())
    rng = np.random.default_rng(9)
    inputs = {"A": rng.normal(size=(8, 12)).astype(np.float32), "B": rng.normal(size=(12, 8)).astype(np.float32)}
    want = expected(inputs["A"], inputs["B"])
    np.testing.assert_allclose(core.run(cand, inputs)["C"], want, rtol=1e-5, atol=1e-6)
    from lemma import gpu
    if gpu.available():         # and the GPU agrees with the reading
        got = gpu.GpuProgram(src, cand, plan=plan)(inputs)["C"].reshape(8, 8)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_what_a_loop_over_an_array_cannot_be_read_as_is_refused():
    acc = TWO_COLUMNS
    # the array is read inside the loop with barriers that accumulates into it
    barrier = REGISTERS.replace("        __syncthreads();\n    }\n    for (int a = 0; a < 2; a++)\n        for (int b = 0; b < 2; b++) C",
                                "        float seen = acc[0];\n        __syncthreads();\n    }\n    for (int a = 0; a < 2; a++)\n        for (int b = 0; b < 2; b++) C")
    assert barrier != REGISTERS
    rejected_product(barrier, "read inside a loop that writes it")
    # a write at the counter of a loop too long to run iteration by iteration, which is not a write of every element
    long = acc.replace("float acc[2];", "float acc[2];\n    float big[128];").replace(
        "for (int b = 0; b < 2; b++) acc[b] = 0.0f;",
        "for (int b = 0; b < 2; b++) acc[b] = 0.0f;\n    for (int b = 0; b < 100; b++) big[b] = 0.0f;")
    rejected_product(long, "100 of the 128 elements")
    # past the end of the array
    rejected_product(acc.replace("for (int b = 0; b < 2; b++) acc[b] = 0.0f;", "for (int b = 0; b < 3; b++) acc[b] = 0.0f;"),
                     "position inside it")
    # written at fixed positions inside a loop around stores, where it was declared outside
    rejected_product(acc.replace("C[i * 8 + jj * 2 + b] = acc[b];", "{ acc[0] = 1.0f; C[i * 8 + jj * 2 + b] = acc[b]; }"),
                     "straight-line code")
    # read at a counter, but only ever written element by element
    rejected_product(acc.replace("for (int b = 0; b < 2; b++) acc[b] = 0.0f;", "acc[0] = 0.0f;\n    acc[1] = 0.0f;")
                     .replace("for (int b = 0; b < 2; b++) acc[b] += a * B[k * 8 + jj * 2 + b];",
                              "acc[0] += a * B[k * 8 + jj * 2];\n        acc[1] += a * B[k * 8 + jj * 2 + 1];"),
                     "no loop has written every element|constant position")


def rejected_product(src, why):
    with pytest.raises(cuda.Reject, match=why):
        kernels.lift(src, product_spec())


def test_neighbouring_digits_are_one_digit_of_the_larger_base():
    """`ipoly.recompose`: (y / m % n) * m + y % m is y % (m * n), for every natural number y. Checked at
    every point of small ranges, with other terms and factors beside the digits."""
    import itertools
    import random

    from lemma import ipoly
    from lemma.core import IBin, IConst, IVar

    def value(e, env):
        if isinstance(e, IVar):
            return env[e.name]
        if isinstance(e, IConst):
            return e.value
        a, b = value(e.a, env), value(e.b, env)
        return a + b if e.op == "+" else a * b if e.op == "*" else a // b if e.op == "//" else a % b

    def digit(v, unit, size):
        return IBin("%", IBin("//", v, IConst(unit)), IConst(size))

    rng = random.Random(11)
    joined = 0
    for _ in range(300):
        x, y = IVar("x"), IVar("y")
        bases = [rng.choice([2, 3, 4]) for _ in range(rng.randint(2, 4))]
        units = [1]
        for b in bases[:-1]:
            units.append(units[-1] * b)
        lo = rng.randint(0, len(bases) - 2)
        hi = rng.randint(lo + 1, len(bases) - 1)
        factor = rng.choice([None, y])
        scale = rng.choice([1, 1, 2, 5])
        e = None
        for k in range(lo, hi + 1):         # the digits lo..hi of x, each at its weight relative to digit lo
            weight = scale * units[k] // units[lo]
            if rng.random() < 0.15:
                weight += 1                 # not the digit's weight: nothing may be joined across it
            term = IBin("*", digit(x, units[k], bases[k]), IConst(weight))
            if factor is not None:
                term = IBin("*", term, factor)
            e = term if e is None else IBin("+", e, term)
        if rng.random() < 0.5:
            e = IBin("+", e, IBin("*", y, IConst(rng.randint(1, 4))))
        canon = ipoly.canon(e)
        joined += canon != e and "%" in core.pi(canon)
        for point in itertools.product(range(units[-1] * bases[-1] * 2), range(3)):
            env = dict(zip(("x", "y"), point))
            assert value(canon, env) == value(e, env), (core.pi(e), core.pi(canon), env)
    assert joined > 50              # the rule was used


# y = x * w + x for an input and an output of five axes, w along the last. The kernel reads x
# at its flat position and takes the index of w from that position.
WIDE = """// lemma: launch f grid 3 block 16
__global__ void f(float* y, const float* x, const float* w) {
    int i = blockIdx.x * 16 + threadIdx.x;
    y[i] = x[i] * (w[i % 2] + 1.0f);
}
"""


def wide_spec():
    shape, at = (2, 2, 3, 2, 2), tuple(core.IVar(f"v{k}") for k in range(5))
    x = core.Read("x", at)
    y = Def("y", tuple(v.name for v in at), shape, core.Add(core.Mul(x, core.Read("w", (at[4],))), x))
    return Program([Input("x", shape), Input("w", (2,))], [y], ["y"])


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
def test_a_kernel_with_five_axes_in_and_out_derives_its_claim(monkeypatch):
    """An input and an output are read at a list of indices, one for each axis, like any tensor."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = wide_spec()
    cand, plan = kernels.lift(WIDE, spec)
    assert text(cand) == ["def y[v0:2, v1:2, v2:3, v3:2, v4:2] = x[v0, v1, v2, v3, v4] * (w[v4] + 1.0)"]
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    # w read along the fourth axis is another program, and has no proof
    wrong, _ = kernels.lift(WIDE.replace("w[i % 2]", "w[i / 2 % 2]"), spec)
    assert text(wrong) == ["def y[v0:2, v1:2, v2:3, v3:2, v4:2] = x[v0, v1, v2, v3, v4] * (w[v3] + 1.0)"]
    assert not prove.check(spec, wrong).ok


def test_the_gpu_runs_five_axes_as_they_were_read(monkeypatch):
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    cand, plan = kernels.lift(WIDE, wide_spec())
    rng = np.random.default_rng(5)
    inputs = {"x": rng.normal(size=(2, 2, 3, 2, 2)).astype(np.float32), "w": rng.normal(size=2).astype(np.float32)}
    got = gpu.GpuProgram(WIDE, cand, plan=plan)(inputs)["y"].reshape(2, 2, 3, 2, 2)
    np.testing.assert_allclose(got, inputs["x"] * inputs["w"] + inputs["x"], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("source", [TILED, TILED_2D, TWO_COLUMNS, REGISTERS, PARTS, PADDED],
                         ids=["strips", "grid", "columns", "registers", "parts", "padded"])
def test_the_gpu_runs_the_tiled_product_as_it_was_read(source, monkeypatch):
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    cand, plan = kernels.lift(source, product_spec())
    rng = np.random.default_rng(4)
    inputs = {"A": rng.normal(size=(8, 12)).astype(np.float32), "B": rng.normal(size=(12, 8)).astype(np.float32)}
    got = gpu.GpuProgram(source, cand, plan=plan)(inputs)["C"].reshape(8, 8)
    np.testing.assert_allclose(got, inputs["A"] @ inputs["B"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(got, core.run(cand, inputs)["C"], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(("change", "why"), [
    # the next iteration would overwrite the tiles while other threads still read them
    (("        __syncthreads();\n    }\n    C[", "    }\n    C["), "ends its body with one"),
    # the tiles are read in the phase that writes them
    (("        __syncthreads();\n        for (int q", "        for (int q"), "read and written between the same two barriers|not one tensor"),
    # a tile is read before this iteration has written it: that would be the last iteration's
    (("        a[threadIdx.x] = A[row * 12 + tile * 4 + col];",
      "        acc += a[threadIdx.x];\n        a[threadIdx.x] = A[row * 12 + tile * 4 + col];"), "not one tensor written"),
    # after the loop the memory holds the last tile only
    (("    C[row * 8 + J * 4 + col] = acc;", "    C[row * 8 + J * 4 + col] = acc + a[threadIdx.x];"),
     "only inside that loop"),
    # an accumulator that is overwritten is not a sum over the tiles
    (("acc += a[row * 4 + q] * b[q * 4 + col];", "acc = a[row * 4 + q] * b[q * 4 + col];"), "overwritten|accumulate"),
    # not every thread runs the loop
    (("    float acc = 0.0f;", "    float acc = 0.0f;\n    if (threadIdx.x >= 31) return;"), "every thread|same element|row-major"),
    # the number of iterations depends on the thread
    (("tile < 3; tile++", "tile < 3 + col; tile++"), "between constants"),
    # a barrier that only some iterations reach
    (("        __syncthreads();\n        for (int q", "        if (tile < 2) { __syncthreads(); }\n        for (int q"),
     "__syncthreads|barriers"),
])
def test_refused_loops_with_barriers(change, why):
    old, new = change
    assert old in TILED
    with pytest.raises(cuda.Reject, match=why):
        kernels.lift(TILED.replace(old, new), product_spec())


def test_a_loop_with_barriers_is_read_once_only_where_that_is_what_runs():
    """Three readings that would be wrong, each refused: the loop is read for one iteration
    that stands for all, so nothing in it may depend on which iterations came before."""
    # a helper adds into the thread's own array on every iteration; read once it would add once
    counting = TILED.replace("__global__ void mm", "__device__ float bump(float* acc, float x) {\n"
                             "    acc[0] += x;\n    return acc[0];\n}\n__global__ void mm")
    counting = counting.replace("    float acc = 0.0f;", "    float acc = 0.0f;\n    float n[1];\n    n[0] = 0.0f;")
    counting = counting.replace("        a[threadIdx.x] = A[", "        bump(n, 1.0f);\n        a[threadIdx.x] = A[")
    counting = counting.replace("    C[row * 8 + J * 4 + col] = acc;", "    C[row * 8 + J * 4 + col] = acc * n[0];")
    with pytest.raises(cuda.Reject, match="own array is written"):
        kernels.lift(counting, product_spec())
    # memory that is not tied to the iteration: the first iterations would read what the last one writes
    ahead = one("""    float acc = 0.0f;
    for (int tile = 0; tile < 3; tile++) {
        p[tile * 4 + threadIdx.x] = b[tile * 4 + threadIdx.x];
        __syncthreads();
        acc += p[8 + threadIdx.x];
        __syncthreads();
    }
    o[threadIdx.x] = acc;""", block=4, grid=1, params="float* o, float* p, const float* b")
    rejected(ahead, "stores only into __shared__ memory")


def test_a_change_of_variables_inside_a_loop_reaches_what_the_loop_started_from():
    """The accumulator starts from a value of the thread, and the position is first read as
    digits inside the loop: the start value is rewritten with everything else."""
    started = TILED.replace("    float acc = 0.0f;", "    float acc = B[J * 4 + col];")
    cand, _ = kernels.lift(started, product_spec())
    assert text(cand)[-1] == ("def C[v0:8, v1:8] = B[0, v1] + sum[v2:3](sum[v3:4](a[v1 // 4, v2, v0, v3] * "
                              "b[v1 // 4, v2, v3, v1 % 4]))")
    rng = np.random.default_rng(6)
    A, B = rng.normal(size=(8, 12)), rng.normal(size=(12, 8))
    np.testing.assert_allclose(core.run(cand, {"A": A, "B": B})["C"], A @ B + B[0], rtol=1e-5, atol=1e-6)


def test_a_loop_with_barriers_may_not_be_nested_or_write_one_element_twice():
    nested = TILED.replace("    for (int tile = 0; tile < 3; tile++) {", "    for (int z = 0; z < 2; z++)\n    for (int tile = 0; tile < 3; tile++) {")
    with pytest.raises(cuda.Reject, match="ends its body with one|top level"):
        kernels.lift(nested, product_spec())
    # a store to global memory in the loop must tell the iterations apart
    twice = TILED.replace("        __syncthreads();\n    }\n", "        C[row * 8 + J * 4 + col] = 1.0f;\n        __syncthreads();\n    }\n")
    with pytest.raises(cuda.Reject, match="stores only into __shared__ memory"):
        kernels.lift(twice, product_spec())


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize(("case", "FUSED"), [*_cases(), *_cases(CODEX)])
def test_fused_candidates_derive_their_claim(case, FUSED, monkeypatch):
    """Each saved candidate, most of them a single launch, is admitted under LEMMA_STRICT: Bend
    derives the claim that it computes what the Lemma function computes."""
    from examples.benchmark_small_architectures import check_outputs

    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    monkeypatch.setenv("LEMMA_STRICT", "1")
    source = (FUSED / f"{case.name}.cu").read_text()
    args = case.inputs(3)
    probe = lm.compile(case.model, loops=False, model="test/model", effort="high")
    probe(*args)
    cand, plan = kernels.lift(source, probe.last.ir)
    assert len(plan.launches) < len(probe.last.ir.defs)
    result = prove.check(probe.last.ir, cand)
    assert result.ok and result.claim, result.reason
    Path(probe.last.dir, "candidate.cu").write_text(source)
    compiled = lm.compile(case.model, loops=False, model="test/model", effort="high")
    for seed in (3, 4):
        args = case.inputs(seed)
        check_outputs(compiled(*args), case.expected(*args), rtol=2e-5, atol=2e-6)
        assert compiled.last.status == "verified", compiled.last.detail
    assert compiled.last.candidate == cand


@pytest.mark.parametrize(("case", "FUSED"), [*_cases(), *_cases(CODEX)])
def test_the_gpu_runs_the_text_that_was_read(case, FUSED, monkeypatch):
    """The lifted program on the reference interpreter and the same text on the GPU agree."""
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    source = (FUSED / f"{case.name}.cu").read_text()
    args = case.inputs(5)
    probe = lm.compile(case.model, loops=False, model="test/model", effort="high")
    probe(*args)
    kernel = probe.last
    cand, plan = kernels.lift(source, kernel.ir)
    bound = dict(probe.sig.bind(*args).arguments)
    inputs = {inp.name: (bound[what]._v.data if how == "arg" else what)
              for inp, (how, what) in zip(kernel.spec.inputs, kernel.sources)}
    want = core.run(cand, inputs)
    got = gpu.GpuProgram(source, cand, plan=plan)(inputs)
    for name in cand.outputs:
        np.testing.assert_allclose(got[name].reshape(want[name].shape), want[name], rtol=2e-5, atol=2e-6)


# -- sizes the text names: one text at several shapes ------------------------------------------

from lemma.core import Add, IBin, IConst, IVar, Mul, Read, Sum       # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")

SIZED = """// lemma: size n x 0
// lemma: shape part 2 n
// lemma: launch halves grid 2 block n
// lemma: launch turn grid 1 block n
__global__ void halves(float* part, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    part[i] = x[i % n] * 0.5f;
}
__global__ void turn(float* y, const float* x, const float* part, int n) {
    int i = threadIdx.x;
    float s = 0.0f;
    for (int j = 0; j < n; j++) s += part[j] + part[n + j];
    y[i] = x[(i + 1) % n] + s;
}
"""


def sized_spec(n):
    i, j = IVar("i"), IVar("j")
    turned = Read("x", (IBin("%", IBin("+", i, IConst(1)), IConst(n)),))
    half = Mul(Read("x", (j,)), Const(0.5))
    return core.normalize(Program([Input("x", (n,))],
                                  [Def("y", ("i",), (n,), Add(turned, Sum("j", n, Add(half, half))))], ["y"]))


@pytest.mark.parametrize("n", [1, 5, 7])
def test_a_text_that_names_its_size_is_read_at_the_size_of_the_call(n, rng):
    """`int n` is the length of x in the call at hand. The text is read as if that number
    were written in it: the launches, the layout of `part` and the loop all have it."""
    cand, plan = kernels.lift(SIZED, sized_spec(n))
    assert [(l.kernel, l.grid, l.block, l.args) for l in plan.launches] == [
        ("halves", 2, n, ("part", "x", n)), ("turn", 1, n, ("y", "x", "part", n))]
    assert cand.get("part").shape == ((2, n) if n > 1 else (2, 1))
    x = rng.normal(size=n)
    np.testing.assert_allclose(core.run(cand, {"x": x})["y"], np.roll(x, -1) + x.sum())


def test_sizes_that_are_not_declared_or_not_there_are_refused():
    spec = sized_spec(5)
    for change, why in [
        (("// lemma: size n x 0\n", ""), "not a number or a size"),
        (("size n x 0", "size n x 1"), "not an input with an axis 1"),
        (("size n x 0", "size n z 0"), "not an input"),
        (("size n x 0", "size x x 0"), "takes the name of a buffer"),
        (("const float* part, int n)", "const float* part, int n, int m)"), "int m is not a size"),
        (("grid 1 block n", "grid 1 block n-6"), "goes below zero"),
        (("grid 1 block n", "grid 1 block n n"), "not a launch, shape, size or update line"),
        (("// lemma: shape part 2 n", "// lemma: shapes part 2 n"), "not a launch, shape, size or update line"),
    ]:
        with pytest.raises(clang.Reject, match=why):
            kernels.lift(SIZED.replace(*change), spec)


@needs_bend
@pytest.mark.parametrize("n", [1, 5, 7])
def test_one_text_is_proved_at_each_size_it_runs_at(n, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = sized_spec(n)
    result = prove.check(spec, kernels.lift(SIZED, spec)[0])
    assert result.ok and result.claim, result.reason
    # a text that leaves out the last term is another program at every size
    short = SIZED.replace("for (int j = 0; j < n; j++)", "for (int j = 0; j < n - 1; j++)")
    if n > 1:
        assert not prove.check(spec, kernels.lift(short, spec)[0]).ok


@pytest.mark.parametrize("n", [5, 7])
def test_the_gpu_gets_the_size_the_text_was_read_with(n, monkeypatch):
    """The reader and the launcher have to agree on n: it is the launcher that passes it.
    The same text at two sizes, through each of the three ways a launch is issued."""
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    cand, plan = kernels.lift(SIZED, sized_spec(n))
    x = np.random.default_rng(n).normal(size=n).astype(np.float32)
    want = np.roll(x, -1) + x.sum()
    program = gpu.GpuProgram(SIZED, cand, plan=plan)
    np.testing.assert_allclose(program({"x": x})["y"], want, rtol=2e-5, atol=2e-6)                 # CuPy's call
    assert program.direct is not None
    blocks = program.resident({"x": x})["y"].download((n,), np.float32)                             # parameter blocks
    np.testing.assert_allclose(blocks, want, rtol=2e-5, atol=2e-6)
    program.direct = None
    plain = program.resident({"x": x})["y"].download((n,), np.float32)                              # CuPy, by pointer
    np.testing.assert_allclose(plain, want, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(core.run(cand, {"x": x})["y"], want, rtol=2e-5, atol=2e-6)
