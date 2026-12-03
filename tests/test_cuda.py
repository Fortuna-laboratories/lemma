"""6. cuda.py: the naive lowering, and the strict front-end that reads CUDA back.

Ground truth for a lifted kernel is twofold: the equation written by hand
here, and numpy computing what the C text computes."""
import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, einsum, nn, optim, rearrange
from lemma.core import Const, Def, Input, Program
import lemma.nn.functional as F

from conftest import T

PROLOGUE = "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i >= {n}) return;\n"


def kernel(name, params, n, body):
    ps = "".join(", " + p for p in params)
    return f"__global__ void {name}(float* out{ps}) {{\n{PROLOGUE.format(n=n)}{body}\n}}\n"


def spec_with(outs: dict, output=None):
    """A spec with fixed inputs and tensors of the given shapes (lift only reads the shapes)."""
    inputs = [Input("a", (4, 128)), Input("b", (128,)), Input("m", (3, 5)), Input("sc", ()),
              Input("y", (4,), "index", 128), Input("u", (4,), "index", None)]
    defs = [Def(n, tuple(f"v{k}" for k in range(len(s))), s, Const(0.0)) for n, s in outs.items()]
    return Program(inputs, defs, [output or list(outs)[-1]])


A, B, M, S0, Y, U = ("const float* a", "const float* b", "const float* m", "const float* sc",
                     "const int* y", "const int* u")


@pytest.fixture
def data(rng):
    return {"a": rng.normal(size=(4, 128)), "b": rng.normal(size=(128,)), "m": rng.normal(size=(3, 5)),
            "sc": np.array(rng.normal()), "y": rng.integers(0, 128, 4), "u": rng.integers(0, 4, 4)}


def lifted(src, outs, output=None):
    return cuda.lift(src, spec_with(outs, output))


def text(prog):
    return [core.print_def(d) for d in prog.defs]


# -- hand-written kernels lift to the expected equations ------------------------------------

MATVEC_BODY = """    float s = 0.0f;
    for (int k = 0; k < 128; k++) {
        s += a[i * 128 + k] * b[k];
    }
    out[i] = s;"""
MATVEC = kernel("o", [A, B], 4, MATVEC_BODY)


def test_matvec(data):
    p = lifted(MATVEC, {"o": (4,)})
    assert text(p) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]
    assert p.outputs == ["o"] and [i.name for i in p.inputs] == ["a", "b", "m", "sc", "y", "u"]
    np.testing.assert_allclose(core.run(p, data)["o"], data["a"] @ data["b"], rtol=1e-12)


def test_preincrement_and_comments_are_fine(data):
    src = MATVEC.replace("k++", "++k").replace("    out[i] = s;", "    /* the store */ out[i] = s; // done")
    assert text(lifted(src, {"o": (4,)})) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]


def test_pick_through_a_bounded_index_buffer(data):
    p = lifted(kernel("o", [A, Y], 4, "    out[i] = a[i * 128 + y[i]];"), {"o": (4,)})
    assert text(p) == ["def o[v0:4] = a[v0, y[v0]]"]
    np.testing.assert_array_equal(core.run(p, data)["o"], data["a"][np.arange(4), data["y"]])


def test_two_axis_output(data):
    want = ["def o[v0:4, v1:128] = a[v0, v1] + b[v1]"]
    named = kernel("o", [A, B], 512, "    int r = i / 128;\n    int c = i % 128;\n    out[i] = a[r * 128 + c] + b[c];")
    inline = kernel("o", [A, B], 512, "    out[i] = a[(i / 128) * 128 + i % 128] + b[i % 128];")
    for src in (named, inline):
        p = lifted(src, {"o": (4, 128)})
        assert text(p) == want
        np.testing.assert_allclose(core.run(p, data)["o"], data["a"] + data["b"])


def test_transpose(data):
    p = lifted(kernel("o", [M], 15, "    int r = i / 3;\n    int c = i % 3;\n    out[i] = m[c * 5 + r];"), {"o": (5, 3)})
    assert text(p) == ["def o[v0:5, v1:3] = m[v1, v0]"]
    np.testing.assert_array_equal(core.run(p, data)["o"], data["m"].T)


def test_flat_read_of_a_two_axis_buffer(data):
    p = lifted(kernel("o", [A], 512, "    out[i] = a[i];"), {"o": (512,)})
    assert text(p) == ["def o[v0:512] = a[v0 // 128, v0 % 128]"]
    np.testing.assert_array_equal(core.run(p, data)["o"], data["a"].reshape(-1))


def test_reshape_through_flat_index(data):
    """m is [3, 5]; the output [5, 3] reads the same flat element: a reshape, not a transpose."""
    p = lifted(kernel("o", [M], 15, "    out[i] = m[(i / 3) * 3 + i % 3];"), {"o": (5, 3)})
    np.testing.assert_array_equal(core.run(p, data)["o"], data["m"].reshape(5, 3))


def test_functions_and_ternaries(data):
    body = ("    out[i] = (b[i] > 0.0f ? 1.0f : 0.0f) * fmaxf(b[i], 0.0f) + 1.0f / b[i]"
            " + expf(logf(sqrtf(b[i] * b[i]))) / 2.0f - -b[i];")
    p = lifted(kernel("o", [B], 128, body), {"o": (128,)})
    assert text(p) == ["def o[v0:128] = step(b[v0]) * relu(b[v0]) + recip(b[v0]) "
                       "+ exp(log(sqrt(b[v0] * b[v0]))) / 2.0 - -b[v0]"]
    b = data["b"]
    np.testing.assert_allclose(core.run(p, data)["o"], (b > 0) * np.maximum(b, 0) + 1 / b + np.abs(b) / 2 + b, rtol=1e-12)


def test_select_on_index_equality(data):
    p = lifted(kernel("o", [B, Y], 512, "    out[i] = (i % 128 == y[i / 128] ? b[i % 128] : 0.0f);"), {"o": (4, 128)})
    assert text(p) == ["def o[v0:4, v1:128] = select(v1 == y[v0], b[v1], 0.0)"]
    want = np.zeros((4, 128))
    want[np.arange(4), data["y"]] = data["b"][data["y"]]
    np.testing.assert_array_equal(core.run(p, data)["o"], want)


def test_nested_ternary_and_precedence(data):
    p = lifted(kernel("o", [B], 128, "    out[i] = i == 3 ? b[i] : i == 4 ? 2.0f : 0.5f + 1.0f;"), {"o": (128,)})
    assert text(p) == ["def o[v0:128] = select(v0 == 3, b[v0], select(v0 == 4, 2.0, 0.5 + 1.0))"]
    want = np.full(128, 1.5)
    want[3], want[4] = data["b"][3], 2.0
    np.testing.assert_array_equal(core.run(p, data)["o"], want)


def test_scalar_output_nested_loops_and_minus_equals(data):
    body = """    float s = 1.5f;
    for (int r = 0; r < 4; r++) {
        for (int k = 0; k < 128; ++k) {
            s += a[r * 128 + k] * b[k];
            s -= b[k];
        }
    }
    out[i] = s * sc[0];"""
    p = lifted(kernel("o", [A, B, S0], 1, body), {"o": ()})
    assert text(p) == ["def o[] = (1.5 + sum[v0:4](sum[v1:128](a[v0, v1] * b[v1] - b[v1]))) * sc[]"]
    a, b = data["a"], data["b"]
    np.testing.assert_allclose(core.run(p, data)["o"], (1.5 + (a @ b).sum() - 4 * b.sum()) * data["sc"], rtol=1e-11)


def test_locals_inside_a_loop_and_two_accumulators(data):
    body = """    float s = 0.0f;
    float q = 0.0f;
    for (int k = 0; k < 128; k++) {
        float v = a[i * 128 + k];
        s += v;
        q += v * v;
    }
    float mean = s / 128.0f;
    mean = mean * mean;
    out[i] = q / 128.0f - mean;"""
    p = lifted(kernel("o", [A], 4, body), {"o": (4,)})
    np.testing.assert_allclose(core.run(p, data)["o"], data["a"].var(axis=1), rtol=1e-6)


def test_inner_loop_into_a_loop_local(data):
    body = """    float s = 0.0f;
    for (int r = 0; r < 4; r++) {
        float t = b[r];
        for (int k = 0; k < 128; k++) {
            t += a[r * 128 + k];
        }
        s += t * t;
    }
    out[i] = s;"""
    p = lifted(kernel("o", [A, B], 1, body), {"o": ()})
    a, b = data["a"], data["b"]
    np.testing.assert_allclose(core.run(p, data)["o"], ((b[:4] + a.sum(1)) ** 2).sum(), rtol=1e-11)


def test_sequential_loops_may_reuse_a_name(data):
    body = """    float s = 0.0f;
    for (int k = 0; k < 128; k++) { s += a[i * 128 + k]; }
    for (int k = 0; k < 128; k++) { s += b[k]; }
    out[i] = s;"""
    p = lifted(kernel("o", [A, B], 4, body), {"o": (4,)})
    np.testing.assert_allclose(core.run(p, data)["o"], data["a"].sum(1) + data["b"].sum(), rtol=1e-11)


SOFTMAX = ("// lemma: shape 4 1\n"
           + kernel("denom", [A], 4, "    float s = 0.0f;\n    for (int k = 0; k < 128; k++) { s += expf(a[i * 128 + k]); }\n    out[i] = s;")
           + kernel("o", [A, "const float* denom"], 512, "    out[i] = expf(a[(i / 128) * 128 + i % 128]) / denom[i / 128];"))


def test_temporary_with_a_shape_directive(data):
    p = lifted(SOFTMAX, {"o": (4, 128)})
    assert text(p) == ["def denom[v0:4, v1:1] = sum[v2:128](exp(a[v0, v2]))",
                       "def o[v0:4, v1:128] = exp(a[v0, v1]) / denom[v0, 0]"]
    e = np.exp(data["a"])
    np.testing.assert_allclose(core.run(p, data)["o"], e / e.sum(1, keepdims=True), rtol=1e-12)


def test_temporary_without_a_directive_is_flat(data):
    src = SOFTMAX.replace("// lemma: shape 4 1\n", "")
    p = lifted(src, {"o": (4, 128)})
    assert p.shape_of("denom") == (4,)
    e = np.exp(data["a"])
    np.testing.assert_allclose(core.run(p, data)["o"], e / e.sum(1, keepdims=True), rtol=1e-12)


def test_axis_overflow_inside_the_buffer_is_read_flat(data):
    """j runs past the row, but rows 0..2 plus 199 stays inside the 512 elements:
    C reads the flat element, and so must the lift."""
    body = "    float s = 0.0f;\n    for (int j = 0; j < 200; j++) { s += a[i * 128 + j]; }\n    out[i] = s;"
    p = lifted(kernel("o", [A], 3, body), {"o": (3,)})
    flat = data["a"].reshape(-1)
    want = [flat[r * 128:r * 128 + 200].sum() for r in range(3)]
    np.testing.assert_allclose(core.run(p, data)["o"], want, rtol=1e-11)


def test_signatures():
    assert cuda.signatures(SOFTMAX) == [("denom", ["a"], 4), ("o", ["a", "denom"], 512)]


# -- every documented restriction is enforced ----------------------------------------------------
# Each case is one edit of a kernel that lifts (asserted), and must be refused
# with the message of the rule it breaks.

TWO_AXIS = kernel("o", [A, B], 512, "    int r = i / 128;\n    int c = i % 128;\n    out[i] = a[r * 128 + c] + b[c];")
PICK = kernel("o", [A, Y], 4, "    out[i] = a[i * 128 + y[i]];")

REJECTED = {
    # the store
    "second store": (MATVEC, "    out[i] = s;", "    out[i] = 0.0f;\n    out[i] = s;", "only store"),
    "store to another element": (MATVEC, "    out[i] = s;", "    out[0] = s;", "last statement"),
    "store to another buffer": (MATVEC, "    out[i] = s;", "    s[i] = s;", "last statement"),
    "store not last": (MATVEC, "    out[i] = s;", "    out[i] = s;\n    float z = 0.0f;", "last statement"),
    "store inside a loop": (MATVEC, "        s += a[i * 128 + k] * b[k];", "        out[i] = b[k];", "only store"),
    "no store": (MATVEC, "    out[i] = s;", "", "last statement"),
    "compound store": (MATVEC, "    out[i] = s;", "    out[i] += s;", None),
    # aliasing
    "reading out": (MATVEC, "    out[i] = s;", "    out[i] = s + out[i];", "'out' is not a float buffer"),
    "reading out in a loop": (MATVEC, "* b[k];", "* out[k];", "'out' is not a float buffer"),
    "non-const input": (MATVEC, "const float* b", "float* b", "must be const"),
    "out is const": (MATVEC, "float* out", "const float* out", "first parameter"),
    "out is not first": (MATVEC, "float* out, const float* a", "const float* a, float* out", "first parameter"),
    "same buffer twice": (MATVEC, "const float* b", "const float* a", "not an input"),
    "unknown buffer": (MATVEC, "const float* b", "const float* zz", "not an input"),
    "reading an undeclared buffer": (MATVEC, "* b[k];", "* m[k];", "'m' is not a float buffer"),
    "int buffer declared float": (PICK, "const int* y", "const float* y", "index buffer"),
    "float buffer declared int": (MATVEC, "const float* b", "const int* b", "real buffer"),
    "by-value parameter": (MATVEC, "const float* b", "const float b", None),
    "double buffer": (MATVEC, "const float* b", "const double* b", "float\\* or int\\*"),
    "kernel named after an input": (MATVEC, "void o(", "void b(", "name is taken"),
    # loops
    "loop variable reused in a nested loop": (
        MATVEC, "        s += a[i * 128 + k] * b[k];",
        "        for (int k = 0; k < 128; k++) { s += a[i * 128 + k] * b[k]; }", "'k' is declared twice"),
    "loop variable shadows the thread index": (
        MATVEC, "for (int k = 0; k < 128; k++) {\n        s += a[i * 128 + k] * b[k];",
        "for (int i = 0; i < 128; i++) {\n        s += a[i] * b[i];", "'i' is declared twice"),
    "loop variable shadows a local": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    int k = 0;", "'k' is declared twice"),
    "local declared twice": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    float s = 1.0f;", "'s' is declared twice"),
    "local shadows a buffer": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    float b = 1.0f;", "'b' is declared twice"),
    "local named out": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    float out = 1.0f;", "declared twice"),
    "local redeclared inside the loop": (MATVEC, "        s += a", "        float s = 0.0f;\n        s += a", "'s' is declared twice"),
    "overwrite inside a loop": (MATVEC, "s += a[i * 128 + k] * b[k];", "s = a[i * 128 + k] * b[k];", "overwritten inside a loop"),
    "reading the accumulator in its loop": (MATVEC, "s += a[i * 128 + k] * b[k];", "s += s * a[i * 128 + k] * b[k];",
                                            "read inside the loop that accumulates"),
    "reading the accumulator in a nested loop": (
        MATVEC, "        s += a[i * 128 + k] * b[k];",
        "        s += b[k];\n        for (int j = 0; j < 4; j++) { float t = s; }", "read inside the loop that accumulates"),
    "accumulating into the loop variable": (MATVEC, "s += a[i * 128 + k] * b[k];", "k += 1;", "not a float variable"),
    "loop does not start at 0": (MATVEC, "int k = 0;", "int k = 1;", "expected '0'"),
    "loop bound is not a literal": (MATVEC, "k < 128;", "k < i;", "expected int"),
    "loop with <=": (MATVEC, "k < 128;", "k <= 127;", None),
    "loop step": (MATVEC, "k++", "k += 2", None),
    "loop counting down": (MATVEC, "k++", "k--", None),
    "loop tests another variable": (MATVEC, "k < 128;", "i < 128;", "expected 'k'"),
    "empty loop range": (MATVEC.replace("128", "1"), "k < 1;", "k < 0;", "at least one iteration"),
    "while loop": (MATVEC, "for (int k = 0; k < 128; k++) {", "while (1) {", None),
    "if statement": (MATVEC, "    out[i] = s;", "    if (i == 0) s = 0.0f;\n    out[i] = s;", "unsupported statement"),
    "early return": (MATVEC, "    out[i] = s;", "    return;\n    out[i] = s;", "unsupported statement"),
    "using a loop local after the loop": (
        MATVEC, "        s += a[i * 128 + k] * b[k];\n    }\n    out[i] = s;",
        "        float t = a[i * 128 + k] * b[k];\n        s += t;\n    }\n    out[i] = s + t;", "'t' is not a float variable"),
    "using the loop variable after the loop": (MATVEC, "    out[i] = s;", "    out[i] = s + b[k];", "'k' is not an int variable"),
    # bounds
    "flat index out of bounds": (MATVEC, "* b[k];", "* b[k + 1];", "reading b: index may reach 128, past the end of a buffer of 128"),
    "loop one too long": (MATVEC, "k < 128;", "k < 129;", "past the end"),
    "constant index out of bounds": (MATVEC, "* b[k];", "* b[128];", "past the end"),
    "row out of bounds": (MATVEC, "a[i * 128 + k]", "a[(i + 1) * 128 + k]", "reading a: index may reach 639, past the end of a buffer of 512"),
    "per-axis out of bounds": (MATVEC, "k < 128; k++) {\n        s += a[i * 128 + k] * b[k];",
                               "k < 200; k++) {\n        s += a[i * 128 + k];", "reading a: index may reach 583"),
    "wrong stride": (MATVEC, "a[i * 128 + k]", "a[i * 129 + k]", "reading a: index may reach 514"),
    "index buffer read out of bounds": (PICK, "y[i]", "y[i + 1]", "reading y"),
    "scalar read off 0": (kernel("o", [S0], 4, "    out[i] = sc[0];"), "sc[0]", "sc[1]", "reading sc: index may reach 1, past the end of a buffer of 1"),
    "int overflow": (MATVEC, "a[i * 128 + k]", "a[(i * 2000000000 * 2) / 2000000000 / 2 * 128 + k]", "overflow"),
    # every load and every int declaration is checked where it is written, used or not
    "dead declaration reads out of bounds": (
        MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    float z = b[i + 125];",
        "reading b: index may reach 128, past the end of a buffer of 128"),
    "dead declaration in a loop reads out of bounds": (
        MATVEC, "        s += a[i * 128 + k] * b[k];", "        float z = b[k + 1];\n        s += a[i * 128 + k] * b[k];",
        "reading b: index may reach 128, past the end of a buffer of 128"),
    "dead declaration reads a 2-axis buffer out of bounds": (
        MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    float z = a[i * 128 + 128];",
        "reading a: index may reach 512, past the end of a buffer of 512"),
    "dead int declaration reads out of bounds": (PICK, "    out[i]", "    int z = y[i + 1];\n    out[i]",
                                                 "reading y: index may reach 4, past the end of a buffer of 4"),
    "dead int declaration overflows": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    int z = i * 2000000000;",
                                       "index arithmetic may overflow int"),
    "dead int declaration divides by zero": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    int z = i / 0;",
                                             "positive literal"),
    "read through a dead-looking int out of bounds": (
        MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\n    int z = i + 125;\n    float w = b[z];",
        "reading b: index may reach 128"),
    # index arithmetic
    "index subtraction": (MATVEC, "* b[k];", "* b[127 - k];", "no subtraction"),
    "negated index": (MATVEC, "* b[k];", "* b[-k];", "index arithmetic"),
    "division by a variable": (MATVEC, "* b[k];", "* b[k / (i + 1)];", "positive literal"),
    "division by zero": (MATVEC, "* b[k];", "* b[k / 0];", "positive literal"),
    "remainder by a variable": (TWO_AXIS, "b[c]", "b[c % (r + 1)]", "positive literal"),
    # int / float mixing
    "int literal in float code": (MATVEC, "    out[i] = s;", "    out[i] = s * 2;", "float literals"),
    "int initialiser for a float": (MATVEC, "float s = 0.0f;", "float s = 0;", "float literals"),
    "float initialiser for an int": (TWO_AXIS, "int c = i % 128;", "int c = 1.0f;", "index arithmetic"),
    "int variable in float code": (MATVEC, "    out[i] = s;", "    out[i] = s * i;", "'i' is not a float variable"),
    "float variable as an index": (MATVEC, "    out[i] = s;", "    out[i] = b[s];", "'s' is not an int variable"),
    "float buffer as an index": (MATVEC, "* b[k];", "* b[b[k]];", "'b' is not an int buffer"),
    "int buffer in float code": (PICK, "a[i * 128 + y[i]]", "a[i * 128 + y[i]] * y[i]", "'y' is not a float buffer"),
    "assigning to an int": (TWO_AXIS, "    out[i]", "    c = 0;\n    out[i]", "not a float variable"),
    "comparing floats for equality": (MATVEC, "    out[i] = s;", "    out[i] = (s == 0.0f ? 1.0f : s);", "'s' is not an int variable"),
    "cast": (MATVEC, "    out[i] = s;", "    out[i] = s * (float)i;", None),
    # calls and conditionals
    "unknown call": (MATVEC, "    out[i] = s;", "    out[i] = tanhf(s);", "unsupported call tanhf"),
    "double-precision call": (MATVEC, "    out[i] = s;", "    out[i] = exp(s);", "unsupported call exp"),
    "fmaxf against a non-zero": (MATVEC, "    out[i] = s;", "    out[i] = fmaxf(s, 1.0f);", "unsupported call fmaxf"),
    "fmaxf with the zero first": (MATVEC, "    out[i] = s;", "    out[i] = fmaxf(0.0f, s);", "unsupported call fmaxf"),
    "fminf": (MATVEC, "    out[i] = s;", "    out[i] = fminf(s, 0.0f);", "unsupported call fminf"),
    "wrong arity": (MATVEC, "    out[i] = s;", "    out[i] = expf(s, s);", "unsupported call expf"),
    "general float ternary": (MATVEC, "    out[i] = s;", "    out[i] = (s > 0.0f ? s : 0.0f);", "a ternary is"),
    "ternary against a non-zero": (MATVEC, "    out[i] = s;", "    out[i] = (s > 1.0f ? 1.0f : 0.0f);", "a ternary is"),
    "less-than ternary": (MATVEC, "    out[i] = s;", "    out[i] = (s < 0.0f ? 1.0f : 0.0f);", None),
    # the frame
    "preprocessor": (MATVEC, "__global__", "#define N 4\n__global__", "no preprocessor"),
    "preprocessor in the body": (MATVEC, "    float s = 0.0f;", "#pragma unroll\n    float s = 0.0f;", "no preprocessor"),
    "wrong N": (MATVEC, "if (i >= 4)", "if (i >= 5)", r"guard is i >= 5, but shape \[4\] has 4 elements"),
    "N too small": (MATVEC, "if (i >= 4)", "if (i >= 3)", "guard is i >= 3"),
    "no guard": (MATVEC, "    if (i >= 4) return;\n", "", "expected 'if'"),
    "guard with >": (MATVEC, "if (i >= 4)", "if (i > 3)", "expected '>='"),
    "2D thread index": (MATVEC, "threadIdx.x;", "threadIdx.y;", "expected 'x'"),
    "thread index without the block": (MATVEC, "blockIdx.x * blockDim.x + threadIdx.x", "threadIdx.x", "expected 'blockIdx'"),
    "raw thread index past a 1-axis buffer": (TWO_AXIS, "b[c]", "b[i]", "reading b: index may reach 511, past the end of a buffer of 128"),
    "not a kernel": (MATVEC, "__global__ void", "void", "expected '__global__'"),
    "returns a value": (MATVEC, "__global__ void", "__global__ float", "expected 'void'"),
    "trailing code": (MATVEC + "\n", "}\n\n", "}\nint x = 0;\n", "expected '__global__'"),
    "string": (MATVEC, "    float s = 0.0f;", '    float s = 0.0f;\n    "x";', "unexpected character"),
    "address-of": (MATVEC, "    out[i] = s;", "    out[i] = *(&s);", "unexpected character|unexpected"),
    # the text is cut into tokens the way C cuts it, or refused
    "pre-decrement": (MATVEC, "    out[i] = s;", "    out[i] = --s;", "unexpected '--'"),
    "post-decrement": (MATVEC, "    out[i] = s;", "    out[i] = s--;", "'--'"),
    "minus minus between operands": (MATVEC, "    out[i] = s;", "    out[i] = s--s;", "'--'"),
    "increment statement": (MATVEC, "    out[i] = s;", "    s++;\n    out[i] = s;", "unsupported statement"),
    "float literal without f": (MATVEC, "    out[i] = s;", "    out[i] = s * 1.0;", "number '1.': write ints as 12 and floats as 1.5f"),
    "float initialiser without f": (MATVEC, "float s = 0.0f;", "float s = 0.0;", "write ints as 12 and floats as 1.5f"),
    "exponent literal without f": (MATVEC, "    out[i] = s;", "    out[i] = s * 1e3;", "number '1e'"),
    "long double literal": (MATVEC, "    out[i] = s;", "    out[i] = s * 1.0L;", "write ints as 12 and floats as 1.5f"),
    "octal-looking index": (MATVEC, "* b[k];", "* b[010];", "number '01'"),
    "octal-looking loop bound": (MATVEC, "k < 128;", "k < 0200;", "number '02'"),
    "int with an f suffix": (MATVEC, "    out[i] = s;", "    out[i] = s * 5f;", "number '5f'"),
    "hex literal": (MATVEC, "* b[k];", "* b[0x10];", "number '0x'"),
    "unsigned literal": (MATVEC, "* b[k];", "* b[10u];", "number '10u'"),
    "int literal past INT_MAX": (MATVEC, "* b[k];", "* b[2147483648];", "integer literal 2147483648 does not fit in int"),
    "loop bound past INT_MAX": (MATVEC, "k < 128;", "k < 4294967424;", "does not fit in int"),
    "float literal that overflows": (MATVEC, "    out[i] = s;", "    out[i] = s * 1e99f;", "float literal 1e99f is outside the float32 range"),
    "float literal that underflows": (MATVEC, "    out[i] = s;", "    out[i] = s * 1e-99f;", "outside the float32 range"),
    "backslash": (MATVEC, "    float s = 0.0f;", "    float s = \\\n 0.0f;", "no backslashes"),
    "backslash ending a line comment": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f; // note \\", "no backslashes"),
    "trigraph": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f; // really??/", "no trigraphs"),
    "digraph brackets": (MATVEC, "* b[k];", "* b<:k:>;", "no digraphs"),
    "digraph braces": (MATVEC, "k++) {", "k++) <%", "no digraphs"),
    "non-ASCII": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f; // caf\u00e9", "non-ASCII"),
    "non-ASCII identifier": (MATVEC, "    out[i] = s;", "    out[i] = \u0455;", "non-ASCII"),
    "carriage return": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\r", "no carriage returns"),
    "form feed": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\f", "no form feeds"),
    "vertical tab": (MATVEC, "    float s = 0.0f;", "    float s = 0.0f;\v", "no vertical tabs"),
    "unterminated comment": (MATVEC, "    out[i] = s;", "    out[i] = s; /* the store", "unterminated comment"),
    "comment closed only inside a line comment": (MATVEC, "    out[i] = s;", "    /* open\n    out[i] = s;\n}\n// */", "last statement"),
}


@pytest.mark.filterwarnings("ignore:overflow encountered in cast")     # np.float32(1e99), inside the lexer's own check
@pytest.mark.parametrize("case", list(REJECTED), ids=list(REJECTED))
def test_rejected(case):
    base, old, new, message = REJECTED[case]
    shapes = {"o": (4, 128)} if base is TWO_AXIS else {"o": (4,)}
    cuda.lift(base, spec_with(shapes))                    # the unedited kernel is accepted
    assert base.count(old) == 1, "the edit must apply exactly once"
    src = base.replace(old, new)
    with pytest.raises(cuda.Reject, match=message):
        cuda.lift(src, spec_with(shapes))


def test_index_buffer_without_a_bound():
    """y is declared `< 128` by the spec, u has no bound: the same kernel over u cannot be vouched for."""
    lifted(PICK, {"o": (4,)})
    assert PICK.count("const int* y") == 1 and PICK.count("y[i]") == 1
    with pytest.raises(cuda.Reject, match="values of u have no known bound"):
        lifted(PICK.replace("const int* y", "const int* u").replace("y[i]", "u[i]"), {"o": (4,)})


def test_missing_output_kernel():
    with pytest.raises(cuda.Reject, match="no kernel computes o"):
        lifted(MATVEC.replace("void o(", "void other("), {"o": (4,)})
    with pytest.raises(cuda.Reject, match="no kernel computes o"):
        lifted("", {"o": (4,)})
    # a kernel for another tensor of the spec does not count as the output
    with pytest.raises(cuda.Reject, match="no kernel computes o"):
        lifted(MATVEC.replace("void o(", "void t(").replace("if (i >= 4)", "if (i >= 4)"), {"t": (4,), "o": (4,)})


def test_kernel_defined_twice():
    with pytest.raises(cuda.Reject, match="name is taken"):
        lifted(MATVEC + MATVEC, {"o": (4,)})


def test_kernels_may_only_read_earlier_kernels():
    first, second = SOFTMAX.split("__global__ void o(")
    swapped = "__global__ void o(" + second + first
    with pytest.raises(cuda.Reject, match="denom is not an input or the output of an earlier kernel"):
        lifted(swapped, {"o": (4, 128)})
    with pytest.raises(cuda.Reject, match="not an input or the output of an earlier kernel"):
        lifted(MATVEC.replace("const float* b", "const float* o").replace("* b[k]", "* o[k]"), {"o": (4,)})


def test_shape_directive_must_agree():
    with pytest.raises(cuda.Reject, match="guard is i >= 4"):
        lifted(SOFTMAX.replace("shape 4 1", "shape 2 4"), {"o": (4, 128)})
    with pytest.raises(cuda.Reject, match=r"the spec says shape \[4\]"):
        lifted("// lemma: shape 2 2\n" + MATVEC, {"o": (4,)})
    with pytest.raises(cuda.Reject):
        lifted(SOFTMAX.replace("shape 4 1", "shape 4 0"), {"o": (4, 128)})


@pytest.mark.parametrize(("directive", "layout"), [("", (4,)), ("// lemma: shape 2 2\n", (2, 2))])
def test_private_buffer_may_reuse_a_name_with_a_different_layout(data, directive, layout):
    src = directive + kernel("scratch", [B], 4, "    out[i] = b[i];")
    src += kernel("o", ["const float* scratch"], 4, "    out[i] = scratch[i];")
    p = lifted(src, {"scratch": (3,), "o": (4,)})
    assert p.shape_of("scratch") == layout
    np.testing.assert_array_equal(core.run(p, data)["o"], data["b"][:4])


def test_the_spec_decides_the_shape_of_a_claimed_tensor(data):
    """o is [4, 128] in the spec.  A kernel that treats it as 512 flat elements is still
    read as the spec's two-axis tensor: thread i computes element [i // 128, i % 128],
    so the flat read a[i] is a[v0, v1]."""
    p = lifted(kernel("o", [A], 512, "    out[i] = a[i];"), {"o": (4, 128)})
    assert p.shape_of("o") == (4, 128)
    assert text(p) == ["def o[v0:4, v1:128] = a[v0, v1]"]
    np.testing.assert_array_equal(core.run(p, data)["o"], data["a"])
    # the same text against a spec that says o is flat gives the flat reading
    assert text(lifted(kernel("o", [A], 512, "    out[i] = a[i];"), {"o": (512,)})) == ["def o[v0:512] = a[v0 // 128, v0 % 128]"]
    # and the element count must be the spec's
    with pytest.raises(cuda.Reject, match=r"guard is i >= 256, but shape \[4, 128\] has 512 elements"):
        lifted(kernel("o", [A], 256, "    out[i] = a[i];"), {"o": (4, 128)})


# -- a bare thread index in a multi-axis output is the row-major position ---------------------

def test_elementwise_kernel_over_a_two_axis_tensor(rng):
    """`out[i] = a[i] + c[i]` on [4, 128] tensors: i is v0 * 128 + v1 on every side."""
    spec = Program([Input("a", (4, 128)), Input("c", (4, 128))],
                   [Def("o", ("v0", "v1"), (4, 128), Const(0.0))], ["o"])
    p = cuda.lift(kernel("o", [A, "const float* c"], 512, "    out[i] = a[i] + c[i];"), spec)
    assert text(p) == ["def o[v0:4, v1:128] = a[v0, v1] + c[v0, v1]"]
    a, c = rng.normal(size=(4, 128)), rng.normal(size=(4, 128))
    np.testing.assert_array_equal(core.run(p, {"a": a, "c": c})["o"], a + c)


def test_bare_thread_index_next_to_per_axis_indices(data):
    src = TWO_AXIS.replace("a[r * 128 + c]", "a[i]")
    assert src != TWO_AXIS
    p = lifted(src, {"o": (4, 128)})
    assert text(p) == text(lifted(TWO_AXIS, {"o": (4, 128)})) == ["def o[v0:4, v1:128] = a[v0, v1] + b[v1]"]
    np.testing.assert_array_equal(core.run(p, data)["o"], data["a"] + data["b"])


def test_bare_thread_index_in_a_select(data):
    src = TWO_AXIS.replace("a[r * 128 + c]", "(i == 131 ? 1.0f : 0.0f)")
    p = lifted(src, {"o": (4, 128)})
    assert text(p) == ["def o[v0:4, v1:128] = delta(v0 * 128 + v1, 131) + b[v1]"]
    want = np.zeros(512)
    want[131] = 1.0                                 # what the C does: thread 131 adds 1
    np.testing.assert_array_equal(core.run(p, data)["o"], want.reshape(4, 128) + data["b"])


BARE_INDEX = {
    # body, output shape, what the C computes for thread i (numpy, flat)
    "three axes": ("    out[i] = a[i];", (4, 2, 64), lambda d, i: d["a"].reshape(-1)[i]),
    "unit axis": ("    out[i] = a[i];", (4, 1, 128), lambda d, i: d["a"].reshape(-1)[i]),
    "offset": ("    out[i] = a[i + 1];", (7, 73), lambda d, i: d["a"].reshape(-1)[i + 1]),
    "scaled": ("    out[i] = a[i * 2] - a[i];", (2, 128), lambda d, i: d["a"].reshape(-1)[i * 2] - d["a"].reshape(-1)[i]),
    "divided": ("    out[i] = b[i / 4] * a[i];", (4, 128), lambda d, i: d["b"][i // 4] * d["a"].reshape(-1)[i]),
    "in a loop": ("    float s = 0.0f;\n    for (int k = 0; k < 2; k++) { s += a[i + k]; }\n    out[i] = s;", (7, 73),
                  lambda d, i: d["a"].reshape(-1)[i] + d["a"].reshape(-1)[i + 1]),
    "through a local": ("    int j = i + 1;\n    out[i] = a[j];", (7, 73), lambda d, i: d["a"].reshape(-1)[i + 1]),
}


@pytest.mark.parametrize("case", list(BARE_INDEX), ids=list(BARE_INDEX))
def test_bare_thread_index_is_the_row_major_position(case, data):
    body, shape, c = BARE_INDEX[case]
    n = int(np.prod(shape))
    p = lifted(kernel("o", [A, B], n, body), {"o": shape})
    assert p.shape_of("o") == shape
    want = c(data, np.arange(n)).reshape(shape)
    np.testing.assert_allclose(core.run(p, data)["o"], want, rtol=1e-12)


def test_bare_thread_index_is_still_bounds_checked():
    with pytest.raises(cuda.Reject, match="reading a: index may reach 512, past the end of a buffer of 512"):
        lifted(kernel("o", [A], 512, "    out[i] = a[i + 1];"), {"o": (4, 128)})
    with pytest.raises(cuda.Reject, match="reading b: index may reach 511, past the end of a buffer of 128"):
        lifted(kernel("o", [B], 512, "    out[i] = b[i];"), {"o": (4, 128)})


# -- every load is checked where it is written ---------------------------------------------------

def test_dead_declarations_in_bounds_are_accepted_and_ignored(data):
    body = MATVEC_BODY.replace("    float s = 0.0f;", "    float s = 0.0f;\n    float z = b[i + 124];\n    int w = i * 2 + y[i];")
    p = lifted(kernel("o", [A, B, Y], 4, body), {"o": (4,)})
    assert text(p) == ["def o[v0:4] = sum[v1:128](a[v0, v1] * b[v1])"]


def test_dead_out_of_bounds_declaration_is_rejected():
    """`float z = b[i + 125];` is never used, but the GPU still executes the load."""
    ok = MATVEC.replace("    float s = 0.0f;", "    float s = 0.0f;\n    float z = b[i + 124];")
    bad = MATVEC.replace("    float s = 0.0f;", "    float s = 0.0f;\n    float z = b[i + 125];")
    lifted(ok, {"o": (4,)})
    with pytest.raises(cuda.Reject, match="o: reading b: index may reach 128, past the end of a buffer of 128"):
        lifted(bad, {"o": (4,)})


# -- lexical soundness: the lift must read the text the way a C compiler does --------------------

def test_predecrement_is_rejected():
    """`--s` is a pre-decrement in C (the kernel would store s - 1), not two negations."""
    with pytest.raises(cuda.Reject, match="unexpected '--'"):
        lifted(kernel("o", [B], 128, "    float s = b[i];\n    out[i] = --s;"), {"o": (128,)})


def test_two_separate_minus_signs_are_a_double_negation(data):
    p = lifted(kernel("o", [B], 128, "    float s = b[i];\n    out[i] = - -s + (s - -s);"), {"o": (128,)})
    assert text(p) == ["def o[v0:128] = --b[v0] + (b[v0] - -b[v0])"]
    np.testing.assert_allclose(core.run(p, data)["o"], 3 * data["b"], rtol=1e-12)


def test_octal_literals_are_rejected():
    """C reads `010` as 8; the lift refuses to read it at all."""
    src = kernel("o", [B], 128, "    float s = 0.0f;\n    for (int k = 0; k < 010; k++) { s += b[k]; }\n    out[i] = s;")
    with pytest.raises(cuda.Reject, match="number '01'"):
        lifted(src, {"o": (128,)})
    with pytest.raises(cuda.Reject, match="number '01'"):
        lifted(kernel("o", [B], 128, "    out[i] = b[010];"), {"o": (128,)})
    # a lone 0 and a 0 inside a number are ordinary decimals
    p = lifted(kernel("o", [B], 128, "    out[i] = b[0] + b[100];"), {"o": (128,)})
    assert text(p) == ["def o[v0:128] = b[0] + b[100]"]


@pytest.mark.parametrize("lit,value", [("1.5f", "1.5"), ("1.f", "1.0"), (".5f", "0.5"), ("2.0F", "2.0"), ("1e3f", "1000.0"),
                                       ("2.5e-1f", "0.25"), ("1E+2f", "100.0"), ("0.5f", "0.5"), ("-3.0f", "(-3.0)")])
def test_float_literals_with_an_f_suffix(lit, value):
    p = lifted(kernel("o", [B], 128, f"    out[i] = b[i] + {lit};"), {"o": (128,)})
    assert text(p) == [f"def o[v0:128] = b[v0] + {value}"]


def test_int_max_is_a_literal_but_not_an_index():
    with pytest.raises(cuda.Reject, match="reading b: index may reach 2147483647"):
        lifted(kernel("o", [B], 128, "    out[i] = b[2147483647];"), {"o": (128,)})
    with pytest.raises(cuda.Reject, match="integer literal 2147483648 does not fit in int"):
        lifted(kernel("o", [B], 128, "    out[i] = b[2147483648];"), {"o": (128,)})


COMMENTS = {
    # C strips comments in one left-to-right scan: the first opener wins
    "block opener inside a line comment": ("    float s = b[i]; // start /*\n    s = s * 2.0f;\n    // */\n    out[i] = s;", 2.0),
    "line opener inside a block comment": ("    float s = b[i]; /* // */ s = s * 2.0f;\n    out[i] = s;", 2.0),
    "block comments do not nest": ("    float s = b[i]; /* a /* b */ s = s * 2.0f;\n    out[i] = s;", 2.0),
    "block comment over live-looking code": ("    float s = b[i]; /*\n    s = s * 2.0f;\n    */\n    out[i] = s;", 1.0),
    "line comment over live-looking code": ("    float s = b[i];\n    // s = s * 2.0f;\n    out[i] = s;", 1.0),
    "a comment right after a slash-slash": ("    float s = b[i] //**/ * 2.0f\n    ;\n    out[i] = s;", 1.0),
    "a comment separates tokens": ("    float/**/s = b[i];\n    s = s/**/* 2.0f;\n    out[i] = s;", 2.0),
}


@pytest.mark.parametrize("case", list(COMMENTS), ids=list(COMMENTS))
def test_comments_are_removed_the_way_c_removes_them(case, data):
    body, factor = COMMENTS[case]
    p = lifted(kernel("o", [B], 128, body), {"o": (128,)})
    assert text(p) == ["def o[v0:128] = b[v0]" + (" * 2.0" if factor == 2.0 else "")]
    np.testing.assert_allclose(core.run(p, data)["o"], data["b"] * factor, rtol=1e-12)


def test_line_comment_continued_with_a_backslash_is_rejected():
    """In C the backslash splices the next line into the comment; the lift refuses backslashes."""
    src = kernel("o", [B], 128, "    float s = b[i];\n    // note \\\n    s = s * 2.0f;\n    out[i] = s;")
    with pytest.raises(cuda.Reject, match="no backslashes"):
        lifted(src, {"o": (128,)})


def test_signatures_reads_the_text_the_same_way():
    """gpu.py launches kernels by `signatures`: it must lex exactly as `lift` does."""
    assert cuda.signatures(MATVEC.replace("__global__", "// __global__ void x(float* out) {} /*\n__global__")) \
        == cuda.signatures(MATVEC) == [("o", ["a", "b"], 4)]
    for bad in (MATVEC.replace("k < 128", "k < 0200"), MATVEC + "/* open", MATVEC + "// \\\n"):
        with pytest.raises(cuda.Reject):
            cuda.signatures(bad)


# -- emit ---------------------------------------------------------------------------------------------

def traced(fn, *args):
    c = lm.compile(fn, model="test/model", effort="high")
    c(*args)
    return c.last


def mlp_step():
    lm.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(6, 4)
            self.l2 = nn.Linear(4, 3)

        def __call__(self, x):
            return self.l2(F.relu(self.l1(x.flatten(1))))

    model = Net()
    opt = optim.Adam(model.parameters(), lr=0.01)

    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss

    return step


def pick_grad():
    class H(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = lm.rand(3, 5)

    h = H()
    opt = optim.SGD(h.parameters(), lr=0.1)

    def f(y):
        opt.zero_grad()
        loss = (h.w.pick(y) * h.w.pick(y)).sum()
        loss.backward()
        opt.step()
        return loss

    return f


PROGRAMS = {
    "broadcast": lambda: traced(lambda a, b: (a + b) * a - b / a, lm.rand(3, 4), lm.rand(4) + 1.0),
    "sums": lambda: traced(lambda a: a.sum(1, keepdim=True) * a.mean(0) + a.sum(), lm.rand(3, 4)),
    "scalar": lambda: traced(lambda a: (a * a).sum(), lm.rand(5)),
    "scalar in, scalar out": lambda: traced(lambda a, s: a.sum() * s + s, lm.rand(5), lm.rand()),
    "constants": lambda: traced(lambda a: (a * -2.0 + 1e-8) / 3.0 - 0.1, lm.rand(2, 3)),
    "functions": lambda: traced(lambda a: (a.exp().log() + a.sqrt()).relu() / a, lm.rand(2, 3) + 0.5),
    "softmax": lambda: traced(lambda a: F.log_softmax(a), lm.rand(2, 5)),
    "pick": lambda: traced(lambda a, y: a.pick(y), lm.rand(4, 5), lm.tensor([0, 4, 2, 2])),
    "cross entropy": lambda: traced(lambda a, y: F.cross_entropy(a, y), lm.rand(4, 5), lm.tensor([0, 4, 2, 2])),
    "einsum": lambda: traced(lambda q, k: einsum("b t d, b s d -> b t s", q, k), lm.rand(2, 3, 4), lm.rand(2, 5, 4)),
    "flatten": lambda: traced(lambda a: a.flatten(1) * 2.0, lm.rand(2, 3, 4)),
    "rearrange": lambda: traced(lambda a: rearrange(a, "b t d -> (d b) t"), lm.rand(2, 3, 4)),
    "unit axes": lambda: traced(lambda a, b: a + b, lm.rand(3, 1, 4), lm.rand(1, 5, 1)),
    "four axes": lambda: traced(lambda a: rearrange(a, "a b c d -> d (c a) b") + 1.0, lm.rand(2, 3, 4, 5)),
    "identity": lambda: traced(lambda a: a, lm.rand(2, 3)),
    "tuple": lambda: traced(lambda a, b: (a + b, (a * b).sum(), a), lm.rand(2, 3), lm.rand(3)),
    "pick gradient (select)": lambda: traced(pick_grad(), lm.tensor([0, 4, 2])),
    "mlp adam step": lambda: traced(mlp_step(), lm.rand(5, 2, 3), lm.tensor([0, 1, 2, 1, 0])),
}


@pytest.fixture(params=list(PROGRAMS), ids=list(PROGRAMS))
def program(request):
    return PROGRAMS[request.param]()


def test_emit_lift_round_trip(program):
    """Lifting the naive lowering gives the spec back, equation for equation."""
    ir = program.ir
    back = cuda.lift(cuda.emit(ir), ir)
    assert back.text() == ir.text()
    assert [core.canon(d) for d in back.defs] == [core.canon(d) for d in ir.defs]
    assert back.inputs == ir.inputs and back.outputs == ir.outputs


def test_emit_is_one_kernel_per_tensor(program):
    ir = program.ir
    src = cuda.emit(ir)
    sigs = cuda.signatures(src)
    assert [name for name, _, _ in sigs] == [d.name for d in ir.defs]
    assert src.count("__global__") == len(ir.defs)
    for (name, reads, n), d in zip(sigs, ir.defs):
        assert n == int(np.prod(d.shape))
        assert reads == list(dict.fromkeys(core.reads_of(d.body)))
    assert src.count("out[i] =") == len(ir.defs)


def test_lifted_naive_kernels_compute_what_the_function_computed(program):
    """The lifted program, run on the first call's inputs, reproduces the first call's outputs."""
    spec = program.spec
    rng = np.random.default_rng(0)
    inputs = {}
    for i in spec.inputs:
        if i.kind == "index":
            inputs[i.name] = rng.integers(0, i.bound, i.shape)
        else:
            inputs[i.name] = rng.uniform(0.5, 1.5, i.shape)
    want = core.run(spec, inputs)
    got = core.run(cuda.lift(cuda.emit(program.ir), program.ir), inputs)
    for name in spec.outputs:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-5, atol=1e-7, err_msg=name)


def test_the_mlp_has_selects_sums_and_index_reads():
    """Guards the round trip against a vacuous pass: the big program exercises every construct."""
    src = cuda.emit(PROGRAMS["mlp adam step"]().ir)
    for needle in ("for (int k0", "fmaxf(", "> 0.0f ? 1.0f : 0.0f", "expf(", "logf(", "sqrtf(", " == ", "y[", "9.99999994e-09f"):
        assert needle in src, needle


def test_emit_text_for_a_small_program():
    k = traced(lambda a, b: (a + b).sum(1), lm.rand(3, 4), lm.rand(4))
    assert k.ir.text().splitlines()[2:] == ["def t0[v0:3, v1:4] = a[v0, v1] + b[v1]",
                                            "def ret[v0:3] = sum[v1:4](t0[v0, v1])",
                                            "output ret"]
    assert cuda.emit(k.ir) == """__global__ void t0(float* out, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (a[((a0 * 4) + a1)] + b[a1]);
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t0[((i * 4) + k0)];
    }
    out[i] = s0;
}
"""


def test_emit_handles_hand_built_definitions(data):
    """Constructs the tracer rarely produces: a sum with a start value, a select on constants, nested sums."""
    from lemma.core import Add, Fn, IConst, IVar, Mul, Neg, Read, Select, Sum
    v0, k, j = IVar("v0"), IVar("k"), IVar("j")
    body = Add(Sum("k", 128, Mul(Read("a", (v0, k)), Sum("j", 5, Read("m", (IConst(2), j)), Read("b", (k,)))),
                   Fn("step", Read("sc", ()))),
               Select(v0, IConst(2), Neg(Const(0.25)), Fn("recip", Read("b", (v0,)))))
    spec = spec_with({"o": (4,)})
    spec = Program(spec.inputs, [Def("o", ("v0",), (4,), body)], ["o"])
    ir = core.normalize(spec)
    back = cuda.lift(cuda.emit(ir), ir)
    assert back.text() == ir.text()
    a, b, m, s0 = data["a"], data["b"], data["m"], data["sc"]
    want = (s0 > 0) + (a * (b + m[2].sum())).sum(1) + np.where(np.arange(4) == 2, -0.25, 1 / b[:4])
    np.testing.assert_allclose(core.run(back, data)["o"], want, rtol=1e-11)


# argument name -> the buffer's name in the program: a name the naive lowering (or the tracer)
# generates itself gets a trailing underscore
ARGUMENT_NAMES = {"x": "x", "s": "s", "k": "k", "a": "a", "t9": "t9_", "s0": "s0_", "k0": "k0_", "a0": "a0_", "a1": "a1_",
                  "i": "i_", "out": "out_", "t0": "t0_", "ret": "ret_", "const": "const_", "float": "float_",
                  "threadIdx": "threadIdx_", "expf": "expf_"}


@pytest.mark.parametrize("name", list(ARGUMENT_NAMES))
def test_naive_lowering_with_any_argument_name(name):
    """The generated C uses i, out, a<k>, s<k>, k<k>; an input may be called anything."""
    ns = {}
    exec(f"def f({name}):\n    return {name}.sum(2)\n", ns)
    k = traced(ns["f"], lm.rand(2, 3, 4))
    assert [i.name for i in k.ir.inputs] == [ARGUMENT_NAMES[name]]
    src = cuda.emit(k.ir)
    back = cuda.lift(src, k.ir)
    assert back.text() == k.ir.text()
    locals_ = {"i", "out", "a0", "a1", "s0", "k0"}
    (kernel_name, reads, n), = cuda.signatures(src)
    assert reads == [ARGUMENT_NAMES[name]] and not {kernel_name, *reads} & locals_, "a buffer collides with a generated C name"
    assert f"const float* {ARGUMENT_NAMES[name]})" in src


# -- the front-end's only failure mode is Reject ------------------------------------------------------

FUZZ_SEED_SRC = SOFTMAX + kernel("p", [A, "const float* o", Y], 4, """    float s = -1.5f;
    for (int k = 0; k < 128; ++k) {
        float e = o[i * 128 + k] * (k == y[i] ? 1.0f : 0.5f);
        s += fmaxf(e, 0.0f) - logf(e);
    }
    out[i] = s / sqrtf(2.0f) + (s > 0.0f ? 1.0f : 0.0f);""")


def test_mutated_kernels_are_lifted_or_rejected_never_crash():
    """verify.attach only catches cuda.Reject: any other exception from the lift would
    take the user's compiled call down with it."""
    import random
    spec = spec_with({"o": (4, 128), "p": (4,)})
    assert len(cuda.lift(FUZZ_SEED_SRC, spec).defs) == 3
    body = FUZZ_SEED_SRC.split("\n", 1)[1]
    toks = [m.group() for m in cuda._TOKEN.finditer(body) if m.lastgroup != "ws"]
    pool = sorted(set(toks)) + ["0", "1", "9", "-", "(", ")", "{", "}", "[", "]", "?", ":", "==", ">", "%", "/",
                                "0.0f", "out", "i", "y", "u", "m", "sc", "const", "*", ",", ";", "=", "+=", "++"]
    rnd = random.Random(0)
    accepted = 0
    for _ in range(4000):
        t = list(toks)
        for _ in range(rnd.choice([1, 1, 1, 2, 3])):
            op, j = rnd.random(), rnd.randrange(len(t))
            if op < 0.35:
                del t[j]
            elif op < 0.7:
                t[j] = rnd.choice(pool)
            elif op < 0.9:
                t.insert(j, rnd.choice(pool))
            else:
                k = rnd.randrange(len(t))
                t[j], t[k] = t[k], t[j]
        try:
            cuda.lift("// lemma: shape 4 1\n" + " ".join(t), spec)
            accepted += 1
        except cuda.Reject:
            pass
    assert 0 < accepted < 4000          # the mutations are neither all fatal nor all harmless
