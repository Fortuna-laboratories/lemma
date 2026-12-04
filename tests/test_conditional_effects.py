"""A store that C++ makes only on a condition is not read as made always.

The equations take both arms of `c ? a : b`, and both sides of `&&` and `||`, as values.
C++ evaluates one arm. A function called in an arm that is passed memory it can write
may store there, and the store happens only when that arm runs: such a call is refused.
Found by an outside review (2026-12-04): a kernel that set a local array inside an arm
was read as setting it for every thread, and accepted against a spec it does not compute.
"""
import numpy as np
import pytest

from lemma import clang, core, kernels
from lemma.core import Def, IVar, Input, Program, Read

SPEC = Program([Input("x", (3,))], [Def("ret", ("t",), (3,), Read("x", (IVar("t"),)))], ["ret"])
HEAD = ("// lemma: launch kernel grid 1 block 3\n"
        "__device__ float set(float *a, float v) { a[0] = v; return 0.0f; }\n"
        "__device__ float twice(float v) { return v + v; }\n"
        "__global__ void kernel(float *ret, const float *x) {\n    int t = threadIdx.x;\n    float a[1]; a[0] = 0.0f;\n")


def kernel(body: str) -> str:
    return HEAD + body + "\n}\n"


@pytest.mark.parametrize("body", [
    "float unused = t == 0 ? set(a, x[t]) : 0.0f;\n    ret[t] = a[0];",
    "float unused = t == 0 ? 0.0f : set(a, x[t]);\n    ret[t] = a[0];",
    "ret[t] = (t == 0 && set(a, x[t]) == 0.0f) ? a[0] : a[0];",
    "ret[t] = (t == 0 || set(a, x[t]) == 0.0f) ? a[0] : a[0];",
    "float unused = t == 0 ? (t == 0 ? set(a, x[t]) : 0.0f) + 1.0f : 0.0f;\n    ret[t] = a[0];",
])
def test_a_call_that_may_store_where_only_one_arm_runs_is_refused(body):
    with pytest.raises(clang.Reject, match="may not evaluate it exactly once"):
        kernels.lift(kernel(body), SPEC)


@pytest.mark.parametrize("body, want", [
    ("float unused = set(a, x[t]);\n    ret[t] = a[0];", lambda x: x),                     # always evaluated
    ("ret[t] = t == 0 ? twice(x[t]) : x[t];", lambda x: np.array([2 * x[0], x[1], x[2]])),  # nothing to write
])
def test_calls_that_cannot_store_there_are_read_as_before(body, want):
    candidate, _ = kernels.lift(kernel(body), SPEC)
    x = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(core.run(candidate, {"x": x})["ret"], want(x))


def test_a_call_that_may_store_in_a_loop_header_is_refused():
    """The condition runs once an iteration. A kernel whose condition added one to an array
    each time was read as adding one once."""
    head = ("// lemma: launch kernel grid 1 block 1\n"
            "__device__ int limit(float *a) { a[0] += 1.0f; return 3; }\n"
            "__device__ int step(float *a) { a[0] += 1.0f; return 1; }\n"
            "__global__ void kernel(float *ret, const float *x) {\n    float a[1]; a[0] = 0.0f;\n    float s = 0.0f;\n")
    for header in ("int t = 0; t < limit(a); t++", "int t = 0; t < 3; t += step(a)"):
        text = head + f"    for ({header}) {{\n        s += 1.0f;\n        ret[t] = s + a[0];\n    }}\n}}\n"
        with pytest.raises(clang.Reject, match="may not evaluate it exactly once"):
            kernels.lift(text, SPEC)


def test_a_loop_read_again_keeps_what_it_read_and_wrote_apart():
    """Reading a loop a second way puts the reader's notes back. They were put back under
    one another's names, and a later write lost the note that the array had been read:
    the kernel below was read as storing 2.0, where it stores 3.0."""
    text = ("// lemma: launch kernel grid 1 block 1\n"
            "__global__ void kernel(float *ret, const float *x) {\n"
            "    float a[2]; a[0] = 1.0f; a[1] = 0.0f;\n"
            "    for (int j = 0; j < 2; j++) {\n        float v = a[0];\n        for (int h = 0; h < 1; h++) {}\n"
            "        a[j] = v + 1.0f;\n    }\n    ret[0] = a[1];\n}\n")
    spec = Program([Input("x", (1,))], [Def("ret", ("t",), (1,), Read("x", (IVar("t"),)))], ["ret"])
    candidate, _ = kernels.lift(text, spec)
    np.testing.assert_allclose(core.run(candidate, {"x": np.zeros(1)})["ret"], [3.0])


def test_a_maximum_over_no_terms_is_its_start_in_the_interpreter():
    """Row 1 of the recurrence takes a maximum over row-many terms: none at row 0."""
    from lemma.core import Const, IBin, IConst, Max, Prev, Scan
    for size in (IVar("t"), IBin("+", IConst(0), IVar("t"))):
        p = Program([], [Def("s", ("t",), (3,), Scan(Const(1.0), Max("j", size, Const(7.0), Prev(()))))], ["s"])
        np.testing.assert_allclose(core.run(p, {})["s"], [1.0, 1.0, 7.0])
