"""Warp shuffles and minus infinity, read in two small kernels (the large one is in test_production_openfold_softmax).

`rs` sums a row of 32 with one warp: a butterfly of `__shfl_xor_sync` with masks 1, 2, 4, 8, 16, after which every lane
holds the sum of the whole row. `sm` is a softmax in one thread per row that starts its maximum at `-1 * CUDART_INF_F`
and uses `max`, `__expf` and `__fdividef`. Each is proved as written, and each mutant (one token or one line away) is
refused where and why asserted: the reader follows the 32 lanes of a warp one by one, and gives a shuffle a meaning
only when every lane of the warp reaches it together and takes the value of the lane whose number differs in the
bits of a constant mask; minus infinity means the start of a maximum and nothing else. All sources compile under NVRTC.
"""
import importlib.util
import pathlib
import re

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"

ROWSUM_SPEC = """import lemma as lm


@lm.compile
def rowsum(x):
    return x.sum(-1)


rowsum(lm.rand(6, 32))
"""
ROWSUM = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
  if (lane == 0) ret[w] = v;
}
"""
ROWSUM_3_SPEC = ROWSUM_SPEC.replace("rand(6, 32)", "rand(3, 32)")
# six warps, three rows: the warps from the third on do nothing
GUARDED = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (w < 3) {
    float v = x[w * 32 + lane];
    for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
    if (lane == 0) ret[w] = v;
  }
}
"""
HELPER = """// lemma: launch rs grid 1 block 192
__device__ float step(float v, int m) { return v + __shfl_xor_sync(0xffffffff, v, m); }
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 1; m < 32; m *= 2) v = step(v, m);
  if (lane == 0) ret[w] = v;
}
"""
GUARD = GUARDED[GUARDED.index("  if (w < 3) {"):GUARDED.rindex("}\n")]
READ = "  float y = x[w * 32 + lane];\n"
SOFTMAX_SPEC = """import lemma as lm
import lemma.nn.functional as F


@lm.compile
def softmax(input):
    return F.softmax(input, -1)


softmax(lm.rand(6, 33))
"""
SOFTMAX = """// lemma: launch sm grid 1 block 6
#define CUDART_INF_F __int_as_float(0x7f800000U)
__global__ void sm(float* ret, const float* input) {
  int r = threadIdx.x;
  float m = -1 * CUDART_INF_F;
  for (int c = 0; c < 33; c++) m = max(m, input[r * 33 + c]);
  float s = 0.0f;
  for (int c = 0; c < 33; c++) s += __expf(input[r * 33 + c] - m);
  for (int c = 0; c < 33; c++) ret[r * 33 + c] = __fdividef(__expf(input[r * 33 + c] - m), s);
}
"""

# the kernel -> (its spec, its name, its file); every mutant: name -> (text, text in its place, stage, what it says)
KERNELS = {"rs": (ROWSUM_SPEC, "rowsum", ROWSUM), "sm": (SOFTMAX_SPEC, "softmax", SOFTMAX),
           "rs_guarded": (ROWSUM_3_SPEC, "rowsum", GUARDED), "rs_helper": (ROWSUM_SPEC, "rowsum", HELPER)}
BUTTERFLY = "for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);"
SHUFFLE = "__shfl_xor_sync(0xffffffff, v, m)"
# the butterfly in a loop of six iterations whose last shuffles nothing; and the same with the lanes from 16 on one
# iteration behind (each lane still shuffles by 1, 2, 4, 8, 16 in this order, and all at the one call of the text)
STEPS = "for (int i = 0; i < 6; i++) {\n    int j = i;\n    %s    if (%sj < 5) v += __shfl_xor_sync(0xffffffff, v, 1 << j);\n  }"
IN_STEP = STEPS % ("", "")
OUT_OF_STEP = STEPS % ("if (lane >= 16) j = i - 1;\n    ", "j >= 0 && ")
MUTANTS = {
    # the butterfly must reach every lane once
    "m *= 3": ("rs", "m *= 2", "m *= 3", "prove", "not proven"),
    "m starts at 2": ("rs", "int m = 1", "int m = 2", "prove", "not proven"),
    "m stops at 16": ("rs", "m < 32", "m < 16", "prove", "not proven"),
    "m reaches 32": ("rs", "m < 32", "m <= 32", "front-end", "the lane mask of a shuffle is a constant below 32"),
    "shuffle of another value": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, x[w * 32 + lane], m)", "prove",
                                 "not proven"),
    "a maximum, not a sum": ("rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = max(v, __shfl_xor_sync(0xffffffff, v, m));",
                             "prove", "not proven"),
    "the first lane's value twice": ("rs", "float v = x[w * 32 + lane];", "float v = x[w * 32];", "prove", "not proven"),
    # a shuffle is read when the whole warp reaches it, with the mask and the width the reading assumes
    "the mask names 16 lanes": ("rs", "0xffffffff, v", "0xffffU, v", "front-end", "the mask 0xffffffff"),
    "the width is 16": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, v, m, 16)", "front-end", "width 32"),
    "the lanes meet in different iterations": ("rs", BUTTERFLY, OUT_OF_STEP, "front-end", "reach different shuffles"),
    "the shuffle is in an arm of a conditional on the lane": (
        "rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = lane == 3 ? v + __shfl_xor_sync(0xffffffff, v, m) : v;",
        "front-end", "a lane has returned while 1 wait at a shuffle"),
    "a function with the shuffle is called under a condition on the lane": (
        "rs_helper", "v = step(v, m);", "v = lane < 16 ? step(v, m) : v;", "front-end",
        "a lane has returned while 16 wait at a shuffle"),
    # (a shuffled value is read as the value the other lane held wherever it is used, so what refuses this one is the
    # second shuffle, in an arm that C++ runs only for the lanes whose sum is positive)
    "the shuffled sum is compared": (
        "rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = (v + __shfl_xor_sync(0xffffffff, v, m)) > 0.0f ? "
                         "(v + __shfl_xor_sync(0xffffffff, v, m)) : 0.0f;", "front-end",
        "is executed by the lanes whose values compare that way"),
    # the guard `if (w < 3)` ends the warps from the third on, when nothing follows it; whatever follows it is read by
    # all six warps, however the guard is wrapped
    "a read follows the guard": ("rs_guarded", GUARD, GUARD + READ, "front-end", "past the end of a buffer of 96"),
    "a read follows the guard in a block": ("rs_guarded", GUARD, "  {\n" + GUARD + "  }\n" + READ, "front-end",
                                            "past the end of a buffer of 96"),
    "a read follows the guard in a true conditional": ("rs_guarded", GUARD, "  if (lane < 32) {\n" + GUARD + "  }\n" + READ,
                                                       "front-end", "past the end of a buffer of 96"),
    "half the lanes shuffle": ("rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) if (lane < 16) v += __shfl_xor_sync("
                                                "0xffffffff, v, m);", "front-end", "a lane has returned while 16 wait"),
    "a lane returns first": ("rs", "float v = x[w * 32 + lane];", "if (lane == 7) return;\n  float v = x[w * 32 + lane];",
                             "front-end", "a lane has returned while 31 wait at a shuffle"),
    "the lanes shuffle by their number": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, v, lane)", "front-end",
                                          "different lane masks"),
    "blocks of 200 threads": ("rs", "block 192", "block 200", "front-end", "blocks of whole warps"),
    # what is read and written stays inside the row, once
    "a lane reads the next element": ("rs", "float v = x[w * 32 + lane];", "float v = x[w * 32 + lane + 1];", "front-end",
                                      "past the end of a buffer of 192"),
    "two lanes store": ("rs", "if (lane == 0)", "if (lane < 2)", "front-end", "skip or repeat some"),
    # minus infinity starts a maximum and nothing else
    "minus infinity starts the sum": ("sm", "float s = 0.0f;", "float s = -1 * CUDART_INF_F;", "front-end", "is used in a sum"),
    "plus infinity starts the max": ("sm", "float m = -1 * CUDART_INF_F;", "float m = 1 * CUDART_INF_F;", "front-end",
                                     "infinity is read as -INF"),
    "infinity alone starts the max": ("sm", "float m = -1 * CUDART_INF_F;", "float m = CUDART_INF_F;", "front-end",
                                      "infinity is read as -INF"),
    "minus one over infinity": ("sm", "float m = -1 * CUDART_INF_F;", "float m = -1 / CUDART_INF_F;", "front-end",
                                "infinity is read as -INF"),
    "infinity and one": ("sm", "float m = -1 * CUDART_INF_F;", "float m = CUDART_INF_F + 1;", "front-end",
                         "infinity is read as -INF"),
    "not infinity: a NaN": ("sm", "0x7f800000U", "0x7f800001U", "front-end", "0x7f800000"),
    "the max is a min": ("sm", "m = max(m, input[r * 33 + c]);", "m = fminf(m, input[r * 33 + c]);", "front-end",
                         "-infinity is the identity of max"),
    "the max of a float and an int": ("sm", "m = max(m, input[r * 33 + c]);", "m = max(m, 1.0);", "front-end",
                                      "with the type of its parameter"),
    "the sum divides by the max": ("sm", ", s);", ", m);", "prove", "not proven"),
    "the max is not subtracted twice": ("sm", "__expf(input[r * 33 + c] - m), s)", "__expf(input[r * 33 + c] - s), s)",
                                        "prove", "not proven"),
}


def build(kernel, name=None):
    spec, _, text = KERNELS[kernel]
    if name is None:
        return text
    _, old, new, _, _ = MUTANTS[name]
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()
    assert verify.CLI_HOOK is None


def run(work, kernel, text):
    spec, name, _ = KERNELS[kernel] if kernel in KERNELS else EXTRA[kernel]
    (work / "spec.py").write_text(spec)
    (work / "kernel.cu").write_text(text)
    return cli.main(["verify", "spec.py", "kernel.cu", "--kernel", name])


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_kernel_is_proved(kernel, work, capsys):
    assert run(work, kernel, build(kernel)) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


def test_a_butterfly_leaves_the_sum_in_every_lane_so_any_lane_may_store_it(work, capsys):
    assert run(work, "rs", ROWSUM.replace("if (lane == 0)", "if (lane == 13)")) == cli.PROVED


def test_the_same_loop_with_every_lane_in_the_same_iteration_is_proved(work, capsys):
    assert BUTTERFLY in ROWSUM
    assert run(work, "rs", ROWSUM.replace(BUTTERFLY, IN_STEP)) == cli.PROVED


def test_the_maximum_may_start_from_the_first_element_as_well_as_from_minus_infinity(work, capsys):
    text = SOFTMAX.replace("float m = -1 * CUDART_INF_F;\n  for (int c = 0;", "float m = input[r * 33];\n  for (int c = 1;")
    assert text != SOFTMAX
    assert run(work, "sm", text) == cli.PROVED


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    kernel, _, _, stage, why = MUTANTS[name]
    assert run(work, kernel, build(kernel, name)) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_kernels_and_their_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    sources = [(k, build(k)) for k in KERNELS] + [(n, build(MUTANTS[n][0], n)) for n in MUTANTS]
    for name, src in sources:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)


# ---------------------------------------------------------------------------------------------------------------------
# The review of the first version (close:openfold-softmax-fix1).
#
# 1. Minus infinity is `-1 * INF` with -1 an int, a long or a float and nothing else: `(unsigned)-1 * INF` is 4294967295
#    times infinity, which is +infinity on the GPU (PTX `mov.u32 %r, 2139095040`), and used to be read as -infinity.
# 2. The lanes meet at one call site: `if (lane < 16) v = step(v, 1); else v = step(v, 1);` is two shfl.sync instructions.
#    A shuffle in an arm of `?:` on a float comparison is run by some lanes only.
# 3. A lane's loop of more than 64 iterations is read as a recurrence, as in a kernel without shuffles.
# 4. The class "a butterfly loop over lane masks, and a shuffled value used as a value".
# ---------------------------------------------------------------------------------------------------------------------
INF = "-1 * CUDART_INF_F"
# spellings of minus infinity that the GPU computes as -infinity, and are read: the factor is -1 as an int, a long, a
# float or a double, or the infinity is negated
MINUS_INF = ["-1 * CUDART_INF_F", "-1.0f * CUDART_INF_F", "-1.0 * CUDART_INF_F", "(-1) * CUDART_INF_F",
             "(int)-1 * CUDART_INF_F", "(long)-1 * CUDART_INF_F", "(long long)-1 * CUDART_INF_F",
             "(float)-1 * CUDART_INF_F", "(double)-1 * CUDART_INF_F", "CUDART_INF_F * -1", "-CUDART_INF_F"]
# spellings that are not: what the refusal says, each at the front-end. A factor other than -1, or one that goes through
# an unsigned or a bool, or a type that the reader does not read
NOT_MINUS_INF = {
    "(unsigned)-1 * CUDART_INF_F": "the factor goes through a conversion to or from unsigned int",
    "4294967295u * CUDART_INF_F": "the factor goes through a conversion to or from unsigned int",
    "(bool)-1 * CUDART_INF_F": "the factor goes through a conversion to or from bool",
    "-1u * CUDART_INF_F": "unsupported unary operator - on uint",
    "(char)-1 * CUDART_INF_F": "unsupported type `char`",
    "(signed char)-1 * CUDART_INF_F": "from int to narrow",
    "(unsigned short)-1 * CUDART_INF_F": "from int to narrow",
    "-1ull * CUDART_INF_F": "unsupported unary operator - on uint",
    "-1ul * CUDART_INF_F": "unsupported unary operator - on uint",
    "(unsigned long long)-1 * CUDART_INF_F": "the factor goes through a conversion to or from unsigned int",
    "(unsigned long)-1 * CUDART_INF_F": "the factor goes through a conversion to or from unsigned int",
    "(unsigned)(-1.0f) * CUDART_INF_F": "unsupported conversion FloatingToIntegral from float to uint",
    "-2 * CUDART_INF_F": "the factor is not the unary minus of the literal 1",
    "1 * CUDART_INF_F": "the factor is not the unary minus of the literal 1",
}


def infinity(spelling):
    text = SOFTMAX.replace(INF, spelling)
    assert text.count("CUDART_INF_F") >= 2
    return text


@pytest.mark.parametrize("spelling", MINUS_INF)
def test_minus_infinity_in_every_spelling_the_gpu_computes_as_minus_infinity_is_proved(spelling, work, capsys):
    assert run(work, "sm", infinity(spelling)) == cli.PROVED


@pytest.mark.parametrize("spelling", NOT_MINUS_INF)
def test_a_factor_that_is_not_minus_one_is_not_read_as_minus_infinity(spelling, work, capsys):
    assert run(work, "sm", infinity(spelling)) == cli.REFUSED
    out = capsys.readouterr().out
    assert "stage  front-end" in out and NOT_MINUS_INF[spelling] in out, out


def nvrtc_module():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    return nvrtc


def test_what_the_gpu_computes_for_each_spelling_of_minus_infinity():
    """The PTX says it: `(unsigned)-1 * INF` is the bits of +infinity and the spellings that are read are -infinity."""
    nvrtc = nvrtc_module()
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")

    def stored(spelling):
        src = ("#define CUDART_INF_F __int_as_float(0x7f800000U)\n__global__ void k(float* ret) "
               "{ ret[threadIdx.x] = %s; }\n" % spelling)
        ok, log, ptx = nvrtc.compile_cuda(src)
        assert ok, (spelling, log)
        return {int(n) & 0xFFFFFFFF for n in re.findall(r"mov\.u32\s+%r\d+, (-?\d+);", ptx)} & {0x7F800000, 0xFF800000}
    for spelling in MINUS_INF:
        assert stored(spelling) == {0xFF800000}, spelling              # -infinity
    for spelling in ("(unsigned)-1 * CUDART_INF_F", "4294967295u * CUDART_INF_F", "(bool)-1 * CUDART_INF_F",
                     "(unsigned short)-1 * CUDART_INF_F", "(unsigned long long)-1 * CUDART_INF_F"):
        assert stored(spelling) == {0x7F800000}, spelling              # +infinity, which the reader used to call minus


# -- the lanes meet at one call site ------------------------------------------------------------------------------------
STEP = "__device__ float step(float v, int m) { return v + __shfl_xor_sync(0xffffffff, v, m); }\n"
SITE = ("// lemma: launch rs grid 1 block 192\n" + STEP + "__global__ void rs(float* ret, const float* x) {\n"
        "  int w = threadIdx.x / 32;\n  int lane = threadIdx.x % 32;\n  float v = x[w * 32 + lane];\n"
        "  @FIRST@ for (int m = @START@; m < 32; m *= 2) v = step(v, m);\n  if (lane == 0) ret[w] = v;\n}\n")


def site(first, start):
    return SITE.replace("@FIRST@", first).replace("@START@", str(start))



EXTRA = {}       # the kernels of the review: proved or refused by the tests below, not by `test_the_kernel_is_proved`
EXTRA["rs_site"] = (ROWSUM_SPEC, "rowsum", site("v = step(v, 1);", 2))
EXTRA["rs_two_sites"] = (ROWSUM_SPEC, "rowsum", site("v = step(v, 1); v = step(v, 2);", 4))
# two call sites of one function, each reached by half of the warp: two shfl.sync instructions, which sm_6x does not pair
SITES = {
    "if and else": site("if (lane < 16) v = step(v, 1); else v = step(v, 1);", 2),
    "if and else, another argument": site("if (lane < 16) v = step(v, 1); else v = step(v + 0.0f, 1);", 2),
    "a conditional expression": site("v = lane < 16 ? step(v, 1) : step(v, 1);", 2),
    "each arm in a block": site("if (lane < 16) { v = step(v, 1); } else { v = step(v, 1); }", 2),
}
SITE_CALLS = ["from call site 1", "from call site 2", "reach different shuffles"]


@pytest.mark.parametrize("kernel", ["rs_site", "rs_two_sites"])
def test_calls_of_one_function_that_every_lane_makes_are_proved(kernel, work, capsys):
    assert run(work, kernel, EXTRA[kernel][2]) == cli.PROVED


@pytest.mark.parametrize("name", SITES)
def test_two_call_sites_that_the_lanes_split_between_are_not_one_shuffle(name, work, capsys):
    assert run(work, "rs_site", SITES[name]) == cli.REFUSED
    out = capsys.readouterr().out
    assert "stage  front-end" in out and all(m in out for m in SITE_CALLS), out


DIVERGENT = ("// lemma: launch rs grid 1 block 192\n" + STEP + "__global__ void rs(float* ret, const float* x) {\n"
             "  int w = threadIdx.x / 32;\n  int lane = threadIdx.x % 32;\n  float v = x[w * 32 + lane];\n"
             "  float t = step(v, 0);\n  v = (t > 0.0f) ? step(v, 0) : 0.0f;\n  ret[w * 32 + lane] = v;\n}\n")
RELU_SPEC = ROWSUM_SPEC.replace("def rowsum(x):\n    return x.sum(-1)", "def relu2(x):\n    return (x + x).relu()").replace(
    "rowsum(lm.rand(6, 32))", "relu2(lm.rand(6, 32))")


EXTRA["relu2"] = (RELU_SPEC, "relu2", DIVERGENT)


def test_a_shuffle_in_an_arm_that_only_the_lanes_with_a_positive_value_run_is_refused(work, capsys):
    assert run(work, "relu2", DIVERGENT) == cli.REFUSED
    out = capsys.readouterr().out
    assert "stage  front-end" in out and "is executed by the lanes whose values compare that way" in out, out
    # the same kernel with the arm's shuffle taken out of it is proved: the value is the one the lanes hold together
    together = DIVERGENT.replace("float t = step(v, 0);\n  v = (t > 0.0f) ? step(v, 0) : 0.0f;",
                                 "float t = step(v, 0);\n  v = (t > 0.0f) ? t : 0.0f;")
    assert together != DIVERGENT
    assert run(work, "relu2", together) == cli.PROVED


# -- the other usual spellings of a butterfly loop ---------------------------------------------------------------------
SHFL = "v += __shfl_xor_sync(0xffffffff, v, m);"
LOOPS = {
    "rs_div": f"for (int m = 16; m > 0; m /= 2) {SHFL}",
    "rs_shr": f"for (int m = 16; m > 0; m >>= 1) {SHFL}",
    "rs_shr_ge": f"for (int m = 16; m >= 1; m >>= 1) {SHFL}",
    "rs_shl": f"for (int m = 1; m < 32; m <<= 1) {SHFL}",
    "rs_mul_le": f"for (int m = 1; m <= 16; m *= 2) {SHFL}",
    "rs_div_ne": f"for (int m = 16; m != 0; m /= 2) {SHFL}",
    "rs_mul_assign": f"for (int m = 1; m != 32; m = m * 2) {SHFL}",
    "rs_shr_assign": f"for (int m = 16; m > 0; m = m >> 1) {SHFL}",
    "rs_mirror": f"for (int m = 16; 0 < m; m /= 2) {SHFL}",
    "rs_down": "for (int i = 4; i >= 0; i--) v += __shfl_xor_sync(0xffffffff, v, 1 << i);",
    "rs_ne": "for (int i = 0; i != 5; i++) v += __shfl_xor_sync(0xffffffff, v, 1 << i);",
    # a counter of another type: copied into an int for the mask (unsigned, long), or shifted into one (unsigned)
    "rs_uns_local": f"for (unsigned i = 16; i > 0; i /= 2) {{ int m = i; {SHFL} }}",
    "rs_long_local": f"for (long i = 1; i < 32; i <<= 1) {{ int m = i; {SHFL} }}",
    "rs_uns_shift": "for (unsigned i = 0; i != 5u; i++) v += __shfl_xor_sync(0xffffffff, v, 1 << i);",
}
for _name, _loop in LOOPS.items():
    EXTRA[_name] = (ROWSUM_SPEC, "rowsum", ROWSUM.replace(BUTTERFLY, _loop))
EXTRA["rs_all_reduce"] = (ROWSUM_SPEC, "rowsum", """// lemma: launch rs grid 1 block 192
__device__ float all_sum(float v) {
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
  return v;
}
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = all_sum(x[w * 32 + lane]);
  if (lane == 0) ret[w] = v;
}
""")
SHR = "for (int m = 16; m > 0; m >>= 1) " + SHFL
DOWN = LOOPS["rs_down"]
# (the kernel, what is replaced, what it is replaced by, where it stops, what it says)
LOOP_MUTANTS = {
    "starts at 8": ("rs_shr", "m = 16", "m = 8", "prove", "not proven"),
    "stops before 1": ("rs_shr", "m > 0", "m > 1", "prove", "not proven"),
    "stops before 1, >=": ("rs_shr_ge", "m >= 1", "m >= 2", "prove", "not proven"),
    "shifts by 2": ("rs_shr", "m >>= 1", "m >>= 2", "prove", "not proven"),
    "divides by 3": ("rs_div", "m /= 2", "m /= 3", "prove", "not proven"),
    "shifts left past 16": ("rs_shl", "m < 32", "m < 16", "prove", "not proven"),
    "counts down to 1 only": ("rs_down", "i >= 0", "i > 0", "prove", "not proven"),
    "counts down from 3": ("rs_down", "i = 4", "i = 3", "prove", "not proven"),
    "counts down by 2": ("rs_down", "i--", "i -= 2", "prove", "not proven"),
    "an unsigned counter that stops before 1": ("rs_uns_local", "i > 0", "i > 1", "prove", "not proven"),
    "a long counter that stops before 16": ("rs_long_local", "i < 32", "i < 16", "prove", "not proven"),
    "an unsigned counter that stops one early": ("rs_uns_shift", "i != 5u", "i != 4u", "prove", "not proven"),
    "the != is a conjunction": ("rs_ne", "i != 5", "i != 5 && i != 7", "front-end", "a loop in a lane runs while"),
    "does not end: divides by 1": ("rs_div", "m /= 2", "m /= 1", "front-end", "runs more than 64 iterations, or does not end"),
    "does not end: shifts by 0": ("rs_shr", "m >>= 1", "m >>= 0", "front-end", "runs more than 64 iterations, or does not end"),
    "does not end: unsigned, >= 0": ("rs_shr", SHR, "for (unsigned m = 16; m >= 0; m >>= 1) v += __shfl_xor_sync("
                                                    "0xffffffff, v, 1);", "front-end",
                                     "runs more than 64 iterations, or does not end"),
    "shifts by 32": ("rs_shr", "m >>= 1", "m >>= 32", "front-end", "divides its counter by a positive number, or shifts it"),
    "divides by 0": ("rs_div", "m /= 2", "m /= 0", "front-end", "divides its counter by a positive number, or shifts it"),
    "shifts left past INT_MAX": ("rs_shl", "m < 32", "m > 0", "front-end", "may overflow int"),
    "counts down while an unsigned 0 is not above it": ("rs_down", "i >= 0", "i >= 0u", "front-end",
                                                         "goes below zero where the test is unsigned"),
    "the same, the unsigned 0 on the left": ("rs_down", "i >= 0", "0u <= i", "front-end",
                                             "goes below zero where the test is unsigned"),
    "counts below zero": ("rs_down", "i >= 0", "i >= -1", "front-end", "starts, steps and stops at numbers that are known"),
    "steps by a float": ("rs_div", "m /= 2", "m /= 2.0f", "front-end", "the step of a loop in a lane is an integer number"),
    "a long counter": ("rs_div", "int m = 16", "long m = 16", "front-end", "pass each argument with the type of its parameter"),
    "an unsigned counter": ("rs_div", "int m = 16", "unsigned m = 16", "front-end",
                            "pass each argument with the type of its parameter"),
    "the counter is changed in the body": ("rs_div", SHFL, "{ " + SHFL + " m = m; }", "front-end",
                                           "m is changed inside the loop whose range it sets"),
    "one lane stops sooner": ("rs_div", "m > 0", "m > lane / 31", "front-end", "a lane has returned while 31 wait"),
    "the counter and the bound swap": ("rs_div", "m > 0", "m > m", "front-end", "the bound of a loop in a lane is an integer"),
    "an anything else step": ("rs_div", "m /= 2", "m = lane", "front-end", "a loop in a lane steps its counter"),
    "a % step": ("rs_div", "m /= 2", "m %= 2", "front-end", "unsupported assignment %="),
}


def loop_mutant(name):
    kernel, old, new, _, _ = LOOP_MUTANTS[name]
    text = EXTRA[kernel][2]
    assert text.count(old) == 1, (name, old)
    return text.replace(old, new)


@pytest.mark.parametrize("kernel", [*LOOPS, "rs_all_reduce"])
def test_the_usual_spellings_of_a_butterfly_loop_are_proved(kernel, work, capsys):
    assert run(work, kernel, EXTRA[kernel][2]) == cli.PROVED


@pytest.mark.parametrize("name", LOOP_MUTANTS)
def test_a_butterfly_loop_that_does_not_reach_every_lane_once_is_not_proved(name, work, capsys):
    kernel, _, _, stage, why = LOOP_MUTANTS[name]
    assert run(work, kernel, loop_mutant(name)) == cli.REFUSED
    out = capsys.readouterr().out
    assert f"stage  {stage}" in out and why in out, out


def test_a_shift_assignment_is_read_as_a_loop_step_and_nowhere_else(work, capsys):
    text = ROWSUM.replace("float v = x[w * 32 + lane];", "int k = 1;\n  k <<= 2;\n  float v = x[w * 32 + lane + k - 4];")
    assert run(work, "rs", text) == cli.REFUSED
    out = capsys.readouterr().out
    assert "stage  front-end" in out and "unsupported integer assignment <<=" in out, out


def test_a_shuffle_in_an_arm_chosen_by_a_loaded_index_is_refused():
    """`idx[lane] == 3 ? step(v, 0) : v`: C++ runs the shuffle for the lanes whose index is 3, the reader read both arms."""
    from lemma import core, kernels
    from lemma.core import Const, Def, Input, Program
    text = ("// lemma: launch rs grid 1 block 32\n" + STEP + "__global__ void rs(float* ret, const float* x, const int* idx) {\n"
            "  int lane = threadIdx.x;\n  float v = x[lane];\n  v = (idx[lane] == 3) ? @ARM@ : v;\n  ret[lane] = v;\n}\n")
    spec = Program([Input("x", (32,)), Input("idx", (32,), "index", 8)], [Def("ret", ("v0",), (32,), Const(0.0))], ["ret"])
    for arm in ("step(v, 0)", "v + __shfl_xor_sync(0xffffffff, v, 0)"):
        with pytest.raises(clang.Reject, match="is executed by the lanes whose values compare that way"):
            kernels.lift(text.replace("@ARM@", arm), spec)
    kernels.lift(text.replace("@ARM@", "v + 1.0f"), spec)        # the arm that no lane has to meet at is read


# -- a shuffled value used as a value ----------------------------------------------------------------------------------
QUARTER_SPEC = ROWSUM_SPEC.replace("x.sum(-1)", "x.sum(-1) * 0.25").replace("rowsum", "quarter")
COLUMN_SPEC = ROWSUM_SPEC.replace("x.sum(-1)", "x[:, 1]").replace("rowsum", "column")
DOUBLE_SPEC = ROWSUM_SPEC.replace("x.sum(-1)", "x * 2.0").replace("rowsum", "double")
PLAIN = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
  float u = __shfl_xor_sync(0xffffffff, v, 5);
  if (lane == 0) ret[w] = u;
}
"""
# the shuffled values: after the butterfly every lane holds the sum, so any lane's value is the sum; before it, the lane
# the shuffle names holds its own element
EXTRA["plain_total"] = (ROWSUM_SPEC, "rowsum", PLAIN)
EXTRA["plain_assigned"] = (ROWSUM_SPEC, "rowsum", PLAIN.replace(
    "float u = __shfl_xor_sync(0xffffffff, v, 5);", "float u = 1.0f;\n  u = __shfl_xor_sync(0xffffffff, v, 5);"))
EXTRA["plain_scaled"] = (QUARTER_SPEC, "quarter", PLAIN.replace("ret[w] = u;", "ret[w] = u * 0.25f;"))
EXTRA["plain_other_lane"] = (COLUMN_SPEC, "column", """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  float u = __shfl_xor_sync(0xffffffff, v, 1);
  if (lane == 0) ret[w] = u;
}
""")
EXTRA["plain_self"] = (DOUBLE_SPEC, "double", """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  ret[w * 32 + lane] = __shfl_xor_sync(0xffffffff, v, 0) * 2.0f;
}
""")
PLAIN_MUTANTS = {
    "the butterfly stops early": ("plain_total", "m > 0", "m > 1", "prove", "not proven"),
    "the other lane is the third": ("plain_other_lane", "v, 1)", "v, 2)", "prove", "not proven"),
    "the other lane is the fifth": ("plain_other_lane", "v, 1)", "v, 5)", "prove", "not proven"),
    "the other lane is the last": ("plain_other_lane", "v, 1)", "v, 31)", "prove", "not proven"),
    "scaled by a half": ("plain_scaled", "0.25f", "0.5f", "prove", "not proven"),
    "stored by its own lane, which is not one formula of the place": (
        "plain_self", "__shfl_xor_sync(0xffffffff, v, 0) * 2.0f", "__shfl_xor_sync(0xffffffff, v, 1) * 2.0f", "front-end",
        "not one formula of the element's place in the row"),
    "shuffled by the lane that stores it": ("plain_total", "float u = __shfl_xor_sync(0xffffffff, v, 5);\n  if (lane == 0) ret[w] = u;",
                                            "if (lane == 0) ret[w] = __shfl_xor_sync(0xffffffff, v, 5);", "front-end",
                                            "a lane has returned while 1 wait at a shuffle"),
    "shuffled in a branch": ("plain_total", "float u = __shfl_xor_sync(0xffffffff, v, 5);",
                             "float u = v;\n  if (lane < 8) u = __shfl_xor_sync(0xffffffff, v, 5);", "front-end",
                             "a lane has returned while 8 wait at a shuffle"),
    "the empty maximum is shuffled": ("plain_other_lane", "float v = x[w * 32 + lane];",
                                      "float v = -1 * CUDART_INF_F;", "front-end", "-infinity is the identity of max"),
}


def plain_mutant(name):
    kernel, old, new, _, _ = PLAIN_MUTANTS[name]
    text = EXTRA[kernel][2]
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
    return "#define CUDART_INF_F __int_as_float(0x7f800000U)\n" + text if "CUDART_INF_F" in new else text


@pytest.mark.parametrize("kernel", ["plain_total", "plain_assigned", "plain_scaled", "plain_other_lane", "plain_self"])
def test_a_shuffled_value_used_as_a_value_is_the_value_the_other_lane_held(kernel, work, capsys):
    assert run(work, kernel, EXTRA[kernel][2]) == cli.PROVED


@pytest.mark.parametrize("name", PLAIN_MUTANTS)
def test_a_shuffled_value_from_the_wrong_lane_or_under_a_condition_is_not_proved(name, work, capsys):
    kernel, _, _, stage, why = PLAIN_MUTANTS[name]
    assert run(work, kernel, plain_mutant(name)) == cli.REFUSED
    out = capsys.readouterr().out
    assert f"stage  {stage}" in out and why in out, out


# -- a lane's loop of more than 64 iterations ----------------------------------------------------------------------------
LONG_SPEC = ROWSUM_SPEC.replace("rand(6, 32)", "rand(6, 2240)")
LONG = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = 0.0f;
  for (int i = 0; i < 70; i++) v += x[w * 2240 + lane * 70 + i];
  for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
  if (lane == 0) ret[w] = v;
}
"""
EXTRA["rs_long"] = (LONG_SPEC, "rowsum", LONG)
LONG_MUTANTS = {       # (what is replaced, by what, the stage, what it says)
    "one iteration short": ("i < 70", "i < 69", "prove", "not proven"),
    "the lanes' rows overlap": ("lane * 70 + i", "lane * 69 + i", "prove", "not proven"),
    "a shuffle in the long loop": ("v += x[w * 2240 + lane * 70 + i];",
                                   "v += x[w * 2240 + lane * 70 + i] + __shfl_xor_sync(0xffffffff, v, 1);", "front-end",
                                   "a shuffle is not read inside a loop that is read as a sum or a recurrence"),
}


def test_a_lane_loop_of_more_than_64_iterations_is_read_as_a_recurrence_not_iteration_by_iteration(work, capsys):
    """The reader lifts it (the sum of the lanes' recurrences). Whether the prover then proves it is its own matter."""
    verdict = run(work, "rs_long", LONG)
    out = capsys.readouterr().out
    assert verdict == cli.PROVED or ("stage  prove" in out and "recur(row 0" in out), out


@pytest.mark.parametrize("name", LONG_MUTANTS)
def test_a_lane_loop_of_more_than_64_iterations_that_is_wrong_is_not_proved(name, work, capsys):
    old, new, stage, why = LONG_MUTANTS[name]
    assert LONG.count(old) == 1
    assert run(work, "rs_long", LONG.replace(old, new)) == cli.REFUSED
    out = capsys.readouterr().out
    assert f"stage  {stage}" in out and why in out, out


def test_the_review_kernels_and_their_mutants_compile_under_nvrtc():
    nvrtc = nvrtc_module()
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    sources = [(k, EXTRA[k][2]) for k in EXTRA] + [(n, text) for n, text in SITES.items()] + [
        ("divergent", DIVERGENT)] + [(n, loop_mutant(n)) for n in LOOP_MUTANTS if "float" not in n] + [
        (n, plain_mutant(n)) for n in PLAIN_MUTANTS] + [(n, infinity(s)) for n, s in enumerate(MINUS_INF)] + [
        (n, LONG.replace(*LONG_MUTANTS[n][:2])) for n in LONG_MUTANTS]
    for name, src in sources:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
    # the spellings of infinity that the reader refuses are programs too: NVRTC compiles all of them but `-1u * INF` (valid)
    for spelling in NOT_MINUS_INF:
        ok, log, _ = nvrtc.compile_cuda(infinity(spelling))
        assert ok, (spelling, log)
