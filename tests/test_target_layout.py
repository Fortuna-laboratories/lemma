"""What clang folds from its model of the target is never read.

libclang's nvptx64 layout and NVRTC's differ (`long double` is 8 bytes to one and 16 to the other), so a
`sizeof` or `alignof` of anything but `float`, `int` or `unsigned` written out, an `alignas`/`__align__` that is
not a number, `long double`, and a float literal with the suffix `L` are refused at the front end wherever they
stand: an array bound, a struct's field, an alignment. Each text below is one that proved before (reviewer's
regressions ld1, ld2, ld3, ld7, ld10) and compiles under NVRTC; each is refused with the stage and reason.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="needs clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]
HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
SPEC = """import lemma as lm


@lm.compile
def k(x):
    return x[:, 0] * 1.0


k(lm.rand(2, 8))
"""
HEAD = "// lemma: shape x 2 8\n// lemma: shape ret 2\n// lemma: launch k grid 2 block 1\n"
PAIR = ("// lemma: launch k grid 1 block 4\n{decl}\n__global__ void k(float* __restrict__ ret, const float* __restrict__ x) {{\n"
        "  const pair_t* s = reinterpret_cast<const pair_t*>(x);\n  int i = threadIdx.x;\n"
        "  ret[i] = s[i / 2].v[i % 2] * 2.0f;\n}}\n")
ARRAY = HEAD + ("__global__ void k(float* __restrict__ ret, const float* __restrict__ x) {{\n  float a[2][{bound}];\n"
                "  a[0][3] = x[blockIdx.x * 8];\n  a[1][1] = x[blockIdx.x * 8 + 1];\n  ret[blockIdx.x] = a[0][3];\n}}\n")
SIZE = "the type float, int or unsigned"
REFUSED = {
    "ld1 field bound by sizeof(long double)": (PAIR.format(decl="struct pair_t { float v[sizeof(long double) / 4]; };"), SIZE),
    "ld2 alignas(long double)": (PAIR.format(decl="struct alignas(long double) pair_t { float v[2]; };"), "alignas and __align__ take a number"),
    "ld3 __align__(alignof(long double))": (PAIR.format(decl="struct __align__(alignof(long double)) pair_t { float v[2]; };"), SIZE),
    "ld7 inner bound 32 / sizeof(long double)": (ARRAY.format(bound="32 / sizeof(long double)"), SIZE),
    "ld10 sizeof of a long double literal": (ARRAY.format(bound="32 / sizeof(1.0L)"), SIZE),
    "a long double local": (ARRAY.format(bound="4").replace("  a[0][3]", "  long double u = 0;\n  a[0][3]"), "long double"),
    "a literal with the suffix L": (ARRAY.format(bound="4").replace("  a[0][3]", "  float u = 1.0L;\n  a[0][3]"), "suffix L"),
    "an exponent literal with the suffix L": (ARRAY.format(bound="4").replace("  a[0][3]", "  float u = 1e3L;\n  a[0][3]"), "suffix L"),
    "alignas of alignof(long)": (PAIR.format(decl="struct alignas(alignof(long)) pair_t { float v[2]; };"), SIZE),
    "alignas of a name": (PAIR.format(decl="constexpr int A = 8;\nstruct alignas(A) pair_t { float v[2]; };"), "alignas and __align__ take a number"),
    "sizeof of a struct": (PAIR.format(decl="struct pair_t { float v[2]; };\nstruct q_t { float w[sizeof(pair_t)]; };"), SIZE),
    "sizeof of a long": (ARRAY.format(bound="32 / sizeof(long)"), SIZE),
}
PROVED = {
    "float, int and unsigned written out": ARRAY.format(bound="16 / sizeof(float)"),
    "alignas with a number": PAIR.format(decl="struct alignas(8) pair_t { float v[2]; };"),
    "a float literal with the suffix f": ARRAY.format(bound="4").replace("  a[0][3]", "  float u = 1.0f;\n  a[0][3]"),
}


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    (tmp_path / "spec.py").write_text(SPEC)
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()


@pytest.mark.parametrize("name", REFUSED)
def test_a_size_from_the_targets_model_is_refused(name, work, capsys):
    text, why = REFUSED[name]
    (work / "kernel.cu").write_text(text)
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "k"]) == cli.REFUSED
    out = capsys.readouterr().out
    assert "stage  front-end" in out and why in out, out


@pytest.mark.parametrize("name", [n for n in PROVED if n.startswith("float, int")])
def test_a_size_of_a_type_that_is_four_bytes_everywhere_is_read(name, work, capsys):
    (work / "kernel.cu").write_text(PROVED[name])
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "k"]) == cli.PROVED


def test_every_text_compiles_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [*((n, t) for n, (t, _) in REFUSED.items()), *PROVED.items()]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
