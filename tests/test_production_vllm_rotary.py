"""The production kernel vllm-rotary, proved as it stands (Fortuna-laboratories/lemma#52).

vLLM's NeoX rotary embedding, applied in place to query and key: two `inline __device__`
helpers whose pointers are `__restrict__`, `__ldg`, `int64_t` positions that pick a row of the
cos/sin cache, `key != nullptr`, and two block-stride loops of which the second leaves lanes
idle. The files are read from benchmarks/production/vllm-rotary unchanged. Mutants of the
kernel, one token away, compute something else and are not proved.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "vllm-rotary"

# (the text, the text in its place, where the verifier stops, what it says)
MUTANTS = {
    "the rotation is inverted": ("const bool inverse = false;", "const bool inverse = true;", "prove", "eq_ret0"),
    "cos and sin from the same half": ("const float* sin_ptr = cache_ptr + embed_dim;",
                                       "const float* sin_ptr = cache_ptr;", "prove", "eq_ret0"),
    "the product with sin is added": ("arr[x_index] = static_cast<float>(x_f * cos_f - y_f * sin_f);",
                                      "arr[x_index] = static_cast<float>(x_f * cos_f + y_f * sin_f);", "prove", "eq_ret0"),
    "the second half takes x for y": ("arr[y_index] = static_cast<float>(y_f * cos_f + x_f * sin_f);",
                                      "arr[y_index] = static_cast<float>(x_f * cos_f + x_f * sin_f);", "prove", "eq_ret0"),
    "the first position for every token": ("int64_t pos = positions[token_idx];", "int64_t pos = positions[0];",
                                           "prove", "eq_ret0"),
    "the y index is the x index": ("y_index = embed_dim + rot_offset;", "y_index = rot_offset;", "front-end",
                                   "the launch that stores a row of query reads nothing from it"),
    "the key is skipped": ("if (key != nullptr) {", "if (key == nullptr) {", "front-end", "no launch computes all of ret1"),
    "the key row of the query": ("token_idx * key_stride", "token_idx * query_stride", "front-end",
                                 "reading key: index may reach 19, past the end of a buffer of 16"),
    "heads overlap": ("const int64_t head_stride = 8;", "const int64_t head_stride = 4;", "front-end",
                      "the launch that stores a row of query reads nothing from it"),
    "a cache row too wide": ("const int rot_dim = 8;", "const int rot_dim = 16;", "front-end",
                             "reading cos_sin_cache: index may reach 55, past the end of a buffer of 32"),
    "a loop of stride one": ("for (int i = threadIdx.x; i < nq; i += blockDim.x) {",
                             "for (int i = threadIdx.x; i < nq; i += 1) {", "front-end",
                             "a loop around stores runs between constants, or strides from the thread's own index"),
    "a key loop one lane further": ("for (int i = threadIdx.x; i < nk; i += blockDim.x) {",
                                    "for (int i = threadIdx.x; i <= nk; i += blockDim.x) {", "front-end",
                                    "reading key: index may reach 19, past the end of a buffer of 16"),
    "an offset into the head": ("const int64_t rope_dim_offset = 0;", "const int64_t rope_dim_offset = 1;", "front-end",
                                "reading query: index may reach 32, past the end of a buffer of 32"),
    "one token": ("grid 2 block 8", "grid 1 block 8", "front-end", "the launch that stores a row of query reads nothing from it"),
    # a restrict pointer that shares what is written: C++ leaves the helper undefined
    "the written query is the cos pointer too": (
        "query + token_head, cos_ptr, sin_ptr", "query + token_head, query + token_head, sin_ptr", "front-end",
        "apply_token_rotary_embedding: its pointer parameters arr and cos_ptr all reach query, one of them "
        "__restrict__ and one that may write it"),
}


def mutant(name):
    old, new = MUTANTS[name][:2]
    text = (PORT / "kernel.cu").read_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    (tmp_path / "spec.py").write_bytes((PORT / "spec.py").read_bytes())
    (tmp_path / "kernel.cu").write_bytes((PORT / "kernel.cu").read_bytes())
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()
    assert verify.CLI_HOOK is None


def test_the_kernel_is_proved_as_it_stands(work, capsys):
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "rotary_embedding"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
    (kernel,) = work.glob(".lemma/rotary_embedding-*")
    candidate = (kernel / "candidate.lm").read_text()
    # each thread rotates its own pair of elements: x * cos - y * sin, y * cos + x * sin, in place
    assert candidate.count("cos_sin_cache[positions[v0], ") == 8 and "def ret0" in candidate and "def ret1" in candidate, candidate


def test_positions_are_read_as_eight_byte_integers():
    from lemma import kernels
    src = (PORT / "kernel.cu").read_text()
    spec = _spec(PORT / "spec.py")
    _, plan = kernels.lift(src, spec)
    assert plan.elements == {"positions": "int64", "query": "float", "key": "float", "cos_sin_cache": "float"}
    assert plan.updates == {"ret0": "query", "ret1": "key"}


def _spec(path):
    """The spec Program of a spec.py: what `lemma verify` hands the prover."""
    import runpy

    class Hook:
        ir = None

        def attach(self, kernel, fn):
            Hook.ir = kernel.ir
            raise cli._Done

        def control(self, kernel, fn):
            raise cli._Done

    verify.CLI_HOOK = Hook()
    try:
        runpy.run_path(str(path))
    except cli._Done:
        pass
    finally:
        verify.CLI_HOOK = None
    return Hook.ir


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "rotary_embedding"]) == cli.REFUSED
    out = " ".join(capsys.readouterr().out.split())
    assert out.startswith("REFUSED") and f"stage {MUTANTS[name][2]}" in out, out
    assert MUTANTS[name][3] in out, out


def test_the_kernel_and_its_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [("kernel.cu", (PORT / "kernel.cu").read_text()), *((n, mutant(n)) for n in MUTANTS)]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
