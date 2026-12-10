"""Lemma writes no CUDA and runs none of its own: an LLM is the only source.

These pin the rule from the outside. The package has no printer, the one place that hands
text to NVRTC takes it from a proved candidate, and a GPU run with no such candidate raises
instead of running something else.
"""
from pathlib import Path
import re

import pytest

import lemma as lm
from lemma import cuda, gpu, verify

PACKAGE = Path(lm.__file__).parent


def test_the_package_has_no_cuda_printer():
    for name in ("emit", "emit_kernel", "element"):
        assert not hasattr(cuda, name)
    for module in ("fusion", "reduction", "native_loop", "native_match", "native_proof",
                   "native_schedule", "native_specialization"):
        assert not (PACKAGE / f"{module}.py").exists()


def test_only_the_gpu_runner_compiles_cuda_and_only_text_it_is_given():
    """NVRTC is reached in one file, with the `src` its caller passed and nothing built here."""
    compiling = re.compile(r"RawModule|RawKernel|ElementwiseKernel|ReductionKernel")
    users = sorted(p.name for p in PACKAGE.glob("**/*.py") if compiling.search(p.read_text()))
    assert users == ["gpu.py"]
    source = (PACKAGE / "gpu.py").read_text()
    # One more call, for a candidate whose reading took the layout of a struct for granted
    # (`Plan.assumes`): `agreed` adds after the text's last character only `static_assert`
    # lines (below), which build no code. It is the branch taken when there is something to
    # assert, and only then.
    layouts = "RawModule(code=agreed(src, plan),"
    assert source.count(layouts) == 1 and source.count("agreed(") == 2      # its definition, and this call
    before = [line.strip() for line in source[:source.index(layouts)].split("\n")[-5:-1]]
    assert before[0] == 'if not getattr(plan, "assumes", ()):' and before[2].startswith("self.module = cp.RawModule(code=src,")
    assert before[3] == "else:"
    calls = re.findall(r"RawModule\(code=([^,]+),", source.replace(layouts, ""))
    assert calls == ["src", "src"]              # the text as given, with nothing around it
    plan = type("P", (), {"assumes": ('static_assert(sizeof(int) == 4, "x");',)})()
    text = "__global__ void k() {}\\"
    given = gpu.agreed(text, plan)
    assert given.startswith(text + "\n\n") and gpu.agreed(text, type("P", (), {})()) is text
    assert [l for l in given[len(text):].split("\n") if l.strip()] == [
        "namespace lemma_agree {", 'static_assert(sizeof(int) == 4, "x");', "}"]
    # One kernel of the runtime's own, outside every proof: `lemma_as_index` turns numbers
    # into indices between two compiled functions (`Tensor.as_index`, see
    # docs/verification-boundaries.md). Nothing else is compiled from text built here.
    kernels = re.findall(r"RawKernel\(([^)]*)\)", (PACKAGE / "gpu.py").read_text().replace("a RawKernel wraps", ""))
    assert kernels == ['_AS_INDEX, "lemma_as_index"']


def test_no_array_library_but_numpy_evaluates_tensors():
    for path in PACKAGE.glob("**/*.py"):
        if path.name in ("gpu.py", "__main__.py", "agent_workspace.py"):
            continue                      # device set-up and memory copies, no arithmetic
        assert not re.search(r"\bimport cupy|\bfrom cupy", path.read_text()), path.name


def test_the_installer_cannot_run_without_the_llm_source():
    with pytest.raises(TypeError):
        verify._install(None, None, "gpu", [], "anything")


def test_gpu_without_proved_cuda_raises(monkeypatch):
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setenv("LEMMA_LLM", "0")
    built = []
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "GpuProgram", lambda *a, **k: built.append(a))
    f = lm.compile(lambda x: x * x, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="no proved CUDA"):
        f(lm.tensor([1.0, 2.0]))
    assert not built


def test_a_function_that_keeps_its_loops_does_not_reach_the_gpu(monkeypatch):
    def crossed(x):
        total, twice, out = x[0], x[0], []
        for row in x:
            twice = twice + total       # one carried value read by the update of another:
            total = total + row         # not read as equations yet
            out.append(twice)
        return tuple(out)

    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    with pytest.raises(verify.Rejected, match="the update of one carried value reads another") as err:
        lm.compile(crossed, model="test/model", effort="high")(lm.ones(3, 2))
    assert err.value.kernel.status == "rejected"


def test_loops_read_once_for_all_iterations_need_proved_cuda_like_any_function(monkeypatch):
    def rows(x):
        out = []
        for row in x:
            out.append(row + row)
        return tuple(out)

    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setenv("LEMMA_LLM", "0")
    built = []
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "GpuProgram", lambda *a, **k: built.append(a))
    with pytest.raises(verify.Rejected, match="no proved CUDA"):
        lm.compile(rows, model="test/model", effort="high")(lm.ones(3, 2))
    assert not built
