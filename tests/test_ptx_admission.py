"""Opt-in PTX admission (`LEMMA_PTX_VERIFY=1`): the PTX NVRTC emits is what is proved,
cached and loaded on the GPU, byte for byte; the CUDA reader is never asked."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import agent_workspace, core, cuda, gpu, kernels, ptx_admit, verify
from conftest import HAVE_BEND
from proposal import square_cu


def _have_nvrtc():
    try:
        from cupy_backends.cuda.libs import nvrtc
        nvrtc.getVersion()
        return True
    except Exception:
        return False


pytestmark = [pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed"),
              pytest.mark.skipif(not _have_nvrtc(), reason="needs cupy's NVRTC")]
needs_gpu = pytest.mark.skipif(not gpu.available(), reason="needs cupy and a CUDA GPU")

i, j, k = core.IVar("i"), core.IVar("j"), core.IVar("k")

SCALE = """// lemma: launch scale grid 1 block 256
__global__ void scale(float* y, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 200) y[i] = x[i] * 0.5f + x[i];
}
"""
SCALE_SPEC = core.Program([core.Input("x", (200,))], [core.Def(
    "y", ("i",), (200,), core.Add(core.Mul(core.Read("x", (i,)), core.Const(0.5)), core.Read("x", (i,))))], ["y"])

MATVEC = """// lemma: launch matvec grid 1 block 16
__global__ void matvec(float* y, const float* A, const float* x) {
    int i = threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < 32; ++k) acc += A[i * 32 + k] * x[k];
    y[i] = acc;
}
"""
MATVEC_SPEC = core.Program([core.Input("A", (16, 32)), core.Input("x", (32,))], [core.Def(
    "y", ("i",), (16,), core.Sum("k", 32, core.Mul(core.Read("A", (i, k)), core.Read("x", (k,)))))], ["y"])

FLOAT4 = """// lemma: launch scale4 grid 1 block 16
__global__ void scale4(float* y, const float* x) {
    int i = threadIdx.x;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    v.x *= 2.f; v.y *= 2.f; v.z *= 2.f; v.w *= 2.f;
    reinterpret_cast<float4*>(y)[i] = v;
}
"""
FLOAT4_SPEC = core.Program([core.Input("x", (64,))], [core.Def(
    "y", ("i",), (64,), core.Mul(core.Read("x", (i,)), core.Const(2.0)))], ["y"])

EMBED = """// lemma: launch embed grid 4 block 8
__global__ void embed(float* y, const int* tok, const float* table) {
    int r = blockIdx.x, c = threadIdx.x;
    y[r * 8 + c] = table[tok[r] * 8 + c];
}
"""
EMBED_SPEC = core.Program([core.Input("tok", (4,), kind="index", bound=10), core.Input("table", (10, 8))], [core.Def(
    "y", ("i", "j"), (4, 8), core.Read("table", (core.IRead("tok", (i,)), j)))], ["y"])

HALF = """#include <cuda_fp16.h>
// lemma: launch twice grid 1 block 64
__global__ void twice(__half* y, const __half* x) { int i = threadIdx.x; y[i] = __hadd(x[i], x[i]); }
"""
HALF_SPEC = core.Program([core.Input("x", (64,))], [core.Def(
    "y", ("i",), (64,), core.Add(core.Read("x", (i,)), core.Read("x", (i,))))], ["y"])

VALID = {"elementwise": (SCALE, SCALE_SPEC), "matvec": (MATVEC, MATVEC_SPEC), "float4": (FLOAT4, FLOAT4_SPEC),
         "embed": (EMBED, EMBED_SPEC), "half": (HALF, HALF_SPEC)}

WRONG = {
    "wrong constant": (SCALE.replace("0.5f", "0.25f"), SCALE_SPEC),
    "short guard": (SCALE.replace("i < 200", "i < 199"), SCALE_SPEC),
    "short loop": (MATVEC.replace("k < 32", "k < 31"), MATVEC_SPEC),
    "transposed read": (MATVEC.replace("A[i * 32 + k]", "A[k * 16 + i]"), MATVEC_SPEC),
    "wrong row": (EMBED.replace("tok[r] * 8", "tok[c % 4] * 8"), EMBED_SPEC),
    "does not compile": (SCALE.replace("x[i] * 0.5f", "x[i] * undefined_name"), SCALE_SPEC),
}


@pytest.fixture(autouse=True)
def _ptx_mode(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("LEMMA_PTX_VERIFY", "1")
    # the HMAC key of recorded verdicts, private to the test session (not ~/.cache)
    monkeypatch.setenv(ptx_admit.KEY_ENV, str(tmp_path_factory.getbasetemp() / "ptx_cache.key"))
    # the verifier's sources, as they stood when the test began: an edit to them while it
    # runs (another checkout's work) is not what a test of the record is about
    pinned = ptx_admit.verifier_sha256()
    monkeypatch.setattr(ptx_admit, "verifier_sha256", lambda: pinned)
    monkeypatch.delenv("LEMMA_STRICT", raising=False)
    monkeypatch.delenv("LEMMA_PTX_NVRTC_OPTIONS", raising=False)
    monkeypatch.setattr(ptx_admit, "_PROVED", {})


@pytest.fixture
def no_reader(monkeypatch):
    """The CUDA reader must not be asked: any call to it fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("the CUDA reader was asked under LEMMA_PTX_VERIFY=1")
    monkeypatch.setattr(kernels, "lift", refuse)
    monkeypatch.setattr(cuda, "lift", refuse)


def _prove(spec, src, d=None):
    lines = []
    v = verify.prove_text(spec, str(d) if d else None, src, lines)
    return v, lines


def test_the_switch_is_exactly_one(monkeypatch):
    for value, on in (("1", True), ("0", False), ("", False), ("true", False)):
        monkeypatch.setenv("LEMMA_PTX_VERIFY", value)
        assert ptx_admit.enabled() is on
    monkeypatch.delenv("LEMMA_PTX_VERIFY")
    assert not ptx_admit.enabled()


@pytest.mark.parametrize("value", [None, "0"])
def test_default_mode_never_asks_the_ptx_gate(monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv("LEMMA_PTX_VERIFY")
    else:
        monkeypatch.setenv("LEMMA_PTX_VERIFY", value)

    def refuse(*args, **kwargs):
        raise AssertionError("the PTX gate was asked in default mode")
    monkeypatch.setattr(ptx_admit, "verify_cuda", refuse)
    v, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert v.ptx is None
    assert not (tmp_path / "candidate.ptx").exists() and not (tmp_path / "ptx_manifest.json").exists()


@pytest.mark.parametrize("name", list(VALID))
def test_valid_kernels_admit_with_their_ptx(name, tmp_path, no_reader):
    src, spec = VALID[name]
    v, lines = _prove(spec, src, tmp_path)
    assert v.ok, v.detail
    pv = v.ptx
    assert pv.ok and pv.stage == "proved" and not pv.cached
    assert pv.ptx_sha256 == hashlib.sha256(pv.ptx.encode()).hexdigest()
    assert ".entry" in pv.ptx and pv.arch.startswith("compute_")
    assert any(o == f"--gpu-architecture={pv.arch}" for o in pv.nvrtc_options)
    # every launch's every store has a claim Bend derived; every integer check passed
    assert pv.claims and all(pv.claims) and all(isinstance(c, str) and c for launch in pv.claims for c in launch)
    assert pv.int_checks and all(ok for *_, ok in pv.int_checks)
    # the plan the launcher takes: the source's kernel names, bound to the PTX's entries
    assert {l.kernel for l in pv.plan.launches} <= set(pv.symbols)
    assert all(pv.symbols[l.kernel] in pv.ptx for l in pv.plan.launches)
    assert set(pv.plan.buffers) == set(spec.outputs)
    assert v.cand is spec and v.claim == pv.claim and v.launches == len(pv.plan.launches)
    # the cache entry records the proved PTX beside its manifest and claims
    assert (tmp_path / "candidate.ptx").read_text() == pv.ptx
    manifest = json.loads((tmp_path / "ptx_manifest.json").read_text())
    assert manifest["ptx_sha256"] == pv.ptx_sha256
    assert tuple(manifest["nvrtc_options"]) == pv.nvrtc_options and manifest["arch"] == pv.arch
    assert manifest["symbols"] == pv.symbols and manifest["claims"] >= 1
    assert manifest["spec_sha256"] == hashlib.sha256(spec.text().encode()).hexdigest()
    assert manifest["candidate_sha256"] == hashlib.sha256(src.encode()).hexdigest()
    assert (tmp_path / "CLAIM.bend").read_text() == pv.claim
    # vc sets LEMMA_STRICT=1 for itself; it must not leak into the rest of the process
    assert "LEMMA_STRICT" not in os.environ


@pytest.mark.parametrize("name", list(WRONG))
def test_wrong_kernels_are_refused_without_falling_back(name, tmp_path, no_reader):
    src, spec = WRONG[name]
    v, _ = _prove(spec, src, tmp_path)
    assert not v.ok and not v.ptx.ok
    assert v.detail.startswith(("candidate not proven: PTX", "candidate rejected by the front-end: PTX"))
    assert v.ptx.plan is None and v.ptx.claims == ()
    assert not (tmp_path / "candidate.ptx").exists() and not (tmp_path / "ptx_manifest.json").exists()


def test_a_refusal_removes_an_earlier_record(tmp_path, no_reader):
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok
    assert (tmp_path / "candidate.ptx").exists()
    assert not _prove(SCALE_SPEC, WRONG["wrong constant"][0], tmp_path)[0].ok
    assert not (tmp_path / "candidate.ptx").exists() and not (tmp_path / "ptx_manifest.json").exists()
    assert not (tmp_path / "CLAIM.bend").exists()


def test_an_exception_in_the_verifier_is_a_refusal(monkeypatch, no_reader):
    vc = ptx_admit._prototype()[2]

    def broken(*args, **kwargs):
        raise TypeError("verifier bug")
    monkeypatch.setattr(vc, "verify_launches", broken)
    v, _ = _prove(SCALE_SPEC, SCALE)
    assert not v.ok and "verifier bug" in v.detail


def test_a_result_without_a_derived_claim_is_refused(monkeypatch, no_reader):
    from lemma import prove
    vc = ptx_admit._prototype()[2]
    real = vc.verify_launches

    def no_claim(*args, **kwargs):
        reports = real(*args, **kwargs)
        for r in reports:
            r.result = [(n, prove.Result(True, "checked"), *rest) for n, _, *rest in r.result]
        return reports
    monkeypatch.setattr(vc, "verify_launches", no_claim)
    v, _ = _prove(SCALE_SPEC, SCALE)
    assert not v.ok and "no derived claim" in v.detail


def test_a_failed_integer_check_is_refused(monkeypatch, no_reader):
    vc = ptx_admit._prototype()[2]
    real = vc.verify_launches

    def failing(*args, **kwargs):
        reports = real(*args, **kwargs)
        reports[0].int_checks.append(("planted", None, False))
        return reports
    monkeypatch.setattr(vc, "verify_launches", failing)
    v, _ = _prove(SCALE_SPEC, SCALE)
    assert not v.ok and "failed integer check: planted" in v.detail


def test_tampered_ptx_is_refused_before_it_is_loaded(monkeypatch, no_reader):
    pv = ptx_admit.verify_cuda(SCALE_SPEC, SCALE)
    assert pv.ok

    def load(*args, **kwargs):
        raise AssertionError("a module was loaded")
    monkeypatch.setattr(gpu, "load_ptx", load)
    args = ptx_admit.gpu_arguments(pv)
    tampered = pv.ptx.replace("0f3F000000", "0f3E800000")        # 0.5f -> 0.25f
    assert tampered != pv.ptx
    for change in ({"ptx_text": tampered}, {"ptx_text": pv.ptx + "\n"}, {"ptx_sha256": "0" * 64},
                   {"ptx_sha256": None}, {"ptx_text": None}):
        with pytest.raises(ValueError, match="PTX"):
            gpu.GpuProgram(SCALE, SCALE_SPEC, **{**args, **change})
    with pytest.raises(ValueError, match="no PTX entry for scale"):
        gpu.GpuProgram(SCALE, SCALE_SPEC, **{**args, "symbols": {}})
    with pytest.raises(ValueError, match="launch plan"):
        gpu.GpuProgram(SCALE, SCALE_SPEC, **{**args, "plan": None})


def test_tampered_ptx_never_runs_through_install(monkeypatch, no_reader):
    """A verdict whose PTX was changed after its proof does not install on the GPU."""
    pv = ptx_admit.verify_cuda(SCALE_SPEC, SCALE)
    pv.ptx = pv.ptx.replace("0f3F000000", "0f3E800000")

    class Kernel:
        first, spec, name = None, SCALE_SPEC, "scale"
    kernel = Kernel()
    monkeypatch.setattr(gpu, "load_ptx", lambda *a: (_ for _ in ()).throw(AssertionError("loaded")))
    lines = []
    verify._install(kernel, SCALE_SPEC, "gpu", lines, "PTX-proven candidate", source=SCALE, plan=pv.plan, ptx=pv)
    assert kernel.status == "reference" and "could not build" in kernel.detail and "SHA-256" in kernel.detail


def test_the_proof_cache_keys_on_the_ptx_and_its_options(monkeypatch, tmp_path, no_reader):
    rp, _, vc, *_ = ptx_admit._prototype()
    calls = []
    real = vc.verify_launches
    monkeypatch.setattr(vc, "verify_launches", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    first, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    second, lines = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert first.ok and second.ok and len(calls) == 1
    assert second.ptx.cached and not first.ptx.cached and "cached" in lines[0]
    assert second.ptx.ptx_sha256 == first.ptx.ptx_sha256 and second.ptx.claims == first.ptx.claims
    # other NVRTC options are another key, even when they happen to emit the same PTX
    monkeypatch.setenv("LEMMA_PTX_NVRTC_OPTIONS", "-DLEMMA_UNUSED=1")
    third, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert third.ok and not third.ptx.cached and len(calls) == 2
    assert third.ptx.nvrtc_options[-1] == "-DLEMMA_UNUSED=1"
    assert json.loads((tmp_path / "ptx_manifest.json").read_text())["nvrtc_options"][-1] == "-DLEMMA_UNUSED=1"
    # other PTX bytes are another key
    compile_ptx = rp.compile_ptx
    monkeypatch.setattr(rp, "compile_ptx", lambda *a: (lambda t, s: (t + "\n// recompiled\n", s))(*compile_ptx(*a)))
    fourth, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert fourth.ok and not fourth.ptx.cached and len(calls) == 3
    assert fourth.ptx.ptx_sha256 != third.ptx.ptx_sha256
    assert (tmp_path / "candidate.ptx").read_text().endswith("// recompiled\n")
    # a refusal is never cached
    _prove(SCALE_SPEC, WRONG["wrong constant"][0])
    _prove(SCALE_SPEC, WRONG["wrong constant"][0])
    assert len(calls) == 5


def test_an_unsupported_allocation_type_fails_closed(no_reader):
    """Exact PTX allocates the element types its proof certifies (`gpu.TYPED`) and no other:
    a plan naming another type, an index type too narrow for its bound, or a typed buffer
    updated in place is refused before anything is loaded."""
    pytest.importorskip("cupy")
    from dataclasses import replace
    pv = ptx_admit.verify_cuda(HALF_SPEC, HALF)
    assert pv.ok and pv.plan.elements["y"] == "__half"
    args = ptx_admit.gpu_arguments(pv)
    with pytest.raises(NotImplementedError, match="buffers only; this CUDA stores y as long long"):
        gpu.GpuProgram(HALF, HALF_SPEC, **{**args, "plan": replace(pv.plan, elements={"x": "__half", "y": "long long"})})
    wide = core.Program([core.Input("x", (64,), kind="index", bound=300)], list(HALF_SPEC.defs), ["y"])
    with pytest.raises(NotImplementedError, match="bound 300, which signed char does not hold"):
        gpu.GpuProgram(HALF, wide, **{**args, "plan": replace(pv.plan, elements={"x": "signed char", "y": "__half"})})
    with pytest.raises(NotImplementedError, match="only an index input may be"):
        gpu.GpuProgram(HALF, HALF_SPEC, **{**args, "plan": replace(pv.plan, elements={"x": "__half", "y": "short"})})
    updated = core.Program([core.Input("x", (64,)), core.Input("s", (64,))], list(HALF_SPEC.defs), ["y"])
    with pytest.raises(NotImplementedError, match="updated in place is a float buffer"):
        gpu.GpuProgram(HALF, updated, **{**args, "plan": replace(pv.plan, updates={"y": "x"})})


def test_the_cuda_reader_plans_keep_float_and_int_buffers(no_reader):
    """Only an exact-PTX launch allocates typed buffers: without the proved PTX the launcher
    refuses them as before (`test_dtypes.test_the_launcher_refuses_buffers_it_does_not_allocate`)."""
    pytest.importorskip("cupy")
    pv = ptx_admit.verify_cuda(HALF_SPEC, HALF)
    assert pv.ok
    with pytest.raises(NotImplementedError, match="float and int buffers only; this CUDA stores x as __half"):
        gpu.GpuProgram(HALF, HALF_SPEC, plan=pv.plan)


# Kernels whose buffers are stored in another type than float or int, as the PTX proof's
# buffer contracts certify them (`symbolic.buffer_contract`), and the launcher allocates.
DOUBLE = """// lemma: launch f grid 1 block 64
__global__ void f(double* y, const double* x) { int i = threadIdx.x; y[i] = x[i] * 0.5 + x[i]; }
"""
DOUBLE_SPEC = core.Program([core.Input("x", (64,))], [core.Def("y", ("i",), (64,), core.Add(
    core.Mul(core.Read("x", (i,)), core.Const(0.5)), core.Read("x", (i,))))], ["y"])
BF16 = """#include <cuda_bf16.h>
// lemma: launch f grid 1 block 64
__global__ void f(__nv_bfloat16* y, const __nv_bfloat16* x) {
    int i = threadIdx.x;
    y[i] = __float2bfloat16(__bfloat162float(x[i]) * 2.0f);
}
"""
BF16_SPEC = core.Program([core.Input("x", (64,))], [core.Def(
    "y", ("i",), (64,), core.Mul(core.Read("x", (i,)), core.Const(2.0)))], ["y"])
WIDE_EMBED_SPEC = core.Program([core.Input("tok", (4,), kind="index", bound=300), core.Input("table", (300, 8))],
                               [core.Def("y", ("i", "j"), (4, 8), core.Read("table", (core.IRead("tok", (i,)), j)))],
                               ["y"])
TYPED = {
    "__half": (HALF, HALF_SPEC, {"x": "__half", "y": "__half"}),
    "double": (DOUBLE, DOUBLE_SPEC, {"x": "double", "y": "double"}),
    "__nv_bfloat16": (BF16, BF16_SPEC, {"x": "__nv_bfloat16", "y": "__nv_bfloat16"}),
    "signed char": (EMBED.replace("const int* tok", "const signed char* tok"), EMBED_SPEC,
                    {"y": "float", "tok": "signed char", "table": "float"}),
    "unsigned short": (EMBED.replace("const int* tok", "const unsigned short* tok"), WIDE_EMBED_SPEC,
                       {"y": "float", "tok": "unsigned short", "table": "float"}),
}


def _dyadic(spec, seed=0):
    """Inputs every element type here holds exactly: k / 8 with |k| <= 16, and indices."""
    rng = np.random.default_rng(seed)
    return {inp.name: (rng.integers(0, inp.bound, inp.shape).astype(np.int32) if inp.kind == "index"
                       else (rng.integers(-16, 17, inp.shape) / 8).astype(np.float32)) for inp in spec.inputs}


@needs_gpu
@pytest.mark.parametrize("name", list(TYPED))
def test_the_gpu_runs_proved_ptx_with_typed_buffers(name, monkeypatch, no_reader):
    """half, double, bfloat16 and narrow index buffers: proved, then run from the exact PTX
    in buffers of their own type, through a call and through `resident`."""
    import cupy as cp
    src, spec, elements = TYPED[name]
    pv = ptx_admit.verify_cuda(spec, src)
    assert pv.ok, pv.reason
    assert pv.plan.elements == elements

    def recompile(*args, **kwargs):
        raise AssertionError("the CUDA was compiled a second time")
    monkeypatch.setattr(cp, "RawModule", recompile)
    run = gpu.GpuProgram(src, spec, **ptx_admit.gpu_arguments(pv))
    assert run.ptx_sha256 == pv.ptx_sha256 and run.direct is not None
    typed = {b for b, t in elements.items() if t in gpu.TYPED}
    assert set(run.typed.arrays) == typed
    for b in typed:
        assert run.typed.arrays[b].dtype == gpu.TYPED[elements[b]][1]
    inputs = _dyadic(spec)
    want = core.run(spec, {n: a.astype(np.float64) if a.dtype.kind == "f" else a for n, a in inputs.items()})
    got = run(inputs)
    kept = run.resident(inputs)
    for out in spec.outputs:
        np.testing.assert_array_equal(got[out].reshape(want[out].shape), want[out])
        np.testing.assert_array_equal(kept[out].download(want[out].shape, np.float32), want[out])
    if name == "__half":
        # an input already on the device (a compiled step's state): converted where it is
        twice = run.resident({"x": kept["y"]})
        np.testing.assert_array_equal(twice["y"].download((64,), np.float32), 4 * inputs["x"])
    if name == "signed char":
        # indices already on the device (`Tensor.as_index`): converted to signed char where they are
        values = cp.asarray(inputs["tok"].astype(np.float32))
        tok = gpu.as_index(gpu.Resident(values, 0, values.size, cp.cuda.get_current_stream()), 10)
        got = run.resident({"tok": tok, "table": inputs["table"]})
        np.testing.assert_array_equal(got["y"].download(want["y"].shape, np.float32), want["y"])
    # a second call reads the typed inputs anew
    again = _dyadic(spec, seed=1)
    want = core.run(spec, {n: a.astype(np.float64) if a.dtype.kind == "f" else a for n, a in again.items()})
    for out in spec.outputs:
        np.testing.assert_array_equal(run(again)[out].reshape(want[out].shape), want[out])


@needs_gpu
def test_typed_index_inputs_are_range_checked(no_reader):
    src, spec, _ = TYPED["signed char"]
    run = gpu.GpuProgram(src, spec, **ptx_admit.gpu_arguments(ptx_admit.verify_cuda(spec, src)))
    inputs = _dyadic(spec)
    inputs["tok"] = np.array([0, 3, 10, 1], np.int32)
    with pytest.raises(IndexError, match=r"values must be in \[0, 10\)"):
        run(inputs)


def test_bfloat16_rounds_to_nearest_even_on_the_device():
    if not gpu.available():
        pytest.skip("needs cupy and a CUDA GPU")
    import cupy as cp
    rng = np.random.default_rng(3)
    with np.errstate(over="ignore"):
        x = np.concatenate([(rng.normal(size=4096) * 10.0 ** rng.integers(-40, 39, 4096)).astype(np.float32),
                            np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 3.4e38, 1.00390625, 1.01171875,
                                      1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8], np.float32)])
    bits = x.view(np.uint32).astype(np.uint64)
    want = np.where((bits & 0x7FFFFFFF) > 0x7F800000, (bits >> 16) | 0x40,
                    (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    got = cp.empty(x.size, dtype=np.uint16)
    gpu._converter("to_bf16")(cp.asarray(x), got)
    np.testing.assert_array_equal(cp.asnumpy(got), want)
    back = cp.empty(x.size, dtype=np.float32)
    gpu._converter("from_bf16")(got, back)
    np.testing.assert_array_equal(cp.asnumpy(back).view(np.uint32), want.astype(np.uint32) << 16)
    assert want[-4] == 0x3F80 and want[-3] == 0x3F82          # ties: to the even neighbour


# -- `// lemma: update OUTPUT INPUT`: an output that is an input's memory after the launches --

def _update_spec(old_value_after=False):
    """h_new = h / 2 + x, stored over h's own memory; o = 2 h_new (or, wrongly, 2 h)."""
    h, x = core.Read("h", (i,)), core.Read("x", (i,))
    later = h if old_value_after else core.Read("h_new", (i,))
    return core.Program([core.Input("h", (64,)), core.Input("x", (64,))], [
        core.Def("t", ("i",), (64,), core.Add(core.Mul(h, core.Const(0.5)), x)),
        core.Def("h_new", ("i",), (64,), core.Read("t", (i,))),
        core.Def("o", ("i",), (64,), core.Mul(later, core.Const(2.0)))], ["h_new", "o"])


UPDATE_SPEC = _update_spec()
UPDATE = """// lemma: update h_new h
// lemma: launch stage grid 1 block 64
// lemma: launch commit grid 1 block 64
// lemma: launch twice grid 1 block 64
__global__ void stage(float* t, const float* h, const float* x) { int i = threadIdx.x; t[i] = h[i] * 0.5f + x[i]; }
__global__ void commit(float* h, const float* t) { int i = threadIdx.x; h[i] = t[i]; }
__global__ void twice(float* o, const float* h) { int i = threadIdx.x; o[i] = h[i] * 2.0f; }
"""


def test_an_update_in_place_is_bound_and_proved(no_reader):
    """Before the launch that stores into h, `h` is the input; from it on, the output
    h_new. The proof binds it so; the plan names the input's memory, as the launcher takes it."""
    pv = ptx_admit.verify_cuda(UPDATE_SPEC, UPDATE)
    assert pv.ok, pv.reason
    assert pv.plan.updates == {"h_new": "h"}
    assert "h_new" not in pv.plan.buffers and "h" not in pv.plan.buffers
    assert [l.args for l in pv.plan.launches] == [("t", "h", "x"), ("h", "t"), ("o", "h")]
    assert pv.plan.elements == {"t": "float", "h": "float", "x": "float", "o": "float"}
    assert len(pv.claims) == 3 and all(pv.claims)


WRONG_UPDATES = {
    # the VC refuses what the binding hands it
    "the storing launch reads the buffer": (UPDATE.replace("h[i] = t[i];", "h[i] = t[i] + 0.0f * h[i];"),
                                            UPDATE_SPEC, "read and written by the kernel"),
    "half of the buffer is stored": (UPDATE.replace("h[i] = t[i];", "if (i < 32) h[i] = t[i];"),
                                     UPDATE_SPEC, "unwritten"),
    "one row stored at a position": (
        "// lemma: update ret1 keys\n// lemma: launch put grid 1 block 8\n"
        "__global__ void put(float* keys, const float* row, const int* pos) "
        "{ int p = pos[0]; keys[p * 8 + threadIdx.x] = row[threadIdx.x]; }\n",
        core.Program([core.Input("keys", (4, 8)), core.Input("pos", (1,), kind="index", bound=4),
                      core.Input("row", (8,))],
                     [core.Def("ret1", ("i", "j"), (4, 8), core.Select(i, core.IRead("pos", (core.IConst(0),)),
                                                                       core.Read("row", (j,)), core.Read("keys", (i, j))))],
                     ["ret1"]), "scatter"),
    "a later launch is said to read the old value": (UPDATE, _update_spec(old_value_after=True), "twice: store_0"),
    "no update line": (UPDATE.replace("// lemma: update h_new h\n", ""), UPDATE_SPEC, "writes no buffer"),
    "a store into the input before the update": (
        UPDATE.replace("t[i] = h[i] * 0.5f + x[i];", "t[i] = h[i] * 0.5f + x[i]; const_cast<float*>(h)[i] = 1.0f;"),
        UPDATE_SPEC, "store to h, which is not an output"),
    "a second store after the update": (
        UPDATE.replace("__global__ void twice(float* o, const float* h) { int i = threadIdx.x; o[i] = h[i] * 2.0f; }",
                       "__global__ void twice(float* o, float* h, const float* x) "
                       "{ int i = threadIdx.x; o[i] = h[i] * 2.0f; h[i] = x[i]; }"),
        UPDATE_SPEC, "store to h_new, which is not an output"),
    # the binding refuses
    "the output passed by its own name": (
        UPDATE.replace("twice(float* o, const float* h) { int i = threadIdx.x; o[i] = h[i]",
                       "twice(float* o, const float* h_new) { int i = threadIdx.x; o[i] = h_new[i]"),
        UPDATE_SPEC, "h_new is h updated in place, and is passed as h"),
    "an update of something that is not an input": (UPDATE.replace("update h_new h", "update h_new x2"), UPDATE_SPEC,
                                                    "x2 is not a real input"),
    "an update into something that is not an output": (UPDATE.replace("update h_new h", "update t h"), UPDATE_SPEC,
                                                       "t is not an output the spec defines"),
    "an input named twice": (UPDATE.replace("// lemma: update h_new h\n", "// lemma: update h_new h\n// lemma: update o h\n"),
                             UPDATE_SPEC, "already in an update line"),
    "no launch stores into it": (UPDATE.replace("update h_new h", "update h_new x"), UPDATE_SPEC,
                                 "no launch takes x through a writable pointer"),
    "no launch lines": ("// lemma: update h_new h\n__global__ void h_new(float* h, const float* x) "
                        "{ int i = threadIdx.x; if (i >= 64) return; h[i] = x[i]; }\n", UPDATE_SPEC,
                        "needs `// lemma: launch` lines"),
}


@pytest.mark.parametrize("what", list(WRONG_UPDATES))
def test_what_is_not_an_update_in_place_is_refused(what, no_reader):
    src, spec, why = WRONG_UPDATES[what]
    pv = ptx_admit.verify_cuda(spec, src)
    assert not pv.ok and pv.plan is None and pv.claims == ()
    assert why in pv.reason, pv.reason


def test_an_index_or_differently_shaped_input_is_not_updated(no_reader):
    spec = core.Program([core.Input("h", (64,), kind="index", bound=4), core.Input("x", (64,))],
                        [core.Def("h_new", ("i",), (64,), core.Read("x", (i,)))], ["h_new"])
    src = ("// lemma: update h_new h\n// lemma: launch f grid 1 block 64\n"
           "__global__ void f(float* h, const float* x) { int i = threadIdx.x; h[i] = x[i]; }\n")
    assert "h is not a real input" in ptx_admit.verify_cuda(spec, src).reason
    spec = core.Program([core.Input("h", (32,)), core.Input("x", (64,))],
                        [core.Def("h_new", ("i",), (64,), core.Read("x", (i,)))], ["h_new"])
    assert "h has shape (32,), h_new (64,)" in ptx_admit.verify_cuda(spec, src).reason


@needs_gpu
def test_the_gpu_updates_the_input_in_place(no_reader):
    pv = ptx_admit.verify_cuda(UPDATE_SPEC, UPDATE)
    run = gpu.GpuProgram(UPDATE, UPDATE_SPEC, **ptx_admit.gpu_arguments(pv))
    inputs = _inputs(UPDATE_SPEC)
    want = core.run(UPDATE_SPEC, {n: a.astype(np.float64) for n, a in inputs.items()})
    got = run(inputs)
    for out in UPDATE_SPEC.outputs:
        np.testing.assert_allclose(got[out], want[out], rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(inputs["h"], _inputs(UPDATE_SPEC)["h"])     # the caller's array is untouched
    # resident: the state stays on the device, updated where the previous call left it
    first = run.resident(inputs)
    state = first["h_new"]
    second = run.resident({"h": state, "x": inputs["x"]})
    assert state.consumed
    with pytest.raises(gpu.Consumed):
        state.download((64,), np.float32)
    again = core.run(UPDATE_SPEC, {"h": want["h_new"], "x": inputs["x"].astype(np.float64)})
    for out in UPDATE_SPEC.outputs:
        np.testing.assert_allclose(second[out].download((64,), np.float32), again[out], rtol=2e-6, atol=2e-6)


def _inputs(spec, seed=0):
    rng = np.random.default_rng(seed)
    return {inp.name: (rng.integers(0, inp.bound, inp.shape).astype(np.int32) if inp.kind == "index"
                       else rng.uniform(-1, 1, inp.shape).astype(np.float32)) for inp in spec.inputs}


@needs_gpu
@pytest.mark.parametrize("name", ["elementwise", "matvec", "float4", "embed"])
def test_the_gpu_runs_the_proved_ptx(name, monkeypatch, no_reader):
    import cupy as cp
    src, spec = VALID[name]
    pv = ptx_admit.verify_cuda(spec, src)
    assert pv.ok, pv.reason

    def recompile(*args, **kwargs):
        raise AssertionError("the CUDA was compiled a second time")
    monkeypatch.setattr(cp, "RawModule", recompile)
    run = gpu.GpuProgram(src, spec, **ptx_admit.gpu_arguments(pv))
    assert run.ptx_sha256 == pv.ptx_sha256 and run.ptx_loader
    inputs = _inputs(spec)
    got = run(inputs)
    want = core.run(spec, {n: a.astype(np.float64) if a.dtype.kind == "f" else a for n, a in inputs.items()})
    for out in spec.outputs:
        np.testing.assert_allclose(got[out].reshape(want[out].shape), want[out], rtol=2e-5, atol=2e-6)
    # `resident` launches through raw parameter blocks built from the PTX module's functions
    assert run.direct is not None
    kept = run.resident(inputs)
    for out in spec.outputs:
        np.testing.assert_allclose(kept[out].download(want[out].shape, np.float32), want[out], rtol=2e-5, atol=2e-6)


@needs_gpu
def test_compile_admits_and_runs_exact_ptx_end_to_end(monkeypatch, no_reader):
    """lm.compile with a cached candidate: admitted through its PTX and run from it on the GPU."""
    def square(x):
        return x * x

    x = lm.tensor([2.0, -3.0, 0.5])
    first = lm.compile(square, model="test/model", effort="high")
    first(x)
    directory = Path(first.last.dir)
    (directory / "candidate.cu").write_text(square_cu(3))
    loaded = []
    load = gpu.load_ptx
    monkeypatch.setattr(gpu, "load_ptx", lambda cp, text: loaded.append(text) or load(cp, text))
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    compiled = lm.compile(square, model="test/model", effort="high")
    np.testing.assert_allclose(compiled(x).numpy(), [4, 9, 0.25], rtol=1e-6)
    assert compiled.status == "verified", compiled.last.detail
    assert "PTX-proven" in compiled.last.detail
    ptx = (directory / "candidate.ptx").read_text()
    manifest = json.loads((directory / "ptx_manifest.json").read_text())
    assert loaded == [ptx] and manifest["ptx_sha256"] == hashlib.sha256(ptx.encode()).hexdigest()
    assert "ptx: proved" in (directory / "report.txt").read_text()


@needs_gpu
def test_compile_refuses_a_wrong_candidate_without_the_reader(monkeypatch, no_reader):
    def square(x):
        return x * x

    x = lm.tensor([2.0, -3.0])
    first = lm.compile(square, model="test/model", effort="high")
    first(x)
    directory = Path(first.last.dir)
    (directory / "candidate.cu").write_text(square_cu(2).replace("x[i] * x[i]", "x[i] + x[i]"))
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    with pytest.raises(verify.Rejected, match="candidate not proven: PTX"):
        lm.compile(square, model="test/model", effort="high")(x)
    assert not (directory / "candidate.ptx").exists()


def test_the_agent_check_proves_the_ptx(no_reader):
    inputs = _inputs(SCALE_SPEC)
    expected = core.run(SCALE_SPEC, inputs)
    assert agent_workspace.check_source(SCALE_SPEC, (inputs, expected), SCALE).startswith("PASS. PTX proved")
    with pytest.raises(ValueError, match="candidate not proven: PTX"):
        agent_workspace.check_source(SCALE_SPEC, (inputs, expected), WRONG["wrong constant"][0])


def test_only_a_verdict_proved_in_this_process_reaches_the_gpu(monkeypatch, no_reader):
    pv = ptx_admit.verify_cuda(SCALE_SPEC, SCALE)
    assert ptx_admit.gpu_arguments(pv)["ptx_sha256"] == pv.ptx_sha256
    forged = ptx_admit.PtxVerdict(**{**pv.__dict__, "ptx": pv.ptx + "\n", "ptx_sha256": ptx_admit.sha256(pv.ptx + "\n")})
    with pytest.raises(ValueError, match="not proved in this process"):
        ptx_admit.gpu_arguments(forged)
    with pytest.raises(ValueError, match="not admitted"):
        ptx_admit.gpu_arguments(ptx_admit.verify_cuda(SCALE_SPEC, WRONG["wrong constant"][0]))
    monkeypatch.setattr(ptx_admit, "_PROVED", {})
    with pytest.raises(ValueError, match="not proved in this process"):
        ptx_admit.gpu_arguments(pv)


def test_the_prover_patch_is_scoped_to_the_ptx_gate(monkeypatch, no_reader):
    """The prototype's untrusted proof-search tweak is in place only while PTX is proved:
    default-mode proofs in the same process keep the stock search."""
    import sys
    from lemma import autoprove
    stock = autoprove._Prover.peel
    seen = []
    real = ptx_admit._verify
    monkeypatch.setattr(ptx_admit, "_verify", lambda *a: seen.append(autoprove._Prover.peel) or real(*a))
    assert ptx_admit.verify_cuda(MATVEC_SPEC, MATVEC).ok
    assert seen == [sys.modules["lemma.ptx.prover_patch"].peel_all]
    assert autoprove._Prover.peel is stock is sys.modules["lemma.ptx.prover_patch"]._peel


# -- verdicts recorded by an earlier process (`ptx_admit.save` / `ptx_admit._load`) ----------

@pytest.fixture
def bend_runs(monkeypatch):
    """How many times the launches were proved (Bend run), not taken from a record."""
    _, _, vc, *_ = ptx_admit._prototype()
    calls = []
    real = vc.verify_launches
    monkeypatch.setattr(vc, "verify_launches", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    return calls


def _new_process(monkeypatch):
    """What a new process knows: nothing proved in memory."""
    monkeypatch.setattr(ptx_admit, "_PROVED", {})


def _manifest(d):
    return json.loads((Path(d) / "ptx_manifest.json").read_text())


def _write_manifest(d, m, sign=False, secret=None):
    if sign:
        m["hmac"] = ptx_admit._sign(m, secret or ptx_admit._secret())
    (Path(d) / "ptx_manifest.json").write_text(json.dumps(m))


def test_a_recorded_verdict_replaces_only_bends_run(monkeypatch, tmp_path, bend_runs, no_reader):
    first, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert first.ok and len(bend_runs) == 1
    manifest = _manifest(tmp_path)
    assert manifest["format"] == ptx_admit.CACHE_FORMAT and set(manifest) == ptx_admit.MANIFEST_FIELDS
    assert manifest["bend_sha256"] == ptx_admit.bend_sha256() != ""
    assert manifest["verifier_sha256"] == ptx_admit.verifier_sha256() and manifest["prover_overlay"] is None
    assert manifest["claims_sha256"] and manifest["claim_sha256"] == ptx_admit.sha256(first.claim)
    assert isinstance(manifest["hmac"], str) and len(manifest["hmac"]) == 64

    _new_process(monkeypatch)
    compiled = []
    rp = ptx_admit._prototype()[0]
    compile_ptx = rp.compile_ptx
    monkeypatch.setattr(rp, "compile_ptx", lambda *a: compiled.append(1) or compile_ptx(*a))
    second, lines = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert second.ok and len(bend_runs) == 1, second.detail
    assert compiled == [1]                       # NVRTC ran: the PTX taken is the PTX emitted now
    pv = second.ptx
    assert pv.cached and pv.cached_from == "disk" and "Bend not re-run" in lines[0]
    assert pv.ptx == first.ptx.ptx and pv.claims == first.ptx.claims and pv.claim == first.claim
    assert pv.int_checks == [tuple(c) for c in first.ptx.int_checks]
    assert pv.plan == first.ptx.plan and pv.symbols == first.ptx.symbols
    # admitted in this process now: the GPU may load it
    assert ptx_admit.gpu_arguments(pv)["ptx_sha256"] == pv.ptx_sha256
    # and the next call is a hit in memory
    third, lines = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert third.ok and third.ptx.cached_from == "process" and len(bend_runs) == 1


def test_a_new_process_takes_the_record_and_refuses_a_tampered_one(tmp_path, no_reader):
    """Two real processes: the record proves nothing by itself, Bend is replaced only where
    the record checks; tampered, the child must prove again (here it cannot: refused)."""
    import pickle
    import subprocess
    import sys
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok
    spec_file = tmp_path.parent / f"{tmp_path.name}.spec.pkl"
    spec_file.write_bytes(pickle.dumps(SCALE_SPEC))
    root = Path(__file__).resolve().parents[1]
    script = f"""
import pickle, sys
sys.path.insert(0, {str(root)!r})
from lemma import ptx_admit, verify
ptx_admit.verifier_sha256 = lambda: {ptx_admit.verifier_sha256()!r}   # as the parent pinned it
vc = ptx_admit._prototype()[2]
def bend(*a, **k):
    raise AssertionError("Bend ran in the child")
vc.verify_launches = bend
spec = pickle.loads(open({str(spec_file)!r}, "rb").read())
lines = []
v = verify.prove_text(spec, {str(tmp_path)!r}, {SCALE!r}, lines)
print("OK" if v.ok else "REFUSED", v.ptx.cached_from or "-", v.detail.replace(chr(10), " "))
if v.ok:
    print(ptx_admit.gpu_arguments(v.ptx)["ptx_sha256"])
"""
    def child():
        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600,
                             env={**os.environ, "PYTHONPATH": str(root)})
        assert out.returncode == 0, out.stderr
        return out.stdout.split("\n")
    first = child()
    assert first[0].startswith("OK disk"), first
    assert first[1] == hashlib.sha256((tmp_path / "candidate.ptx").read_text().encode()).hexdigest()
    (tmp_path / "CLAIM.bend").write_text((tmp_path / "CLAIM.bend").read_text() + "\n")
    second = child()
    assert second[0].startswith("REFUSED - ") and "Bend ran in the child" in second[0], second


def _append_ptx(d):
    (d / "candidate.ptx").write_text((d / "candidate.ptx").read_text() + "// edited\n")


def _forge_ptx(d):
    """candidate.ptx changed and the manifest's digest of it updated, unsigned."""
    _append_ptx(d)
    m = _manifest(d)
    m["ptx_sha256"] = hashlib.sha256((d / "candidate.ptx").read_text().encode()).hexdigest()
    _write_manifest(d, m)


def _edit(change, sign=True):
    def go(d):
        m = _manifest(d)
        change(m)
        _write_manifest(d, m, sign=sign)
    return go


def _other_key(d):
    m = _manifest(d)
    _write_manifest(d, m, sign=True, secret=os.urandom(32))


def _claim_texts(m):
    m["claim_texts"] = [[t + " " for t in launch] for launch in m["claim_texts"]]


TAMPER = {
    "candidate.ptx edited": _append_ptx,
    "candidate.ptx removed": lambda d: (d / "candidate.ptx").unlink(),
    "candidate.ptx and its digest forged": _forge_ptx,
    "CLAIM.bend edited": lambda d: (d / "CLAIM.bend").write_text("def forged = 1\n"),
    "CLAIM.bend removed": lambda d: (d / "CLAIM.bend").unlink(),
    "manifest not JSON": lambda d: (d / "ptx_manifest.json").write_text("{"),
    "manifest not an object": lambda d: (d / "ptx_manifest.json").write_text("[]"),
    "manifest field edited, unsigned": _edit(lambda m: m.update(claims=m["claims"] + 1), sign=False),
    "hmac zeroed": _edit(lambda m: m.update(hmac="0" * 64), sign=False),
    "hmac removed": _edit(lambda m: m.update(hmac=None), sign=False),
    "signed with another key": _other_key,
    "extra field": _edit(lambda m: m.update(note="trust me")),
    "missing field": _edit(lambda m: m.pop("bend_sha256")),
    "ptx digest": _edit(lambda m: m.update(ptx_sha256="0" * 64)),
    "spec digest": _edit(lambda m: m.update(spec_sha256="0" * 64)),
    "candidate digest": _edit(lambda m: m.update(candidate_sha256="0" * 64)),
    "bend digest": _edit(lambda m: m.update(bend_sha256="0" * 64)),
    "verifier digest": _edit(lambda m: m.update(verifier_sha256="0" * 64)),
    "prover overlay": _edit(lambda m: m.update(prover_overlay="elsewhere")),
    "nvrtc options": _edit(lambda m: m.update(nvrtc_options=m["nvrtc_options"] + ["-DX=1"])),
    "arch": _edit(lambda m: m.update(arch="compute_00")),
    "lemma_strict": _edit(lambda m: m.update(lemma_strict="0")),
    "format": _edit(lambda m: m.update(format="lemma-ptx-cache/0")),
    "symbols": _edit(lambda m: m.update(symbols={"scale": "_Z5otherv"})),
    "launch grid": _edit(lambda m: m["launches"][0].update(grid=2)),
    "buffers": _edit(lambda m: m.update(buffers={"y": 1})),
    "claims count": _edit(lambda m: m.update(claims=m["claims"] + 1)),
    "claim texts without their digest": _edit(_claim_texts),
    "no claims": _edit(lambda m: m.update(claim_texts=[[]], claims=0,
                                          claims_sha256=ptx_admit._json_sha256([[]]))),
    "a failed integer check": _edit(lambda m: m["int_check_list"][0].__setitem__(2, False)),
    "an integer check dropped": _edit(lambda m: m.update(int_check_list=m["int_check_list"][1:])),
}


@pytest.mark.parametrize("name", list(TAMPER))
def test_a_tampered_record_is_proved_again(name, monkeypatch, tmp_path, bend_runs, no_reader):
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok and len(bend_runs) == 1
    TAMPER[name](tmp_path)
    _new_process(monkeypatch)
    v, lines = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert v.ok and len(bend_runs) == 2 and not v.ptx.cached and "Bend not re-run" not in lines[0]
    # proved again, the entry holds a good record once more
    _new_process(monkeypatch)
    again, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert again.ok and again.ptx.cached_from == "disk" and len(bend_runs) == 2


def test_a_record_never_admits_a_wrong_candidate(monkeypatch, tmp_path, bend_runs, no_reader):
    """A good record of one candidate, moved beside another, even re-signed with the key:
    the other candidate is proved (and refused), never taken from it."""
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok
    wrong = WRONG["wrong constant"][0]
    m = _manifest(tmp_path)
    m["candidate_sha256"] = ptx_admit.sha256(wrong)
    _write_manifest(tmp_path, m, sign=True)
    _new_process(monkeypatch)
    v, _ = _prove(SCALE_SPEC, wrong, tmp_path)
    assert not v.ok and len(bend_runs) == 2
    assert not (tmp_path / "ptx_manifest.json").exists() and not (tmp_path / "candidate.ptx").exists()


def _same_scale_spec():
    """SCALE_SPEC written the other way round: the same reals, another spec text."""
    x = core.Read("x", (i,))
    return core.Program([core.Input("x", (200,))], [core.Def("y", ("i",), (200,), core.Add(
        x, core.Mul(x, core.Const(0.5))))], ["y"])


INVALIDATE = {
    "nvrtc options": lambda mp: mp.setenv("LEMMA_PTX_NVRTC_OPTIONS", "-DLEMMA_UNUSED=1"),
    "arch": lambda mp: mp.setenv("LEMMA_PTX_ARCH", "compute_80"),
    "bend binary": lambda mp: mp.setattr(ptx_admit, "bend_sha256", lambda: "f" * 64),
    "verifier sources": lambda mp: mp.setattr(ptx_admit, "verifier_sha256", lambda: "f" * 64),
    "prover overlay": lambda mp: mp.setattr(ptx_admit, "overlay_sha256", lambda: "overlay"),
}


@pytest.mark.parametrize("name", [*INVALIDATE, "spec"])
def test_a_record_of_another_key_is_not_taken(name, monkeypatch, tmp_path, bend_runs, no_reader):
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok and len(bend_runs) == 1
    before = _manifest(tmp_path)
    _new_process(monkeypatch)
    spec = SCALE_SPEC
    if name == "spec":
        spec = _same_scale_spec()
        assert spec.text() != SCALE_SPEC.text()
    else:
        INVALIDATE[name](monkeypatch)
    v, _ = _prove(spec, SCALE, tmp_path)
    assert v.ok and not v.ptx.cached and len(bend_runs) == 2
    after = _manifest(tmp_path)
    changed = {k for k in ptx_admit.MANIFEST_FIELDS if before[k] != after[k]} - {"hmac"}
    assert changed, "the new record must be under the new key"


def test_no_cache_key_means_no_reuse(monkeypatch, tmp_path, bend_runs, no_reader):
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok
    secret = ptx_admit._secret
    monkeypatch.setattr(ptx_admit, "_secret", lambda: None)
    _new_process(monkeypatch)
    v, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert v.ok and not v.ptx.cached and len(bend_runs) == 2
    assert _manifest(tmp_path)["hmac"] is None
    # the key is back, but an unsigned record is still no record
    monkeypatch.setattr(ptx_admit, "_secret", secret)
    _new_process(monkeypatch)
    v, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert v.ok and not v.ptx.cached and len(bend_runs) == 3


def test_the_cache_key_file_is_private(monkeypatch, tmp_path):
    key = tmp_path / "keys" / "ptx_cache.key"
    monkeypatch.setenv(ptx_admit.KEY_ENV, str(key))
    secret = ptx_admit._secret()
    assert secret is not None and len(secret) == 32 and ptx_admit._secret() == secret
    assert (key.stat().st_mode & 0o777) == 0o600
    key.write_bytes(b"short")
    assert ptx_admit._secret() is None


def test_default_mode_reads_no_record(monkeypatch, tmp_path):
    """A PTX record in the cache entry changes nothing without LEMMA_PTX_VERIFY=1: the CUDA
    reader proves the text as before, and the record is neither read nor removed."""
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok
    record = {n: (tmp_path / n).read_text() for n in ("candidate.ptx", "ptx_manifest.json")}
    monkeypatch.setenv("LEMMA_PTX_VERIFY", "0")
    for name in ("_load", "verify_cuda", "save", "forget"):
        monkeypatch.setattr(ptx_admit, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))
    v, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
    assert v.ok and v.ptx is None, v.detail
    assert record == {n: (tmp_path / n).read_text() for n in record}


def test_the_ptx_instructions_are_opt_in(monkeypatch):
    """The LLM is told how the PTX gate reads constants only under LEMMA_PTX_VERIFY=1; the
    default instructions are unchanged."""
    from lemma import clang, llm
    monkeypatch.setenv("LEMMA_PTX_VERIFY", "1")
    ptx = llm._instructions()
    assert ptx.endswith(llm.PTX) and "total / 896.0f" in ptx
    for value in ("0", None):
        if value is None:
            monkeypatch.delenv("LEMMA_PTX_VERIFY")
        else:
            monkeypatch.setenv("LEMMA_PTX_VERIFY", value)
        default = llm._instructions()
        assert llm.PTX not in default
        assert default == llm._reader_instructions(clang_reader=clang.available())


def test_a_key_that_changed_during_the_proof_signs_no_record(monkeypatch, tmp_path, bend_runs, no_reader):
    """The record carries the key the verdict was proved under. If the verifier's sources
    changed between the proof and its record, the record is left unsigned: no later
    process takes it, under either key."""
    stamps = iter(["a" * 64] + ["b" * 64] * 100)
    monkeypatch.setattr(ptx_admit, "verifier_sha256", lambda: next(stamps))
    assert _prove(SCALE_SPEC, SCALE, tmp_path)[0].ok and len(bend_runs) == 1
    m = _manifest(tmp_path)
    assert m["verifier_sha256"] == "a" * 64 and m["hmac"] is None
    for stamp in ("a" * 64, "b" * 64):
        monkeypatch.setattr(ptx_admit, "verifier_sha256", lambda stamp=stamp: stamp)
        _new_process(monkeypatch)
        v, _ = _prove(SCALE_SPEC, SCALE, tmp_path)
        assert v.ok and not v.ptx.cached
    assert len(bend_runs) == 3


def test_the_verifier_digest_follows_its_sources(tmp_path):
    root = tmp_path / "pkg"
    (root / "bend").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n")
    (root / "bend" / "L.bend").write_text("def f = 1\n")
    (root / "test_a.py").write_text("ignored\n")
    roots = [(root, ("*.py", "bend/*.bend"))]
    first = ptx_admit._sources_sha256(roots)
    (root / "test_a.py").write_text("still ignored\n")
    assert ptx_admit._sources_sha256(roots) == first
    for path, text in ((root / "a.py", "x = 2\n"), (root / "bend" / "L.bend", "def f = 2\n")):
        old = path.read_text()
        path.write_text(text)
        assert ptx_admit._sources_sha256(roots) != first
        path.write_text(old)
    (root / "b.py").write_text("")
    assert ptx_admit._sources_sha256(roots) != first
