"""CUDA on several GPUs, read by kernels.py and proved equal to a one-device Lemma spec
(docs/multi-gpu.md): the second half of a Llama-3-8B layer (RMSNorm, gated MLP, residual)
split over ranks in Megatron's way, with an all-reduce written in CUDA.

Every rank runs the same launches. w_gate and w_up are split by rows (column-parallel),
w_down by columns (row-parallel), so each rank computes a partial sum of the down
projection; the all-reduce reads every rank's partial through a table of peer pointers.

* The reading is checked against NumPy, and, where there is a GPU, against what the CUDA
  computes on virtual ranks: every rank's memory on the one GPU, launches in order.
* At Llama-3-8B's size Bend proves the right ones equal to the spec, on 1, 2 and 4 ranks and
  on a 2 x 2 mesh, and refuses the wrong ones; the reader refuses what it cannot read.
"""
import importlib

import numpy as np
import pytest

import lemma as lm
from lemma import clang, core, devices, kernels, prove
from examples import llama
from examples.llama import Config

from conftest import HAVE_BEND

pytestmark = pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang")
needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
lemma_tensor = importlib.import_module("lemma.tensor")

TOY = Config(width=8, heads=2, kv_heads=1, head_dim=4, hidden=16)
LLAMA = Config()


def spec(c: Config, rows: int):
    """The MLP half traced at its shapes, equations only (at Llama's size evaluating it
    would take gigabytes)."""
    z = lambda *s: lm.tensor(np.zeros(s, np.float32))
    traced = lm.compile(llama.mlp(c), loops=False, model="test/model", effort="high")
    token = lemma_tensor._equations_only.set(True)
    try:
        traced(x=z(rows, c.width), ln2=z(c.width), w_gate=z(c.hidden, c.width), w_up=z(c.hidden, c.width),
               w_down=z(c.width, c.hidden))
    finally:
        lemma_tensor._equations_only.reset(token)
    return traced.last.ir


def source(c: Config, rows: int, tp: int, dp: int = 1, wrong: str | None = None) -> str:
    """The MLP half over `rows` rows on tp ranks (and dp ranks that split the rows), one
    thread per element. `wrong` names a mistake to make."""
    W, H = c.width, c.hidden
    HL, R = H // tp, rows // dp                          # one rank's hidden features and rows
    B = 256 if R * W % 256 == 0 and R * HL % 256 == 0 else 1
    ranks = f"dp {dp} tp {tp}" if dp > 1 else f"tp {tp}"
    rows_split = "// lemma: split x 0 dp\n// lemma: split ret 0 dp\n" if dp > 1 else ""
    gate_split = "" if wrong == "neighbour's rows of w_gate" else "// lemma: split w_gate 0 tp\n"
    gate_row = "((r + 1) % 2 * " + str(HL) + " + j)" if wrong == "neighbour's rows of w_gate" else "j"
    rank_line = "// lemma: rank r tp\n" if wrong == "neighbour's rows of w_gate" else ""
    rank_param = ", int r" if wrong == "neighbour's rows of w_gate" else ""
    axis = "dp" if wrong == "all-reduce over dp" else "tp"
    count = dp if wrong == "all-reduce over dp" else tp
    k_down = "k + 1" if wrong == "read past the rank's block" else "k"
    residual = "x[p] + " if wrong == "all-reduce after the residual" else ""
    if wrong == "no all-reduce":
        finish = "ret[p] = x[p] + part[p];"
    elif wrong == "partial times the rank count":
        finish = f"ret[p] = x[p] + {float(tp)}f * part[p];"
    elif wrong == "all-reduce after the residual":
        finish = f"float s = 0.0f;\n    for (int v = 0; v < {count}; v++) s += parts[v][p];\n    ret[p] = s;"
    else:
        finish = f"float s = 0.0f;\n    for (int v = 0; v < {count}; v++) s += parts[v][p];\n    ret[p] = x[p] + s;"
    return f"""// lemma: ranks {ranks}
{rows_split}{gate_split}// lemma: split w_up 0 tp
// lemma: split w_down 1 tp
// lemma: peers parts part {axis}
{rank_line}
// lemma: launch rms grid {R * W // B} block {B}
__global__ void rms(float* z, const float* x, const float* ln2) {{
    int p = blockIdx.x * {B} + threadIdx.x;
    int t = p / {W};
    int i = p % {W};
    float s = 0.0f;
    for (int k = 0; k < {W}; k++) s += x[t * {W} + k] * x[t * {W} + k];
    z[p] = x[p] / sqrtf(s * (1.0f / {W}.0f) + 1e-5f) * ln2[i];
}}

// lemma: launch gate_up grid {R * HL // B} block {B}
__global__ void gate_up(float* h, const float* z, const float* w_gate, const float* w_up{rank_param}) {{
    int p = blockIdx.x * {B} + threadIdx.x;
    int t = p / {HL};
    int j = p % {HL};
    float g = 0.0f;
    float u = 0.0f;
    for (int k = 0; k < {W}; k++) {{
        g += z[t * {W} + k] * w_gate[{gate_row} * {W} + k];
        u += z[t * {W} + k] * w_up[j * {W} + k];
    }}
    h[p] = g / (1.0f + expf(-g)) * u;
}}

// The share of this rank in the down projection: its hidden features, its columns of w_down.
// lemma: launch down grid {R * W // B} block {B}
__global__ void down(float* part, const float* h, const float* w_down, const float* x) {{
    int p = blockIdx.x * {B} + threadIdx.x;
    int t = p / {W};
    int n = p % {W};
    float s = 0.0f;
    for (int k = 0; k < {HL}; k++) s += h[t * {HL} + k] * w_down[n * {HL} + {k_down}];
    part[p] = {residual}s;
}}

// The all-reduce: every rank adds the partials of all ranks, read where they are.
// lemma: launch reduce grid {R * W // B} block {B}
__global__ void reduce(float* ret, const float* x, const float* part, const float* const* parts) {{
    int p = blockIdx.x * {B} + threadIdx.x;
    {finish}
}}
"""


def numpy_mlp(c: Config, w: dict, x: np.ndarray) -> np.ndarray:
    z = x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(c.rms_norm_eps)) * w["ln2"]
    g = z @ w["w_gate"].T
    return x + (g / (1 + np.exp(-g)) * (z @ w["w_up"].T)) @ w["w_down"].T


def run_ranks(src: str, plan: kernels.Plan, inputs: dict) -> dict:
    """Run the plan on virtual ranks: every rank's memory on the one GPU, each launch on every
    rank before the next one starts, peer pointers to the other ranks' memory. Returns each
    output put together from the ranks' blocks (split) or, held whole, every rank's copy
    stacked along new leading axes."""
    import cupy as cp
    names, counts = [a for a, _ in plan.ranks], [n for _, n in plan.ranks]
    kernel_names = tuple(dict.fromkeys(launch.kernel for launch in plan.launches))
    module = cp.RawModule(code=src, options=("--std=c++14",), name_expressions=kernel_names)
    ranks = list(np.ndindex(*counts))
    mem = {r: {} for r in ranks}
    for name, a in inputs.items():
        for r in ranks:
            if name in plan.splits:
                axis, mesh = plan.splits[name]
                k = names.index(mesh)
                b = a.shape[axis] // counts[k]
                a_r = np.take(a, range(r[k] * b, (r[k] + 1) * b), axis=axis)
            else:
                a_r = a
            mem[r][name] = cp.asarray(np.ascontiguousarray(a_r))
    for name, n in plan.buffers.items():
        for r in ranks:
            mem[r][name] = cp.zeros(n, cp.float32)
    for launch in plan.launches:
        fn = module.get_function(launch.kernel)
        for r in ranks:
            args = []
            for a in launch.args:
                if isinstance(a, tuple) and a[0] == "rank":
                    args.append(np.int32(r[names.index(a[1])]))
                elif isinstance(a, tuple) and a[0] == "peer":
                    buffer, at = plan.peers[a[2]]
                    if isinstance(at, int):                 # a table along mesh axis `at`
                        table = [mem[r[:at] + (v,) + r[at + 1:]][buffer].data.ptr for v in range(counts[at])]
                        args.append(cp.asarray(np.array(table, np.uint64)))
                    else:
                        values = {f"u{k}": r[k] for k in range(len(r))}
                        args.append(mem[tuple(kernels.evaluate(e, values) for e in at)][buffer])
                elif isinstance(a, int):
                    args.append(np.int32(a))
                else:
                    args.append(mem[r][a])
            fn((launch.grid,), (launch.block,), tuple(args))
        cp.cuda.Device().synchronize()
    out = {}
    for name in plan.buffers:
        if name not in inputs:
            out[name] = {r: cp.asnumpy(mem[r][name]) for r in ranks}
    return out


def assembled(held: dict, name: str, plan, shape) -> np.ndarray:
    """The output the ranks hold: put together from blocks, or rank 0's copy."""
    names, counts = [a for a, _ in plan.ranks], [n for _, n in plan.ranks]
    if name not in plan.splits:
        return held[(0,) * len(counts)].reshape(shape)
    axis, mesh = plan.splits[name]
    k = names.index(mesh)
    local = shape[:axis] + (shape[axis] // counts[k],) + shape[axis + 1:]
    blocks = [held[tuple(v if j == k else 0 for j in range(len(counts)))].reshape(local) for v in range(counts[k])]
    return np.concatenate(blocks, axis=axis)


def weights(c: Config, rows: int, seed: int = 3):
    w = llama.random_weights(c, seed)
    w = {k: w[k] for k in ("ln2", "w_gate", "w_up", "w_down")}
    w["x"] = np.random.default_rng(seed + 1).standard_normal((rows, c.width), dtype=np.float32)
    return w


# -- the reading ------------------------------------------------------------------------------

RIGHT = [(1, 1), (2, 1), (4, 1), (2, 2)]           # (tp, dp)
WRONG = ["no all-reduce", "all-reduce after the residual", "partial times the rank count",
         "all-reduce over dp", "neighbour's rows of w_gate"]


@pytest.mark.parametrize("tp,dp", RIGHT)
def test_the_reading_is_what_the_ranks_compute(tp, dp):
    rows = 4
    s = spec(TOY, rows)
    cand, plan = kernels.lift(source(TOY, rows, tp, dp), s)
    inputs = weights(TOY, rows)
    want = numpy_mlp(TOY, inputs, inputs["x"])
    np.testing.assert_allclose(core.run(cand, inputs)["ret"], want, rtol=1e-4, atol=1e-5)
    from lemma import gpu
    if gpu.available():
        held = run_ranks(source(TOY, rows, tp, dp), plan, inputs)["ret"]
        np.testing.assert_allclose(assembled(held, "ret", plan, want.shape), want, rtol=1e-4, atol=1e-5)


def test_the_reading_over_ranks():
    """Memory a launch writes has the rank's coordinates first where it depends on them; a
    split input is the rank's block of the spec's input; the all-reduce is a sum over ranks."""
    cand, _ = kernels.lift(source(TOY, 2, 2), spec(TOY, 2))
    shapes = {d.name: d.shape for d in cand.defs}
    assert shapes["z"] == (2, 8)                       # the norm: the same on every rank
    assert shapes["h"] == (2, 2, 8) and shapes["part"] == (2, 2, 8)
    text = cand.text()
    assert "w_gate[v0 * 8 + v2" in text and "w_down[v2, v0 * 8 + v3]" in text
    assert "sum[v2:2](part[v2, v0, v1])" in text
    assert cand.outputs == ["ret"]


@pytest.mark.parametrize("wrong", WRONG)
def test_a_wrong_program_is_read_as_what_it_computes(wrong):
    """The wrong programs are read as what the GPU computes, which is not the layer."""
    rows, tp, dp = 4, 2, (2 if wrong == "all-reduce over dp" else 1)
    src = source(TOY, rows, tp, dp, wrong)
    cand, plan = kernels.lift(src, spec(TOY, rows))
    inputs = weights(TOY, rows)
    got = core.run(cand, inputs)
    assert not np.allclose(got["ret"], numpy_mlp(TOY, inputs, inputs["x"]), rtol=1e-3, atol=1e-3)
    from lemma import gpu
    if gpu.available():
        held = run_ranks(src, plan, inputs)["ret"]
        np.testing.assert_allclose(assembled(held, "ret", plan, got["ret"].shape), got["ret"], rtol=1e-4, atol=1e-5)
        if "ret" + devices.ON_DEVICES in got and len(plan.ranks) == 1:   # every rank's copy, as claimed
            every = got["ret" + devices.ON_DEVICES]
            for r, v in held.items():
                np.testing.assert_allclose(v.reshape(every.shape[len(r):]), every[r], rtol=1e-4, atol=1e-5)


# -- refusals of the reader -------------------------------------------------------------------

REFUSED = {
    "read past the rank's block": (lambda s: s, "past the end of a buffer of 64"),
    "a branch on the rank": (lambda s: s.replace("    part[p] = s;", "    if (r == 0) part[p] = s;\n    else part[p] = s;")
                             .replace("const float* x) {", "const float* x, int r) {")
                             .replace("// lemma: peers", "// lemma: rank r\n// lemma: peers"),
                             "a condition on the thread"),
    "memory read on another rank and written by the same launch": (
        lambda s: s.replace("__global__ void reduce(float* ret, const float* x, const float* part,",
                            "__global__ void reduce(float* ret, const float* x, float* part,").replace(
            "    ret[p] = x[p] + s;", "    ret[p] = x[p] + s;\n    part[p] = 0.0f;"),
        "read on another rank"),
    "a table read past its ranks": (lambda s: s.replace("for (int v = 0; v < 2; v++)", "for (int v = 0; v < 3; v++)"),
                                    "past its 2 ranks"),
    "a peer outside the mesh": (lambda s: s.replace("// lemma: peers parts part tp",
                                                    "// lemma: peer other part tp=tp+1"), "outside 0 .. 1"),
    "a split that does not divide": (lambda s: s.replace("// lemma: split w_up 0 tp", "// lemma: split w_up 1 tp")
                                     .replace("// lemma: ranks tp 2", "// lemma: ranks tp 3"), "multiple of 3"),
    "a split without ranks": (lambda s: s.replace("// lemma: ranks tp 2\n", ""), "an axis of the ranks line"),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_the_reader_refuses(case):
    edit, why = REFUSED[case]
    wrong = "read past the rank's block" if case == "read past the rank's block" else None
    src = edit(source(TOY, 2, 2, wrong=wrong))
    assert src != source(TOY, 2, 2) or wrong
    with pytest.raises(clang.Reject, match=why):
        kernels.lift(src, spec(TOY, 2))


def test_a_plan_for_several_ranks_does_not_run_on_one_gpu():
    from lemma import gpu
    cand, plan = kernels.lift(source(TOY, 2, 2), spec(TOY, 2))
    with pytest.raises(NotImplementedError, match="several GPUs"):
        gpu.GpuProgram(source(TOY, 2, 2), cand, plan=plan)


# -- proofs at Llama-3-8B's size --------------------------------------------------------------

def check(src: str, rows: int):
    s = spec(LLAMA, rows)
    cand, _ = kernels.lift(src, s)
    return prove.check(devices.widen(s, cand), cand)


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")


@needs_bend
@pytest.mark.parametrize("tp,dp", RIGHT)
def test_proved_at_llama_size(strict, tp, dp):
    result = check(source(LLAMA, 4, tp, dp), 4)
    assert result.ok and result.claim is not None, result.reason


@needs_bend
@pytest.mark.parametrize("wrong", WRONG)
def test_refused_at_llama_size(strict, wrong):
    dp = 2 if wrong == "all-reduce over dp" else 1
    assert not check(source(LLAMA, 4, 2, dp, wrong), 4).ok


@needs_bend
@pytest.mark.parametrize("form", ["one pointer per rank", "pointers to the next ranks"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="a false negative: an all-reduce unrolled over literal ranks is not joined into "
                                       "one sum by the prover, where a loop over the ranks is")
def test_unrolled_all_reduce_at_llama_size(strict, form):
    src = source(LLAMA, 4, 2)
    if form == "one pointer per rank":
        peers = "// lemma: peer p0 part tp=0\n// lemma: peer p1 part tp=1"
    else:
        peers = "// lemma: peer p0 part tp=tp\n// lemma: peer p1 part tp=(tp+1)%2"
    src = src.replace("// lemma: peers parts part tp", peers).replace(
        "const float* const* parts", "const float* p0, const float* p1").replace(
        "float s = 0.0f;\n    for (int v = 0; v < 2; v++) s += parts[v][p];\n    ret[p] = x[p] + s;",
        "ret[p] = x[p] + (p0[p] + p1[p]);")
    s = spec(LLAMA, 4)
    cand, _ = kernels.lift(src, s)                  # read: the refusal is the proof's
    assert "part[" in cand.text()
    assert prove.check(devices.widen(s, cand), cand).ok
