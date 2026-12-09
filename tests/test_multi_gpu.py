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


def source(c: Config, rows: int, tp: int, dp: int = 1, wrong: str | None = None, *, rank_rows: bool = False) -> str:
    """The MLP half over `rows` rows on tp ranks (and dp ranks that split the rows), one
    thread per element. `wrong` names a mistake to make. With `rank_rows`, w_gate is whole on
    every rank and gate_up reads the rows of its rank, r * HL + j, by the rank parameter r."""
    W, H = c.width, c.hidden
    HL, R = H // tp, rows // dp                          # one rank's hidden features and rows
    B = 256 if R * W % 256 == 0 and R * HL % 256 == 0 else 1
    ranks = f"dp {dp} tp {tp}" if dp > 1 else f"tp {tp}"
    rows_split = "// lemma: split x 0 dp\n// lemma: split ret 0 dp\n" if dp > 1 else ""
    rank_rows = rank_rows or wrong == "neighbour's rows of w_gate"
    gate_split = "" if rank_rows else "// lemma: split w_gate 0 tp\n"
    if wrong == "neighbour's rows of w_gate":
        gate_row = f"((r + 1) % 2 * {HL} + j)"
    else:
        gate_row = f"(r * {HL} + j)" if rank_rows else "j"
    rank_line = "// lemma: rank r tp\n" if rank_rows else ""
    rank_param = ", int r" if rank_rows else ""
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


def numpy_parts(c: Config, w: dict, x: np.ndarray, tp: int) -> list:
    """Each rank's partial sum of the down projection, on tp ranks."""
    z = x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(c.rms_norm_eps)) * w["ln2"]
    HL = c.hidden // tp
    parts = []
    for v in range(tp):
        mine = slice(v * HL, (v + 1) * HL)
        g = z @ w["w_gate"][mine].T
        parts.append((g / (1 + np.exp(-g)) * (z @ w["w_up"][mine].T)) @ w["w_down"][:, mine].T)
    return parts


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


def block_of(whole: np.ndarray, name: str, plan, r: tuple) -> np.ndarray:
    """What rank r holds of an output whose value is `whole`: all of it, or its block along
    the split axis."""
    if name not in plan.splits:
        return whole
    names, counts = [a for a, _ in plan.ranks], [n for _, n in plan.ranks]
    axis, mesh = plan.splits[name]
    k = names.index(mesh)
    b = whole.shape[axis] // counts[k]
    return np.take(whole, range(r[k] * b, (r[k] + 1) * b), axis=axis)


def every_rank(held: dict, name: str, plan, want):
    """Every rank's copy of an output is what `want` (the whole output, or a function of the
    rank that gives it) says: all of it where the output is not split, its block along the
    split axis where it is, so each dp block on every tp rank."""
    assert sorted(held) == list(np.ndindex(*(n for _, n in plan.ranks)))
    for r, v in held.items():
        mine = block_of(want(r) if callable(want) else want, name, plan, r)
        np.testing.assert_allclose(v.reshape(mine.shape), mine, rtol=1e-4, atol=1e-5, err_msg=f"{name} on rank {r}")


def on_devices(got: dict, name: str, plan):
    """`<name>__on_devices` as a function of the rank: the output as the rank holds it. Its
    leading indices are the rank's coordinates along the mesh axes the output is not split on."""
    on = got[name + devices.ON_DEVICES]
    names = [a for a, _ in plan.ranks]
    whole = [k for k, a in enumerate(names) if name not in plan.splits or plan.splits[name][1] != a]
    assert on.ndim == len(whole) + got[name].ndim
    return lambda r: on[tuple(r[k] for k in whole)]


def weights(c: Config, rows: int, seed: int = 3):
    w = llama.random_weights(c, seed)
    w = {k: w[k] for k in ("ln2", "w_gate", "w_up", "w_down")}
    w["x"] = np.random.default_rng(seed + 1).standard_normal((rows, c.width), dtype=np.float32)
    return w


def the_reading_is_the_layer(src: str, rows: int = 4):
    """Read `src` at TOY's size. What the reading computes is the layer (NumPy), every rank's
    copy too where it has one per rank (`ret__on_devices`), and so is what the CUDA leaves on
    every rank. Returns the reading's values and, with a GPU, what every rank holds."""
    cand, plan = kernels.lift(src, spec(TOY, rows))
    inputs = weights(TOY, rows)
    want = numpy_mlp(TOY, inputs, inputs["x"])
    got = core.run(cand, inputs)
    np.testing.assert_allclose(got["ret"], want, rtol=1e-4, atol=1e-5)
    copies = "ret" + devices.ON_DEVICES in got
    if copies:
        for r in np.ndindex(*(n for _, n in plan.ranks)):
            np.testing.assert_allclose(on_devices(got, "ret", plan)(r), want, rtol=1e-4, atol=1e-5)
    from lemma import gpu
    if not gpu.available():
        return got, None
    held = run_ranks(src, plan, inputs)
    every_rank(held["ret"], "ret", plan, want)
    if copies:          # every rank's copy, as the claim reads it, is what that rank holds
        every_rank(held["ret"], "ret", plan, on_devices(got, "ret", plan))
    return got, held


# -- the reading ------------------------------------------------------------------------------

RIGHT = [(1, 1), (2, 1), (4, 1), (2, 2)]           # (tp, dp)
WRONG = ["no all-reduce", "all-reduce after the residual", "partial times the rank count",
         "all-reduce over dp", "neighbour's rows of w_gate"]


@pytest.mark.parametrize("tp,dp", RIGHT)
def test_the_reading_is_what_the_ranks_compute(tp, dp):
    the_reading_is_the_layer(source(TOY, 4, tp, dp))


@pytest.mark.parametrize("tp,dp", RIGHT)
def test_rows_picked_by_the_rank(tp, dp):
    """The control for "neighbour's rows of w_gate": w_gate whole on every rank, and gate_up
    reads rows r * HL + j of it, r the rank's coordinate along tp: the rank's own block."""
    src = source(TOY, 4, tp, dp, rank_rows=True)
    assert "split w_gate" not in src and f"w_gate[(r * {TOY.hidden // tp} + j)" in src
    _, plan = kernels.lift(src, spec(TOY, 4))
    assert "w_gate" not in plan.splits and ("rank", "tp") in plan.launches[1].args
    the_reading_is_the_layer(src)


UNROLLED = {"one pointer per rank": "// lemma: peer p0 part tp=0\n// lemma: peer p1 part tp=1",
            "pointers to the next ranks": "// lemma: peer p0 part tp=tp\n// lemma: peer p1 part tp=(tp+1)%2"}


def unrolled(src: str, form: str) -> str:
    """The all-reduce on 2 ranks with one peer pointer per rank, `x[p] + (p0[p] + p1[p])`, in
    place of the loop over a table."""
    out = src.replace("// lemma: peers parts part tp", UNROLLED[form]).replace(
        "const float* const* parts", "const float* p0, const float* p1").replace(
        "float s = 0.0f;\n    for (int v = 0; v < 2; v++) s += parts[v][p];\n    ret[p] = x[p] + s;",
        "ret[p] = x[p] + (p0[p] + p1[p]);")
    assert "parts" not in out
    return out


@pytest.mark.parametrize("form", list(UNROLLED))
def test_an_unrolled_all_reduce_is_read_as_what_the_ranks_compute(form):
    """Pointers to the next ranks name the ranks by tp, so the sum reads as depending on the
    rank: every rank's copy is one more output, ret__on_devices, and it is what each rank holds."""
    got, _ = the_reading_is_the_layer(unrolled(source(TOY, 4, 2), form))
    assert ("ret" + devices.ON_DEVICES in got) == (form == "pointers to the next ranks")


def shared_norm(src: str, c: Config, rows: int) -> str:
    """The norm with a block of `width` lanes for each of the rank's `rows` rows: half the lanes
    each add two squares into shared memory, a barrier, then every lane adds those sums."""
    W, half = c.width, c.width // 2
    start, end = src.index("// lemma: launch rms"), src.index("// lemma: launch gate_up")
    return src[:start] + f"""// lemma: shape sq {rows} {half}
// lemma: launch rms grid {rows} block {W}
__global__ void rms(float* z, const float* x, const float* ln2) {{
    __shared__ float sq[{half}];
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < {half}) {{
        float s = 0.0f;
        for (int k = 0; k < 2; k++) s += x[t * {W} + i * 2 + k] * x[t * {W} + i * 2 + k];
        sq[i] = s;
    }}
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < {half}; c++) total += sq[c];
    z[t * {W} + i] = x[t * {W} + i] / sqrtf(total * (1.0f / {W}.0f) + 1e-5f) * ln2[i];
}}

""" + src[end:]


@pytest.mark.parametrize("tp,dp", [(2, 1), (2, 2)])
def test_shared_memory_and_a_barrier_on_ranks(tp, dp):
    """Shared memory is the rank's own too: on a 2 x 2 mesh, where the rows are the rank's
    block of x, it has the dp coordinate as its leading axis."""
    src = shared_norm(source(TOY, 4, tp, dp), TOY, 4 // dp)
    cand, _ = kernels.lift(src, spec(TOY, 4))
    assert {d.name: d.shape for d in cand.defs}["sq"] == ((dp,) if dp > 1 else ()) + (4 // dp, TOY.width // 2)
    the_reading_is_the_layer(src)


def copied(src: str, c: Config, rows: int, layout: str) -> str:
    """The all-reduce on 2 ranks in two launches: `fetch` copies the neighbour's partial into
    private memory `other`, which has no shape line (as it is, or transposed), and `reduce`
    adds the rank's own partial and the copy."""
    W, n = c.width, rows * c.width
    at = f"(p % {W}) * {rows} + p / {W}" if layout == "transposed" else "p"
    out = src.replace("// lemma: peers parts part tp", "// lemma: peer nb part tp=(tp+1)%2")
    out = out[:out.index("// The all-reduce")] + f"""// lemma: launch fetch grid {n} block 1
__global__ void fetch(float* other, const float* nb) {{
    int p = blockIdx.x;
    other[{at}] = nb[p];
}}

// lemma: launch reduce grid {n} block 1
__global__ void reduce(float* ret, const float* x, const float* part, const float* other) {{
    int p = blockIdx.x;
    ret[p] = x[p] + (part[p] + other[{at}]);
}}
"""
    assert "parts" not in out
    return out


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("layout", ["as it is", "transposed"])
def test_a_peer_read_copied_into_private_memory(layout, dp):
    """Another rank's memory stored into the rank's own: the reader reads it as what the GPU
    computes, or refuses it. Anything else (a crash, another reading) is a bug of the reader."""
    src = copied(source(TOY, 4, 2, dp), TOY, 4 // dp, layout)
    try:
        kernels.lift(src, spec(TOY, 4))
    except clang.Reject:
        return
    got, _ = the_reading_is_the_layer(src)
    assert "ret" + devices.ON_DEVICES in got       # the rank's own partial and its neighbour's


# The all-reduce replaced by a launch that adds one rank's partial to each element, through a
# table entry taken before the reader reads the thread's position as other variables. A wrong
# program, read as what it computes. (case: launch geometry, body, the rank whose partial
# element [t, n] adds)
TABLE_ENTRIES = {
    "digits of the position": ("grid 32 block 1", """    int p = blockIdx.x;
    const float* q = parts[p % 2];
    int t = p % 4;
    int i = p / 4;
    ret[t * 8 + i] = x[t * 8 + i] + q[t * 8 + i];""", lambda t, n: t % 2),
    "lane and block of the store": ("grid 4 block 8", """    int p = blockIdx.x * 8 + threadIdx.x;
    const float* q = parts[p % 2];
    int i = threadIdx.x * 4 + blockIdx.x;
    ret[i] = x[i] + q[i];""", lambda t, n: n // 4),
    "a return on the lane": ("grid 8 block 8", """    const float* q = parts[threadIdx.x % 2];
    if (threadIdx.x >= 4) return;
    int p = blockIdx.x * 4 + threadIdx.x;
    ret[p] = x[p] + q[p];""", lambda t, n: n % 2),
}


@pytest.mark.parametrize("case", list(TABLE_ENTRIES))
def test_a_table_entry_follows_the_thread_into_new_variables(case):
    """`q = parts[...]` names its rank by the thread's position. The reader then reads the
    position as other variables (its digits, its lane and block, the lanes a return leaves),
    and the entry's rank changes with them: the reading is what NumPy and every rank compute."""
    geometry, body, rank_of = TABLE_ENTRIES[case]
    base = source(TOY, 4, 2)
    src = base[:base.index("// The all-reduce")] + f"""// lemma: launch reduce {geometry}
__global__ void reduce(float* ret, const float* x, const float* part, const float* const* parts) {{
{body}
}}
"""
    cand, plan = kernels.lift(src, spec(TOY, 4))
    inputs = weights(TOY, 4)
    got = core.run(cand, inputs)["ret"]
    parts = numpy_parts(TOY, inputs, inputs["x"], 2)
    want = inputs["x"] + np.array([[parts[rank_of(t, n)][t, n] for n in range(8)] for t in range(4)])
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    from lemma import gpu
    if gpu.available():
        every_rank(run_ranks(src, plan, inputs)["ret"], "ret", plan, got)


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

def check(src: str, rows: int, c: Config = LLAMA):
    s = spec(c, rows)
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
@pytest.mark.parametrize("tp,dp", RIGHT)
def test_rows_picked_by_the_rank_proved_at_llama_size(strict, tp, dp):
    result = check(source(LLAMA, 4, tp, dp, rank_rows=True), 4)
    assert result.ok and result.claim is not None, result.reason


@needs_bend
@pytest.mark.parametrize("wrong", WRONG)
def test_refused_at_llama_size(strict, wrong):
    """Refused by Bend, not by a timeout or by a form the prover does not support."""
    dp = 2 if wrong == "all-reduce over dp" else 1
    result = check(source(LLAMA, 4, 2, dp, wrong), 4)
    assert not result.ok and result.reason.startswith("bend rejected the proof"), result.reason


@needs_bend
@pytest.mark.parametrize("tp,dp", [(2, 1), (2, 2)])
def test_shared_memory_and_a_barrier_proved_at_toy_size(strict, tp, dp):
    result = check(shared_norm(source(TOY, 4, tp, dp), TOY, 4 // dp), 4, TOY)
    assert result.ok and result.claim is not None, result.reason


@needs_bend
@pytest.mark.parametrize("form", list(UNROLLED))
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a false negative: an all-reduce unrolled over literal ranks is not joined into one sum by "
                          "the prover, where a loop over the ranks is")
def test_unrolled_all_reduce_at_llama_size(strict, form):
    src = unrolled(source(LLAMA, 4, 2), form)
    s = spec(LLAMA, 4)
    cand, _ = kernels.lift(src, s)                  # read: the refusal is the proof's
    assert "part[" in cand.text()
    assert prove.check(devices.widen(s, cand), cand).ok
