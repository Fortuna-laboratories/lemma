"""Launch geometry: `grid dim3(x, y, z) block dim3(x, y, z)`, and the refusal of a dimension no launch line states.

A launch line `block 128` is a block of 128 threads in x. A kernel that reads `threadIdx.y` of it would read 0, which is
not the program of an author who launches `dim3(32, 4)` and writes `block 128` for short, so the reader refuses any
`.y` or `.z` (of threadIdx, blockIdx, blockDim and gridDim, in the kernel or in a function it calls) that its
launch line does not write. A thread's place in its block is the linear id x + X * (y + Y * z), a block's in its grid
likewise, and the launcher launches with the dimensions the line wrote. Each kernel is proved as written; each mutant,
one token or one line away, is refused where and why asserted; every text compiles under NVRTC.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, core, gpu, kernels, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"


def spec(shape, body="x * 2.0"):
    return (f"import lemma as lm\n\n\n@lm.compile\ndef f(x):\n    return {body}\n\n\nf(lm.rand({', '.join(map(str, shape))}))\n")


DOUBLE_4x8 = spec((4, 8))
DOUBLE_2x2x4 = spec((2, 2, 4))

# one block of 8 x 4 threads: x is the column, y the row
BLOCK_2D = """// lemma: launch f grid 1 block dim3(8, 4)
__global__ void f(float* ret, const float* x) {
  int c = threadIdx.x;
  int r = threadIdx.y;
  ret[r * 8 + c] = x[r * 8 + c] * 2.0f;
}
"""
# a grid of 2 x 2 blocks of 4 x 2 threads
GRID_2D = """// lemma: launch f grid dim3(2, 2) block dim3(4, 2)
__global__ void f(float* ret, const float* x) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  ret[r * 8 + c] = x[r * 8 + c] * 2.0f;
}
"""
# a block of 4 x 2 x 2 threads, one layer for each z, and the dimensions as an expression
BLOCK_3D = """// lemma: launch f grid 1 block dim3(2*2, 2, 2)
__global__ void f(float* ret, const float* x) {
  int i = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  ret[i] = x[i] * 2.0f;
}
"""
# the linear id of a thread, as CUDA numbers them, over a grid of one dimension: it is the element the thread reads
LINEAR = """// lemma: launch f grid 2 block dim3(8, 2)
__global__ void f(float* ret, const float* x) {
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int i = blockIdx.x * (blockDim.x * blockDim.y) + t;
  int r = blockIdx.x * blockDim.y + threadIdx.y;
  ret[r * 8 + threadIdx.x] = x[i] * 2.0f;
}
"""
# a one-dimensional grid whose blocks are two rows each: blockDim.y is used, blockIdx.y is not
ROWS = """// lemma: launch f grid 2 block dim3(8, 2)
__global__ void f(float* ret, const float* x) {
  int r = blockIdx.x * blockDim.y + threadIdx.y;
  ret[r * 8 + threadIdx.x] = x[r * 8 + threadIdx.x] * 2.0f;
}
"""
# __shared__ memory is one copy for each block, in a grid of two dimensions too: the blocks are numbered x + X * y
SHARED = """// lemma: launch f grid dim3(2, 2) block dim3(2, 2)
__global__ void f(float* ret, const float* x) {
  __shared__ float h[4];
  int t = threadIdx.x + blockDim.x * threadIdx.y;
  int b = blockIdx.x + gridDim.x * blockIdx.y;
  h[t] = x[b * 4 + t] * 2.0f;
  __syncthreads();
  ret[b * 4 + t] = h[t];
}
"""
SPEC_16 = spec((16,))
# a function that is called reads the dimensions too, and a dimension the line writes may be 1
HELPER = """__device__ int row() { return blockIdx.y * blockDim.y + threadIdx.y; }
// lemma: launch f grid dim3(1, 2) block dim3(8, 2, 1)
__global__ void f(float* ret, const float* x) {
  int r = row();
  ret[r * 8 + threadIdx.x + threadIdx.z] = x[r * 8 + threadIdx.x] * 2.0f;
}
"""
# a square block of 4 x 4 over a matrix and a vector that scales its columns: x is the column of a thread, y its row
SCALE_SPEC = ("import lemma as lm\n\n\n@lm.compile\ndef f(x, y):\n    return x * y\n\n\nf(lm.rand(4, 4), lm.rand(4))\n")
SCALE = """// lemma: launch f grid 1 block dim3(4, 4)
__global__ void f(float* ret, const float* x, const float* y) {
  int c = threadIdx.x;
  int r = threadIdx.y;
  ret[r * 4 + c] = x[r * 4 + c] * y[c];
}
"""

KERNELS = {"block2d": (DOUBLE_4x8, BLOCK_2D), "grid2d": (DOUBLE_4x8, GRID_2D), "block3d": (DOUBLE_2x2x4, BLOCK_3D),
           "linear": (DOUBLE_4x8, LINEAR), "rows": (DOUBLE_4x8, ROWS), "helper": (DOUBLE_4x8, HELPER),
           "scale": (SCALE_SPEC, SCALE), "shared": (SPEC_16, SHARED)}

# name -> (kernel, the text, the text in its place, where the verifier stops, what it says)
MUTANTS = {
    # X and Y swapped: a block of 4 x 8 threads is another program than one of 8 x 4
    "the block dimensions are swapped": ("block2d", "dim3(8, 4)", "dim3(4, 8)", "front-end", "past the end of a buffer of 32"),
    "the grid dimensions are swapped": ("grid2d", "grid dim3(2, 2) block dim3(4, 2)", "grid dim3(2, 2) block dim3(2, 4)",
                                        "front-end", "past the end of a buffer of 32"),
    "x is read transposed": ("scale", "x[r * 4 + c] * y[c]", "x[c * 4 + r] * y[c]", "prove", "not proven"),
    "y is indexed by the row": ("scale", "x[r * 4 + c] * y[c]", "x[r * 4 + c] * y[r]", "prove", "not proven"),
    "both indices are the row": ("scale", "int c = threadIdx.x;", "int c = threadIdx.y;", "front-end", "several threads or iterations write the same element"),
    "the columns are the rows' blockDim": ("rows", "blockIdx.x * blockDim.y", "blockIdx.x * blockDim.x", "front-end",
                                           "past the end of a buffer of 32"),
    "the linear id puts y first": ("linear", "threadIdx.x + blockDim.x * threadIdx.y", "threadIdx.y + blockDim.y * threadIdx.x",
                                   "prove", "not proven"),
    "the z layer is the stride of y": ("block3d", "(threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x",
                                       "(threadIdx.z * blockDim.x + threadIdx.y) * blockDim.x + threadIdx.x", "front-end",
                                       "past the end of a buffer of 16"),
    # a dimension that the launch line does not state
    "a neighbour's shared element is read": ("shared", "ret[b * 4 + t] = h[t];", "ret[b * 4 + t] = h[(t + 1) % 4];", "prove",
                                             "not proven"),
    "the block number is its x": ("shared", "int b = blockIdx.x + gridDim.x * blockIdx.y;", "int b = blockIdx.x;",
                                  "front-end", "several threads or iterations write the same element"),
    "a block of 32 reads threadIdx.y": ("block2d", "dim3(8, 4)", "32", "front-end",
                                        "threadIdx.y is used, and the launch line states only the first 1 dimension of its block"),
    "a block of 8 x 4 reads threadIdx.z": ("block2d", "int c = threadIdx.x;", "int c = threadIdx.x + threadIdx.z;",
                                           "front-end", "threadIdx.z is used, and the launch line states only the first "
                                                        "2 dimensions of its block"),
    "a block of 8 x 4 reads blockDim.z": ("block2d", "int c = threadIdx.x;", "int c = threadIdx.x + blockDim.z - 1;",
                                          "front-end", "blockDim.z is used, and the launch line states only"),
    "a grid of 1 reads blockIdx.y": ("block2d", "int c = threadIdx.x;", "int c = threadIdx.x + blockIdx.y;", "front-end",
                                     "blockIdx.y is used, and the launch line states only the first 1 dimension of its grid"),
    "a grid of 1 reads gridDim.y": ("block2d", "int c = threadIdx.x;", "int c = threadIdx.x + gridDim.y - 1;",
                                    "front-end", "gridDim.y is used"),
    "a grid of 2 x 2 reads blockIdx.z": ("grid2d", "int r = blockIdx.y", "int r = blockIdx.z + blockIdx.y", "front-end",
                                         "blockIdx.z is used, and the launch line states only the first 2 dimensions of "
                                         "its grid"),
    "a function reads the y of a bare block": ("helper", "block dim3(8, 2, 1)", "block 16", "front-end",
                                               "blockDim.y is used, and the launch line states only the first 1"),
    "a function reads the y of a bare grid": ("helper", "grid dim3(1, 2)", "grid 2", "front-end",
                                              "blockIdx.y is used, and the launch line states only the first 1"),
    # what CUDA launches
    "more than 1024 threads in a block": ("block2d", "dim3(8, 4)", "dim3(32, 32, 2)", "front-end", "is not a launch geometry"),
    "z of a block is at most 64": ("block2d", "dim3(8, 4)", "dim3(1, 1, 65)", "front-end", "is not a launch geometry"),
    "y of a grid is at most 65535": ("block2d", "grid 1", "grid dim3(1, 65536)", "front-end", "is not a launch geometry"),
    "a dimension of 0": ("block2d", "dim3(8, 4)", "dim3(8, 0)", "front-end", "is not a launch dimension"),
    "four dimensions": ("block2d", "dim3(8, 4)", "dim3(8, 4, 1, 1)", "front-end", "is not a launch, shape, size or update line"),
}


def build(kernel, name=None):
    text = KERNELS[kernel][1]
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
    (work / "spec.py").write_text(KERNELS[kernel][0])
    (work / "kernel.cu").write_text(text)
    return cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "f"])


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_kernel_is_proved(kernel, work, capsys):
    assert run(work, kernel, build(kernel)) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    kernel, _, _, stage, why = MUTANTS[name]
    assert run(work, kernel, build(kernel, name)) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_launch_carries_the_dimensions_the_line_wrote():
    program = core.Program([core.Input("x", (4, 8))], [core.Def("ret", ("v0", "v1"), (4, 8), core.Mul(
        core.Read("x", (core.IVar("v0"), core.IVar("v1"))), core.Const(2.0)))], ["ret"])
    _, plan = kernels.lift(BLOCK_2D, program)
    (launch,) = plan.launches
    assert (launch.grid, launch.block, launch.grid_dims, launch.block_dims) == (1, 32, (), (8, 4))
    _, plan = kernels.lift(GRID_2D, program)
    (launch,) = plan.launches
    assert (launch.grid, launch.block, launch.grid_dims, launch.block_dims) == (4, 8, (2, 2), (4, 2))
    _, plan = kernels.lift(LINEAR, program)
    (launch,) = plan.launches
    assert (launch.grid, launch.block, launch.grid_dims, launch.block_dims) == (2, 16, (), (8, 2))


def test_the_launcher_passes_the_dimensions_to_the_driver():
    assert gpu._dims(2) == (2,) and gpu._dims((8, 4)) == (8, 4)
    assert gpu._dims(2, 3) == (2, 1, 1) and gpu._dims((8, 4), 3) == (8, 4, 1) and gpu._dims((1, 2, 3), 3) == (1, 2, 3)


def test_the_texts_compile_under_nvrtc():
    spec_ = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    # the launch line is a comment to NVRTC: a mutant that the reader refuses for what its line states is a text
    # NVRTC compiles, so the refusal is the reader's, and nothing else is wrong with it
    sources = [(k, build(k)) for k in KERNELS] + [(n, build(MUTANTS[n][0], n)) for n in MUTANTS]
    for name, src in sources:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
