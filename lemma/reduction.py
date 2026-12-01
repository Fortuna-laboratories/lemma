"""One certified GPU schedule for a power-of-two row sum or row sum of squares.

One block owns a row and one lane loads each term. At every barrier the
active lanes combine neighboring disjoint subtrees. Bend checks that the
resulting tree is a reassociation of the serial fold in Prelude.bend.
The fixed shared-memory template and launch geometry are trusted lowering.
"""
from __future__ import annotations

import functools
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import core


_WIDTHS = (32, 64, 128, 256)


def row_reduction(d: core.Def, prog: core.Program) -> tuple[int, bool] | None:
    """Return (lanes, square) only for the precise layout the lowering reads."""
    s = d.body
    if len(d.shape) != 1 or not isinstance(s, core.Sum) or s.init != core.ZERO:
        return None
    width = s.size
    if width not in _WIDTHS or d.shape[0] * width > 2**31 - 1:
        return None
    term = s.body
    squared = isinstance(term, core.Mul) and term.a == term.b
    load = term.a if squared else term
    if not isinstance(load, core.Read) or prog.shape_of(load.tensor) != (d.shape[0], width):
        return None
    row = core.IConst(0) if d.shape == (1,) else core.IVar(d.vars[0])
    if load.idx != (row, core.IVar(s.var)):
        return None
    return width, squared


def _strides(width: int):
    stride = 1
    while stride < width:
        yield stride
        stride *= 2


def source(width: int, squared: bool) -> str:
    """All lanes reach every barrier. Exactly one lane writes each live sum."""
    stages = []
    for stride in _strides(width):
        stages += [f"    if (lane % {2 * stride} == 0) partial[lane] += partial[lane + {stride}];",
                   "    __syncthreads();"]
    return "\n".join([
        'extern "C" __global__ void lemma_row_sum(float* out, const float* values) {',
        "    int lane = threadIdx.x;",
        f"    float x = values[blockIdx.x * {width} + lane];",
        f"    __shared__ float partial[{width}];",
        "    partial[lane] = " + ("x * x;" if squared else "x;"),
        "    __syncthreads();", *stages,
        "    if (lane == 0) out[blockIdx.x] = 0.0f + partial[0];", "}",
    ])


def _certificate(width: int) -> str:
    # Symbolically execute the shared-memory reads and writes at each barrier.
    tree = [f"T.Leaf{{{i}n}}" for i in range(width)]
    for stride in _strides(width):
        for lane in range(0, width, 2 * stride):
            tree[lane] = f"T.Pair{{{tree[lane]}, {tree[lane + stride]}}}"
    return f"""import Base
import ./Prelude.bend as P
import ./Reduction.bend as T

def schedule() -> T.Tree:
  {tree[0]}

law row_sum:
  for ~R: Data
  for ~add: R -> R -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {{add(add(x, y), z) == add(x, add(y, z)) : R}}
  for ~zero: R
  for ~f: @+i: Nat -> R
  {{P.sum(~R, ~add, ~zero, ~f, {width}n) == add(zero, T.value(~R, ~add, ~f, schedule())) : R}}

def row_sum(R, add, assoc, zero, f):
  T.reassociate(~R, ~add, ~assoc, ~f, schedule(), zero)
"""


@functools.lru_cache(maxsize=32)
def certified(width: int, bend: str | None) -> bool:
    if bend is None or width not in _WIDTHS:
        return False
    trusted = Path(__file__).parent / "bend"
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-reduction-") as directory:
            tmp = Path(directory)
            for name in ("Prelude.bend", "Reduction.bend"):
                shutil.copyfile(trusted / name, tmp / name)
            (tmp / "Schedule.bend").write_text(_certificate(width))
            result = subprocess.run([bend, "Schedule.bend", "--verdict"], cwd=tmp,
                                    capture_output=True, text=True, timeout=30)
        return (result.returncode == 0 and "ALL PROOFS CHECK" in result.stdout
                and "SOME PROOFS FAIL" not in result.stdout + result.stderr)
    except (OSError, subprocess.TimeoutExpired):
        return False
