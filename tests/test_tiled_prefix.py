"""A cumulative sum in two launches: the total of every tile of rows, then, for each tile,
the totals of the tiles before it added up and a running total carried through its rows.

It is the kernel that is fast on long sequences: every (tile, channel) is a thread, and no
thread adds more than the tiles before it and the rows of its own. Proving it equal to
`sum(rows[:end])` takes three facts, all proved lemmas: tiles of b rows added up are one
sum (`Lem.sum_split`), the first a rows and the next b are one sum (`Lem.sum_append`), and
a row's tile times b plus its place in the tile is the row (`qr_b`, a hypothesis of the
claim since digits were first read).

The kernels are written by hand, so they are read and proved on the CPU only.
"""
import numpy as np
import pytest

import lemma as lm
from lemma import clang, core, kernels, prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

TEXT = """\
// lemma: size n x 0
// lemma: launch totals grid n/4 block 256
// lemma: launch prefix grid n/4 block 256
__global__ void totals(float* tot, const float* x, int n) {
    int tile = blockIdx.x;
    int c = threadIdx.x;
    float s = 0.0f;
    for (int r = 0; r < 4; r++) s += x[(tile * 4 + r) * 256 + c];
    tot[tile * 256 + c] = s;
}
__global__ void prefix(float* ret, const float* x, const float* tot, int n) {
    int tile = blockIdx.x;
    int c = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < tile; k++) s += tot[k * 256 + c];
    for (int r = 0; r < 4; r++) {
        s += x[(tile * 4 + r) * 256 + c];
        ret[(tile * 4 + r) * 256 + c] = s;
    }
}
"""


def tiles_of(rows: int) -> str:
    return TEXT.replace("n/4", f"n/{rows}").replace("r < 4", f"r < {rows}").replace("tile * 4", f"tile * {rows}")


def spec_at(rows, monkeypatch, tmp_path):
    from examples import running
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    monkeypatch.setenv("LEMMA_STRICT", "1")          # an accept must derive its claim
    cumsum = lm.compile(running.cumsum, model="test/model", effort="high")
    cumsum(lm.tensor(np.zeros((rows, 256), dtype="float32")))
    return cumsum.last.ir


def difference(candidate, spec):
    rng = np.random.default_rng(1)
    inputs = {i.name: rng.normal(size=i.shape) for i in spec.inputs}
    want, got = core.run(spec, inputs), core.run(candidate, inputs)
    return max(float(np.abs(want[o] - got[o]).max()) for o in spec.outputs)


TWO_TILES = pytest.mark.xfail(strict=True, reason=(
    "with two tiles the reader folds the tile whose total is read to tile 0, the only one "
    "before another: the proof must then know that row / b is below 2, which no hypothesis says"))


@pytest.mark.parametrize("rows, tile", [(4, 4), pytest.param(8, 4, marks=TWO_TILES), (12, 4), (16, 4), (48, 16),
                                        (192, 64), (384, 128), (1024, 64)])
def test_tile_totals_then_a_carried_total_is_proved(rows, tile, monkeypatch, tmp_path):
    spec = spec_at(rows, monkeypatch, tmp_path)
    candidate, _ = kernels.lift(tiles_of(tile), spec)
    assert any(isinstance(d.body, core.Scan) for d in candidate.defs)
    assert difference(candidate, spec) < 1e-3
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason
    assert "K.Rec{" in result.claim


WRONG = {
    "it also adds its own tile's total": ("k < tile;", "k < tile + 1;"),
    "it leaves out the tile before": ("k < tile; k++", "k + 1 < tile; k++"),
    "its totals leave out a row": ("for (int r = 0; r < 4; r++) s += x[(tile * 4 + r) * 256 + c];",
                                   "for (int r = 0; r < 3; r++) s += x[(tile * 4 + r) * 256 + c];"),
    "its totals are of the tile after": ("s += x[(tile * 4 + r) * 256 + c];\n    tot",
                                         "s += x[((tile + 1) % (n / 4) * 4 + r) * 256 + c];\n    tot"),
    "it adds the totals of another channel": ("s += tot[k * 256 + c];", "s += tot[k * 256 + (c + 1) % 256];"),
    "it carries from the row after": ("        s += x[(tile * 4 + r) * 256 + c];\n        ret",
                                      "        s += x[(tile * 4 + (r + 1) % 4) * 256 + c];\n        ret"),
    "it adds every total twice": ("s += tot[k * 256 + c];", "s += tot[k * 256 + c] + tot[k * 256 + c];"),
}


@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_tiled_cumulative_sum_is_refused(what, monkeypatch, tmp_path):
    old, new = WRONG[what]
    assert TEXT.count(old) == 1, what
    spec = spec_at(16, monkeypatch, tmp_path)
    try:
        candidate, _ = kernels.lift(TEXT.replace(old, new), spec)
    except clang.Reject:
        return                                      # refused by the reader: also a refusal
    assert difference(candidate, spec) > 1e-3
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None
