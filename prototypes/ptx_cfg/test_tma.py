"""Hopper sm_90 TMA + mbarrier: NVRTC-compiled kernels proved in Bend, and their mutations
refused (`tma.py`).

Every kernel is CUDA text compiled by NVRTC for `compute_90`; each mutation is the same text
with one `#define` changed, compiled again. A refusal is asserted with the stage that refused
and a fragment of its reason; a parse failure (stage "reader") never counts as one. Proofs are
`prove.check` under LEMMA_STRICT=1 (an accept without a claim Bend derived is a refusal).

Run `python test_tma.py` (add `-v` for each case); `python test_tma.py --summary` prints the
table in TMA_REPORT.md.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache

os.environ["LEMMA_STRICT"] = "1"

import lower_ptx
import ptx
import tma
from lemma.core import Add, Const, Def, IBin, IConst, IVar, Input, Mul, Program, Read, Sum
from tma import Buffer, Launch, TensorMap
from uop import Refused

# --- the kernels -------------------------------------------------------------------------------

PRELUDE = r"""
struct __align__(64) TensorMap { unsigned long long opaque[16]; };   // a CUtensorMap, by value

__device__ __forceinline__ unsigned smem(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
// the CUTLASS ClusterBarrier::wait spin loop
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra LAB_WAIT;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_2d(unsigned dst, const TensorMap* map, int x, int y, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_1d(unsigned dst, const TensorMap* map, int x, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.1d.shared::cta.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2}], [%3];" :: "r"(dst), "l"(map), "r"(x), "r"(bar) : "memory");
}
// the CUTLASS elect_one_sync
__device__ __forceinline__ unsigned elect_one() {
    unsigned pred = 0, lane = 0;
    asm volatile("{\n.reg .b32 %%rx;\n.reg .pred %%px;\n"
                 "elect.sync %%rx|%%px, %2;\n"
                 "@%%px mov.s32 %1, 1;\n"
                 "mov.s32 %0, %%rx;\n}" : "+r"(lane), "+r"(pred) : "r"(0xFFFFFFFFu));
    return pred;
}
"""

# Kernel 1: one 8 x 32 box per CTA, one mbarrier phase, out = x * x + 2 x. x is 20 x 40, so the
# boxes of the last row and column of CTAs are partly out of bounds and zero-filled; the
# store guard keeps those elements out of `out`.
TILE = PRELUDE + r"""
#ifndef ISSUE_GUARD
#define ISSUE_GUARD (threadIdx.x == 0)
#endif
#ifndef TMA_GUARD
#define TMA_GUARD ISSUE_GUARD
#endif
#ifndef TX_BYTES
#define TX_BYTES (8 * 32 * 4)
#endif
#ifndef WAIT
#define WAIT(bar) mbar_wait(bar, 0)
#endif
#ifndef COORDS
#define COORDS c0, r0
#endif
#ifndef INIT_SYNC
#define INIT_SYNC __syncthreads()
#endif
#ifndef STORE_GUARD
#define STORE_GUARD (r < H && c < W)
#endif

extern "C" __global__ void __launch_bounds__(256) tma_tile(const __grid_constant__ TensorMap map,
                                                           float* out, int H, int W) {
    __shared__ __align__(128) float tile[8 * 32];
    __shared__ __align__(8) unsigned long long bar;
    const int r0 = blockIdx.y * 8, c0 = blockIdx.x * 32;
    if (threadIdx.x == 0) {
        mbar_init(smem(&bar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    INIT_SYNC;
    if (ISSUE_GUARD)
        mbar_expect_tx(smem(&bar), TX_BYTES);
    if (TMA_GUARD)
        tma_load_2d(smem(tile), &map, COORDS, smem(&bar));
    WAIT(smem(&bar));
    const int r = r0 + threadIdx.x / 32, c = c0 + threadIdx.x % 32;
    if (STORE_GUARD) {
        const float v = tile[threadIdx.x];
        out[r * W + c] = v * v + 2.0f * v;
    }
}
"""

# Kernel 2: C = A B, 16 x 16 C tile per CTA, K = 56 in four 16-wide TMA steps over two stages
# (double buffered: one mbarrier per stage, its parity flips every second step). The last
# step's boxes are half out of bounds and zero-filled. The first warp elects the issuing lane.
GEMM = PRELUDE + r"""
#define BM 16
#define BN 16
#define BK 16
#define KT 4
#ifndef LEADER
#define LEADER (threadIdx.x / 32 == 0 && elect_one())
#endif
#ifndef STAGE_TX
#define STAGE_TX ((BM * BK + BK * BN) * 4)
#endif
#ifndef PARITY
#define PARITY(kt) (((kt) >> 1) & 1)
#endif
#ifndef WAIT
#define WAIT(bar, parity) mbar_wait(bar, parity)
#endif
#ifndef A_ROW
#define A_ROW m0
#endif
#ifndef CONSUMER_RELEASE
#define CONSUMER_RELEASE __syncthreads()
#endif

extern "C" __global__ void __launch_bounds__(256) tma_gemm(const __grid_constant__ TensorMap mapA,
                                                           const __grid_constant__ TensorMap mapB,
                                                           float* C, int N) {
    __shared__ __align__(128) float As[2][BM * BK];
    __shared__ __align__(128) float Bs[2][BK * BN];
    __shared__ __align__(8) unsigned long long full[2];
    const int tx = threadIdx.x % BN, ty = threadIdx.x / BN;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const bool leader = LEADER;
    if (threadIdx.x == 0) {
        mbar_init(smem(&full[0]), 1);
        mbar_init(smem(&full[1]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (leader) {
        for (int s = 0; s < 2; ++s) {
            mbar_expect_tx(smem(&full[s]), STAGE_TX);
            tma_load_2d(smem(As[s]), &mapA, s * BK, A_ROW, smem(&full[s]));
            tma_load_2d(smem(Bs[s]), &mapB, n0, s * BK, smem(&full[s]));
        }
    }
    float acc = 0.0f;
    for (int kt = 0; kt < KT; ++kt) {
        const int s = kt & 1;
        WAIT(smem(&full[s]), PARITY(kt));
        for (int kk = 0; kk < BK; ++kk)
            acc += As[s][ty * BK + kk] * Bs[s][kk * BN + tx];
        CONSUMER_RELEASE;
        if (leader && kt + 2 < KT) {
            mbar_expect_tx(smem(&full[s]), STAGE_TX);
            tma_load_2d(smem(As[s]), &mapA, (kt + 2) * BK, A_ROW, smem(&full[s]));
            tma_load_2d(smem(Bs[s]), &mapB, n0, (kt + 2) * BK, smem(&full[s]));
        }
    }
    C[(m0 + ty) * N + n0 + tx] = acc;
}
"""

# Kernel 3: the 1-D form into a `.shared::cta` destination. The mbarrier counts two arrivals:
# the issuing thread's arrive.expect_tx and a plain `mbarrier.arrive.shared.b64` by thread 32.
ROW = PRELUDE + r"""
#ifndef SECOND_ARRIVE
#define SECOND_ARRIVE if (threadIdx.x == 32) mbar_arrive(smem(&bar))
#endif
extern "C" __global__ void __launch_bounds__(64) tma_row(const __grid_constant__ TensorMap map, float* y, int n) {
    __shared__ __align__(128) float buf[64];
    __shared__ __align__(8) unsigned long long bar;
    const int i0 = blockIdx.x * 64;
    if (threadIdx.x == 0) {
        mbar_init(smem(&bar), 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        mbar_expect_tx(smem(&bar), 64 * 4);
        tma_load_1d(smem(buf), &map, i0, smem(&bar));
    }
    SECOND_ARRIVE;
    mbar_wait(smem(&bar), 0);
    const int i = i0 + threadIdx.x;
    if (i < n) y[i] = buf[threadIdx.x] * 3.0f;
}
"""

H, W = 20, 40
M, N, K = 32, 32, 56
L = 200


def _x(i, j):
    return Read("x", (i, j))


def tile_spec(scale=2.0):
    x = _x(IVar("i"), IVar("j"))
    return Program([Input("x", (H, W))], [Def("out", ("i", "j"), (H, W), Add(Mul(x, x), Mul(Const(scale), x)))],
                   ["out"])


def gemm_spec(k=K, transposed=False):
    a = Read("A", (IVar("i"), IVar("k")))
    b = Read("B", (IVar("k"), IVar("j")))
    body = Sum("k", k, Mul(a, b))
    return Program([Input("A", (M, K)), Input("B", (K, N))], [Def("C", ("i", "j"), (M, N), body)], ["C"])


def row_spec():
    return Program([Input("x", (L,))], [Def("y", ("i",), (L,), Mul(Const(3.0), Read("x", (IVar("i"),))))], ["y"])


TILE_LAUNCH = Launch("tma_tile", (2, 3, 1), (256, 1, 1), [TensorMap("x", (W, H), (32, 8)), Buffer("out"), H, W])
GEMM_LAUNCH = Launch("tma_gemm", (2, 2, 1), (256, 1, 1),
                     [TensorMap("A", (K, M), (16, 16)), TensorMap("B", (N, K), (16, 16)), Buffer("C"), N])
ROW_LAUNCH = Launch("tma_row", (4, 1, 1), (64, 1, 1), [TensorMap("x", (L,), (64,)), Buffer("y"), L])


def mutate(source, **defines):
    return "".join(f"#define {k} {v}\n" for k, v in defines.items()) + source


@lru_cache(maxsize=None)
def ptx_of(source):
    return tma.compile_sm90(source)


@lru_cache(maxsize=None)
def run(kind, defines=(), spec_args=()):
    source, launch, spec, tile = {
        "tile": (TILE, TILE_LAUNCH, tile_spec, None),
        "gemm": (GEMM, GEMM_LAUNCH, gemm_spec, 16),
        "row": (ROW, ROW_LAUNCH, row_spec, None),
    }[kind]
    return tma.verify(ptx_of(mutate(source, **dict(defines))), launch, spec(*spec_args), tile=tile)


# Each negative: (kernel, mutation, spec arguments, refusing stage, reason fragment).
NEGATIVES = {
    # missing mbarrier.try_wait.parity: reading before the TMA completes
    "tile: no wait": ("tile", (("WAIT(bar)", ""),), (), "protocol", "before its transfer completed"),
    "gemm: no wait": ("gemm", (("WAIT(bar, parity)", ""),), (), "protocol", "before its transfer completed"),
    # wrong expect_tx byte count
    "tile: expect_tx half the box": ("tile", (("TX_BYTES", "(8 * 32 * 2)"),), (), "protocol",
                                     "expect_tx byte count mismatch"),
    "tile: expect_tx one box too many": ("tile", (("TX_BYTES", "(2 * 8 * 32 * 4)"),), (), "protocol",
                                         "expect_tx byte count mismatch"),
    "gemm: expect_tx one tile short": ("gemm", (("STAGE_TX", "(BM * BK * 4)"),), (), "protocol",
                                       "expect_tx byte count mismatch"),
    "gemm: expect_tx one tile extra": ("gemm", (("STAGE_TX", "((2 * BM * BK + BK * BN) * 4)"),), (), "protocol",
                                       "expect_tx byte count mismatch"),
    # wrong parity bit
    "tile: wait on parity 1": ("tile", (("WAIT(bar)", "mbar_wait(bar, 1)"),), (), "protocol", "wrong parity bit"),
    "gemm: parity not flipped on stage 2": ("gemm", (("PARITY(kt)", "0"),), (), "protocol", "stale phase"),
    "gemm: parity inverted": ("gemm", (("PARITY(kt)", "((((kt) >> 1) & 1) ^ 1)"),), (), "protocol",
                              "wrong parity bit"),
    # missing single-thread / elect.sync guard on the TMA issue
    "tile: every thread announces and issues": ("tile", (("ISSUE_GUARD", "(true)"),), (), "protocol",
                                                 "missing single-thread / elect.sync guard"),
    "tile: one announcement, every thread issues the TMA": ("tile", (("TMA_GUARD", "(true)"),), (), "protocol",
                                                            "duplicate TMA issue"),
    "gemm: warp 0 without elect.sync": ("gemm", (("LEADER", "(threadIdx.x / 32 == 0)"),), (), "protocol",
                                        "missing single-thread / elect.sync guard"),
    "gemm: elect.sync in every warp": ("gemm", (("LEADER", "(elect_one() != 0)"),), (), "protocol",
                                       "missing single-thread / elect.sync guard"),
    # wrong TMA box coordinates / wrong spec formula: rejected by Bend
    "tile: box row of the neighbouring CTA": ("tile", (("COORDS", "c0, (r0 ^ 8)"),), (), "bend", "bend rejected"),
    "gemm: A box at the wrong row": ("gemm", (("A_ROW", "(blockIdx.x * BM)"),), (), "bend", "bend rejected"),
    "tile: spec 3x instead of 2x": ("tile", (), (3.0,), "bend", "bend rejected"),
    "gemm: spec sums 48 of 56 terms": ("gemm", (), (48,), "bend", "bend rejected"),
    # further protocol and memory errors
    # (the leader runs first in the schedule, so the lanes then meet the refill in flight)
    "gemm: stage refilled without a consumer release": ("gemm", (("CONSUMER_RELEASE", ""),), (), "protocol",
                                                         ("consumer release", "before its transfer completed",
                                                          "may still read")),
    "tile: mbarrier used before its init is ordered": ("tile", (("INIT_SYNC", ""),), (), "protocol",
                                                       "before mbarrier.init"),
    # zero-filled columns past W land on the next row's elements (and past the end of out)
    "tile: store guard dropped": ("tile", (("STORE_GUARD", "(true)"),), (), "coverage", "stored twice"),
    # swapped coordinates read partly zero-filled boxes: no single expression per CTA
    "tile: box coordinates swapped": ("tile", (("COORDS", "r0, c0"),), (), "template", "no affine expression"),
    "row: second arrival missing": ("row", (("SECOND_ARRIVE", ""),), (), "protocol", "deadlock"),
}


class Proved(unittest.TestCase):
    def assert_proved(self, rep, claims):
        self.assertTrue(rep.ok, str(rep))
        self.assertEqual(len(rep.claims), claims)
        self.assertEqual(rep.derived, claims, f"claims accepted verbatim: {rep.identical}")
        self.assertTrue(rep.bend.ok and rep.bend.claim)
        self.assertEqual(rep.bend.reason, "ALL PROOFS CHECK")

    def test_kernel1_single_stage_tile(self):
        rep = run("tile")
        self.assert_proved(rep, 6)
        self.assertEqual((rep.stores, rep.ctas, rep.tmas), (H * W, 6, 6))

    def test_kernel2_double_buffered_gemm(self):
        rep = run("gemm")
        self.assert_proved(rep, 4)
        self.assertEqual((rep.stores, rep.ctas, rep.tmas, rep.elect_runs), (M * N, 4, 32, 2))

    def test_kernel2_any_elected_lane(self):
        """The same stores whichever of the 32 lanes elect.sync elects (no Bend call: the
        stores are compared with each other, the claim is test_kernel2's)."""
        kernel = tma.read_module(ptx_of(GEMM))["tma_gemm"]
        runs = [tma._Run(kernel, GEMM_LAUNCH, gemm_spec(), lane).run() for lane in range(32)]
        first = {k: tma.canon(v[0]) for k, v in runs[0].items()}
        for lane, stores in enumerate(runs[1:], 1):
            self.assertEqual({k: tma.canon(v[0]) for k, v in stores.items()}, first, f"lane {lane}")

    def test_verbatim_claims_are_not_counted_as_derived(self):
        """Untiled, kernel 2's expression is the spec's equation verbatim: prove.check accepts
        it without a Bend derivation, and the report counts none."""
        rep = tma.verify(ptx_of(GEMM), GEMM_LAUNCH, gemm_spec(), elect_lanes=(0,))
        self.assertTrue(rep.ok, str(rep))
        self.assertEqual((sorted(rep.identical), rep.derived), (sorted(rep.claims), 0))

    def test_kernel3_1d_shared_cta(self):
        rep = run("row")
        self.assert_proved(rep, 4)


class Refusals(unittest.TestCase):
    def test_mutations(self):
        for name, (kind, defines, spec_args, stage, fragment) in NEGATIVES.items():
            with self.subTest(name):
                rep = run(kind, defines, spec_args)
                self.assertFalse(rep.ok, name)
                self.assertNotEqual(rep.stage, "reader", f"{name}: {rep}")
                self.assertEqual(rep.stage, stage, f"{name}: {rep}")
                fragments = fragment if isinstance(fragment, tuple) else (fragment,)
                self.assertTrue(any(f in rep.reason for f in fragments), f"{name}: {rep}")


class RefillOrder(unittest.TestCase):
    def test_refill_while_lanes_may_still_read(self):
        """Without the consumer release, with lane 31 elected the leader runs after lanes 0-30
        have read the stage: the refill itself is refused (not only a later read)."""
        kernel = tma.read_module(ptx_of(mutate(GEMM, CONSUMER_RELEASE="")))["tma_gemm"]
        with self.assertRaises(tma.TmaRefused) as caught:
            tma._Run(kernel, GEMM_LAUNCH, gemm_spec(), 31).run()
        self.assertIn("may still read it (missing CTA barrier before the stage is reused)", caught.exception.reason)


class Reader(unittest.TestCase):
    FORMS = [
        "mbarrier.init.shared::cta.b64 [%r1], %r2",
        "mbarrier.init.shared.b64 [%r1], 1",
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], %r2",
        "mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 2048",
        "mbarrier.arrive.shared.b64 _, [%r1]",
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1]",
        "mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], %r2",
        "mbarrier.try_wait.parity.shared.b64 %p1, [%r1], 0",
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r4]",
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, 0}], [%r4]",
        "cp.async.bulk.tensor.1d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2}], [%r4]",
        "elect.sync %r1|%p1, %r2",
        "fence.mbarrier_init.release.cluster",
    ]
    REFUSED = [
        "mbarrier.test_wait.parity.shared::cta.b64 %p1, [%r1], %r2",
        "mbarrier.try_wait.shared::cta.b64 %p1, [%r1], %rd2",
        "mbarrier.inval.shared::cta.b64 [%r1]",
        "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%r1], %r2",
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%r1], "
        "[%rd1, {%r2, %r3}], [%r4], %rs1",
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3, %r5}], [%r4]",
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2}], [%r4]",
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1], 1024, [%r4]",
        "fence.proxy.async.shared::cta",
    ]

    def test_forms_decode(self):
        for text in self.FORMS:
            with self.subTest(text):
                self.assertIsInstance(tma.lower(ptx.read_instruction(text)), tma.AsyncOp)

    def test_other_spellings_refused(self):
        for text in self.REFUSED:
            with self.subTest(text):
                with self.assertRaises((Refused, ptx.Unreadable)):
                    tma.decode(ptx.read_instruction(text))

    def test_old_lowering_stays_fail_closed(self):
        """lower_ptx (the other verifiers' lowering) refuses every form: they cannot
        misread a TMA kernel as one without asynchronous writes."""
        for text in self.FORMS:
            with self.subTest(text):
                with self.assertRaises(Refused):
                    lower_ptx.lower(ptx.read_instruction(text))

    def test_parallel_verifier_refuses_kernel(self):
        """vc's route (whole-module lowering, as run_parity does) refuses kernel 1."""
        kernels = tma.read_module(ptx_of(TILE))
        with self.assertRaises(Refused):
            for block in kernels["tma_tile"].blocks.values():
                for ins in block.instrs:
                    if ins.op[0] not in ("bra", "ret"):
                        lower_ptx.lower(ins)

    def test_tensor_operand(self):
        ins = ptx.read_instruction(self.FORMS[8])
        self.assertEqual(ins.op[5:], ("shared::cluster", "global", "mbarrier::complete_tx::bytes"))
        self.assertEqual(ins.args[1], ptx.TensorRef("%rd1", ("%r2", "%r3")))

    def test_asm_scopes_flattened_apart(self):
        kernel = tma.read_module(ptx_of(GEMM))["tma_gemm"]
        waits = [b for b in kernel.blocks if b.startswith("$tma") and "LAB_WAIT" in b]
        self.assertEqual(len(waits), 1)
        regs = [r for r in kernel.reg_types if r.startswith("%tma")]
        self.assertEqual(sorted(kernel.reg_types[r] for r in regs), ["b32", "pred", "pred"])

    def test_nested_scope_left_unreadable(self):
        text = ptx_of(TILE).replace("@!P1 bra LAB_WAIT;", "{\n@!P1 bra LAB_WAIT;\n}", 1)
        with self.assertRaises(ptx.Unreadable):
            tma.read_module(text)

    @unittest.skipUnless(shutil.which("ptxas"), "ptxas not installed (pip install nvidia-cuda-nvcc)")
    def test_ptxas_assembles_sm90(self):
        """The inline-asm spellings NVRTC copies through are valid sm_90 PTX."""
        with tempfile.TemporaryDirectory() as d:
            for name, source in (("tile", TILE), ("gemm", GEMM), ("row", ROW)):
                path = os.path.join(d, name + ".ptx")
                with open(path, "w") as f:
                    f.write(ptx_of(source))
                done = subprocess.run([shutil.which("ptxas"), "-arch=sm_90", path, "-o", path + ".cubin"],
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)

    def test_wait_outside_spin_idiom(self):
        text = ptx_of(TILE)
        text = text.replace("@!P1 bra LAB_WAIT;", "", 1)
        rep = tma.verify(text, TILE_LAUNCH, tile_spec())
        self.assertEqual(rep.stage, "reader")
        self.assertIn("spin-wait idiom", rep.reason)


class Contract(unittest.TestCase):
    def test_descriptor_rules(self):
        bad = [dict(dims=(40, 20), box=(2, 8)),            # inner box 8 bytes
               dict(dims=(40, 20), box=(32, 300)),          # box above 256
               dict(dims=(40, 20), box=(32, 8), strides=(176,)),   # not the dense row stride
               dict(dims=(40, 20), box=(32, 8), swizzle="128B"),
               dict(dims=(40, 20, 2), box=(32, 8, 1)),
               dict(dims=(10, 20), box=(8, 8), strides=(40,))]     # stride not a multiple of 16
        for kw in bad:
            with self.subTest(kw):
                with self.assertRaises(tma.TmaRefused):
                    TensorMap("x", **kw)

    def test_zero_fill_and_bytes(self):
        m = TensorMap("x", (40, 20), (32, 8))
        self.assertEqual(m.box_bytes, 1024)
        box = m.tile((32, 16))                      # columns 32..63, rows 16..23
        self.assertEqual(box[0], Read("x", (IConst(16), IConst(32))))
        self.assertEqual(box[7], Read("x", (IConst(16), IConst(39))))
        self.assertEqual(box[8], Const(0.0))        # column 40 is outside
        self.assertEqual(box[4 * 32], Const(0.0))   # row 20 is outside
        self.assertEqual(sum(v != Const(0.0) for v in box), 4 * 8)
        self.assertEqual(m.tile((-1, 0))[0], Const(0.0))

    def test_tensor_map_parameter_binding(self):
        launch = Launch("tma_tile", (2, 3, 1), (256, 1, 1), [Buffer("x"), Buffer("out"), H, W])
        rep = tma.verify(ptx_of(TILE), launch, tile_spec())
        self.assertEqual(rep.stage, "contract")

    def test_map_of_wrong_tensor_shape(self):
        launch = Launch("tma_tile", (2, 3, 1), (256, 1, 1), [TensorMap("x", (W, H + 1), (32, 8)), Buffer("out"), H, W])
        self.assertEqual(tma.verify(ptx_of(TILE), launch, tile_spec()).stage, "contract")


class Check(unittest.TestCase):
    """The trusted instance check under the proposer."""

    def test_wrong_template_refused(self):
        rep = run("gemm")
        self.assertTrue(rep.ok)
        names = ("u0", "u1")
        a = lambda r, k: Read("A", (r, k))
        b = lambda k, c: Read("B", (k, c))
        good = Sum("k", K, Mul(a(IVar("u0"), IVar("k")), b(IVar("k"), IVar("u1"))))
        off = Sum("k", K, Mul(a(IVar("u0"), IVar("k")), b(IVar("k"), IBin("+", IVar("u1"), IConst(1)))))
        elements = {(i, j): tma.subst_closed(good, {"u0": i, "u1": j}) for i in range(2) for j in range(2)}
        tma.check(good, elements, names)
        with self.assertRaises(tma.TmaRefused):
            tma.check(off, elements, names)

    def test_zero_products_are_zero(self):
        x = Read("x", (IConst(0), IConst(0)))
        self.assertEqual(tma.canon(Add(Mul(Const(0.0), x), x)), tma.canon(x))
        self.assertNotEqual(tma.canon(Add(Mul(Const(1.0), x), x)), tma.canon(Add(x, x)))


def summary():
    rows = []
    for kind, label in (("tile", "Kernel 1"), ("gemm", "Kernel 2"), ("row", "Kernel 3")):
        rep = run(kind)
        rows.append(f"| {label} `{rep.entry}` | {'proved' if rep.ok else 'REFUSED'} | {len(rep.claims)} "
                    f"({rep.derived} derived) | {rep.stores} | {rep.ctas} | {rep.tmas} |")
    print("| kernel | result | Bend claims | stores | CTAs | TMA transfers per run |")
    print("|---|---|---|---|---|---|")
    print("\n".join(rows))
    print()
    print("| mutation | refused at | reason |")
    print("|---|---|---|")
    for name, (kind, defines, spec_args, _, _) in NEGATIVES.items():
        rep = run(kind, defines, spec_args)
        print(f"| {name} | {rep.stage if not rep.ok else 'NOT REFUSED'} | {rep.reason[:150]} |")


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        unittest.main()
