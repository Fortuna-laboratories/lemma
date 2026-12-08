"""N-stage cp.async pipelines: three NVRTC-compiled kernels proved in Bend, and mutants refused.

Run from this directory with PYTHONPATH=<repo>:. . The PTX of every kernel and mutant is
cached in k/pipeline (keyed by source hash), so NVRTC is needed only for new sources; the
Bend tests need the `bend` binary and run under LEMMA_STRICT=1 (vc._flat sets it).
"""
import os
import unittest

os.environ.setdefault("LEMMA_LLM", "0")   # LEMMA_STRICT=1 is set by the gate (vc._flat) per claim

import pipeline
from lemma import prove
from pipeline import FLOAT, Dom, Lin, Ptr
from sem import Refused

HAVE_BEND = prove.bend_binary() is not None


def claims(rep):
    return {name: ok for name, ok, _, _ in rep.claims}


@unittest.skipUnless(HAVE_BEND, "bend is not installed")
class Proved(unittest.TestCase):
    """Every claim derived by Bend; the store claim is the chain's end (sum[k: 16 KT] is the
    spec's sum), so only entry and step claims count as derived."""

    def proved(self, name, arch="compute_120", **kw):
        rep = pipeline.check(name, arch=arch, **kw)
        self.assertTrue(rep.proved, rep.claims)
        return rep

    def test_kernel1_at_n_equals_k(self):
        # the launch of the transposed-B and swap_k refusals below proves when unmutated
        self.assertEqual(self.proved("gemm2", N=256).derived, 3)

    def test_kernel1_two_stage_double_buffer(self):
        rep = self.proved("gemm2")
        self.assertEqual(claims(rep), {"C:entry": True, "C:step r=0": True, "C:step r=1": True, "C:store": True})
        self.assertEqual(rep.derived, 3)

    def test_kernel2_three_stage_ring(self):
        rep = self.proved("gemm3")
        self.assertEqual(sorted(claims(rep)), ["C:entry", "C:step r=0", "C:step r=1", "C:step r=2", "C:store"])
        self.assertEqual(rep.derived, 4)

    def test_kernel3_asymmetric_fa_style(self):
        rep = self.proved("dual")
        self.assertEqual(len(rep.claims), 8)
        self.assertEqual(rep.derived, 6)

    def test_compute_90(self):
        for name in pipeline.KERNELS:
            with self.subTest(name=name):
                self.proved(name, arch="compute_90")

    def test_cost_is_independent_of_the_k_tile_count(self):
        small, large = (self.proved("gemm3", k_tiles=kt) for kt in (16, 4096))
        self.assertEqual(large.trips, 4094)
        self.assertEqual(small.body_runs, large.body_runs)          # 3S - 1 proposer + S symbolic + 1 exit
        self.assertEqual(small.body_runs, 3 * 3 - 1 + 3 + 1)
        self.assertEqual([c[0] for c in small.claims], [c[0] for c in large.claims])


@unittest.skipUnless(HAVE_BEND, "bend is not installed")
class RefusedByBend(unittest.TestCase):
    """The async discipline holds, so every Python check passes; the arithmetic is wrong,
    and Bend refuses the step claims."""

    def refused(self, name, **kw):
        rep = pipeline.check(name, **kw)
        self.assertFalse(rep.proved)
        got = claims(rep)
        self.assertTrue(got[next(c for c in got if c.endswith(":entry"))])
        steps = [c for c in got if ":step" in c]
        self.assertTrue(steps and not any(got[c] for c in steps), rep.claims)

    def test_transposed_b_tile(self):
        # copy_b reads B as if stored [K, N]: the MMA multiplies A[i, 16m + t] by Bt[16m + t', n0 + ..]
        self.refused("gemm2", defines={"TRANSPOSED_B": "1"}, N=256)

    def test_spec_with_b_transposed(self):
        self.refused("gemm2", wrong_spec="swap_k", N=256)

    def test_spec_with_a_wrong_formula(self):
        self.refused("gemm3", wrong_spec="square")


class RefusedByAsyncSafety(unittest.TestCase):
    """Unsafe async pipelines are refused before any claim is stated."""

    def test_mutants(self):
        for name, defines, reason in (
            ("gemm2", {"NO_WAIT": "1"}, "shared read before completion or barrier"),     # missing wait_group
            ("gemm2", {"WAIT_N": "2"}, "shared read before completion or barrier"),      # 1 group may stay in flight
            ("gemm3", {"WAIT_N": "2"}, "shared read before completion or barrier"),
            ("gemm2", {"NO_TAIL_SYNC": "1"}, "async overwrite before completion or barrier"),
            ("dual", {"NO_TAIL_SYNC": "1"}, "async overwrite before completion or barrier"),   # single V buffer
            ("gemm3", {"READ_SLOT": "(kt + 1) % 3"}, "shared read before completion or barrier"),
        ):
            with self.subTest(name=name, defines=defines), self.assertRaisesRegex(Refused, reason):
                pipeline.check(name, defines=defines, bend=False)

    def test_wrong_slot_in_the_double_buffer(self):
        src = pipeline.KERNELS["gemm2"].body
        self.assertIn("frag_a(a, sa[kt & 1]); frag_b(b, sb[kt & 1]);", src)
        kd = pipeline.KERNELS["gemm2"]
        mutant = pipeline.KernelDef(kd.name, src.replace("frag_a(a, sa[kt & 1]); frag_b(b, sb[kt & 1]);",
                                                         "frag_a(a, sa[(kt + 1) & 1]); frag_b(b, sb[(kt + 1) & 1]);"),
                                    kd.stages, kd.ptr_params, kd.outputs, kd.inputs, kd.defines)
        saved = pipeline.KERNELS["gemm2"]
        pipeline.KERNELS["gemm2"] = mutant
        try:
            with self.assertRaisesRegex(Refused, "shared read before completion or barrier"):
                pipeline.check("gemm2", bend=False)
        finally:
            pipeline.KERNELS["gemm2"] = saved

    def test_too_few_k_tiles_for_the_proposer(self):
        with self.assertRaisesRegex(Refused, "proposer needs at least"):
            pipeline.check("gemm3", k_tiles=6, bend=False)


class UntrustedProposal(unittest.TestCase):
    """The fitted invariant is only a proposal: a wrong one is refused by entry or step."""

    def lie(self, tamper, reason):
        with self.assertRaisesRegex(Refused, reason):
            pipeline.check("gemm3", bend=False, tamper=tamper)

    def test_pointer_stride(self):
        def tamper(tmpl):
            for regs in tmpl[1].regs:
                for r, v in regs.items():
                    if isinstance(v, Ptr) and isinstance(v.off, Lin):
                        regs[r] = Ptr(v.space, v.buf, v.off + Lin.var("q", 2))
        self.lie(tamper, "step r=0: thread 0")

    def test_fewer_groups_in_flight(self):
        def tamper(tmpl):
            for gs in tmpl[0].groups:
                del gs[-1]
        self.lie(tamper, "entry: thread 0 cp.async FIFO")

    def test_tile_in_a_pending_slot(self):
        def tamper(tmpl):
            g = tmpl[2].groups[0][0]
            addr, h = g[0]
            g[0] = (addr, pipeline.Half(h.buf, h.idx + 16))
        self.lie(tamper, "step r=1: thread 0 cp.async FIFO")

    def test_float_register_dropped(self):
        def tamper(tmpl):
            for regs in tmpl[0].regs:
                for r in [r for r, v in regs.items() if v is FLOAT][:1]:
                    regs[r] = 0
        self.lie(tamper, "entry: thread 0")


class Integers(unittest.TestCase):
    """The affine domain decides nvcc's bit tricks exactly, or refuses."""

    def setUp(self):
        self.d = Dom({"q": (0, 1000)})
        self.k2 = Lin.var("q", 2) + 1          # k = 2q + 1

    def test_parity_bit(self):
        self.assertEqual(self.d.iop("and", "b32", [self.k2, 1]), 1)

    def test_not_shift_mask(self):
        # ~(k << 10) & 1024 with k odd: bit 10 of -(1024 k) - 1 is 0
        x = self.d.iop("shl", "b32", [self.k2, 10])
        self.assertEqual(self.d.iop("and", "b32", [self.d.iop("not", "b32", [x]), 1024]), 0)

    def test_magic_division_by_three(self):
        k3 = Lin.var("q", 3) + 2           # k = 3q + 2
        hi = self.d.mulhi("u32", k3, 0xAAAAAAAB)
        self.assertEqual(self.d.iop("shr", "u32", [hi, 1]), Lin.var("q"))

    def test_undecided_bits_refuse(self):
        with self.assertRaisesRegex(Refused, "symbolic integer"):
            self.d.iop("and", "b32", [Lin.var("q"), 1])

    def test_wrap_is_kept_modulo_and_refused_when_read(self):
        d = Dom({"q": (0, 1000)})
        x = d.iop("mul", "s32", [Lin.var("q"), -1536])        # -1536 q: wraps at q = 0 vs q > 0
        self.assertEqual(d.iop("and", "b32", [x, 511]), 0)     # low bits are exact modulo 2**32
        self.assertEqual(d._num(x, "s32"), Lin.var("q", -1536))  # exact as a signed delta
        with self.assertRaisesRegex(Refused, "wrap"):
            d.iop("shr", "u32", [x, 4])                        # as unsigned it depends on the wrap

    def test_unsigned_min_reads_the_constant_unsigned(self):
        x = Lin.var("q") + 5
        self.assertEqual(self.d.iop("min", "u32", [x, 0x80000000]), x)
        self.assertEqual(self.d.iop("max", "s32", [x, 0x80000000]), x)   # -2**31 as s32

    def test_undecided_branch_refuses(self):
        with self.assertRaisesRegex(Refused, "undecided branch"):
            self.d.setp("lt", "s32", Lin.var("q"), 500)


if __name__ == "__main__":
    unittest.main()
