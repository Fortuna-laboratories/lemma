"""Multi-GPU step 2: one fused launch on 2 ranks that synchronizes inside the kernel through
a flag per thread (MULTI_GPU_STEP2.md). Every verdict is a Bend proof under LEMMA_STRICT=1,
or a refusal by the VC or by a Bend claim; nothing is run numerically.

The PTX comes from NVRTC for compute_90 (H100); no GPU is needed."""
import os
import tempfile
import unittest

os.environ.update(LEMMA_LLM="0", LEMMA_STRICT="1", LEMMA_QUIET="1", LEMMA_DEVICE="cpu", LEMMA_DTYPE="float32")
os.environ.setdefault("LEMMA_CACHE", tempfile.mkdtemp(prefix="lemma-multi-gpu-flags-"))

from lemma import directives, prove
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read
from lemma.ptx import ints, lower_ptx, ptx, sem, waits
from lemma.ptx.uop import Op
import flag_cases as fc
import multi_gpu as mg
import multi_gpu_cases as mc
from parity_cases import ParityError
import run_parity as rp
import vc

BEND = prove.bend_binary() is not None
VC = ints.Unknown                    # a refusal by the VC, before any Bend claim


def run(source, spec=None, reference=None):
    return mg.prove_module(source, spec or fc.fused_spec(), reference or fc.fused_reference())


def entry(source):
    text, _, _ = mg.compile_module(source)
    return next(iter(ptx.read_module(text).values()))


class Directives(unittest.TestCase):
    def test_grammar(self):
        text = ("// lemma: ranks 2\n// lemma: sharded part\n// lemma: flag flag 128 init 0\n"
                "// lemma: flag g 4 init 3 epoch e\n// lemma: peer flag_peer flag rank (u0+1)%2\n")
        n, sharded, peers = directives.devices(text)
        self.assertEqual((n, sharded), (2, {"part"}))
        self.assertEqual(peers["flag_peer"], ("flag", IBin("%", IBin("+", IVar("u0"), IConst(1)), IConst(2))))
        self.assertEqual(directives.flags(text), {"flag": (128, 0, None), "g": (4, 3, "e")})
        self.assertEqual(directives.flags("// lemma: launch k grid 1 block 1\n"), {})

    def test_refusals(self):
        for text, why in [
            ("// lemma: flag f 8 init 0\n", "without a `// lemma: ranks N`"),
            ("// lemma: ranks 2\n// lemma: sharded f\n// lemma: flag f 8 init 0\n", "is sharded"),
            ("// lemma: ranks 2\n// lemma: flag f 8 init 0\n// lemma: flag f 8 init 1\n", "already a flag buffer"),
            ("// lemma: ranks 2\n// lemma: flag f 0 init 0\n", "no flags"),
            ("// lemma: ranks 2\n// lemma: flag f 8 init 4294967295 epoch e\n", "no 32-bit value above it"),
            ("// lemma: ranks 2\n// lemma: flag f 8 init 0 epoch e\n// lemma: flag g 8 init 0 epoch e\n",
             "already the epoch"),
            ("// lemma: ranks 2\n// lemma: flag f init 0\n", "is not a ranks, sharded or peer line"),
            ("// lemma: ranks 2\n// lemma: peer p f rank 1\n", "f is not sharded"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(directives.Reject, why):
                directives.flags(text)


class Lowering(unittest.TestCase):
    """Flag accesses lower to their own micro-ops, and every executor but a flag module's
    symbolic memory refuses them (fail closed)."""

    def lowered(self, text):
        return lower_ptx.lower(ptx.read_instruction(text)).value

    def test_micro_ops(self):
        for text, op, arg in [
            ("ld.acquire.sys.global.u32 %r1, [%rd2]", Op.SYNC_LOAD, ("acquire", "sys")),
            ("ld.acquire.gpu.global.u32 %r1, [%rd2]", Op.SYNC_LOAD, ("acquire", "gpu")),
            ("ld.volatile.global.u32 %r1, [%rd2]", Op.SYNC_LOAD, ("volatile", "")),
            ("st.release.sys.global.u32 [%rd2], %r1", Op.SYNC_STORE, ("release", "sys")),
            ("st.relaxed.sys.global.u32 [%rd2], %r1", Op.SYNC_STORE, ("relaxed", "sys")),
            ("fence.acq_rel.sys", Op.FENCE, ("acq_rel", "sys")),
            ("fence.sc.cta", Op.FENCE, ("sc", "cta")),
            ("membar.sys", Op.FENCE, ("sc", "sys")),
            ("membar.gl", Op.FENCE, ("sc", "gpu")),
        ]:
            with self.subTest(text=text):
                u = self.lowered(text)
                self.assertEqual((u.op, u.arg), (op, arg))

    def test_other_spellings_are_refused(self):
        for text in ["ld.acquire.sys.global.f32 %f1, [%rd2]", "ld.acquire.sys.shared.u32 %r1, [%r2]",
                     "st.acquire.sys.global.u32 [%rd2], %r1", "ld.release.sys.global.u32 %r1, [%rd2]",
                     "ld.acquire.global.u32 %r1, [%rd2]", "st.release.sys.global.v2.u32 [%rd2], {%r1, %r2}"]:
            with self.subTest(text=text), self.assertRaises(lower_ptx.Refused):
                self.lowered(text)

    def test_the_single_gpu_gate_refuses_them_when_lowering(self):
        for text in ["ld.acquire.sys.global.u32 %r1, [%rd2]", "st.release.sys.global.u32 [%rd2], %r1",
                     "fence.acq_rel.sys", "membar.sys", "ld.volatile.global.u32 %r1, [%rd2]"]:
            with self.subTest(text=text), self.assertRaisesRegex(lower_ptx.Refused, "outside a module with"):
                rp.lower(ptx.read_instruction(text))

    def test_executors_without_flag_memory_refuse_them(self):
        class Plain:                  # a memory with no flag hooks
            pass
        for text in ["ld.acquire.sys.global.u32 %r1, [%rd2]", "st.release.sys.global.u32 [%rd2], %r1",
                     "fence.acq_rel.sys"]:
            with self.subTest(text=text), self.assertRaises(sem.Refused):
                sem.step(ptx.read_instruction(text), {"%rd2": 0, "%r1": 1}, None, Plain())


class Waits(unittest.TestCase):
    """Spin-waits recognized on NVRTC's CFG."""

    def test_loop_only(self):
        found = waits.find(entry(fc.fused_source()))
        self.assertEqual(len(found.heads), 1)
        self.assertFalse(found.firsts or found.bad)
        w = next(iter(found.heads.values()))
        self.assertEqual((w.value, w.first), (1, None))

    def test_load_then_loop(self):
        found = waits.find(entry(fc.fused_source(reader="first")))
        self.assertEqual((len(found.heads), len(found.firsts)), (1, 1))

    def test_volatile_spin_is_a_bad_wait(self):
        found = waits.find(entry(fc.fused_source(reader="volatile")))
        self.assertFalse(found.heads)
        self.assertRegex(next(iter(found.bad.values())).why, "ld.volatile.global.u32, not ld.acquire.sys")

    def test_wait_heads_are_no_loops(self):
        import infer_loops
        k = entry(fc.fused_source())
        self.assertEqual(vc._cycle_heads(k), set())
        self.assertEqual(infer_loops.natural_loops(k), {})


SINGLE_SPEC = Program([Input("a", (16,))], [Def("out", ("j",), (16,), Read("a", (IVar("j"),)))], ["out"])


def single(body):
    return ("// lemma: launch k grid 1 block 16\n" + fc._ASM +
            'extern "C" __global__ void k(float* out, const float* a) {\n  int j = threadIdx.x;\n' + body + "}\n")


class FailClosed(unittest.TestCase):
    """Without flag directives every flag access is refused: by the single-GPU gate when it
    lowers, and by the VC itself when the lowering is bypassed."""

    BODIES = {
        "release": ("  out[j] = a[j];\n  st_release((unsigned*)out + j, 1u);\n", "a flag store .* without flag buffers"),
        "wait": ("  while (ld_acquire((const unsigned*)a + j) != 1u) {}\n  out[j] = a[j];\n",
                 "spin-wait at .* without flag buffers"),
        "fence": ("  out[j] = a[j];\n  fence_acq_rel();\n", "a fence .* without flag buffers"),
    }

    def test_single_gpu_gate(self):
        from lemma import ptx_admit
        for name, (body, _) in self.BODIES.items():
            with self.subTest(name=name):
                v = ptx_admit.verify_cuda(SINGLE_SPEC, single(body))
                self.assertFalse(v.ok)
                self.assertEqual(v.stage, "lower")
                self.assertIn("outside a module with `// lemma: flag` lines", v.reason)

    def test_vc_without_flag_buffers(self):
        for name, (body, why) in self.BODIES.items():
            with self.subTest(name=name):
                source = single(body)
                text, symbols, decls = mg.compile_module(source)
                kernels = ptx.read_module(text)
                launches = rp.bind(source, kernels, symbols, decls, SINGLE_SPEC)
                with self.assertRaisesRegex(VC, why):
                    vc.verify_launches(SINGLE_SPEC, [(kernels[l.entry], (l.grid,), (l.block,), l.args)
                                                     for l in launches], types=rp.buffer_types(launches))

    def test_step1_module_with_a_fence(self):
        # a module on several GPUs without flag lines: lowered as step 1 lowers it
        source = mc.row_parallel_source().replace(
            "  y[j] = ", '  asm volatile("fence.acq_rel.sys;" ::: "memory");\n  y[j] = ')
        with self.assertRaisesRegex(lower_ptx.Refused, "outside a module with"):
            run(source, mc.row_parallel_spec(), mc.row_parallel_reference())


@unittest.skipUnless(BEND, "Bend is not installed")
class Targets(unittest.TestCase):
    """T3-small: part = h_u W2_u, release flag[t], wait for the peer's flag[t], y = part +
    the peer's part. Claims per launch: the part store and the y store (with the K loop
    kept: its entry and step too), then the sharded program against the reference."""

    def test_release(self):
        p = run(fc.fused_source())
        self.assertEqual((p.claims, p.composition), ([2], ["y"]))

    def test_fence_then_relaxed_store(self):
        p = run(fc.fused_source(writer="fence"))
        self.assertEqual((p.claims, p.composition), ([2], ["y"]))

    def test_wait_with_a_load_before_the_loop(self):
        p = run(fc.fused_source(reader="first"))
        self.assertEqual((p.claims, p.composition), ([2], ["y"]))

    def test_counted_loop_before_the_wait(self):
        p = run(fc.fused_source(unroll=False))
        self.assertEqual((p.claims, p.composition), ([4], ["y"]))


class Refused(unittest.TestCase):
    """Each negative of MULTI_GPU_STEP2.md at the small shape, with the stage that refuses
    it: the VC (before any Bend claim) or a Bend claim."""

    def refused(self, why, stage=VC, **variant):
        with self.assertRaisesRegex(stage, why):
            run(fc.fused_source(**variant))

    def test_flag_raised_before_the_data(self):
        self.refused(r"part is read and written by the kernel: .*no store of part comes before the release",
                     writer="early")

    def test_plain_store_to_the_flag(self):
        self.refused(r"a store to flag buffer flag that is no release pattern", writer="plain")

    def test_reader_spins_with_a_volatile_load(self):
        self.refused(r"the spin-wait at \$L__BB0_2 reads flag with ld.volatile.global.u32, not ld.acquire.sys",
                     reader="volatile")

    def test_reader_spins_with_a_plain_load(self):
        # NVRTC hoists the plain load out of the loop: the loop is `bra` to itself
        self.refused(r"flag is a flag buffer: read only by the ld.acquire.sys of a spin-wait", reader="plain")

    def test_waits_on_its_own_flag(self):
        self.refused(r"part is read and written by the kernel: .*observes its own thread's release, which stores "
                     r"part at u0 \* 128 \+ tx", reader="own")

    def test_flag_and_data_of_different_ranks(self):
        self.refused(r"part is read and written by the kernel: .*observes the release of thread \(u0 := 1\)",
                     flag_rank="1")

    def test_data_read_before_the_wait(self):
        self.refused(r"^part is read and written by the kernel$", reader="early")

    def test_peer_read_through_the_non_coherent_cache(self):
        self.refused(r"part is written by the kernel and read through the non-coherent cache", restrict=True)

    def test_release_at_gpu_scope(self):
        self.refused(r"scope .gpu does not hold the peer GPU", writer="gpu")

    def test_fence_at_gpu_scope(self):
        self.refused(r"fence.acq_rel.gpu: scope .gpu does not hold the peer GPU", writer="fence_gpu")

    def test_acquire_at_gpu_scope(self):
        self.refused(r"reads flag with ld.acquire.gpu.global.u32, not ld.acquire.sys \(scope .gpu does not hold",
                     reader="gpu")

    def test_flag_buffer_passed_to_two_launches(self):
        source = fc.fused_source()
        source = source.replace("// lemma: launch fused", "// lemma: launch fused grid 1 block 128\n"
                                                          "// lemma: launch fused", 1)
        with self.assertRaisesRegex(VC, "flag is passed to two launches"):
            run(source)

    @unittest.skipUnless(BEND, "Bend is not installed")
    def test_drops_the_peers_partial(self):
        # y = acc: the VC admits the launch, and Bend rejects the y claim
        self.refused(r"store_1: bend rejected", stage=ParityError, add_peer=False)


if __name__ == "__main__":
    unittest.main()
