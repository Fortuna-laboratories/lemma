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

    def test_epoch_steps(self):
        text = ("// lemma: ranks 2\n// lemma: flag flag 128 init 0 epoch e\n// lemma: epoch e+1 for fused2\n"
                "// lemma: epoch e + 2 for fused3\n")
        self.assertEqual(directives.epoch_steps(text), {"fused2": ("e", 1), "fused3": ("e", 2)})
        self.assertEqual(directives.epoch_steps("// lemma: ranks 2\n// lemma: flag f 8 init 0\n"), {})
        base = "// lemma: ranks 2\n// lemma: flag f 8 init 0 epoch e\n"
        for text, why in [
            (base + "// lemma: epoch d+1 for k\n", "d is not the epoch of a flag line"),
            (base + "// lemma: epoch e+0 for k\n", "a step of 0"),
            (base + "// lemma: epoch e+1 for k\n// lemma: epoch e+2 for k\n", "k is already in an epoch line"),
            ("// lemma: ranks 2\n// lemma: flag f 8 init 4294967294 epoch e\n// lemma: epoch e+1 for k\n",
             "leaves no 32-bit value"),
            (base + "// lemma: epoch e-1 for k\n", "is not a ranks, sharded or peer line"),
            ("// lemma: epoch e+1 for k\n", "without a `// lemma: ranks N`"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(directives.Reject, why):
                directives.epoch_steps(text)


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

    def test_epoch(self):
        # `epoch e`: the kernel releases and waits for its parameter e, one variable over
        # [1, 2^32 - 1]; every flag is below e when the call starts
        p = run(fc.fused_source(epoch="epoch"))
        self.assertEqual((p.claims, p.composition), ([2], ["y"]))
        self.assertIn("flag flag: the release stores e, which no flag holds when the launch starts (every flag is "
                      "below e, left by the host's init or the call before)", p.checks)
        self.assertIn("flag flag: when the module returns every flag is at most e + 0, left by launch 1 of 1 "
                      "(fused): the next call's e is above it (host)", p.checks)


def run_two(**variant):
    return run(fc.two_calls_source(**variant), fc.two_calls_spec(), fc.two_calls_reference())


@unittest.skipUnless(BEND, "Bend is not installed")
class TwoCalls(unittest.TestCase):
    """The fused call twice on one flag buffer, `fused` then `fused2`, ordered by the host.
    The VC carries what every flag holds from launch 1 to launch 2: launch 2's release
    must be a value no flag holds once launch 1 is done (each flag released exactly once
    there). With `epoch e` and `// lemma: epoch e+1 for fused2`, launch 1 leaves every flag
    at e and launch 2 releases e + 1. The same VC, with e symbolic, covers every call
    (MULTI_GPU_STEP2.md, "The epoch")."""

    def test_epoch_then_epoch_plus_one(self):
        p = run_two()
        self.assertEqual((p.claims, p.composition), ([2, 2], ["y", "y2"]))
        for check in [
            "flag flag: the release stores e, which no flag holds when the launch starts (every flag is below e, "
            "left by the host's init or the call before)",
            "flag flag: the release stores e + 1, which no flag holds when the launch starts (each holds e, left by "
            "launch 1 of 2 (fused))",
            "flag flag: when the module returns every flag is at most e + 1, left by launch 2 of 2 (fused2): the "
            "next call's e is above it (host)",
        ]:
            self.assertIn(check, p.checks)

    def test_two_literals_without_an_epoch(self):
        # no epoch: the host resets the flags to 0 before every call; 1, then 2, are fresh
        p = run_two(epoch=None, values=("1u", "2u"))
        self.assertEqual((p.claims, p.composition), ([2, 2], ["y", "y2"]))
        self.assertIn("flag flag: the release stores 2, which no flag holds when the launch starts (each holds 1, "
                      "left by launch 1 of 2 (fused))", p.checks)


@unittest.skipUnless(BEND, "Bend is not installed")
class Llama(unittest.TestCase):
    """T3 at the Llama-8B shape (4096 -> 14336 -> 4096, 2 ranks, M=4): `up_proj` as in step
    1's Target 2, then one fused launch for step 1's `down_proj` and `allreduce_add`. Claims:
    up_proj's loop entry, step and store; the fused launch's loop entry, step, part store
    and y store."""

    def test_up_proj_then_fused(self):
        p = run(fc.llama_fused_source(), mc.llama_mlp_spec(), mc.llama_mlp_reference())
        self.assertEqual((p.claims, p.composition), ([3, 4], ["y"]))

    def test_up_proj_then_fused_with_an_epoch(self):
        p = run(fc.llama_fused_source(epoch="epoch"), mc.llama_mlp_spec(), mc.llama_mlp_reference())
        self.assertEqual((p.claims, p.composition), ([3, 4], ["y"]))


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

    def test_epoch_declared_but_a_literal_released(self):
        # e may be 2 on this call: a flag may hold 1 from the call before
        self.refused(r"^flag: the release stores 1, but every flag is only known to be "
                     r"below e \(1 <= e < 2\^32\): an earlier call may have left it$", epoch="literal")

    def test_epoch_declared_but_a_literal_waited_for(self):
        source = fc.fused_source(epoch="epoch").replace("!= e)", "!= 1u)")
        with self.assertRaisesRegex(VC, r"the release of thread \(u0 := \(u0 \+ 1\) % 2\) stores e, the wait reads "
                                        r"until 1$"):
            run(source)

    def test_epoch_line_for_no_launch(self):
        source = fc.two_calls_source().replace("for fused2", "for fused3")
        with self.assertRaisesRegex(ParityError, "epoch line for fused3, which no launch takes with epoch parameter e"):
            run(source, fc.two_calls_spec(), fc.two_calls_reference())

    def refused_two(self, why, **variant):
        with self.assertRaisesRegex(VC, why):
            run_two(**variant)

    @unittest.skipUnless(BEND, "Bend is not installed")
    def test_two_calls_with_one_literal(self):
        # no epoch, 1 in both calls: once call 1 is done every flag holds 1, so call 2's
        # wait could exit on call 1's release (launch 1 proves; launch 2 is refused)
        self.refused_two(r"^launch 2 of 2 \(fused2\): flag: the release stores 1, but a flag may already hold 1 when "
                         r"the launch starts, left by launch 1 of 2 \(fused\): a wait could observe that earlier "
                         r"release$", epoch=None)

    @unittest.skipUnless(BEND, "Bend is not installed")
    def test_two_calls_with_one_epoch(self):
        # `epoch e` but no epoch line: both calls release e
        self.refused_two(r"^launch 2 of 2 \(fused2\): flag: the release stores e, but a flag may already hold e when "
                         r"the launch starts, left by launch 1 of 2 \(fused\)", step=0)

    def test_two_calls_with_an_epoch_and_literals(self):
        self.refused_two(r"^launch 1 of 2 \(fused\): flag: the release stores 1, but every flag is only known to be "
                         r"below e", epoch="literal")

    @unittest.skipUnless(BEND, "Bend is not installed")
    def test_drops_the_peers_partial(self):
        # y = acc: the VC admits the launch, and Bend rejects the y claim
        self.refused(r"store_1: bend rejected", stage=ParityError, add_peer=False)


# A reviewer's kernel: pointers to rank 0's and rank 1's blocks by constant rank lines, and
# a load past the end of rank 0's block of part (p0[j + 128]). On the GPU that is past the
# end of rank 0's allocation, not rank 1's part[j]. Before the per-block check, the VC
# read it as rank 1's part[j], matched it with the wait on f1 and Bend proved the kernel.
PAST_THE_BLOCK = """// lemma: ranks 2
// lemma: sharded hT
// lemma: sharded w2
// lemma: sharded part
// lemma: sharded y
// lemma: peer p0 part rank 0
// lemma: flag flag 128 init 0
// lemma: peer f0 flag rank 0
// lemma: peer f1 flag rank 1
// lemma: launch fused grid 1 block 128
""" + fc._ASM + """
extern "C" __global__ void fused(float* y, float* part, const float* p0, unsigned* flag, const unsigned* f0,
                                 const unsigned* f1, const float* hT, const float* w2) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= 128) return;
  int i = j / 64, n = j % 64;
  float acc = 0.0f;
  for (int k = 0; k < 32; ++k) acc += hT[k * 2 + i] * w2[k * 64 + n];
  part[j] = acc;
  st_release(flag + j, 1u);
  while (ld_acquire(f0 + j) != 1u) {}
  while (ld_acquire(f1 + j) != 1u) {}
  y[j] = p0[j] + p0[j + 128];
}
"""


class Blocks(unittest.TestCase):
    """Each pointer to a sharded or flag buffer points at one rank's block, its own
    allocation on its own GPU: every access through it stays inside that block, for every
    thread and rank (`vc.device_axis`, `symbolic._Mem.blocks`). All refused by the VC."""

    def test_load_past_the_end_of_a_peer_block(self):
        with self.assertRaisesRegex(VC, r"part through fused_param_2 \(rank 0's block, in bytes\): element "
                                        r"512 \+ 4\*tx may be outside \[0, 512\)"):
            run(PAST_THE_BLOCK)

    def test_pointer_difference_between_blocks(self):
        # part + (flag_peer - flag): the peer's part block by pointer arithmetic on flags
        source = fc.fused_source().replace(
            "float p = peer[j];", "const float* pp = (const float*)((const char*)part + "
                                  "((const char*)flag_peer - (const char*)flag));\n  float p = pp[j];")
        with self.assertRaisesRegex(VC, r"is not one buffer plus an offset \(it mixes buffer bases\)"):
            run(source)

    def test_two_releases_of_one_flag(self):
        source = fc.fused_source().replace("  st_release(flag + j, 1u);\n",
                                           "  st_release(flag + j, 1u);\n  st_release(flag + j, 2u);\n")
        with self.assertRaisesRegex(VC, r"^flag flag: two store sites write the same elements"):
            run(source)

    def test_wait_before_the_release(self):
        # every thread would wait before it releases: a deadlock, refused
        source = fc.fused_source().replace(
            "  st_release(flag + j, 1u);\n  while (ld_acquire(flag_peer + j) != 1u) {}\n",
            "  while (ld_acquire(flag_peer + j) != 1u) {}\n  st_release(flag + j, 1u);\n")
        with self.assertRaisesRegex(VC, r"the release of thread \(u0 := \(u0 \+ 1\) % 2\) is not before the wait"):
            run(source)


if __name__ == "__main__":
    unittest.main()
