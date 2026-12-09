"""Multi-GPU step 1: PTX kernels that read a peer GPU's memory, the GPUs synchronized by
the host between launches. Every verdict is a Bend proof under LEMMA_STRICT=1 (see
multi_gpu.py and MULTI_GPU_REPORT.md); nothing is run numerically.

The PTX comes from NVRTC for compute_90 (H100); no GPU is needed."""
import os
import tempfile
import unittest

os.environ.update(LEMMA_LLM="0", LEMMA_STRICT="1", LEMMA_QUIET="1", LEMMA_DEVICE="cpu", LEMMA_DTYPE="float32")
os.environ.setdefault("LEMMA_CACHE", tempfile.mkdtemp(prefix="lemma-multi-gpu-"))

from lemma import directives, prove
from lemma.core import IBin, IConst, IVar
import multi_gpu as mg
import multi_gpu_cases as mc
from parity_cases import ParityError
import run_parity as rp
import vc

BEND = prove.bend_binary() is not None


def run(source, spec, reference):
    return mg.prove_module(source, spec, reference)


# One launch stores each rank's partial and reads the peer's: no host synchronization
# between the peer's store and this load (in-kernel communication, out of scope).
FUSED = """// lemma: ranks 2
// lemma: sharded a
// lemma: sharded part
// lemma: sharded y
// lemma: peer peer part rank (u0+1)%2
// lemma: launch fused grid 1 block 16
extern "C" __global__ void fused(float* y, float* part, const float* peer, const float* a) {
  int j = threadIdx.x;
  part[j] = a[j];
  y[j] = a[j] + peer[j];
}
"""


def fused_programs():
    from lemma.core import Def, Input, Program, Read, Sum
    j, v, u = IVar("j"), IVar("v"), IVar("u0")
    part = Def("part", ("u0", "j"), (2, 16), Read("a", (IBin("+", IBin("*", u, IConst(16)), j),)))
    y = Def("y", ("u0", "j"), (2, 16), Sum("v", 2, Read("part", (v, j))))
    ref = Def("y", ("j",), (16,), Sum("v", 2, Read("a", (IBin("+", IBin("*", v, IConst(16)), j),))))
    return (Program([Input("a", (32,))], [part, y], ["part", "y"]),
            Program([Input("a", (32,))], [ref], ["y"]))


class Directives(unittest.TestCase):
    def test_grammar(self):
        n, sharded, peers = directives.devices(
            "// lemma: ranks 2\n// lemma: sharded part\n// lemma: sharded x\n"
            "// lemma: peer peer part rank (u0+1)%2\n// lemma: peer x rank 1\n")
        self.assertEqual((n, sharded), (2, {"part", "x"}))
        self.assertEqual(peers["peer"], ("part", IBin("%", IBin("+", IVar("u0"), IConst(1)), IConst(2))))
        self.assertEqual(peers["x"], ("x", IConst(1)))
        self.assertIsNone(directives.devices("// lemma: launch k grid 1 block 1\n"))

    def test_refusals(self):
        for text, why in [
            ("// lemma: sharded x\n", "without a `// lemma: ranks N`"),
            ("// lemma: ranks 1\n", "at least 2 ranks"),
            ("// lemma: ranks 2\n// lemma: ranks 2\n", "more than one"),
            ("// lemma: ranks 2\n// lemma: peer p x rank 1\n", "x is not sharded"),
            ("// lemma: ranks 2\n// lemma: sharded x\n// lemma: peer x rank u0+1\n", "outside 0 .. 1"),
            ("// lemma: ranks 2\n// lemma: sharded x\n// lemma: peer x rank 1-u0\n", "is not a rank"),
            ("// lemma: ranks 2\n// lemma: peers x rank 1\n", "is not a ranks, sharded or peer line"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(directives.Reject, why):
                directives.devices(text)

    def test_single_gpu_readers_refuse_a_multi_gpu_module(self):
        with self.assertRaisesRegex(ParityError, "several GPUs"):
            rp.bind(mc.row_parallel_source(), {}, {}, {}, mc.row_parallel_spec())


@unittest.skipUnless(BEND, "Bend is not installed")
class Targets(unittest.TestCase):
    """The two targets prove: every launch's claims, then the sharded program against the
    one-device reference."""

    def test_target1_megatron_row_parallel(self):
        p = run(mc.row_parallel_source(), mc.row_parallel_spec(), mc.row_parallel_reference())
        self.assertEqual((p.claims, p.composition), ([3, 1], ["y"]))

    def test_target2_llama8b_mlp_allreduce(self):
        p = run(mc.llama_mlp_source(), mc.llama_mlp_spec(), mc.llama_mlp_reference())
        self.assertEqual((p.claims, p.composition), ([3, 3, 1], ["y"]))


@unittest.skipUnless(BEND, "Bend is not installed")
class Refused(unittest.TestCase):
    """Wrong pairings and missing partials: each refused, by Bend or by the VC."""

    def refused(self, source, spec, reference, why):
        with self.assertRaisesRegex(mg.REFUSALS, why):
            run(source, spec, reference)

    def test_peer_pointer_at_own_rank(self):
        # every rank adds its own partial twice: 2 part[u0] is not the sum over ranks
        self.refused(mc.row_parallel_source(peer_rank="u0"), mc.row_parallel_spec(), mc.row_parallel_reference(),
                     "store_0: bend rejected")

    def test_peer_pointer_at_a_fixed_rank(self):
        # right on rank 0, wrong on rank 1 (part[1] + part[1]): one claim over u0 covers both
        self.refused(mc.row_parallel_source(peer_rank="1"), mc.row_parallel_spec(), mc.row_parallel_reference(),
                     "store_0: bend rejected")

    def test_llama_peer_pointer_at_own_rank(self):
        self.refused(mc.llama_mlp_source(peer_rank="u0"), mc.llama_mlp_spec(), mc.llama_mlp_reference(),
                     "store_0: bend rejected")

    def test_missing_peer_partial(self):
        # the kernel never adds the peer's partial
        self.refused(mc.row_parallel_source(add_peer=False), mc.row_parallel_spec(), mc.row_parallel_reference(),
                     "store_0: bend rejected")

    def test_missing_rank_in_the_sharded_program_too(self):
        # kernels and sharded program agree (each rank keeps its own partial): the launches
        # prove, and the composition with the one-device reference is refused by Bend
        self.refused(mc.row_parallel_source(add_peer=False), mc.row_parallel_spec(psum=False),
                     mc.row_parallel_reference(), "against the reference: bend rejected")

    def test_llama_missing_rank_in_the_sharded_program_too(self):
        self.refused(mc.llama_mlp_source(add_peer=False), mc.llama_mlp_spec(ranks_summed=1),
                     mc.llama_mlp_reference(), "against the reference: bend rejected")

    def test_peer_read_without_host_synchronization(self):
        # the peer's partial is read in the launch that stores it: no host sync orders them
        spec, ref = fused_programs()
        self.refused(FUSED, spec, ref, "part is read and written by the kernel")

    def test_replicated_output_written_by_every_rank(self):
        # y not sharded: both ranks store every element of one tensor
        source = mc.row_parallel_source().replace("// lemma: sharded y\n", "")
        spec = mc.row_parallel_spec()
        spec.defs[-1] = type(spec.defs[-1])("y", ("i", "n"), spec.defs[-1].shape[1:], spec.defs[-1].body)
        self.refused(source, spec, mc.row_parallel_reference(), "written twice")

    def test_load_past_the_end_of_a_peer_block(self):
        # peer is rank 0's block of part; peer[j + 16384] is past the end of rank 0's
        # allocation, not rank 1's part[j]. Read as one array, the sum would be right on
        # every rank: each access must stay in its pointer's block
        source = mc.row_parallel_source(peer_rank="0").replace("part[j] + peer[j]", "peer[j] + peer[j + 16384]")
        self.refused(source, mc.row_parallel_spec(), mc.row_parallel_reference(),
                     r"part through allreduce_add_param_2 \(rank 0's block, in bytes\): element 65536 \+ ")

    def test_a_sharded_buffer_splits_into_the_ranks(self):
        # 3 ranks cannot each hold a block of hT's 8192 rows
        self.refused(mc.row_parallel_source().replace("ranks 2", "ranks 3"), mc.row_parallel_spec(),
                     mc.row_parallel_reference(), "does not split into 3 ranks")


class DeviceAxis(unittest.TestCase):
    def test_rank_must_stay_below_the_rank_count(self):
        import ptx
        kernel = ptx.read(".entry k(.param .u64 a) {\nret;\n}")
        with self.assertRaisesRegex(vc.Unknown, "may leave"):
            vc.device_axis(vc.Devices(2, {"a": IBin("+", IVar("u0"), IConst(1))}), kernel, {"a": "t"},
                           {"t": (2, 4)}, lambda b: 4, {}, [], {})


if __name__ == "__main__":
    unittest.main()
