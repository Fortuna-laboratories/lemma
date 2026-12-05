"""The running sum over 1,000 rows, as nvcc -O3 wrote it (unrolled 8 times), against its spec."""
import os, sys, time
os.environ["LEMMA_LLM"] = "0"
import ptx, vc, prover_patch
from ints import var, const
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum

N, W = 1000, 256
t, c, j, m, tx = IVar("t"), IVar("c"), IVar("j"), IVar("m"), IVar("tx")
spec = Program([Input("x", (N, W))], [Input("ret", (N, W))] and [Def("ret", ("t", "c"), (N, W), Sum("j", IBin("+", t, IConst(1)), Read("x", (j, c))))], ["ret"])

kernel = ptx.read(open(sys.argv[1] if len(sys.argv) > 1 else "k/cumsum.ptx").read())
M = var("m"); TX = var("tx")
loop = vc.Loop(head="$L__BB0_1", var="m", trips=125,
               ints={"%r17": const(8) * M,
                     "%rd8": var("@x") + const(4) * TX + const(4096) + const(8192) * M,
                     "%rd7": var("@ret") + const(4) * TX + const(4096) + const(8192) * M},
               floats={"%r18": Sum("j", IBin("*", IConst(8), m), Read("x", (j, tx)))})
t0 = time.time()
rep = vc.verify(kernel, spec, grid=(1,), block=(W,), names={"cumsum_param_0": "ret", "cumsum_param_1": "x"}, loops=[loop])
for name, got, ok in rep.int_checks:
    print(("ok  " if ok else "BAD ") + name)
print(len(rep.float_vcs), "float conditions:")
for name, vars_, shape_, got, want in rep.float_vcs[:4]:
    print("  ", name, vars_, shape_)
for name, res, a, b in rep.result:
    print(f"  {name:12s} Bend derived the claim: {res.ok and res.claim is not None}   {'' if res.ok else res.reason[:80]}")
print(f"{time.time()-t0:.1f}s")
