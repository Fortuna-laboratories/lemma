"""The row sum (8 rows of 784, 2 blocks of 4 threads), nvcc -O3: unrolled 16 times, the
store after the loop. Invariants given by hand."""
import os, time
os.environ["LEMMA_LLM"] = "0"
import ptx, vc, prover_patch
from ints import var, const, Unknown
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum

B, L = 8, 784
b, j, m = IVar("b"), IVar("j"), IVar("m")
spec = Program([Input("x", (B, L))], [Def("ret", ("b",), (B,), Sum("j", L, Read("x", (b, j))))], ["ret"])
M, ROW = var("m"), const(4) * var("bx") + var("tx")
row = IBin("+", IBin("*", IConst(4), IVar("bx")), IVar("tx"))
loop = vc.Loop("$L__BB0_1", "m", 49,
               ints={"%r37": const(16) * M, "%rd9": var("@x") + const(4 * 784) * ROW + const(32) + const(64) * M},
               floats={"%r38": Sum("j", IBin("*", IConst(16), m), Read("x", (row, j)))}, post="%after1")
t0 = time.time()
try:
    rep = vc.verify(ptx.read(open("k/rowsum.ptx").read()), spec, grid=(2,), block=(4,),
                    names={"rowsum_param_0": "ret", "rowsum_param_1": "x"}, loops=[loop])
    for name, got, ok in rep.int_checks:
        print(("ok  " if ok else "BAD ") + name)
    for name, res, a, bb in rep.result:
        print(f"  {name:14s} Bend derived the claim: {res.ok and res.claim is not None}   {'' if res.ok else res.reason[:90]}")
except Unknown as e:
    print("refused:", e)
print(f"{time.time() - t0:.1f}s")
