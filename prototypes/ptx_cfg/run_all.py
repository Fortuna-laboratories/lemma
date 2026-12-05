"""Every running-sum PTX here against one spec; invariants given by hand (the proposer's job)."""
import os, sys, time
os.environ["LEMMA_LLM"] = "0"
import ptx, vc, prover_patch
from ints import var, const, Unknown
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum

N, W = 1000, 256
t, c, j, m, tx = IVar("t"), IVar("c"), IVar("j"), IVar("m"), IVar("tx")
spec = Program([Input("x", (N, W))], [Def("ret", ("t", "c"), (N, W), Sum("j", IBin("+", t, IConst(1)), Read("x", (j, c))))], ["ret"])
M, TX = var("m"), var("tx")
def ptr(buf, start, step): return var("@" + buf) + const(4) * TX + const(start) + const(step) * M
def running(k): return Sum("j", IBin("*", IConst(k), m), Read("x", (j, tx)))

CASES_0 = vc.Loop("$L__BB0_1", "m", 125, {"%r17": const(8) * M, "%rd8": ptr("x", 4096, 8192), "%rd7": ptr("ret", 4096, 8192)}, {"%r18": running(8)})
CASES = [
  ("as written, index bumped, while, break, condition (one PTX)", "k/cumsum.ptx",
   vc.Loop("$L__BB0_1", "m", 125, {"%r17": const(8) * M, "%rd8": ptr("x", 4096, 8192), "%rd7": ptr("ret", 4096, 8192)}, {"%r18": running(8)})),
  ("pointer bumped", "variants1000/v2.ptx",
   vc.Loop("$L__BB0_1", "m", 125, {"%r17": const(8) * M, "%rd7": ptr("x", 0, 8192), "%rd6": ptr("ret", 0, 8192)}, {"%r18": running(8)})),
  ("two rows at a time", "variants1000/v5.ptx",
   vc.Loop("$L__BB0_1", "m", 125, {"%r18": const(8) * M, "%rd8": ptr("x", 4096, 8192), "%rd7": ptr("ret", 4096, 8192)}, {"%r19": running(8)})),
  ("nested: blocks of 8 rows", "variants1000/v7.ptx",
   vc.Loop("$L__BB0_1", "m", 63, {"%r33": const(2) * M, "%rd8": ptr("x", 8192, 16384), "%rd7": ptr("ret", 8192, 16384)}, {"%r34": running(16)})),
  ("WRONG: stores the sum before adding", "wrong/exclusive.ptx",
   vc.Loop("$L__BB0_1", "m", 125, {"%r17": const(8) * M, "%rd7": ptr("x", 4096, 8192), "%rd8": ptr("ret", 4096, 8192)}, {"%r18": running(8)})),
  ("WRONG: 992 rows", "wrong/short.ptx",
   vc.Loop("$L__BB0_1", "m", 62, {"%r33": const(16) * M, "%rd8": ptr("x", 8192, 16384), "%rd7": ptr("ret", 8192, 16384)}, {"%r34": running(16)})),
  ("WRONG: adds twice each row", "wrong/doubled.ptx", CASES_0),
  ("WRONG invariant (one term too many)", "k/cumsum.ptx",
   vc.Loop("$L__BB0_1", "m", 125, {"%r17": const(8) * M, "%rd8": ptr("x", 4096, 8192), "%rd7": ptr("ret", 4096, 8192)},
           {"%r18": Sum("j", IBin("+", IBin("*", IConst(8), m), IConst(1)), Read("x", (j, tx)))})),
]
for name, path, loop in CASES:
    t0 = time.time()
    try:

        kernel = ptx.read(open(path).read())
        rep = vc.verify(kernel, spec, grid=(1,), block=(W,), names={"cumsum_param_0": "ret", "cumsum_param_1": "x"}, loops=[loop])
        bad = [n for n, r, a, b in rep.result if not (r.ok and r.claim)]
        verdict = "PROVED" if not bad else f"refused: Bend did not derive {bad}"
        detail = f"{sum(ok for _, _, ok in rep.int_checks)} integer checks, {len(rep.result)} float claims"
    except Unknown as e:
        verdict, detail = "refused", str(e)[:110]
    print(f"{verdict:8s} {name}  [{time.time()-t0:.1f}s]  {detail}")
