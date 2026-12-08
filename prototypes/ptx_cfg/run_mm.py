"""The tiled matrix product (256 x 256, tiles of 16, shared memory, two barriers per tile)
as nvcc -O3 wrote it, against C = A B. Invariants given by hand."""
import os, time
os.environ["LEMMA_LLM"] = "0"
import ptx, vc, prover_patch
from ints import var, const, Unknown
from lemma import core
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum, Mul

N, T = 256, 16
i, jj, k = IVar("i"), IVar("j"), IVar("k")
spec = Program([Input("A", (N, N)), Input("B", (N, N))],
               [Def("C", ("i", "j"), (N, N), Sum("k", N, Mul(Read("A", (i, k)), Read("B", (k, jj)))))], ["C"])
M, TX, BX, BY = var("m"), var("tx"), var("bx"), var("by")
m, tx, bx, by, q = IVar("m"), IVar("tx"), IVar("bx"), IVar("by"), IVar(vc.ELEM)
row, col = IBin("//", tx, IConst(16)), IBin("%", tx, IConst(16))
d = lambda e, c: IBin("//", e, IConst(c))
r = lambda e, c: IBin("%", e, IConst(c))
plus = lambda a, b: IBin("+", a, b)
times = lambda c, a: IBin("*", IConst(c), a)
# after the first barrier of tile m: a holds A's rows of this block's strip, columns 16m.., b B's;
# at element q (vc.ELEM), an expression vc substitutes each element read or stored into
shared = {1: {"_ZZ2mmE1a": Read("A", (plus(times(16, by), d(q, 16)), plus(times(16, m), r(q, 16)))),
              "_ZZ2mmE1b": Read("B", (plus(times(16, m), d(q, 16)), plus(times(16, bx), r(q, 16))))}}
loop = vc.Loop("$L__BB0_1", "m", T,
    ints={"%r73": M},                                             # %r72 and %rd12 below
    floats={"%r74": Sum("k", times(16, m), Mul(Read("A", (plus(times(16, by), row), k)), Read("B", (k, plus(times(16, bx), col)))))},
    post="%after1", shared=shared)
kernel = ptx.read(open(os.environ.get("PTX", "k/mm.ptx")).read())
# the integer registers in terms of the thread's row and column, as the proposer writes them
from ints import Ranges, div, mod
R = Ranges({"tx": (0, 255)})
ROW, COL = div(TX, 16, R), mod(TX, 16, R)
loop.ints["%r72"] = const(16) * BX + COL + const(256) * ROW + const(4096) * M
A_COL = ROW if os.environ.get("TRANSPOSED") else COL      # the transposed kernel reads row where it should read col
loop.ints["%rd12"] = var("@A") + const(4) * (const(4096) * BY + A_COL + const(256) * ROW) + const(64) * M
t0 = time.time()
try:
    rep = vc.verify(kernel, spec, grid=(16, 16), block=(256,), names={"mm_param_0": "C", "mm_param_1": "A", "mm_param_2": "B"}, loops=[loop])
    for name, got, ok in rep.int_checks:
        print(("ok  " if ok else "BAD ") + name)
    for name, res, a, b in rep.result:
        print(f"  {name:14s} Bend derived the claim: {res.ok and res.claim is not None}   {'' if res.ok else res.reason[:90]}")
        if not res.ok and os.environ.get("SHOW"):
            print(core.print_program(a)); print(core.print_program(b)); print(res.output[:1500])
except Unknown as e:
    print("refused:", e)
print(f"{time.time() - t0:.1f}s")
