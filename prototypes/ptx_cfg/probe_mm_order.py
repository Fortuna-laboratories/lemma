import os
os.environ["LEMMA_LLM"] = "0"
import vc, prover_patch
from lemma import core
from lemma.core import *
N = 256
A_, B_ = Input("A", (N, N)), Input("B", (N, N))
spec = Program([A_, B_], [], [])
m, k, tx, by, bx = IVar("m"), IVar("k"), IVar("tx"), IVar("by"), IVar("bx")
one = lambda e, n: e if n == 0 else IBin("+", one(e, n - 1), IConst(1))
def case(rowi, coli, n, label):
    t = lambda kk: Mul(Read("A", (rowi, kk)), Read("B", (kk, coli)))
    base = IBin("*", IConst(16), m)
    want = Sum("k", one(base, n), t(k))
    got = Sum("k", base, t(k))
    for q in range(n): got = Add(got, t(one(base, q)))
    r, a, b = vc._flat(spec, [("s", ("m", "by", "bx", "tx"), (16, 16, 16, 256), got, want)], 600)
    print(f"{label}, {n} terms: {r.ok and r.claim is not None}  {r.reason[:80]}")
plain_r, plain_c = IVar("by"), IVar("bx")
dig_r = IBin("+", IBin("//", tx, IConst(16)), IBin("*", IConst(16), by))
dig_c = IBin("+", IBin("%", tx, IConst(16)), IBin("*", IConst(16), bx))
case(plain_r, plain_c, 2, "rows by, columns bx")
case(dig_r, dig_c, 2, "rows tx//16 + 16 by")
case(plain_r, plain_c, 16, "rows by, columns bx")
