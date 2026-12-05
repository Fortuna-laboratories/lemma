"""Does Lemma's index prover close the join? Read A at the bit stage's output index against
the spec's index, through prove.check (strict)."""
import os
os.environ["LEMMA_LLM"] = "0"; os.environ["LEMMA_STRICT"] = "1"
from lemma import prove
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read
import bitproof as bp

def ie(t):
    op = t[0]
    if op == "var": return IVar(t[1])
    if op == "c": return IConst(t[1])
    if op in ("add", "mul"): return IBin("+" if op == "add" else "*", ie(t[1]), ie(t[2]))
    if op in ("div", "mod"): return IBin("//" if op == "div" else "%", ie(t[1]), IConst(t[2]))
    raise ValueError(op)

V = lambda n: ("var", n)
tx, by = V("tx"), V("by")
a_el = ("wrap", ("add", ("or", ("and", tx, 15), ("wrap", ("shl", by, 12))), ("and", ("wrap", ("shl", tx, 4)), 16128)))
_, arith, _ = bp.law("x", a_el, {"tx": 256, "by": 16})
e = ie(arith)
A = Input("A", (256, 256))
spec = Program([A], [Def("y", ("by", "tx"), (16, 256), Read("A", (IBin("+", IBin("*", IConst(16), IVar("by")), IBin("//", IVar("tx"), IConst(16))), IBin("%", IVar("tx"), IConst(16)))))], ["y"])
cand = Program([A], [Def("y", ("by", "tx"), (16, 256), Read("A", (IBin("//", e, IConst(256)), IBin("%", e, IConst(256)))))], ["y"])
r = prove.check(spec, cand, timeout=300)
print("bit stage output:", bp.render_arith(arith))
print("join proved by Lemma's prover:", r.ok and r.claim is not None, "|", r.reason[:200])
