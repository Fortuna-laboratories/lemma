"""The two index terms written by hand in bend/TileA.bend, now generated."""
import itertools
import bitproof as bp
V = lambda n: ("var", n); C = lambda v: ("c", v)
tx, by = V("tx"), V("by")
row = ("and", ("wrap", ("shl", tx, 4)), 16128)
a_el = ("wrap", ("add", ("or", ("and", tx, 15), ("wrap", ("shl", by, 12))), row))
cases = {"row_offset": (row, {"tx": 256}), "a_element": (a_el, {"tx": 256, "by": 16})}
out = ["import Base", "import ../../../lemma/bend/Lemmas.bend as Lem", "import ./NatLt.bend as Lt", "import ./NatLe.bend as Le", ""]
for name, (t, b) in cases.items():
    text, arith, w = bp.law(name, t, b)
    print(name, ":", bp.render_arith(arith), "| constant facts:", [n for n, _ in w.facts])
    # the arithmetic computes what the instructions do, at every lane (a reader test, not the proof)
    for env in (dict(zip(b, v)) for v in itertools.product(*[range(n) for n in b.values()])):
        assert bp.evaluate(t, env) == bp.evaluate(arith, env)
    bp.check_bend(bp.BIT_IMPORTS + text, bp.libraries("NatLt", "NatLe"), 30)
    out.append(text)
open("bend/Generated.bend", "w").write("\n".join(out))
