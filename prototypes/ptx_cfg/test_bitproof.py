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

# nvcc's signed division by a constant (examples/.lemma/embed-*): for `int i`, i / 896 is
# mul.hi.s32 by -1840700269 (the word M below), the dividend added back, shr.s32 9 plus the
# sign bit; i % 896 is i - (i / 896) * 896. i / 1024 is the sign-shift form. Not written to
# Generated.bend.
M = 2454267027
i = ("wrap", ("add", ("wrap", ("mul", by, C(256))), tx))


def quotient(m, a=i, shift=9):
    added = ("wrap", ("add", ("mulhi", a, m), a))
    return ("wrap", ("add", ("shr", ("sext", added), shift), ("shr", added, 31)))


def remainder(q, a=i, d=896):
    return ("sub", a, ("wrap", ("mul", q, C(d))))


def lanes(t, b):
    return (dict(zip(b, v)) for v in itertools.product(*[range(n) for n in b.values()]))


def proved(name, t, b):
    """The law, checked lane by lane against PTX's meaning, then by Bend."""
    text, arith, w = bp.law(name, t, b)
    for env in lanes(t, b):
        assert bp.evaluate(t, env) == bp.evaluate(arith, env), (name, env)
    bp.check_bend(bp.BIT_IMPORTS + bp.MAGIC_IMPORT + text, MAGIC_DEPS, 60)
    return text, arith


def refused(text, why):
    try:
        bp.check_bend(bp.BIT_IMPORTS + bp.MAGIC_IMPORT + text, MAGIC_DEPS, 60)
    except bp.NoProof as exc:
        assert "Bend rejected" in str(exc), exc
        print("  refused by Bend:", why)
        return
    raise AssertionError(f"Bend accepted {why}")


def statement(text):
    head, body = text.split("\n\ndef ", 1)
    return head, "\n\ndef " + body


MAGIC_DEPS = bp.libraries("NatLt", "NatLe", "NatRing", "Lemmas", "Prelude", "Magic")
b = {"by": 84, "tx": 256}                  # the shipped launch: 84 blocks of 256
plain_i = ("add", ("mul", ("var", "by"), C(256)), tx)
q_text, q_arith = proved("div896", quotient(M), b)
assert q_arith == ("div", plain_i, 896), q_arith
r_text, r_arith = proved("mod896", remainder(quotient(M)), b)
assert r_arith == ("mod", plain_i, 896), r_arith
print("i / 896 :", bp.render_arith(q_arith), "| i % 896 :", bp.render_arith(r_arith))
shifted = ("wrap", ("add", i, ("shr", ("shr", ("sext", i), 31), 22)))
q1024 = ("shr", ("sext", shifted), 10)
r1024 = ("sub", i, ("and", shifted, (1 << 32) - 1024))
assert proved("div1024", q1024, b)[1] == ("div", plain_i, 1024)
assert proved("mod1024", r1024, b)[1] == ("mod", plain_i, 1024)
print("i / 1024, i % 1024 (sign-shift form): proved")
# a non-negative multiplier (mul.hi.s32 alone, then the sign bit): i / 3 with no shift
# (1431655766), with its remainder, and MagicUse.bend's i / 196 (1402438301, shr.s32 6)
def positive(m, shift):
    hi = ("mulhi", i, m)
    q = ("shr", ("sext", hi), shift) if shift else hi
    return ("wrap", ("add", q, ("shr", hi, 31)))


assert proved("div3", positive(1431655766, 0), b)[1] == ("div", plain_i, 3)
assert proved("mod3", remainder(positive(1431655766, 0), d=3), b)[1] == ("mod", plain_i, 3)
assert proved("div196", positive(1402438301, 6), b)[1] == ("div", plain_i, 196)
print("i / 3, i % 3 and i / 196 (non-negative multipliers): proved")
# M + 1 is also a magic number for 896 below 2^31: it proves too
assert proved("div896_m1", quotient(M + 1), b)[1] == ("div", plain_i, 896)
# every non-negative int: a < 2^31 (the whole range Magic.bend's premises allow here)
a = ("var", "a")
for name, t, want in (("q_all", quotient(M, a), ("div", a, 896)), ("r_all", remainder(quotient(M, a), a), ("mod", a, 896))):
    text, arith, _ = bp.law(name, t, {"a": 1 << 31})
    assert arith == want, arith
    bp.check_bend(bp.BIT_IMPORTS + bp.MAGIC_IMPORT + text, MAGIC_DEPS, 60)
print("i / 896 and i % 896 for every 0 <= i < 2^31: proved")

# Wrong: each defect is wrong on some lane, and refused.
print("negatives:")
# a wrong divisor: the true certificate, claiming 895
head, body = statement(q_text)
assert head.count("896n) : Nat}") == 1
refused(head.replace("896n) : Nat}", "895n) : Nat}") + body, "i / 896 claimed as i // 895")
assert any(bp.evaluate(quotient(M), env) != bp.evaluate(("div", plain_i, 895), env) for env in lanes(None, b))
# a wrong multiplier: M - 1 is wrong at i = 896, so no a // d form; and with M's proof
# Bend refuses another multiplier in the claim (one the law already declares: no new binder)
assert bp.evaluate(quotient(M - 1), {"by": 3, "tx": 128}) == 0       # i = 896
assert bp.law("wrong_m", quotient(M - 1), b)[1] != ("div", plain_i, 896)
binders, goal = head.rsplit("\n", 1)
assert f"N{M})" in goal and "  for ~N2147483648: Nat" in binders
refused(binders + "\n" + goal.replace(f"N{M})", "N2147483648)") + body, f"the multiplier 2^31 with {M}'s proof")
# a dividend past the int range: 2^31 + 5 is negative as an int, and the bound is refused
assert bp.evaluate(quotient(M, a), {"a": (1 << 31) + 5}) != ((1 << 31) + 5) // 896
for t in (quotient(M, a), remainder(quotient(M, a), a)):
    try:
        bp.law("past", t, {"a": (1 << 31) + 1})
        raise AssertionError("a dividend past 2^31 was accepted")
    except bp.NoProof as exc:
        assert "is false" in str(exc), exc
print("  refused in Python: a bound past 2^31 (a premise of f_mulhis)")
qa_text = bp.law("q_all", quotient(M, a), {"a": 1 << 31})[0]
head, body = statement(qa_text)
bound = "  for +h_a: {Nat.is_lt(a, N2147483648)"
assert head.count(bound) == 1 and "  for ~N4294967296: Nat" in head
refused(head.replace(bound, "  for +h_a: {Nat.is_lt(a, N4294967296)") + body, "the dividend bound raised to 2^32")
# a remainder by the wrong constant: i - (i / 896) * 895 is no remainder. It is the natural
# number i // 896 + i % 896 (bitproof's difference rule proves that), never i % 896
wrong_r = ("sub", i, ("wrap", ("mul", quotient(M), C(895))))
text, arith, w = bp.law("wrong_r", wrong_r, b)
assert arith != ("mod", plain_i, 896) and "f_qr" in text, arith
for env in itertools.islice(lanes(None, b), 0, None, 97):
    assert bp.evaluate(wrong_r, env) == bp.evaluate(arith, env), env
head, body = statement(text)
claim = f"== {w.r(arith)} : Nat}}"
assert head.count(claim) == 1
try:
    bp.check_bend(bp.BIT_IMPORTS + bp.MAGIC_IMPORT + bp.RING_IMPORT
                  + head.replace(claim, f"== {w.r(('mod', plain_i, 896))} : Nat}}") + body, MAGIC_DEPS, 60)
    raise AssertionError("Bend accepted i - (i / 896) * 895 as i % 896")
except bp.NoProof as exc:
    assert "Bend rejected" in str(exc), exc
print("  refused by Bend: i - (i / 896) * 895 claimed as i % 896 (it is i // 896 + i % 896)")
