"""Integer certificates behind the CUDA parity blockers: each proved shape against PTX's
meaning lane by lane and in Bend, and a near miss of each refused (by Bend, or by Python
before Bend is asked). Run as a script, as test_bitproof.py is."""
import itertools
import random

import bitproof as bp
import ints
import literal
from symbolic import I

V = lambda n: ("var", n)
C = lambda v: ("c", v)
tx, bx = V("tx"), V("bx")
DEPS = bp.libraries("NatLt", "NatLe", "NatRing", "Lemmas", "Prelude", "Magic")
IMPORTS = bp.BIT_IMPORTS + bp.MAGIC_IMPORT + bp.RING_IMPORT


def lanes(b):
    return (dict(zip(b, v)) for v in itertools.product(*[range(n) for n in b.values()]))


def proved(name, t, b, want=None):
    """The law, checked lane by lane against PTX's meaning, then by Bend."""
    text, plain, w = bp.law(name, t, b)
    for env in lanes(b):
        assert bp.evaluate(t, env) == bp.evaluate(plain, env), (name, env)
    if want is not None:
        assert plain == want, (name, bp.render_arith(plain))
    bp.check_bend(IMPORTS + text, DEPS, 60)
    print(f"  proved {name}: {bp.render_arith(plain)}")
    return text, plain


def refused_by_bend(text, why):
    try:
        bp.check_bend(IMPORTS + text, DEPS, 60)
    except bp.NoProof as exc:
        assert "Bend rejected" in str(exc), exc
        print("  refused by Bend:", why)
        return
    raise AssertionError(f"Bend accepted {why}")


def refused_in_python(t, b, fragment, why):
    try:
        bp.law("no", t, b)
    except bp.NoProof as exc:
        assert fragment in str(exc), exc
        print("  refused in Python:", why)
        return
    raise AssertionError(f"accepted {why}")


def tamper(text, old, new):
    head, body = text.split("\n\ndef ", 1)
    assert head.count(old) == 1, (old, head)
    return head.replace(old, new) + "\n\ndef " + body


def header_ok(name, t, b, text):
    """check_symbolic's gate: the statement regenerated from the law's own premises."""
    _, plain, w = bp.law(name, t, b)
    goal, params = bp._checked_statement(name, t, plain, b, w)
    return text.startswith(goal + f"def {name}({', '.join(params)}):\n")


# -- 1. Bend's stack: literal arithmetic near SMALL deep inside a certificate -------------
print("stack depth (step-df5c20d80fdb launch 1):")
i = ("wrap", ("add", ("wrap", ("mul", bx, C(128))), tx))
M = 2454267027                                        # -1840700269: i / 3584 and i / 28
X = ("wrap", ("add", ("mulhi", i, M), i))
step_b = {"bx": 112, "tx": 128}
plain_i = ("add", ("mul", bx, C(128)), tx)
q28 = ("wrap", ("add", ("shr", ("sext", X), 4), ("shr", X, 31)))      # i / 28 with its sign bit
text, _ = proved("q28", q28, step_b, ("div", plain_i, 28))
proved("r28", ("sub", i, ("wrap", ("mul", q28, C(28)))), step_b, ("mod", plain_i, 28))
proved("zero_sum", ("add", ("shr", X, 31), ("shr", X, 31)), step_b)
# 112 * 128 is now a constant fact, not a unary computation; the fact must be true
assert "c_mul_112_128: {Nat.mul(112n, 128n) == 14336n : Nat}" in text
bad = tamper(text, "c_mul_112_128: {Nat.mul(112n, 128n) == 14336n : Nat}",
             "c_mul_112_128: {Nat.mul(112n, 128n) == 14335n : Nat}")
assert header_ok("q28", q28, step_b, text) and not header_ok("q28", q28, step_b, bad)
print("  refused in Python: a false constant fact c_mul_112_128 (the regenerated statement differs)")
try:
    bp.Writer({}).k_lt(5000, 3000)
    raise AssertionError("a false constant comparison was stated")
except bp.NoProof:
    print("  refused in Python: the constant fact 5000 < 3000")
refused_by_bend(tamper(text, "== io(0n, Nat.add(Nat.mul(bx, 128n), tx), 28n) : Nat}",
                       "== io(0n, Nat.add(Nat.mul(bx, 128n), tx), 27n) : Nat}"), "i / 28 claimed as i // 27")

# -- 2. Remainders: a quotient of several terms, 16-bit, after a shifted magic -----------
print("remainders (WIDE, d0319c24, temporal_conv, fused image_resnet):")
wide_i = ("wrap", ("add", ("wrap", ("shl", bx, 4)), tx))
wide = ("sub", wide_i, ("and", ("wrap", ("add", wide_i, ("shr", wide_i, 31))), (1 << 32) - 2))
proved("wide", wide, {"bx": 8, "tx": 16}, ("mod", ("add", ("mul", bx, C(16)), tx), 2))
refused_in_python(("sub", wide_i, ("wrap", ("shl", ("shr", wide_i, 2), 1))), {"bx": 8, "tx": 16},
                  "not a remainder", "i - (i // 4) 2 as a remainder")
y = ("shr", tx, 2)                                    # 16-bit: y - 5 ((205 y) >> 10) = y % 5
tc = ("sub", y, ("mul", ("shr", ("mul", y, C(205)), 10), C(5)))
proved("tc", tc, {"tx": 256}, ("mod", ("div", tx, 4), 5))
# 204 is no magic number for 5 at this range: (204 y) >> 10 is not y // 5, so no remainder
refused_in_python(("sub", y, ("mul", ("shr", ("mul", y, C(204)), 10), C(5))), {"tx": 256},
                  "not a remainder", "y - 5 ((204 y) >> 10) as y % 5")
assert any(bp.evaluate(("shr", ("mul", y, C(204)), 10), {"tx": v}) != (v // 4) // 5 for v in range(256))
ir_q = ("shr", ("shr", ("mul", ("shr", tx, 1), C(18725)), 16), 1)   # (tx // 2) // 7, two shifts
text, _ = proved("ir_r", ("sub", tx, ("mul", ir_q, C(14))), {"tx": 1568}, ("mod", tx, 14))
refused_by_bend(tamper(text, "== io(1n, tx, 14n) : Nat}", "== io(1n, tx, 12n) : Nat}"), "tx % 14 claimed as tx % 12")
d03 = ("sub", ("and", tx, 255), ("and", ("wrap", ("add", ("and", tx, 255), ("and", ("shr", tx, 13), 3))), 252))
proved("d03", d03, {"tx": 12}, ("mod", tx, 4))

# -- 3. Masks above CALC and SMALL ------------------------------------------------------
print("masks (decode write_cache, codex transformer_encoder):")
q = ("shr", ("sext", ("wrap", ("add", tx, ("shr", ("shr", ("sext", tx), 31), 27)))), 5)
dec = ("sub", q, ("and", ("wrap", ("add", q, ("shr", q, 31))), 67108862))
proved("dec", dec, {"tx": 8192}, ("mod", ("div", tx, 32), 2))
proved("hi_mask", ("and", ("wrap", ("shl", tx, 4)), 0xFFFF0), {"tx": 4096})
refused_in_python(("and", tx, 0x7FFFF), {"tx": 1 << 20}, "not idle", "a mask above SMALL that truncates")

# -- 4. Disjoint-bit or ------------------------------------------------------------------
print("or (TILED, TILED_2D, temporal_conv):")
tiled = ("or", ("wrap", ("mul", ("shr", tx, 2), C(12))), ("and", tx, 3))
proved("tiled", tiled, {"tx": 256})
refused_in_python(("or", ("wrap", ("mul", ("shr", tx, 2), C(6))), ("and", tx, 3)), {"tx": 256},
                  "not an addition", "(tx // 4) 6 | tx % 4 (bit 1 overlaps)")
r16 = ("or", ("wrap", ("shl", ("shr", tx, 2), 3)), ("and", tx, 3))
field = ("and", ("wrap", ("shl", bx, 2)), 4)
for name, t in (("t2d", ("or", r16, field)), ("t2d_swap", ("or", field, r16))):
    text, _ = proved(name, t, {"tx": 16, "bx": 4})
refused_in_python(("or", r16, ("and", ("wrap", ("shl", bx, 2)), 12)), {"tx": 16, "bx": 4},
                  "not an addition", "an inserted field two bits wide over a one-bit gap")
weak = tamper(text, "f_orinsl2_1: @x: Nat -> @y: Nat -> @b: Nat -> {Nat.is_lt(y, 4n)",
              "f_orinsl2_1: @x: Nat -> @y: Nat -> @b: Nat -> {Nat.is_lt(y, 8n)")
refused_by_bend(weak, "f_orinsl at a low part below 8 (a different instance than the proof uses)")
assert header_ok("t2d_swap", ("or", field, r16), {"tx": 16, "bx": 4}, text)
assert not header_ok("t2d_swap", ("or", field, r16), {"tx": 16, "bx": 4}, weak)
print("  refused in Python: the false instance f_orinsl2_1 at y < 8 (the regenerated statement differs)")
proved("tc_or", ("or", ("wrap", ("add", ("wrap", ("mul", ("shr", tx, 4), C(28))),
                                  ("and", ("wrap", ("shl", tx, 2)), 1020))), ("and", tx, 3)), {"tx": 256})

# -- 5. rem/div by a constant (SIZED[n=5]: i % n with int n = 5) --------------------------
print("rem.s32 / div.s32 by a constant:")
si = ("wrap", ("add", ("wrap", ("mul", bx, C(5))), tx))
text, _ = proved("srem", ("srem", si, C(5)), {"bx": 2, "tx": 5}, ("mod", ("add", ("mul", bx, C(5)), tx), 5))
proved("sdiv", ("sdiv", si, C(5)), {"bx": 2, "tx": 5})
proved("urem", ("urem", si, C(3)), {"bx": 2, "tx": 5})
refused_by_bend(tamper(text, "== io(1n, Nat.add(Nat.mul(bx, 5n), tx), 5n) : Nat}",
                       "== io(1n, Nat.add(Nat.mul(bx, 5n), tx), 4n) : Nat}"), "i % 5 claimed as i % 4")
a = V("a")
refused_in_python(("srem", a, C(5)), {"a": (1 << 31) + 1}, "is false", "a dividend bound past 2^31")
assert bp.evaluate(("srem", a, C(5)), {"a": (1 << 31) + 1}) != ((1 << 31) + 1) % 5
refused_in_python(("srem", a, ("wrap", ("add", a, C(1)))), {"a": 8}, "not a positive constant",
                  "a remainder by a variable")

# -- 6. ints' normal form (trusted: brute force) ------------------------------------------
print("ints normal form:")
R = ints.Ranges({"bx": (0, 111), "tx": (0, 127)})
pi = ints.var("bx") * ints.const(128) + ints.var("tx")
e = (ints.div(pi, 3584, R) * ints.const(128) + ints.mod(ints.div(pi, 28, R), 128, R)) * ints.const(28) + ints.mod(pi, 28, R)
assert ints.normal(e, R) == pi, e                     # step's store index is i
assert ints.div(ints.div(pi, 2, R), 7, R) == ints.div(pi, 14, R)   # div: one quotient
rng = random.Random(7)


def value(p, env):
    tot = 0
    for mono, k in p.terms:
        v = k
        for at in mono:
            if at.kind == "var":
                v *= env[at.name]
            elif at.kind == "div":
                v *= value(at.arg, env) // at.c
            else:
                v *= value(at.arg, env) % at.c
        tot += v
    return tot


bad = fired = 0
for trial in range(4000):
    n = rng.randrange(1, 30)
    R1 = ints.Ranges({"a": (0, n - 1), "b": (0, 6)})
    p = ints.var("a") * ints.const(rng.choice([1, 2, 3, 6])) + ints.var("b") + ints.const(rng.randrange(5))
    c1, c2, k = rng.randrange(2, 9), rng.randrange(2, 9), rng.randrange(1, 4)
    for raw, f in ((ints.div(ints.div(p, c1, R1), c2, R1), lambda v, b: (v // c1) // c2),
                   (ints.div(p, c1, R1) * ints.const(c1 * k) + ints.mod(p, c1, R1) * ints.const(k), lambda v, b: k * v),
                   (ints.div(ints.div(p, c1, R1) + ints.var("b"), c2, R1), lambda v, b: (v // c1 + b) // c2),
                   (ints.mod(ints.div(p, c1, R1), c2, R1) * ints.const(c1) + ints.div(p, c1 * c2, R1) * ints.const(c1 * c2)
                    + ints.mod(p, c1, R1), lambda v, b: v)):
        got = ints.normal(raw, R1)
        fired += got != raw
        for av in range(n):
            for bv in range(7):
                env = {"a": av, "b": bv}
                bad += value(got, env) != f(value(p, env), bv)
assert bad == 0 and fired > 4000, (bad, fired)
print(f"  ints.normal rewrote {fired} of 16000 forms; every one evaluates as Python's // and %")

# -- 7. The VC's polynomial (literal.LitTerms) matches what Bend proves ---------------------
print("VC polynomials:")
R2 = ints.Ranges({"bx": (0, 7), "tx": (0, 15)})
dom = literal.LitTerms(R2)
xi = I(ints.var("bx") * ints.const(16) + ints.var("tx"), 32, ("var", "x"))
yi = I(ints.var("bx") * ints.const(16) + ints.div(ints.var("tx"), 2, R2) * ints.const(2), 32, ("var", "y"))
assert dom._remainder(xi, yi) == ints.mod(ints.var("tx"), 2, R2)       # (i // 2) 2 has two terms
yi3 = I(ints.var("bx") * ints.const(16) + ints.div(ints.var("tx"), 2, R2) * ints.const(4), 32, ("var", "y"))
assert dom._remainder(xi, yi3) is None                                   # not (i // c) c
L = ints.div(ints.var("tx"), 4, R2) * ints.const(8) + ints.mod(ints.var("tx"), 4, R2)
assert dom._inserted(L, ints.mod(ints.var("bx"), 2, R2) * ints.const(4)) is not None
assert dom._inserted(L, ints.mod(ints.var("bx"), 4, R2) * ints.const(4)) is None        # overlaps bit 3
# cvt.u64.u32 of a negative immediate is its unsigned word; any other use still refuses
w = dom.cvt("u64", "u32", literal.Pending("imm", 32, 2454267027))
assert w.p == ints.const(2454267027) and w.t == ("c", 2454267027)
for bad in (lambda: dom.cvt("u64", "u32", literal.Pending("mulhi", 32, 2454267027)),
            lambda: dom.cvt("s32", "u32", literal.Pending("imm", 32, 2454267027))):
    try:
        bad()
        raise AssertionError("a negative immediate was read outside its shapes")
    except literal.symbolic.Unknown:
        pass
print("  multi-term remainder, disjoint inserted field, unsigned immediate; near misses refused")

# ints.normal on random nested expressions (div, mod, sums, the rejoin shape) by evaluation
def gen(depth, Rr):
    r = rng.random()
    if depth == 0 or r < 0.2:
        n = rng.choice("ab")
        return (ints.var(n), lambda e, n=n: e[n]) if rng.random() < 0.7 else (lambda c: (ints.const(c), lambda e: c))(rng.randrange(9))
    op = rng.choice(["add", "mul", "div", "mod", "rejoin"])
    p, f = gen(depth - 1, Rr)
    c = rng.randrange(2, 13)
    if op == "div":
        return ints.div(p, c, Rr), (lambda e: f(e) // c)
    if op == "mod":
        return ints.mod(p, c, Rr), (lambda e: f(e) % c)
    if op == "rejoin":
        k = rng.randrange(1, 5)
        return ints.div(p, c, Rr) * ints.const(c * k) + ints.mod(p, c, Rr) * ints.const(k), (lambda e: k * f(e))
    q, g = gen(depth - 1, Rr)
    return (p + q, lambda e: f(e) + g(e)) if op == "add" else (p * ints.const(c), lambda e: f(e) * c)


R3 = ints.Ranges({"a": (0, 23), "b": (0, 9)})
n = rewritten = 0
for trial in range(1500):
    p, f = gen(4, R3)
    q = ints.normal(p, R3)
    n += 1
    rewritten += len(q.terms) < len(p.terms)
    for av in range(24):
        for bv in range(10):
            env = {"a": av, "b": bv}
            assert value(q, env) == f(env) == value(p, env), (p, q, env)
assert rewritten > 50, rewritten
print(f"  ints.normal on {n} random nested expressions ({rewritten} shortened): every one evaluates as before")
print("ok")
