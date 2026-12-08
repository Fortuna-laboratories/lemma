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
# i - (i // 4) 2 is no remainder: the difference rule proves its true value, 2 (i // 4) + i % 4
near = ("sub", wide_i, ("wrap", ("shl", ("shr", wide_i, 2), 1)))
text, plain = proved("near_r", near, {"bx": 8, "tx": 16})
assert plain != ("mod", ("add", ("mul", bx, C(16)), tx), 4), plain
refused_by_bend(tamper(text, f"== {bp.Writer({}).r(plain)} : Nat}}", "== io(1n, Nat.add(Nat.mul(bx, 16n), tx), 4n) : Nat}"),
                "i - (i // 4) 2 claimed as the remainder i % 4")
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

# -- 8. Disjoint-bit or: a high part scaled twice, a low part whose sum bound overstates it --
print("or (transformer_encoder launch 1, astra_cumsum call6 launch 1):")
W = 1 << 32
te_i = ("wrap", ("add", ("wrap", ("mul", bx, C(32))), tx))
te_hi = ("wrap", ("shl", ("wrap", ("mul", ("and", ("shr", te_i, 6), 7), C(192))), 2))   # (q 192) 4 = q 768
te_b = {"bx": 4, "tx": 32}
text, _ = proved("te", ("or", te_hi, C(16)), te_b)
proved("te_swap", ("or", C(16), te_hi), te_b)
refused_in_python(("or", te_hi, C(256)), te_b, "not an addition", "q 768 | 256 (bit 8 overlaps)")
refused_by_bend(tamper(text, "== Nat.add(Nat.mul(Nat.mul(io(0n, Nat.add(Nat.mul(bx, 32n), tx), 64n), 24n), 32n), 16n) : Nat}",
                       "== Nat.add(Nat.mul(Nat.mul(io(0n, Nat.add(Nat.mul(bx, 32n), tx), 64n), 24n), 32n), 17n) : Nat}"),
                "q 768 | 16 claimed as q 768 + 17")
c6_lo = ("wrap", ("add", ("wrap", ("mul", ("and", ("shr", ("wrap", ("mul", bx, C(32))), 5), 7), C(32))), ("and", tx, 31)))
c6_hi = ("wrap", ("shl", ("wrap", ("add", ("wrap", ("shl", ("shr", bx, 3), 4)), ("and", ("shr", tx, 3), 254))), 8))
c6_b = {"bx": 16, "tx": 64}
text, _ = proved("c6", ("or", c6_hi, c6_lo), c6_b)      # (x % 8) 32 + tx % 32 is at most 255, below 2^8
assert "Le.le_lt_trans" in text
# the same above CALC (constant facts for 7 * 512 and 3584 + 511): (bx % 8) 512 + tx % 512 < 2^12
big_lo = ("wrap", ("add", ("wrap", ("mul", ("and", bx, 7), C(512))), ("and", tx, 511)))
text, _ = proved("c6_big", ("or", ("wrap", ("shl", ("shr", tx, 9), 12)), big_lo), {"bx": 16, "tx": 1024})
assert "c_mul_7_512" in text and "c_add_3584_511" in text
# a low part that reaches 287 is still below 512, and the high part is a multiple of 512
# once its factor 256 is distributed (16 256, 2 256): the or is the sum, and is proved
proved("c6_287", ("or", c6_hi, ("wrap", ("add", c6_lo, ("and", tx, 32)))), c6_b)
c6_near = ("or", c6_hi, ("wrap", ("add", c6_lo, ("wrap", ("shl", ("and", tx, 63), 3)))))
refused_in_python(c6_near, c6_b, "not an addition", "a low part that reaches 759 under a multiple of 512")
assert any(bp.evaluate(c6_near, env) != bp.evaluate(c6_hi, env) + bp.evaluate(c6_near[2], env) for env in lanes(c6_b))
try:
    bp.Writer({}).k_lt(256, 256)
    raise AssertionError("a false constant comparison was stated")
except bp.NoProof:
    print("  refused in Python: the constant fact 256 < 256 (a maximum of 256 is not below 2^8)")

# -- 9. Negative immediates: x plus the word of -k (times q) where x - k q is natural ------
print("negative immediates (codex mnist_mlp, tests/cuda fa1330b1, astra_cumsum call9):")
mn = ("wrap", ("add", ("wrap", ("mul", bx, C(W - 3456))), ("wrap", ("add", ("wrap", ("mul", bx, C(3584))), tx))))
text, _ = proved("mn", mn, {"bx": 28, "tx": 128}, ("add", ("mul", bx, C(128)), tx))
assert header_ok("mn", mn, {"bx": 28, "tx": 128}, text)
bad = tamper(text, "c_add_4294963840_3456: {Nat.add(N4294963840, 3456n) == N4294967296 : Nat}",
             "c_add_4294963840_3456: {Nat.add(N4294963840, 3457n) == N4294967296 : Nat}")
assert not header_ok("mn", mn, {"bx": 28, "tx": 128}, bad)
print("  refused in Python: the false constant fact (2^32 - 3456) + 3457 = 2^32 (the regenerated statement differs)")
refused_by_bend(tamper(text, "== Nat.add(Nat.mul(bx, 128n), tx) : Nat}", "== Nat.add(Nat.mul(bx, 127n), tx) : Nat}"),
                "c 3584 + j - 3456 c claimed as 127 c + j")
q6 = ("wrap", ("add", ("mulhi", tx, 715827883), ("shr", ("mulhi", tx, 715827883), 31)))   # i / 6
fa = ("wrap", ("add", ("wrap", ("mul", q6, C(W - 23))), ("wrap", ("shl", tx, 2))))          # 4 i - 23 (i / 6)
text, plain = proved("fa", fa, {"tx": 24})
assert plain == ("add", ("add", ("div", tx, 6), ("mul", ("mod", ("div", tx, 3), 2), C(12))), ("mul", ("mod", tx, 3), C(4)))
refused_by_bend(tamper(text, "Nat.mul(io(1n, io(0n, tx, 3n), 2n), 12n)), Nat.mul(io(1n, tx, 3n), 4n)) : Nat}",
                       "Nat.mul(io(1n, io(0n, tx, 3n), 2n), 12n)), Nat.mul(io(1n, tx, 3n), 5n)) : Nat}"),
                "4 i - 23 (i // 6) with the digit i % 3 counted 5 times")
refused_in_python(("wrap", ("add", ("wrap", ("mul", q6, C(W - 25))), ("wrap", ("shl", tx, 2)))), {"tx": 24},
                  "not cover", "4 i - 25 (i // 6), which is -1 at i = 6")
assert bp.evaluate(("wrap", ("add", ("wrap", ("mul", q6, C(W - 25))), ("wrap", ("shl", tx, 2)))), {"tx": 6}) == W - 1
proved("c9", ("wrap", ("add", ("wrap", ("add", tx, C(1))), C(W - 1))), {"tx": 24}, tx)
# the other operand orders: the word first in the sum and in the product, x first
mn_b, mn_plain = {"bx": 28, "tx": 128}, ("add", ("mul", bx, C(128)), tx)
mn_base = ("wrap", ("add", ("wrap", ("mul", bx, C(3584))), tx))
proved("c9_swap", ("wrap", ("add", C(W - 1), ("wrap", ("add", tx, C(1))))), {"tx": 24}, tx)
proved("mn_swap", ("wrap", ("add", ("wrap", ("mul", C(W - 3456), bx)), mn_base)), mn_b, mn_plain)
proved("mn_xfirst", ("wrap", ("add", mn_base, ("wrap", ("mul", bx, C(W - 3456))))), mn_b, mn_plain)
refused_in_python(("wrap", ("add", tx, C(W - 5))), {"tx": 4}, "not a natural number", "tx - 5 for tx < 4")

# -- 10. nvcc's add-back for an unsigned 16-bit division by 7 (fused residual_mlp) ---------
print("add-back division (fused residual_mlp):")
rs3 = ("shr", ("mul", tx, C(37)), 8)                                 # (37 n) >> 8 = n // 7 for n < 21
proved("addback", ("sub", tx, rs3), {"tx": 21}, ("add", ("mul", ("div", tx, 7), C(6)), ("mod", tx, 7)))
rs7 = ("add", ("shr", ("and", ("sub", tx, rs3), 254), 1), rs3)        # ((n - q) >> 1) + q
rs9 = ("shr", ("and", rs7, 252), 2)                                   # >> 2: n // 7
text, _ = proved("r11", ("sub", tx, ("mul", rs9, C(7))), {"tx": 21}, ("mod", tx, 7))
assert "Mg.div_add_mul" in text
refused_by_bend(tamper(text, "== io(1n, tx, 7n) : Nat}", "== io(1n, tx, 6n) : Nat}"), "n - 7 (n // 7) claimed as n % 6")
refused_in_python(("sub", tx, ("mul", rs9, C(6))), {"tx": 21}, "not a remainder", "n - 6 (n // 7) as a remainder")
refused_in_python(("sub", tx, ("shr", ("mul", tx, C(36)), 8)), {"tx": 21}, "not a remainder",
                  "n - (36 n) >> 8, whose quotient is no n // 7")
# Bend checks the library law itself: a false variant (R // c dropped) is refused
w8 = bp.Writer({})
premises = "".join(f"  for ~{n}: {bp.SCHEMAS[n](w8)}\n" for n in ("f_floor", "f_qr"))
premises += f"  for ~f_modlt: {dict(bp.facts(w8))['f_modlt']}\n"
refused_by_bend("law no_div_add_mul:\n  for ~io: Nat -> Nat -> Nat -> Nat\n" + premises + "  for +Y: Nat\n  for +R: Nat\n"
                "  {io(0n, Nat.add(Nat.mul(Y, 7n), R), 7n) == Y : Nat}\n\n"
                "def no_div_add_mul(io, f_floor, f_qr, f_modlt, Y, R):\n"
                "  Mg.div_add_mul(~io, ~f_floor, ~f_qr, ~f_modlt, Y, R, 6n)\n", "(Y 7 + R) // 7 claimed as Y (R // 7 dropped)")
# and the same law with its true conclusion is accepted (the refusal above is the claim's)
bp.check_bend(IMPORTS + "law yes_div_add_mul:\n  for ~io: Nat -> Nat -> Nat -> Nat\n" + premises + "  for +Y: Nat\n  for +R: Nat\n"
              "  {io(0n, Nat.add(Nat.mul(Y, 7n), R), 7n) == Nat.add(Y, io(0n, R, 7n)) : Nat}\n\n"
              "def yes_div_add_mul(io, f_floor, f_qr, f_modlt, Y, R):\n"
              "  Mg.div_add_mul(~io, ~f_floor, ~f_qr, ~f_modlt, Y, R, 6n)\n", DEPS, 60)

# -- 11. The VC side: split_negative and the literal domain's negative words ----------------
print("negative words in the VC (ints.split_negative, literal.LitTerms):")
assert ints.digits(6) == [3, 2] and ints.digits(12) == [3, 4] and ints.digits(7) == [7] and ints.digits(8) == [8]
R4 = ints.Ranges({"tx": (0, 23), "bx": (0, 27)})
X = ints.var("tx")
assert ints.split_negative(X * ints.const(4) - ints.div(X, 6, R4) * ints.const(23), R4) == \
    ints.div(X, 6, R4) + ints.mod(ints.div(X, 3, R4), 2, R4) * ints.const(12) + ints.mod(X, 3, R4) * ints.const(4)
for p in (X * ints.const(4) - ints.div(X, 6, R4) * ints.const(25),   # -1 at tx = 6
          X - ints.const(1), ints.var("bx") - X, X - ints.mod(X, 7, R4) * ints.const(2)):
    assert ints.split_negative(p, R4) is None, p
checked = 0
for trial in range(600):
    c = rng.randrange(2, 13)
    a, k = rng.randrange(1, 5), rng.randrange(1, 40)
    p = (X * ints.const(a) + ints.var("bx") * ints.const(rng.randrange(3))
         - ints.div(X, c, R4) * ints.const(k))
    got = ints.split_negative(p, R4)
    if got is None:
        continue
    checked += 1
    assert all(v >= 0 for _, v in got.terms), got
    for t in range(24):
        for b_ in (0, 5, 27):
            env = {"tx": t, "bx": b_}
            assert value(got, env) == value(p, env), (p, got, env)
assert checked > 100, checked
dom = literal.LitTerms(ints.Ranges({"bx": (0, 27), "tx": (0, 127)}))
assert dom.iconst(-1, 1).p == ints.const(1)                     # mov.pred %p, -1: true
from uop import Bits
assert Bits.wrap(-1, 1) == 1                                      # as the CPU machine reads it
for bad in (lambda: dom.iconst(-2, 1), lambda: dom.iconst(-1, 16)):
    try:
        bad()
        raise AssertionError("a negative immediate was read outside its shapes")
    except literal.symbolic.Unknown:
        pass
bxi = I(ints.var("bx"), 32, ("var", "bx"))
txi = I(ints.var("tx"), 32, ("var", "tx"))
base = dom.iop("add", "s32", [dom.iop("mul", "s32", [bxi, dom.iconst(3584, 32)]), txi])
neg = dom.iop("mul", "s32", [bxi, dom.iconst(-3456, 32)])
assert isinstance(neg, literal.Pending)
out = dom.iop("add", "s32", [neg, base])
assert out.p == ints.var("bx") * ints.const(128) + ints.var("tx") and out.t == mn, (out.p, out.t)
for bad in (lambda: dom.iop("add", "s32", [dom.iop("mul", "s32", [bxi, dom.iconst(-3585, 32)]), base]),
            lambda: dom.iop("add", "s32", [txi, dom.iconst(-1, 32)]),
            lambda: dom.iop("mul", "s32", [neg, txi])):
    try:
        bad()
        raise AssertionError("a negative word was read as a natural number it is not")
    except literal.symbolic.Unknown:
        pass
print(f"  split_negative on {checked} random differences evaluates as before; near misses refused")

# -- 12. A 16-bit magic division under a branch (step-df5c20d80fdb launch 2) ---------------
# network_step's `if (i < 40) { s = i / 10; label = i % 10; }` over 512 threads: nvcc writes
# i / 10 as the 16-bit (205 i) >> 11. 205 i is a 16-bit value only at the threads that
# take the branch (i <= 39: at most 7995); launch-wide (i <= 511: up to 104755) it wraps.
# symbolic.explore points the no-wrap check (Terms.path_R) at the path's thread box.
print("16-bit magic division under a branch (step launch 2):")
import ptx
import sem
import symbolic
R5 = ints.Ranges({"tx": (0, 511)})
dom = literal.LitTerms(R5)
t16 = dom.cvt("u16", "u32", I(ints.var("tx"), 32, ("var", "tx")))


def s16_chain(dom):
    prod = dom.iop("mul", "s16", [t16, dom.iconst(205, 16)])
    q = dom.iop("shr", "u16", [prod, dom.iconst(11, 16)])
    return q, dom.iop("sub", "s16", [t16, dom.iop("mul", "s16", [q, dom.iconst(10, 16)])])


for box, why in ((None, "launch-wide (i <= 511: 104755)"), ((0, 400), "on a branch i <= 400 (82000)")):
    dom.path_R = None if box is None else R5.narrowed({"tx": box})
    try:
        s16_chain(dom)
        raise AssertionError(f"205 i accepted as a 16-bit value {why}")
    except symbolic.Unknown as exc:
        assert "may leave the b16 range" in str(exc), exc
        print("  refused in Python: 205 i as a 16-bit value", why)
dom.path_R = R5.narrowed({"tx": (0, 39)})
q10, r10 = s16_chain(dom)
dom.path_R = None
assert q10.p == ints.div(ints.var("tx"), 10, R5) and r10.p == ints.mod(ints.var("tx"), 10, R5), (q10.p, r10.p)
q_t = ("shr", ("mul", tx, C(205)), 11)
assert q10.t == q_t, q10.t
# Bend's law is over the launch's bound (tx < 512): Magic.bend's premise 2 * 512 <= 2^11
proved("step_q10", q_t, {"tx": 512}, ("div", tx, 10))
text, _ = proved("step_r10", r10.t, {"tx": 512}, ("mod", tx, 10))
refused_by_bend(tamper(text, "== io(1n, tx, 10n) : Nat}", "== io(1n, tx, 9n) : Nat}"), "i - 10 ((205 i) >> 11) claimed as i % 9")
# check_symbolic: every kept tree against the VC's polynomial, statements regenerated
assert len(bp.check_symbolic(dom, 120)) >= 2
# the same through explore: the branch's box reaches the check, and a wider branch refuses
STEP16 = """
.version 9.3
.target sm_120a
.address_size 64
.visible .entry s16()
{
	.reg .pred 	%p<2>;
	.reg .b16 	%rs<6>;
	.reg .b32 	%r<4>;
	mov.u32 	%r1, %tid.x;
	setp.gt.u32 	%p1, %r1, LIMIT;
	@%p1 bra 	$L__BB0_2;
	cvt.u16.u32 	%rs1, %r1;
	mul.lo.s16 	%rs3, %rs1, 205;
	shr.u16 	%rs4, %rs3, 11;
	cvt.u32.u16 	%r2, %rs4;
$L__BB0_2:
	ret;
}
"""


def explore16(limit):
    k = ptx.read(STEP16.replace("LIMIT", str(limit)))
    d = literal.LitTerms(R5)
    ids = {"%tid.x": I(ints.var("tx"), 32), "%ctaid.x": I(ints.const(0), 32), "%ntid.x": I(ints.const(512), 32)}
    paths = symbolic.explore(k, k.entry, {}, set(), lambda: symbolic._Mem(k, ids, {}, {}, R5, d))
    assert d.path_R is None                            # reset once explore returns
    return paths


got = [p.regs["%r2"].p for p in explore16(39) if "%r2" in p.regs]
assert got == [ints.div(ints.var("tx"), 10, R5)], got
try:
    explore16(400)
    raise AssertionError("205 i accepted as a 16-bit value on a branch i <= 400")
except symbolic.Unknown as exc:
    assert "may leave the b16 range" in str(exc), exc
print("  explore: i / 10 under i <= 39; refused under i <= 400")
# After the loop (a path resumed at a cutpoint, without the branch's box): network_step's
# `and.b16 %rs6, %rs1, 255; mul.lo.s16 %rs7, %rs6, 205; shr.u16 %rs8, %rs7, 11`. 205 (i % 256)
# <= 52275 is a 16-bit pattern launch-wide, and shr.u16 reads it unsigned: (i % 256) // 10.
# A signed reader of the same bits (52275 is -13261 as s16) refuses.
dom = literal.LitTerms(R5)
regs = {"%rs1": t16}
for s_ in ("and.b16 %rs6, %rs1, 255", "mul.lo.s16 %rs7, %rs6, 205", "shr.u16 %rs8, %rs7, 11"):
    sem.step(ptx.read_instruction(s_), regs, dom, None)
assert regs["%rs8"].p == ints.div(ints.mod(ints.var("tx"), 256, R5), 10, R5), regs["%rs8"].p
assert len(bp.check_symbolic(dom, 120)) >= 1           # Bend: (205 (i & 255)) >> 11 is (i % 256) // 10
for s_ in ("shr.s16 %rs9, %rs7, 11", "cvt.s32.s16 %r9, %rs7", "mul.lo.s16 %rs9, %rs7, 2"):
    try:
        sem.step(ptx.read_instruction(s_), dict(regs), dom, None)
        raise AssertionError(f"{s_} read 205 (i % 256) as a 16-bit value it is not")
    except symbolic.Unknown as exc:
        assert "may leave the" in str(exc), exc
print("  launch-wide: shr.u16 of 205 (i % 256) is (i % 256) // 10; shr.s16, cvt.s32.s16, a second product refused")

# -- 13. A byte offset scaled after a sum, or'd with a low constant (attend, fast mode) ----
# attend_decode and decode's `_Z6attend` (--use_fast_math): ((bx 16) & -32 + tx 256) as s32,
# widened by 4, then | 16: the high part (q 32 + tx 256) 4 is a multiple of 32 only after
# distributing the 4 (NatRing.add_mul), so the or is the sum
print("or of a scaled sum (attend_decode / decode launch 4, fast):")
R6 = ints.Ranges({"bx": (0, 15), "tx": (0, 127)})
dom = literal.LitTerms(R6)
import sem
regs = {"%r1": I(ints.var("bx"), 32, ("var", "bx")), "%r2": I(ints.var("tx"), 32, ("var", "tx"))}
for s_ in ("shl.b32 %r5, %r2, 8", "shl.b32 %r6, %r1, 4", "and.b32 %r7, %r6, -32", "add.s32 %r8, %r7, %r5",
           "mul.wide.s32 %rd13, %r8, 4", "or.b64 %rd14, %rd13, 16", "or.b64 %rd15, 16, %rd13"):
    sem.step(ptx.read_instruction(s_), regs, dom, None)          # attend's PTX, as nvcc emits it
rd13 = regs["%rd13"]
for name, out in (("att", regs["%rd14"]), ("att_swap", regs["%rd15"])):
    assert out.p == ints.div(ints.var("bx"), 2, R6) * ints.const(128) + ints.var("tx") * ints.const(1024) + ints.const(16), out.p
    text, plain = proved(name, out.t, {"bx": 16, "tx": 128})
    assert "Ring.add_mul" in text, name
assert len(bp.check_symbolic(dom, 120)) >= 2           # regenerated statements, the VC's polynomial
refused_by_bend(tamper(text, "== Nat.add(Nat.mul(Nat.add(Nat.mul(io(0n, Nat.mul(bx, 16n), 32n), 4n), Nat.mul(tx, 32n)), 32n), 16n) : Nat}",
                       "== Nat.add(Nat.mul(Nat.add(Nat.mul(io(0n, Nat.mul(bx, 16n), 32n), 4n), Nat.mul(tx, 32n)), 32n), 17n) : Nat}"),
                "(q 32 + tx 256) 4 | 16 claimed as ... + 17")
# | 128 overlaps bit 7 of q 128 (q = bx // 2 odd): no addition, in Python before Bend
near = ("or", rd13.t, C(128))
refused_in_python(near, {"bx": 16, "tx": 128}, "not an addition", "(q 32 + tx 256) 4 | 128 (bit 7 overlaps)")
assert any(bp.evaluate(near, {"bx": b_, "tx": 0}) != bp.evaluate(rd13.t, {"bx": b_, "tx": 0}) + 128 for b_ in range(16))

# -- 14. ints.canonical ranges a reduction's own variable in its body ---------------------
print("ints.canonical under a reduction:")
from lemma.core import IBin, IConst, IVar, Read, Sum, Max, Const as LConst
J = IVar("j")
digit = lambda: (IBin("//", J, IConst(28)), IBin("%", J, IConst(28)))
R7 = ints.Ranges({"b": (0, 7), "t": (0, 9)})
e = Sum("j", 784, Read("x", (IVar("b"),) + digit()))
assert ints.canonical(e, R7) == e                      # j // 28, j % 28: j in [0, 783]
# a bound read off the size (t + 1 <= 10): (j // 16) is 0, so the index is j
e2 = Max("j", IBin("+", IVar("t"), IConst(1)), Read("x", (IBin("+", IBin("*", IBin("//", J, IConst(16)), IConst(16)), IBin("%", J, IConst(16))),)), LConst(0.0))
assert ints.canonical(e2, R7).body == Read("x", (J,)), ints.canonical(e2, R7)
# the variable is ranged only inside its own body: the same j outside still has no range
for bad in (Read("x", digit()), Sum("k", 4, Read("x", digit()))):
    try:
        ints.canonical(bad, R7)
        raise AssertionError("an unbound j was given a range")
    except KeyError:
        pass
print("  j // 28 and j % 28 under sum[j: 784]; j // 16 under max[j: t + 1]; a free j still refuses")
# -- 15. An integer selp on a predicate the ranges do not decide stays refused --------------
# fused/transformer_encoder launch 2's grid-stride trip count: `selp.b32 %r, 1, 0, %p` on
# tid + ntid < 1536 over 1024 threads is 1 or 0 by thread; no single polynomial is either
# (the max.u32 before it is the next refusal). Decided by the ranges it is the operand.
print("integer selp (fused transformer_encoder launch 2):")
R8 = ints.Ranges({"tx": (0, 1023)})
dom = literal.LitTerms(R8)
i3 = I(ints.var("tx") + ints.const(1024), 32, ("add", tx, C(1024)))
undecided = dom.setp("lt", "u32", i3, dom.iconst(1536, 32))
try:
    dom.select(undecided, dom.iconst(1, 32), dom.iconst(0, 32))
    raise AssertionError("an integer selp on an undecided predicate was read")
except symbolic.Unknown as exc:
    assert "do not decide" in str(exc), exc
assert dom.select(dom.setp("lt", "u32", i3, dom.iconst(2048, 32)), dom.iconst(1, 32), dom.iconst(0, 32)).p == ints.const(1)
print("  refused in Python: selp 1, 0 on tid + 1024 < 1536; decided on tid + 1024 < 2048")

# -- 16. An overlapping or under a mask of two runs (attend_decode launch 7, fast) ---------
# route's router index `e * 1024 + c * 32 + r` (e = tx / 32, r = tx % 32): nvcc writes
# (tx << 5 | tx) & 0x7C1F for all 1024 threads, after the barrier and outside any guard.
# The or's bits overlap (tx bit 5 meets 32 tx bit 5 for tx >= 32), but under the mask its
# two parts do not: (32 tx) & 0x7C1F is 1024 (tx // 32) (f_andshl), tx & 0x7C1F is tx % 32
# for tx < 1024 (f_andlow), and (a | b) & M = (a & M) | (b & M) (f_andor)
print("an overlapping or under a mask of several runs (attend_decode launch 7, fast):")
route_ptx = ("shl.b32 %r140, %r1, 5", "or.b32 %r141, %r140, %r1", "and.b32 %r142, %r141, 31775",
             "mul.wide.u32 %rd16, %r142, 4")
R9 = ints.Ranges({"tx": (0, 1023)})
dom = literal.LitTerms(R9)
regs = {"%r1": I(ints.var("tx"), 32, ("var", "tx"))}
for s_ in route_ptx:
    sem.step(ptx.read_instruction(s_), regs, dom, None)
want = ints.div(ints.var("tx"), 32, R9) * ints.const(1024) + ints.mod(ints.var("tx"), 32, R9)
assert regs["%r142"].p == want, regs["%r142"].p
route_t = ("and", ("or", ("wrap", ("shl", tx, 5)), tx), 31775)
assert regs["%r142"].t == route_t, regs["%r142"].t             # the instructions, not the polynomial
assert any(c.term == route_t for c in bp.check_symbolic(dom, 120))   # regenerated statement, VC's polynomial
text, plain = proved("route", route_t, {"tx": 1024})
assert all(f in text for f in ("f_andor:", "f_andshl5_31775:", "f_andlow10_31775:"))
for v in range(1024):
    assert bp.evaluate(plain, {"tx": v}) == (v // 32) * 1024 + v % 32
refused_by_bend(tamper(text, "== Nat.add(Nat.mul(Nat.mul(io(0n, tx, 32n), 32n), 32n), io(1n, tx, 32n)) : Nat}",
                       "== Nat.add(Nat.mul(Nat.mul(io(0n, tx, 32n), 32n), 32n), io(1n, tx, 64n)) : Nat}"),
                "(32 tx | tx) & 0x7C1F claimed as 1024 (tx // 32) + tx % 64")
# f_andlow is stated at its constants: the premise x < 1024 widened to x < 2048 is no longer
# the statement check_symbolic regenerates from the fact's name
weak = tamper(text, "f_andlow10_31775: @x: Nat -> {Nat.is_lt(x, 1024n)", "f_andlow10_31775: @x: Nat -> {Nat.is_lt(x, 2048n)")
assert header_ok("route", route_t, {"tx": 1024}, text) and not header_ok("route", route_t, {"tx": 1024}, weak)
print("  refused in Python: f_andlow10_31775 restated at x < 2048 (the regenerated statement differs)")
# tx < 2048: bit 10 of tx meets bit 10 of 32 tx (tx bit 5) under the mask, so the parts
# overlap; refused by the VC's integer domain and by the certificate writer
assert any(bp.evaluate(route_t, {"tx": v}) != (v // 32) * 1024 + v % 32 for v in range(1024, 2048))
for bound, mask, why in ((2048, 31775, "tx < 2048 (bit 10 overlaps)"), (1024, 0x7C3F, "mask 0x7C3F (bit 5 overlaps)")):
    Rn = ints.Ranges({"tx": (0, bound - 1)})
    dom = literal.LitTerms(Rn)
    regs = {"%r1": I(ints.var("tx"), 32, ("var", "tx"))}
    try:
        for s_ in route_ptx[:2] + (f"and.b32 %r142, %r141, {mask}", route_ptx[3]):
            sem.step(ptx.read_instruction(s_), regs, dom, None)
        raise AssertionError(f"accepted (32 tx | tx) & {mask:#x} under {why}")
    except symbolic.Unknown as exc:
        assert "not an addition" in str(exc), exc
    refused_in_python(("and", ("or", ("wrap", ("shl", tx, 5)), tx), mask), {"tx": bound}, "not one run", why)
    assert any(bp.evaluate(("and", ("or", ("wrap", ("shl", tx, 5)), tx), mask), {"tx": v})
               != (v * 32 & mask) + (v & mask) for v in range(bound))
# The bare or (no mask): exact where tx < 32 (32 tx | tx = 33 tx), refused where tx < 64
proved("or33", ("or", ("wrap", ("shl", tx, 5)), tx), {"tx": 32}, ("add", ("mul", tx, C(32)), tx))
refused_in_python(("or", ("wrap", ("shl", tx, 5)), tx), {"tx": 64}, "not an addition", "32 tx | tx for tx < 64")

# -- 17. A high word shifted left, its low bits masked off: a magic division (decode's mix) -
# decode's `mix` (grid 14): g = blockIdx.x / 7 as `mul.hi.u32 bx, -1840700269` (4 bx // 7),
# `shl 4`, `and -64`: 64 ((m bx // 2^32) 16 // 64) = 64 (m bx // 2^34), which is 64 (bx // 7)
# by Magic.bend's magic_hi (S = 2^34, e = 5). Before, the index kept the literal 2454267027,
# which Lemma's tensor prover refuses (an index literal past 2^31)
print("a masked shifted high word (decode launch 5 mix, both modes):")
mix_ptx = ("mul.hi.u32 %r3, %r1, -1840700269", "shl.b32 %r11, %r3, 4", "and.b32 %r12, %r11, -64")
R10 = ints.Ranges({"bx": (0, 13)})
dom = literal.LitTerms(R10)
regs = {"%r1": I(ints.var("bx"), 32, ("var", "bx"))}
for s_ in mix_ptx:
    sem.step(ptx.read_instruction(s_), regs, dom, None)
assert regs["%r12"].p == ints.div(ints.var("bx"), 7, R10) * ints.const(64), regs["%r12"].p
mix_t = regs["%r12"].t
assert any(c.term == mix_t and c.plain == ("mul", ("div", ("var", "bx"), 7), C(64)) for c in bp.check_symbolic(dom, 120))
text, plain = proved("mix", mix_t, {"bx": 14}, ("mul", ("div", ("var", "bx"), 7), C(64)))
assert "f_cancel16_64:" in text and "Mg.magic_hi" in text
refused_by_bend(tamper(text, "== Nat.mul(io(0n, bx, 7n), 64n) : Nat}", "== Nat.mul(io(0n, bx, 6n), 64n) : Nat}"),
                "((m bx // 2^32) 16) & -64 claimed as 64 (bx // 6)")
# `and -32`: (m bx // 2^33) is 2 bx // 7, a division only for bx < 8 (Magic's premise e A <= S):
# at 14 blocks no quotient is read, the product stays (and Bend still certifies that form)
dom = literal.LitTerms(R10)
regs = {"%r1": I(ints.var("bx"), 32, ("var", "bx"))}
for s_ in mix_ptx[:2] + ("and.b32 %r12, %r11, -32",):
    sem.step(ptx.read_instruction(s_), regs, dom, None)
assert "2454267027" in str(regs["%r12"].p), regs["%r12"].p
assert len(bp.check_symbolic(dom, 120)) == 3
assert any(bp.evaluate(regs["%r12"].t, {"bx": v}) != 32 * (v // 4) for v in range(14))
print("  refused a quotient: ((m bx // 2^32) 16) & -32 at bx < 14 (2 bx // 7 is no division there)")

# -- 18. xor.b32: shared-memory swizzles (fa-5090 / CUTLASS), bit by bit --------------------
# ints.xor writes a ^ b in floor division and remainder only (no atom of its own: vc's
# substitution, evaluation and Lemma's index expressions know no other), as
# 2^k (a // 2^k) + sum_{i<k} 2^i ((a // 2^i + b // 2^i) % 2) for b < 2^k; bitproof proves
# the same expansion from the instruction (f_xor_comm, f_xorbits<k>, f_xor_inv)
print("xor.b32 (swizzles):")
R18 = ints.Ranges({"a": (0, 200), "b": (0, 15), "c": (0, 7)})
A_, B_, C_ = ints.var("a"), ints.var("b"), ints.var("c")
xor_forms = [
    (ints.xor(A_, B_, R18), lambda e: e["a"] ^ e["b"]),
    (ints.xor(B_, A_, R18), lambda e: e["a"] ^ e["b"]),
    (ints.xor(ints.xor(A_, C_, R18), C_, R18), lambda e: e["a"]),
    (ints.xor(A_ * ints.const(16), C_ * ints.const(16), R18), lambda e: (e["a"] * 16) ^ (e["c"] * 16)),
    (ints.xor(A_ * ints.const(8) + C_, B_, R18), lambda e: (e["a"] * 8 + e["c"]) ^ e["b"]),
    (ints.xor((A_ * ints.const(64) + B_ * ints.const(4)), ints.mod(A_, 8, R18) * ints.const(16), R18),
     lambda e: (e["a"] * 64 + e["b"] * 4) ^ ((e["a"] & 7) << 4)),
    (ints.xor(B_, B_, R18), lambda e: 0),
    (ints.xor(A_, ints.const(0), R18), lambda e: e["a"]),
]
assert ints.xor(A_, B_, R18) == ints.xor(B_, A_, R18)          # commutative as a polynomial
assert ints.xor(B_, B_, R18) == ints.const(0) and ints.xor(A_, ints.const(0), R18) == A_
for p_, f_ in xor_forms:
    for env in ({"a": av, "b": bv, "c": cv} for av in range(0, 201, 3) for bv in range(16) for cv in range(8)):
        assert value(p_, env) == f_(env), (p_, env)
        assert value(ints.normal(p_, R18), env) == f_(env), (p_, env)
# random operands: sums, quotients and remainders of naturals, xored
for trial in range(300):
    p_, f_ = gen(3, R3)
    q_, g_ = gen(2, R3)
    if R3.of(p_)[0] < 0 or R3.of(q_)[0] < 0 or min(R3.of(p_)[1], R3.of(q_)[1]) >= 1 << ints.XOR_BITS:
        continue
    x_ = ints.xor(p_, q_, R3)
    for av in range(0, 24, 5):
        for bv in range(10):
            env = {"a": av, "b": bv}
            assert value(x_, env) == f_(env) ^ g_(env) == value(ints.normal(x_, R3), env), (p_, q_, env)
for neg in (lambda: ints.xor(A_ - B_, C_, R18), lambda: ints.xor(A_ * ints.const(1 << 20), B_ * ints.const(1 << 20), R18)):
    try:
        neg()
        raise AssertionError("xor of a value that may be negative or of two wide operands accepted")
    except ints.Unknown:
        pass
print("  ints.xor evaluates as Python's ^ (commutative, a ^ a = 0, a ^ 0 = a, (a ^ c) ^ c = a)")

# the PTX of tile[row * 8 + (col ^ row)] (row = tx >> 3, col = tx & 7), through LitTerms
swz_ptx = ("shr.u32 %r2, %r1, 3", "and.b32 %r3, %r1, 7", "xor.b32 %r4, %r3, %r2",
           "and.b32 %r5, %r1, 56", "add.s32 %r6, %r5, %r4", "shl.b32 %r7, %r6, 2")
R18b = ints.Ranges({"tx": (0, 63)})
dom = literal.LitTerms(R18b)
regs = {"%r1": I(ints.var("tx"), 32, ("var", "tx"))}
for s_ in swz_ptx:
    sem.step(ptx.read_instruction(s_), regs, dom, None)
laws = bp.check_symbolic(dom, 120)
xt = regs["%r4"].t
assert xt == ("xor", ("and", tx, 7), ("shr", tx, 3), 3, 0), xt
assert any(c.term == xt and "f_xorbits3" in c.source and "f_xor_comm" in c.source for c in laws)
for v in range(64):
    assert value(regs["%r7"].p, {"tx": v}) == 4 * ((v & 56) + ((v & 7) ^ (v >> 3))) == bp.evaluate(regs["%r7"].t, {"tx": v})
text, plain = proved("swz", xt, {"tx": 64})
# the byte-level swizzle addr ^ ((row & 7) << 4), row = tx >> 6, on a 64-column float tile
byte = ("xor", ("wrap", ("shl", tx, 2)), ("and", ("wrap", ("shl", ("shr", tx, 6), 4)), 112), 7, 1)
proved("swz_byte", byte, {"tx": 512})
# (x ^ k) ^ k is x, by f_xor_inv on the trees as they are (either operand order)
kk = ("and", tx, 7)
inv = ("xor", kk, ("xor", ("shr", tx, 3), kk, 3, 1), 3, 0)
text_inv, _ = proved("swz_inv", inv, {"tx": 64}, ("div", tx, 8))
assert "f_xor_inv" in text_inv
dom = literal.LitTerms(R18b)
regs = {"%r1": I(ints.var("tx"), 32, ("var", "tx"))}
for s_ in ("shr.u32 %r2, %r1, 3", "and.b32 %r3, %r1, 7", "xor.b32 %r4, %r2, %r3", "xor.b32 %r5, %r3, %r4"):
    sem.step(ptx.read_instruction(s_), regs, dom, None)
assert regs["%r5"].p == ints.div(ints.var("tx"), 8, R18b), regs["%r5"].p
assert any(c.term == regs["%r5"].t and "f_xor_inv" in c.source for c in bp.check_symbolic(dom, 120))
# near misses: a width too narrow for the key (the hint is proved, never assumed); the
# expansion claimed with two bits swapped; a premise stated false (Bend would take it: the
# header regenerated from the premise names is what refuses)
refused_in_python(("xor", ("and", tx, 7), ("shr", tx, 3), 2, 0), {"tx": 64}, "not shown below 2^2",
                  "col ^ row with row < 8 expanded at 2 bits")
claim = "Nat.mul(io(1n, Nat.add(io(0n, io(0n, tx, 8n), 2n), io(0n, io(1n, tx, 8n), 2n)), 2n), 2n)"
assert claim.endswith(", 2n), 2n)")
refused_by_bend(tamper(text, "== " + "Nat.add(" * 3 + "io(1n, Nat.add(io(0n, tx, 8n), io(1n, tx, 8n)), 2n), " + claim,
                       "== " + "Nat.add(" * 3 + "io(1n, Nat.add(io(0n, tx, 8n), io(1n, tx, 8n)), 2n), "
                       + claim[:-len("2n)")] + "4n)"),
                "col ^ row with bit 1 claimed at weight 4")
fact = "  for ~f_xorbits3: @a: Nat -> @b: Nat -> {Nat.is_lt(b, 8n) == True{} : Bool} -> "
assert text.count(fact) == 1
# the part of a above the key claimed at weight 16, in the premise, the claim and the proof
# alike: a consistent text whose premise is false (8 ^ 0 is 8, not 16)
false_premise = text.replace(", 8n), 8n))", ", 8n), 16n))")
assert false_premise.count(", 8n), 16n))") >= 3 and false_premise != text
bp.check_bend(IMPORTS + false_premise, DEPS, 60)          # Bend accepts a false premise...
assert header_ok("swz", xt, {"tx": 64}, text) and not header_ok("swz", xt, {"tx": 64}, false_premise)
print("  refused by the header check: f_xorbits3 stated with the high part at 16 (Bend takes a false premise)")

print("ok")
