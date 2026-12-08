"""Proofs, for Bend, that nvcc's integer instructions compute plain arithmetic.

A PTX index term is a tree of what the instructions did: `add`, `mul`, `shl`, `shr`,
`and`, `or`, the 32-bit `wrap` of every 32-bit result and the `sext` of a signed
widening. `eliminate` turns it into arithmetic (+, *, // and % by constants) and writes
a Bend proof that the two are equal, using only

* facts about the instructions, true of all naturals (the trusted part, one line each):
  `f_shl`, `f_shr`, `f_low`, `f_field`, `f_or` (and `f_orhi`, its operands swapped), `f_wrap`,
  `f_sext`, `f_modlt`, `f_divlt`; where a law needs them, `f_mulhi`, `f_mulhis` (nvcc's
  signed multiplier, its dividend added back), `f_sub`, `f_divdiv`, `f_divsmall`, `f_lo`,
  `f_floor`, `f_qr`, `f_srem`/`f_sdiv`/`f_urem`/`f_udiv` (rem and div by a positive
  constant), `f_orins` (a bit field inserted between two parts of the other operand of
  an or), `f_aneg`/`f_mneg` (x plus the word of a negative immediate -k, times q, is
  sub(x, k q) where k q <= x), `f_andor` (and distributes over or), `f_andshl` ((y 2^s) &
  m = (y & (m >> s)) 2^s), `f_andlow` (x < 2^n -> x & m = x & (m % 2^n)) and `f_cancel`
  ((x c) // (D c) = x // D, stated at c and D c), and for `xor.b32` (code 15) `f_xorbits<k>`
  (b < 2^k -> a ^ b is its bit expansion, 2^k (a // 2^k) + sum 2^i ((a // 2^i + b // 2^i)
  % 2), stated at k <= 12), `f_xor_comm`, `f_xor_inv` ((a ^ b) ^ b = a), `f_xor_zero`,
  `f_xor_self`, and `f_xor_lt`, `f_xor_shl`, `f_xor_add` (stated for hand-written laws,
  test_bitproof.py); all are tested in `schemas.py`;
* facts about the constants above CALC (Bend counts in unary, and its stack holds a
  proof term's nesting and such a count together): each one checked here, in Python, on
  the numbers before it is stated, as Lemma's `sz_` facts are, and regenerated from its
  name before Bend sees the law (`_checked_statement`);
* lemmas proved once (NatLt.bend, NatLe.bend), for the bounds that show nothing wraps,
  NatRing.bend's ring laws (an or's high part refactored as q 2^k; the linear forms that
  show a difference x - y is a natural R, x == y + R), and Magic.bend's division by a
  constant through a magic multiplier (after a high word, or a shift of a product: nvcc's
  unsigned and 16-bit divisions) and its `div_add_mul`, (Y c + R) // c == Y + R // c.

Untrusted: a wrong step makes Bend refuse the law.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess

from lemma import prove

SMALL = 16384                # constants up to this are Bend literals; above, opaque names
# Arithmetic Bend may compute itself (in unary): a sum, product or comparison of literals
# whose result is above CALC is a constant fact instead. Bend's stack holds the whole
# nesting of a proof term plus such a computation, so a literal near SMALL evaluated deep
# inside a certificate overflows it (`step`'s 112 * 128 under a signed magic division).
CALC = 1024
W32 = (1 << 32) - 1          # f_wrap: a 32-bit result below this is not wrapped
S31 = (1 << 31) - 1          # f_sext: a value below this widens as itself
T31, WORD = 1 << 31, 1 << 32


class NoProof(Exception):
    pass


# -- terms ------------------------------------------------------------------------------
# ('var', name) ('c', v) ('add', a, b) ('mul', a, b) ('shl', a, k) ('shr', a, k)
# ('and', a, mask) ('or', a, b) ('wrap', a) ('sext', a) ('div', a, c) ('mod', a, c)
# ('mulhi', a, m): mul.hi.s32 of words a and m (m >= 2^31 is a negative multiplier)
# ('sub', a, b): sub.s32, wrapping
# ('srem' | 'sdiv' | 'urem' | 'udiv', a, b): rem/div.s32 and .u32 (C's truncating division)
# ('xor', a, b, k, s): xor.b32 of naturals; k, s the shape literal.LitTerms proposes for
#   the expansion (the smaller operand s, below 2^k), which the proof must establish

CODE = {"div": 0, "mod": 1, "and": 2, "or": 3, "shl": 4, "shr": 5, "wrap": 7, "sext": 8, "mulhi": 9, "sub": 10,
        "srem": 11, "sdiv": 12, "urem": 13, "udiv": 14, "xor": 15}
DIVIDE = {"srem": ("mod", T31), "sdiv": ("div", T31), "urem": ("mod", WORD), "udiv": ("div", WORD)}

# The schemas a law states only when it uses them (schemas.py tests each one).
SCHEMAS = {
    "f_mulhi": lambda w: (f"@a: Nat -> @m: Nat -> {{Nat.is_lt(a, {w.k(T31)}) == True{{}} : Bool}} -> "
                          f"{{Nat.is_lt(m, {w.k(T31)}) == True{{}} : Bool}} -> "
                          f"{{io(9n, a, m) == io(0n, Nat.mul(a, m), {w.k(WORD)}) : Nat}}"),
    "f_mulhis": lambda w: (f"@a: Nat -> @m: Nat -> {{Nat.is_lt(a, {w.k(T31)}) == True{{}} : Bool}} -> "
                           f"{{Nat.is_le({w.k(T31)}, m) == True{{}} : Bool}} -> {{Nat.is_lt(m, {w.k(WORD)}) == True{{}} : Bool}} -> "
                           f"{{io(7n, Nat.add(io(9n, a, m), a), 0n) == io(0n, Nat.mul(a, m), {w.k(WORD)}) : Nat}}"),
    # x plus the word m = 2^32 - k of a negative immediate -k (times q): x - k (x - q k),
    # where that is a natural number
    "f_aneg": lambda w: (f"@x: Nat -> @m: Nat -> @k: Nat -> {{Nat.add(m, k) == {w.k(WORD)} : Nat}} -> "
                         f"{{Nat.is_le(k, x) == True{{}} : Bool}} -> {{Nat.is_lt(x, {w.k(WORD)}) == True{{}} : Bool}} -> "
                         "{io(7n, Nat.add(x, m), 0n) == io(10n, x, k) : Nat}"),
    "f_mneg": lambda w: (f"@q: Nat -> @x: Nat -> @m: Nat -> @k: Nat -> {{Nat.add(m, k) == {w.k(WORD)} : Nat}} -> "
                         f"{{Nat.is_le(Nat.mul(q, k), x) == True{{}} : Bool}} -> {{Nat.is_lt(x, {w.k(WORD)}) == True{{}} : Bool}} -> "
                         "{io(7n, Nat.add(io(7n, Nat.mul(q, m), 0n), x), 0n) == io(10n, x, Nat.mul(q, k)) : Nat}"),
    "f_sub": lambda w: (f"@b: Nat -> @r: Nat -> {{Nat.is_lt(Nat.add(b, r), {w.k(WORD)}) == True{{}} : Bool}} -> "
                        "{io(10n, Nat.add(b, r), b) == r : Nat}"),
    # rem/div.s32 (C's truncation) and .u32 of a dividend that fits, by a positive divisor:
    # the floor remainder and quotient
    **{f"f_{op}": (lambda op, code, top: lambda w: (
        f"@a: Nat -> @b: Nat -> {{Nat.is_lt(a, {w.k(top)}) == True{{}} : Bool}} -> "
        f"{{Nat.is_lt(0n, b) == True{{}} : Bool}} -> {{Nat.is_lt(b, {w.k(top)}) == True{{}} : Bool}} -> "
        f"{{io({code}n, a, b) == io({0 if op.endswith('div') else 1}n, a, b) : Nat}}"))(op, code, top)
       for op, code, top in (("srem", 11, 1 << 31), ("sdiv", 12, 1 << 31), ("urem", 13, 1 << 32), ("udiv", 14, 1 << 32))},
    # and distributes over or, bit by bit
    "f_andor": lambda w: "@a: Nat -> @b: Nat -> @m: Nat -> {io(2n, io(3n, a, b), m) == io(3n, io(2n, a, m), io(2n, b, m)) : Nat}",
    "f_divdiv": lambda w: "@x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}",
    "f_divsmall": lambda w: "@x: Nat -> @b: Nat -> {Nat.is_lt(x, b) == True{} : Bool} -> {io(0n, x, b) == 0n : Nat}",
    "f_lo": lambda w: "@r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}",
    "f_floor": lambda w: ("@x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> "
                          "{Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}"),
    "f_qr": lambda w: "@k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}",
    # xor: commutative, undone by its own operand, the identity at 0, 0 against itself;
    # below a power of two with its operands; through a common shift; past the low k bits
    "f_xor_comm": lambda w: "@a: Nat -> @b: Nat -> {io(15n, a, b) == io(15n, b, a) : Nat}",
    "f_xor_inv": lambda w: "@a: Nat -> @b: Nat -> {io(15n, io(15n, a, b), b) == a : Nat}",
    "f_xor_zero": lambda w: "@a: Nat -> {io(15n, a, 0n) == a : Nat}",
    "f_xor_self": lambda w: "@a: Nat -> {io(15n, a, a) == 0n : Nat}",
    "f_xor_lt": lambda w: ("@a: Nat -> @b: Nat -> @k: Nat -> {Nat.is_lt(a, Nat.pow(2n, k)) == True{} : Bool} -> "
                           "{Nat.is_lt(b, Nat.pow(2n, k)) == True{} : Bool} -> "
                           "{Nat.is_lt(io(15n, a, b), Nat.pow(2n, k)) == True{} : Bool}"),
    "f_xor_shl": lambda w: ("@a: Nat -> @b: Nat -> @s: Nat -> {io(15n, Nat.mul(a, Nat.pow(2n, s)), Nat.mul(b, Nat.pow(2n, s))) "
                            "== Nat.mul(io(15n, a, b), Nat.pow(2n, s)) : Nat}"),
    "f_xor_add": lambda w: ("@a: Nat -> @c: Nat -> @b: Nat -> @k: Nat -> {Nat.is_lt(c, Nat.pow(2n, k)) == True{} : Bool} -> "
                            "{Nat.is_lt(b, Nat.pow(2n, k)) == True{} : Bool} -> "
                            "{io(15n, Nat.add(Nat.mul(a, Nat.pow(2n, k)), c), b) == "
                            "Nat.add(Nat.mul(a, Nat.pow(2n, k)), io(15n, c, b)) : Nat}"),
}


def xor_expansion(a, b, k):
    """The arithmetic of a ^ b for b < 2^k (ints.xor's expansion, f_xorbits<k>): the bits
    (a // 2^i + b // 2^i) % 2 at 2^i, lowest first, then the part of a above them."""
    def bit(i):
        P = 1 << i
        s = ("add", a, b) if i == 0 else ("add", ("div", a, P), ("div", b, P))
        m = ("mod", s, 2)
        return m if i == 0 else ("mul", m, ("c", P))
    out = None
    for i in range(k):
        out = bit(i) if out is None else ("add", out, bit(i))
    high = a if k == 0 else ("mul", ("div", a, 1 << k), ("c", 1 << k))
    return high if out is None else ("add", out, high)


class Writer:
    def __init__(self, bounds: dict[str, int]):
        self.bounds = bounds         # variable -> exclusive bound (a premise of the law)
        self.consts: dict[int, str] = {}
        self.facts: list[tuple[str, str]] = []
        self.fact_names: set[str] = set()

    # -- constants ---------------------------------------------------------------------
    def k(self, v: int) -> str:
        if v <= SMALL:
            return f"{v}n"
        if v not in self.consts:
            self.consts[v] = f"N{v}"
        return self.consts[v]

    def fact(self, name, text, true: bool):
        if not true:
            raise NoProof(f"constant fact {name} is false")
        if name not in self.fact_names:
            self.fact_names.add(name)
            self.facts.append((name, text))
        return name

    def k_add(self, a: int, b: int) -> str:
        """A proof-free spelling of a + b as the constant a + b (a fact when large)."""
        if a + b <= CALC:
            return None
        return self.fact(f"c_add_{a}_{b}", f"{{Nat.add({self.k(a)}, {self.k(b)}) == {self.k(a + b)} : Nat}}", True)

    def k_mul(self, a: int, b: int):
        if a * b <= CALC:
            return None
        return self.fact(f"c_mul_{a}_{b}", f"{{Nat.mul({self.k(a)}, {self.k(b)}) == {self.k(a * b)} : Nat}}", True)

    def schema(self, name):
        return self.fact(name, SCHEMAS[name](self), True)

    def shr_fact(self, k):
        """f_shr at a shift whose power of two is above SMALL (an opaque constant)."""
        return self.fact(f"f_shr{k}", f"@a: Nat -> {{io(5n, a, {k}n) == io(0n, a, {self.k(1 << k)}) : Nat}}", True)

    def field_fact(self, i, j):
        """f_field at a mask above SMALL."""
        mask = ((1 << j) - 1) << i
        return self.fact(f"f_field{i}_{j}", f"@x: Nat -> {{io(2n, x, {self.k(mask)}) == "
                         f"Nat.mul(io(1n, io(0n, x, {self.k(1 << i)}), {self.k(1 << j)}), {self.k(1 << i)}) : Nat}}", True)

    def orins_fact(self, i, j, h_first=True):
        """f_orins at i, j: (x 2^(i+j) + y) | b 2^i = x 2^(i+j) + (b 2^i + y) for y < 2^i,
        b < 2^j (f_orinsl: the operands of the or swapped)."""
        K1, K2 = self.k(1 << i), self.k(1 << (i + j))
        h, l = f"Nat.add(Nat.mul(x, {K2}), y)", f"Nat.mul(b, {K1})"
        lhs = f"io(3n, {h}, {l})" if h_first else f"io(3n, {l}, {h})"
        return self.fact(f"f_orins{'' if h_first else 'l'}{i}_{j}",
                         f"@x: Nat -> @y: Nat -> @b: Nat -> {{Nat.is_lt(y, {K1}) == True{{}} : Bool}} -> "
                         f"{{Nat.is_lt(b, {self.k(1 << j)}) == True{{}} : Bool}} -> "
                         f"{{{lhs} == Nat.add(Nat.mul(x, {K2}), Nat.add(Nat.mul(b, {K1}), y)) : Nat}}", True)

    def andlow_fact(self, n, mask):
        """f_andlow at n, mask: x < 2^n -> x & mask = x & (mask % 2^n)."""
        return self.fact(f"f_andlow{n}_{mask}", f"@x: Nat -> {{Nat.is_lt(x, {self.k(1 << n)}) == True{{}} : Bool}} -> "
                         f"{{io(2n, x, {self.k(mask)}) == io(2n, x, {self.k(mask & ((1 << n) - 1))}) : Nat}}", True)

    def andshl_fact(self, s, mask):
        """f_andshl at s, mask: (y 2^s) & mask = (y & (mask >> s)) 2^s."""
        P = self.k(1 << s)
        return self.fact(f"f_andshl{s}_{mask}", f"@y: Nat -> {{io(2n, Nat.mul(y, {P}), {self.k(mask)}) == "
                         f"Nat.mul(io(2n, y, {self.k(mask >> s)}), {P}) : Nat}}", True)

    def low_fact(self, j):
        """f_low at a mask above CALC: x & (2^j - 1) = x % 2^j."""
        return self.fact(f"f_low{j}", f"@x: Nat -> {{io(2n, x, {self.k((1 << j) - 1)}) == "
                         f"io(1n, x, {self.k(1 << j)}) : Nat}}", True)

    def k_le(self, a: int, b: int) -> str:
        """A proof of {a <= b} for constants."""
        if b <= CALC:
            if not a <= b:
                raise NoProof(f"{a} <= {b} is false")
            return "{==}"
        return self.fact(f"c_le_{a}_{b}", f"{{Nat.is_le({self.k(a)}, {self.k(b)}) == True{{}} : Bool}}", a <= b)

    def below(self, x: str, B: int, pB: str, L: int) -> str:
        """{x < L} from {x < B}, B <= L."""
        if B == L:
            return pB
        return f"Lt.lt_trans({x}, {self.k(B)}, {self.k(L)}, {pB}, {self.k_lt(B, L)})"

    def k_lt(self, a: int, b: int) -> str:
        """A proof of {a < b} for constants."""
        if b <= CALC:
            if not a < b:
                raise NoProof(f"{a} < {b} is false")
            return "{==}"
        return self.fact(f"c_lt_{a}_{b}", f"{{Nat.is_lt({self.k(a)}, {self.k(b)}) == True{{}} : Bool}}", a < b)

    # -- rendering ---------------------------------------------------------------------
    def r(self, t) -> str:
        op = t[0]
        if op == "var":
            return t[1]
        if op == "c":
            return self.k(t[1])
        if op == "add":
            return f"Nat.add({self.r(t[1])}, {self.r(t[2])})"
        if op == "mul":
            return f"Nat.mul({self.r(t[1])}, {self.r(t[2])})"
        if op in ("shl", "shr", "and", "div", "mod"):
            return f"io({CODE[op]}n, {self.r(t[1])}, {self.k(t[2])})"
        if op == "or":
            return f"io(3n, {self.r(t[1])}, {self.r(t[2])})"
        if op == "xor":
            return f"io(15n, {self.r(t[1])}, {self.r(t[2])})"
        if op in ("wrap", "sext"):
            return f"io({CODE[op]}n, {self.r(t[1])}, 0n)"
        if op == "mulhi":
            return f"io(9n, {self.r(t[1])}, {self.k(t[2])})"
        if op in ("sub", "srem", "sdiv", "urem", "udiv"):
            return f"io({CODE[op]}n, {self.r(t[1])}, {self.r(t[2])})"
        raise NoProof(f"term {op}")

    # -- bounds: (B, proof of {t < B}) for an arithmetic term ----------------------------
    def bound(self, t):
        op = t[0]
        if op == "var":
            if t[1] not in self.bounds:
                raise NoProof(f"no bound for {t[1]}")
            return self.bounds[t[1]], f"h_{t[1]}"
        if op == "c":
            v = t[1]
            return v + 1, ("{==}" if v + 1 <= CALC else self.k_lt(v, v + 1))
        if op == "add":
            (A, pa), (B, pb) = self.bound(t[1]), self.bound(t[2])
            p = f"Lt.lt_add({self.r(t[1])}, {self.r(t[2])}, {self.k(A)}, {self.k(B)}, {pa}, {pb})"
            name = self.k_add(A, B)
            if name:
                p = f"Lt.lt_eq({self.r(t)}, Nat.add({self.k(A)}, {self.k(B)}), {self.k(A + B)}, {p}, {name})"
            return A + B, p
        if op == "mul" and t[2][0] == "c" and t[2][1] >= 1:
            (A, pa), c = self.bound(t[1]), t[2][1]
            if c <= SMALL:
                p = f"Lt.lt_mul({self.r(t[1])}, {self.k(A)}, {c - 1}n, {pa})"
            else:
                p = (f"Lt.lt_mul_pos({self.r(t[1])}, {self.k(A)}, {self.k(c)}, {pa}, "
                     f"Lt.lt_trans(0n, 1n, {self.k(c)}, {{==}}, {self.k_lt(1, c)}))")
            name = self.k_mul(A, c)
            if name:
                p = f"Lt.lt_eq({self.r(t)}, Nat.mul({self.k(A)}, {self.k(c)}), {self.k(A * c)}, {p}, {name})"
            return A * c, p
        if op == "mod":
            c = t[2]
            return c, f"f_modlt({self.r(t[1])}, {self.k(c - 1)})" if c - 1 <= SMALL else self._big_mod(t)
        if op == "div":
            (A, pa), c = self.bound(t[1]), t[2]
            C = -(-A // c)                  # x < A <= C c gives x / c < C
            le = self._le(A, C, c)
            within = f"Le.lt_le_trans({self.r(t[1])}, {self.k(A)}, Nat.mul({self.k(C)}, {self.k(c)}), {pa}, {le})"
            return C, f"f_divlt({self.r(t[1])}, {self.k(c)}, {self.k(C)}, {within})"
        raise NoProof(f"no bound rule for {op}")

    def _le(self, a: int, C: int, c: int) -> str:
        """A proof of {a <= C c} where C c is spelled Nat.mul(C, c)."""
        if C * c <= CALC:
            return "{==}"
        product = f"Nat.mul({self.k(C)}, {self.k(c)})"
        return (f"Le.le_eq({self.k(a)}, {self.k(C * c)}, {product}, {self.k_le(a, C * c)}, "
                f"Equal.sym(Nat, {product}, {self.k(C * c)}, {self.k_mul(C, c)}))")

    def _big_mod(self, t):
        raise NoProof("remainder by a large constant")

    def upper(self, t):
        """(M, proof of {t <= M}): the inclusive maximum, which `bound`'s exclusive one
        overstates under a sum of products (8 32 + 32 for (x % 8) 32 + y % 32, whose
        largest value is 255). Le.lt_succ_le at a leaf's bound; Le.le_add and Le.le_mul
        above it, their constants by computation up to CALC, above it by constant facts."""
        op = t[0]
        if op == "c":
            return t[1], f"Le.le_refl({self.k(t[1])})"
        if op == "add":
            (A, pa), (B, pb) = self.upper(t[1]), self.upper(t[2])
            p = f"Le.le_add({self.r(t[1])}, {self.r(t[2])}, {self.k(A)}, {self.k(B)}, {pa}, {pb})"
            name = self.k_add(A, B)
            if name:
                p = f"Le.le_eq({self.r(t)}, Nat.add({self.k(A)}, {self.k(B)}), {self.k(A + B)}, {p}, {name})"
            return A + B, p
        if op == "mul" and t[2][0] == "c":
            (A, pa), c = self.upper(t[1]), t[2][1]
            p = f"Le.le_mul({self.r(t[1])}, {self.k(A)}, {self.k(c)}, {pa})"
            name = self.k_mul(A, c)
            if name:
                p = f"Le.le_eq({self.r(t)}, Nat.mul({self.k(A)}, {self.k(c)}), {self.k(A * c)}, {p}, {name})"
            return A * c, p
        B, pb = self.bound(t)                # a leaf: below B, so at most B - 1
        if B < 1 or B > SMALL:
            raise NoProof(f"no inclusive bound for {op}")
        return B - 1, f"Le.lt_succ_le({self.r(t)}, {self.k(B - 1)}, {pb})"

    def below_tight(self, t, K):
        """A proof of {t < K} through `upper` (or None when its maximum is not below K)."""
        try:
            M, pM = self.upper(t)
        except NoProof:
            return None
        if M >= K:
            return None
        return f"Le.le_lt_trans({self.r(t)}, {self.k(M)}, {self.k(K)}, {pM}, {self.k_lt(M, K)})"

    # -- elimination: (arith term, proof of {t == arith}) ----------------------------------
    def eliminate(self, t, raw=False):
        """`raw`: a high word (literal.high_word) under a shift stays (a m) // 2^32, for the
        shift to read; anywhere else it becomes a // d where Magic.bend's premises hold."""
        op = t[0]
        if op in ("var", "c"):
            return t, None
        if op in ("add", "mul"):
            a, pa = self.eliminate(t[1])
            b, pb = self.eliminate(t[2])
            out = (op, a, b)
            proof = self._cong2(op, t[1], t[2], a, b, pa, pb)
            if op == "add" and ZERO in (a, b):            # a sign bit shown to be 0
                kept = a if b == ZERO else b
                step = f"Mg.add_zero_r({self.r(a)})" if b == ZERO else "{==}"
                return kept, self._trans(t, out, kept, proof, step)
            return out, proof
        if op == "mulhi":
            if t[2] >= T31:
                raise NoProof("mul.hi.s32 by a negative multiplier without nvcc's add-back")
            a, pa = self.eliminate(t[1])
            A, pA = self.bound(a)
            out = ("div", ("mul", a, ("c", t[2])), WORD)
            inner = self._cong1(lambda v: f"io(9n, {v}, {self.k(t[2])})", t[1], a, pa)
            step = (f"{self.schema('f_mulhi')}({self.r(a)}, {self.k(t[2])}, {self.below(self.r(a), A, pA, T31)}, "
                    f"{self.k_lt(t[2], T31)})")
            return self._word_magic(t, out, self._trans(t, ("mulhi", a, t[2]), out, inner, step), raw)
        if op == "sub":
            try:
                return self._remainder(t)
            except NoProof as exc:
                try:
                    return self._sub_general(t)
                except NoProof:
                    raise exc from None
        if op in DIVIDE:
            return self._divide(t)
        if op == "div" or op == "mod":
            a, pa = self.eliminate(t[1])
            out = (op, a, t[2])
            return out, self._cong1(lambda v: f"io({CODE[op]}n, {v}, {self.k(t[2])})", t[1], a, pa)
        if op == "shl":
            a, pa = self.eliminate(t[1])
            k = t[2]
            out = ("mul", a, ("c", 1 << k))
            inner = self._cong1(lambda v: f"io(4n, {v}, {k}n)", t[1], a, pa)
            if (1 << k) <= CALC:
                step = f"f_shl({self.r(a)}, {k}n)"
            else:
                step = self.fact(f"f_shl{k}", f"@a: Nat -> {{io(4n, a, {k}n) == Nat.mul(a, {self.k(1 << k)}) : Nat}}", True) + f"({self.r(a)})"
            return out, self._trans(t, ("shl", a, k), out, inner, step)
        if op == "shr":
            from .literal import high_word
            a, pa = self.eliminate(t[1], high_word(t[1][1] if t[1][0] == "sext" else t[1]) is not None)
            k = t[2]
            out = ("div", a, 1 << k)
            inner = self._cong1(lambda v: f"io(5n, {v}, {k}n)", t[1], a, pa)
            step = f"f_shr({self.r(a)}, {k}n)" if (1 << k) <= CALC else f"{self.shr_fact(k)}({self.r(a)})"
            proof = self._trans(t, ("shr", a, k), out, inner, step)
            return self._shifted(t, a, k, out, proof)
        if op == "and":
            mask = t[2]
            try:
                a, pa = self.eliminate(t[1])
                out, step = self._mask(a, mask)
            except NoProof:
                if t[1][0] != "or" or _one_run(mask):
                    raise
                # an or whose bits overlap, under a mask of several runs (route's
                # `(32 tx | tx) & 0x7C1F`): distributed, each part masked, then joined
                return self._and_or(t)
            inner = self._cong1(lambda v: f"io(2n, {v}, {self.k(mask)})", t[1], a, pa)
            return out, self._trans(t, ("and", a, mask), out, inner, step)
        if op == "or":
            a, pa = self.eliminate(t[1])
            b, pb = self.eliminate(t[2])
            inner = self._cong2_or(t[1], t[2], a, b, pa, pb)
            for lo, hi, lo_first in ((a, b, True), (b, a, False)):
                k = self._multiple(hi)
                if k is None:
                    continue
                q, K = k
                try:
                    B, pl = self.bound(lo)
                except NoProof:
                    continue
                if B > K:
                    # the exclusive bound of a sum overstates it: its largest value may
                    # still be below K (call6's (x % 8) 32 + tx % 32 under a multiple of 256)
                    below = self.below_tight(lo, K)
                    if below is None:
                        continue
                else:
                    below = pl if B == K else f"Lt.lt_trans({self.r(lo)}, {self.k(B)}, {self.k(K)}, {pl}, {self.k_lt(B, K)})"
                hi_form = ("mul", q, ("c", K))
                out = ("add", hi_form, lo)
                fact = self._or_fact(K, lo_first)
                mid = ("or", lo, hi) if lo_first else ("or", hi, lo)
                return out, self._trans(t, mid, out, inner, f"{fact}({self.r(q)}, {self.r(lo)}, {below})",
                                        via_hi=(hi, hi_form, 2 if lo_first else 1))
            # the high part is a sum or a product whose every term is a multiple of K, the
            # least power of two above the low part: refactored as q * K by the ring laws
            for lo, hi, lo_first in ((a, b, True), (b, a, False)):
                try:
                    B, pl = self.bound(lo)
                except NoProof:
                    continue
                K = 1 << max(B - 1, 0).bit_length()
                m = self._as_multiple(hi, K)
                if m is None:
                    continue
                q, p_hi = m
                below = pl if B == K else f"Lt.lt_trans({self.r(lo)}, {self.k(B)}, {self.k(K)}, {pl}, {self.k_lt(B, K)})"
                hi_form = ("mul", q, ("c", K))
                out = ("add", hi_form, lo)
                fact = f"{self._or_fact(K, lo_first)}({self.r(q)}, {self.r(lo)}, {below})"
                mid = ("or", lo, hi) if lo_first else ("or", hi, lo)
                mid2 = ("or", lo, hi_form) if lo_first else ("or", hi_form, lo)
                ctx = (lambda v: f"io(3n, {self.r(lo)}, {v})") if lo_first else (lambda v: f"io(3n, {v}, {self.r(lo)})")
                step = (f"Equal.trans(Nat, {self.r(mid)}, {self.r(mid2)}, {self.r(out)}, "
                        f"Equal.cong(Nat, Nat, v => {ctx('v')}, {self.r(hi)}, {self.r(hi_form)}, {p_hi}), {fact})")
                return out, self._trans(t, mid, out, inner, step)
            ins = self._or_inserted(t, a, b, inner)
            if ins is not None:
                return ins
            raise NoProof(f"or of {self.r(a)} and {self.r(b)} that is not an addition")
        if op == "xor":
            return self._xor(t)
        if op == "wrap" and t[1][0] == "add" and t[1][1][0] == "mulhi" and t[1][1][1] == t[1][2]:
            return self._word_magic(t, *self._mulhi_added(t), raw)
        if op == "wrap" and t[1][0] == "add" and self._negative_word(t[1]) is not None:
            try:                         # the plain reading first: a word that does not wrap
                return self._wrap_sext(t, raw)
            except NoProof:
                return self._wrap_negative(t)
        return self._wrap_sext(t, raw)

    def xorbits_fact(self, k):
        """f_xorbits<k>: b < 2^k -> a ^ b is xor_expansion(a, b, k) (schemas.py)."""
        if not 0 <= k <= 12:
            raise NoProof(f"xor expansion of {k} bits")
        A, B = ("var", "a"), ("var", "b")
        return self.fact(f"f_xorbits{k}", f"@a: Nat -> @b: Nat -> {{Nat.is_lt(b, {self.k(1 << k)}) == True{{}} : Bool}} -> "
                         f"{{io(15n, a, b) == {self.r(xor_expansion(A, B, k))} : Nat}}", True)

    def _xor(self, t):
        """xor.b32 of two naturals, as its bit expansion (ints.xor): the operands
        eliminated, swapped by f_xor_comm when the smaller is first, then f_xorbits<k> at
        the width k literal.LitTerms proposed, its premise (the smaller operand below 2^k)
        proved from the bounds. (x ^ y) ^ y, its trees as they are, is x by f_xor_inv."""
        from .literal import _xor_undone
        und = _xor_undone(t)
        if und is not None:
            x0, inner = und
            y0 = t[2] if t[1] is inner or t[1] == inner else t[1]
            steps, terms = [], [t]
            if t[1] != inner:                          # y ^ (x ^ y): turned round first
                cur = ("xor", inner, y0)
                steps.append(f"{self.schema('f_xor_comm')}({self.r(t[1])}, {self.r(t[2])})")
                terms.append(cur)
            if inner[1] != x0:                         # (y ^ x) ^ y: the inner pair too
                swapped = ("xor", ("xor", x0, y0), y0)
                steps.append(f"Equal.cong(Nat, Nat, v => io(15n, v, {self.r(y0)}), {self.r(inner)}, "
                             f"{self.r(swapped[1])}, {self.schema('f_xor_comm')}({self.r(inner[1])}, {self.r(inner[2])}))")
                terms.append(swapped)
            steps.append(f"{self.schema('f_xor_inv')}({self.r(x0)}, {self.r(y0)})")
            terms.append(x0)
            x, px = self.eliminate(x0)
            terms.append(x)
            steps.append(px)
            return x, self._chain(terms, steps)
        k, s = t[3], t[4]
        a, pa = self.eliminate(t[1])
        b, pb = self.eliminate(t[2])
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => io(15n, v, {self.r(t[2])}), {self.r(t[1])}, {self.r(a)}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => io(15n, {self.r(a)}, v), {self.r(t[2])}, {self.r(b)}, {pb})"
        terms, steps = [t, ("xor", a, t[2]), ("xor", a, b)], [first, second]
        if a == b:                                     # a ^ a (ints.xor: 0)
            terms.append(ZERO)
            steps.append(f"{self.schema('f_xor_self')}({self.r(a)})")
            return ZERO, self._chain(terms, steps)
        if s == 0:                                     # the smaller operand first: swapped
            terms.append(("xor", b, a))
            steps.append(f"{self.schema('f_xor_comm')}({self.r(a)}, {self.r(b)})")
            big, small = b, a
        else:
            big, small = a, b
        if small == ZERO:                              # a ^ 0 (ints.xor: a)
            terms.append(big)
            steps.append(f"{self.schema('f_xor_zero')}({self.r(big)})")
            return big, self._chain(terms, steps)
        K = 1 << k
        try:
            B, pB = self.bound(small)
        except NoProof:
            B = None
        if B is not None and B <= K:
            below = self.below(self.r(small), B, pB, K)
        else:
            below = self.below_tight(small, K)
            if below is None:
                raise NoProof(f"xor: {self.r(small)} is not shown below 2^{k}")
        out = xor_expansion(big, small, k)
        terms.append(out)
        steps.append(f"{self.xorbits_fact(k)}({self.r(big)}, {self.r(small)}, {below})")
        return out, self._chain(terms, steps)

    def _mask(self, a, mask):
        """(out, proof of {a & mask == out}) for an arithmetic term a: one run of bits by
        f_low or f_field (the remainder dropped where it is idle), several by
        `_mask_runs`."""
        if mask <= 0:
            raise NoProof(f"mask {mask:#x} is not one run of bits")
        low = (mask & -mask).bit_length() - 1
        run = mask >> low
        if run & (run + 1):
            return self._mask_runs(a, mask)
        j = run.bit_length()
        # above CALC: the schema's instance at these constants (2^k already spelled as a
        # literal or an opaque constant), so Bend computes no power
        big = max(mask, 1 << (low + j)) > CALC
        if low == 0:
            q = a
            out = ("mod", a, 1 << j)
            step = f"{self.low_fact(j)}({self.r(a)})" if big else f"f_low({self.r(a)}, {j}n)"
        else:
            q = ("div", a, 1 << low)
            out = ("mul", ("mod", q, 1 << j), ("c", 1 << low))
            step = f"{self.field_fact(low, j)}({self.r(a)})" if big else f"f_field({self.r(a)}, {low}n, {j}n)"
        try:
            B, pB = self.bound(q)
        except NoProof:
            B = None
        if B is not None and B <= 1 << j:
            # the mod is idle (f_lo): x & (2^j - 1) 2^low on a value below 2^(low + j)
            # is its multiple of 2^low; x & -2^low on a non-negative int is too
            mid = out
            lo = (f"{self.schema('f_lo')}({self.r(q)}, {self.k(1 << j)}, "
                  f"{self.below(self.r(q), B, pB, 1 << j)})")
            if low == 0:
                out = q
                step = f"Equal.trans(Nat, {self.r(('and', a, mask))}, {self.r(mid)}, {self.r(out)}, {step}, {lo})"
            else:
                out = ("mul", q, ("c", 1 << low))
                step = (f"Equal.trans(Nat, {self.r(('and', a, mask))}, {self.r(mid)}, {self.r(out)}, {step}, "
                        f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(1 << low)}), {self.r(mid[1])}, {self.r(q)}, {lo}))")
                magic = self._magic_quotient(q)
                if magic is not None:
                    # (high word 2^s) & -2^low: q is a magic division (decode's mix, bx / 7)
                    q2, pq = magic
                    out2 = ("mul", q2, ("c", 1 << low))
                    step = (f"Equal.trans(Nat, {self.r(('and', a, mask))}, {self.r(out)}, {self.r(out2)}, {step}, "
                            f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(1 << low)}), {self.r(q)}, {self.r(q2)}, {pq}))")
                    out = out2
        elif (1 << j) - 1 > SMALL:
            raise NoProof("a mask above SMALL whose remainder is not idle")
        return out, step

    def _magic_quotient(self, q):
        """(y // d, proof of {q == y // d}) when q is ((y m) // W) 2^s // D, a high word
        shifted left and its low bits masked off (`and -2^low` after `shl`: decode's
        `mul.hi.u32 bx, -1840700269; shl 4; and -64`, bx / 7): f_cancel to
        ((y m) // W) // (D / 2^s), then Magic.bend's magic_hi where its premises hold
        (literal.LitTerms._magic_field reads the same). None for another shape."""
        from .literal import magic
        if not (q[0] == "div" and q[1][0] == "mul" and q[1][2][0] == "c"):
            return None
        x, c, D = q[1][1], q[1][2][1], q[2]
        if not (c > 1 and D > c and D % c == 0 and x[0] == "div" and x[1][0] == "mul" and x[1][2][0] == "c"):
            return None
        y, m, W, P = x[1][1], x[1][2][1], x[2], D // c
        try:
            Y, pY = self.bound(y)
        except NoProof:
            return None
        S = W * P
        d = magic(S, m, Y)
        if d is None or d - 1 > SMALL:
            return None
        e = m * d - S
        q1 = ("div", x, P)
        cancel = self.fact(f"f_cancel{c}_{D}", f"@x: Nat -> {{io(0n, Nat.mul(x, {self.k(c)}), {self.k(D)}) == "
                           f"io(0n, x, {self.k(P)}) : Nat}}", True)
        hs = self.k_mul(W, P) or "{==}"
        facts = [self.schema(n) for n in ("f_floor", "f_qr", "f_divdiv")]
        law = (f"Mg.magic_hi(~io, ~{facts[0]}, ~{facts[1]}, ~f_modlt, ~{facts[2]}, {self.k(m)}, {d - 1}n, "
               f"{self.k(W)}, {self.k(P)}, {self.k(S)}, {self.k(e)}, {self.k(Y)}, {hs}, "
               f"{self._magic_premises(m, d, S, e, Y)}, {self.r(y)}, {pY})")
        q2 = ("div", y, d)
        return q2, self._chain([q, q1, q2], [f"{cancel}({self.r(x)})", law])

    def _mask_runs(self, a, mask):
        """a & mask, mask of several runs of bits, down to one run: a product y 2^s masks
        as (y & (mask >> s)) 2^s (f_andshl, the low s bits of the product are 0), and a
        value below 2^n drops the mask's bits from n up (f_andlow)."""
        r = self.r
        if a[0] == "mul" and a[2][0] == "c" and a[2][1] > 1 and a[2][1] & (a[2][1] - 1) == 0:
            y, P = a[1], a[2][1]
            s = P.bit_length() - 1
            M2 = mask >> s
            if M2 == 0:
                raise NoProof(f"mask {mask:#x} vanishes on a multiple of {P}")
            mid = ("mul", ("and", y, M2), ("c", P))
            o, p = self._mask(y, M2)
            out = ("mul", o, ("c", P))
            cong = f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(P)}), {r(('and', y, M2))}, {r(o)}, {p})"
            return out, self._chain([("and", a, mask), mid, out], [f"{self.andshl_fact(s, mask)}({r(y)})", cong])
        try:
            B, pB = self.bound(a)
        except NoProof:
            raise NoProof(f"mask {mask:#x} is not one run of bits") from None
        n = max(B - 1, 0).bit_length()            # a < B <= 2^n
        M2 = mask & ((1 << n) - 1)
        if M2 == mask:
            raise NoProof(f"mask {mask:#x} is not one run of bits")
        if M2 == 0:
            raise NoProof(f"mask {mask:#x} vanishes on a value below {1 << n}")
        o, p = self._mask(a, M2)
        step = f"{self.andlow_fact(n, mask)}({r(a)}, {self.below(r(a), B, pB, 1 << n)})"
        return o, self._chain([("and", a, mask), ("and", a, M2), o], [step, p])

    def _and_or(self, t):
        """(A | B) & M where A and B's bits overlap but A & M and B & M's do not:
        (a | b) & M = (a & M) | (b & M) (f_andor), each part masked (`_mask`), then the
        or of the parts eliminated as an addition."""
        A, Bt, mask = t[1][1], t[1][2], t[2]
        a, pa = self.eliminate(A)
        b, pb = self.eliminate(Bt)
        inner = self._cong1(lambda v: f"io(2n, {v}, {self.k(mask)})", t[1], ("or", a, b),
                            self._cong2_or(A, Bt, a, b, pa, pb))
        ma, mb = ("and", a, mask), ("and", b, mask)
        x1, p1 = self._mask(a, mask)
        x2, p2 = self._mask(b, mask)
        out, p3 = self.eliminate(("or", x1, x2))
        mid = ("and", ("or", a, b), mask)
        step = self._chain([mid, ("or", ma, mb), ("or", x1, x2), out],
                           [f"{self.schema('f_andor')}({self.r(a)}, {self.r(b)}, {self.k(mask)})",
                            self._cong2_or(ma, mb, x1, x2, p1, p2), p3])
        return out, self._trans(t, mid, out, inner, step)

    def _chain(self, terms, proofs):
        """A proof of terms[0] == terms[-1] from proofs of each consecutive equality (None:
        the two are the same term)."""
        acc = None
        for i, p in enumerate(proofs):
            if p is None:
                continue
            acc = p if acc is None else (f"Equal.trans(Nat, {self.r(terms[0])}, {self.r(terms[i])}, "
                                         f"{self.r(terms[i + 1])}, {acc}, {p})")
        return acc

    def _wrap_sext(self, t, raw):
        op = t[0]
        if op == "wrap" or op == "sext":
            a, pa = self.eliminate(t[1], raw and op == "sext")
            limit = W32 if op == "wrap" else S31
            B, pb = self.bound(a)
            below = f"Lt.lt_trans({self.r(a)}, {self.k(B)}, {self.k(limit)}, {pb}, {self.k_lt(B, limit)})"
            inner = self._cong1(lambda v: f"io({CODE[op]}n, {v}, 0n)", t[1], a, pa)
            f = "f_wrap" if op == "wrap" else "f_sext"
            return a, self._trans(t, (op, a), a, inner, f"{f}({self.r(a)}, {below})")
        raise NoProof(f"cannot eliminate {op}")

    def _mulhi_added(self, t):
        """wrap(mul.hi.s32(x, m) + x) for m >= 2^31: nvcc's signed magic, (x m) // 2^32."""
        x, m = t[1][2], t[1][1][2]
        if not T31 <= m < WORD:
            raise NoProof("an add-back after mul.hi.s32 by a non-negative multiplier")
        a, pa = self.eliminate(x)
        A, pA = self.bound(a)
        mid = ("wrap", ("add", ("mulhi", a, m), a))
        out = ("div", ("mul", a, ("c", m)), WORD)
        inner = self._cong1(lambda v: f"io(7n, Nat.add(io(9n, {v}, {self.k(m)}), {v}), 0n)", x, a, pa)
        step = (f"{self.schema('f_mulhis')}({self.r(a)}, {self.k(m)}, {self.below(self.r(a), A, pA, T31)}, "
                f"{self.k_le(T31, m)}, {self.k_lt(m, WORD)})")
        return out, self._trans(t, mid, out, inner, step)

    def _word_magic(self, t, out, proof, raw, S=WORD):
        """(y m) // S as y // d (Magic.bend's law), unless `raw`: S = 2^32 after a high
        word, S = 2^k after a shift of a product (literal.LitTerms reads both the same way)."""
        from .literal import magic
        y, m = out[1][1], out[1][2][1]
        Y, pY = self.bound(y)
        d = None if raw else magic(S, m, Y)
        if d is None or d - 1 > SMALL:
            return out, proof
        e = m * d - S
        law = (f"Mg.magic(~io, ~{self.schema('f_floor')}, ~{self.schema('f_qr')}, ~f_modlt, {self.k(m)}, {d - 1}n, "
               f"{self.k(S)}, {self.k(e)}, {self.k(Y)}, {self._magic_premises(m, d, S, e, Y)}, {self.r(y)}, {pY})")
        q = ("div", y, d)
        return q, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, {self.r(q)}, {proof}, {law})"

    def _magic_premises(self, m, d, S, e, Y):
        """hp1, hp2, hp3 of Magic.bend's law: m d = S + e, Y e <= S, 0 < S (constant facts)."""
        hp1 = (f"Equal.trans(Nat, Nat.mul({self.k(m)}, {d}n), {self.k(m * d)}, Nat.add({self.k(S)}, {self.k(e)}), "
               f"{self.k_mul(m, d) or '{==}'}, Equal.sym(Nat, Nat.add({self.k(S)}, {self.k(e)}), {self.k(m * d)}, "
               f"{self.k_add(S, e) or '{==}'}))")
        ae = self.k_mul(Y, e) or "{==}"
        hp2 = (f"Le.eq_le(Nat.mul({self.k(Y)}, {self.k(e)}), {self.k(Y * e)}, {self.k(S)}, {ae}, "
               f"{self.k_le(Y * e, S)})")
        return f"{hp1}, {hp2}, {self.k_lt(0, S)}"

    def _shifted(self, t, a, k, out, proof):
        """After shr by k: 0 when a < 2^k; a // d when a is a high word literal.high_word
        names (Magic.bend's law, under the premises magic() checks); else a // 2^k."""
        from .literal import high_word, magic, scaled
        A, pA = self.bound(a)
        P = 1 << k
        if A <= P:
            zero = f"{self.schema('f_divsmall')}({self.r(a)}, {self.k(P)}, {self.below(self.r(a), A, pA, P)})"
            return ZERO, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, 0n, {proof}, {zero})"
        x = t[1][1] if t[1][0] == "sext" else t[1]
        if high_word(x) is None and scaled(x) is not None and a[0] == "mul" and a[2][0] == "c":
            # a product by a constant shifted: (y m) // 2^k, Magic.bend's law at S = 2^k
            return self._word_magic(t, out, proof, False, S=P)
        if not (a[0] == "div" and a[1][0] == "mul" and a[1][2][0] == "c"):
            return out, proof
        W = a[2]
        if high_word(x) is None and (x[0] != "shr" or scaled(x[1]) is None):
            return out, proof            # only a high word, or a shifted product shifted again
        y, m = a[1][1], a[1][2][1]
        Y, pY = self.bound(y)
        S = W * P
        d = magic(S, m, Y)
        if d is None or d - 1 > SMALL:
            return out, proof
        e = m * d - S
        hs = self.k_mul(W, P) or "{==}"
        facts = [self.schema(n) for n in ("f_floor", "f_qr", "f_divdiv")]
        law = (f"Mg.magic_hi(~io, ~{facts[0]}, ~{facts[1]}, ~f_modlt, ~{facts[2]}, {self.k(m)}, {d - 1}n, "
               f"{self.k(W)}, {self.k(P)}, {self.k(S)}, {self.k(e)}, {self.k(Y)}, {hs}, "
               f"{self._magic_premises(m, d, S, e, Y)}, "
               f"{self.r(y)}, {pY})")
        q = ("div", y, d)
        return q, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, {self.r(q)}, {proof}, {law})"

    def _or_inserted(self, t, a, b, inner):
        """(x 2^(i+j) + y) | b 2^i with y < 2^i, b < 2^j: a bit field inserted between the
        two parts of the other operand (TILED_2D's `(row 8 | col) | 4 (bx % 2)`), the sum
        x 2^(i+j) + (b 2^i + y) by f_orins (or f_orinsl, the operands swapped)."""
        for H, L, h_first in ((a, b, True), (b, a, False)):
            if H[0] != "add":
                continue
            for i in range(16, 0, -1):
                m = self._as_multiple(L, 1 << i)
                if m is not None:
                    break
            else:
                continue
            K1 = 1 << i
            (bq, pL) = m
            try:
                Bb, pBb = self.bound(bq)
                BQ, pQ = self.bound(H[2])
            except NoProof:
                continue
            j = max(Bb - 1, 0).bit_length()
            if j == 0 or BQ > K1:
                continue
            K2 = K1 << j
            mh = self._as_multiple(H[1], K2)
            if mh is None:
                continue
            x, pP = mh
            y = H[2]
            H2 = ("add", ("mul", x, ("c", K2)), y)
            L2 = ("mul", bq, ("c", K1))
            pH = f"Equal.cong(Nat, Nat, v => Nat.add(v, {self.r(y)}), {self.r(H[1])}, {self.r(H2[1])}, {pP})"
            mid = ("or", H, L) if h_first else ("or", L, H)
            mid2 = ("or", H2, L2) if h_first else ("or", L2, H2)
            p1, p2 = (pH, pL) if h_first else (pL, pH)
            m1 = ("or", mid2[1], mid[2])
            first = f"Equal.cong(Nat, Nat, v => io(3n, v, {self.r(mid[2])}), {self.r(mid[1])}, {self.r(mid2[1])}, {p1})"
            second = f"Equal.cong(Nat, Nat, v => io(3n, {self.r(mid2[1])}, v), {self.r(mid[2])}, {self.r(mid2[2])}, {p2})"
            to_mid2 = f"Equal.trans(Nat, {self.r(mid)}, {self.r(m1)}, {self.r(mid2)}, {first}, {second})"
            out = ("add", ("mul", x, ("c", K2)), ("add", L2, y))
            below_y = pQ if BQ == K1 else f"Lt.lt_trans({self.r(y)}, {self.k(BQ)}, {self.k(K1)}, {pQ}, {self.k_lt(BQ, K1)})"
            below_b = self.below(self.r(bq), Bb, pBb, 1 << j)
            fact = f"{self.orins_fact(i, j, h_first)}({self.r(x)}, {self.r(y)}, {self.r(bq)}, {below_y}, {below_b})"
            step = f"Equal.trans(Nat, {self.r(mid)}, {self.r(mid2)}, {self.r(out)}, {to_mid2}, {fact})"
            return out, self._trans(t, mid, out, inner, step)
        return None

    def _flat_div(self, x):
        """(x // c1) // c2 ... as x // (c1 c2 ...), with its proof (f_divdiv; the product of
        the constants by computation up to CALC, above it by a constant fact), or None."""
        if not (x[0] == "div" and x[1][0] == "div"):
            return None
        inner = self._flat_div(x[1]) or (x[1], None)
        (_, y, c1), c2 = inner[0], x[2]
        out = ("div", y, c1 * c2)
        mid = f"io(0n, io(0n, {self.r(y)}, {self.k(c1)}), {self.k(c2)})"
        first = (None if inner[1] is None else
                 f"Equal.cong(Nat, Nat, v => io(0n, v, {self.k(c2)}), {self.r(x[1])}, {self.r(inner[0])}, {inner[1]})")
        dd = f"{self.schema('f_divdiv')}({self.r(y)}, {self.k(c1)}, {self.k(c2)})"
        name = self.k_mul(c1, c2)
        prod = f"io(0n, {self.r(y)}, Nat.mul({self.k(c1)}, {self.k(c2)}))"
        if name:
            dd = (f"Equal.trans(Nat, {mid}, {prod}, {self.r(out)}, {dd}, Equal.cong(Nat, Nat, v => io(0n, {self.r(y)}, v), "
                  f"Nat.mul({self.k(c1)}, {self.k(c2)}), {self.k(c1 * c2)}, {name}))")
        else:
            dd = f"Equal.trans(Nat, {mid}, {prod}, {self.r(out)}, {dd}, {{==}})"
        proof = dd if first is None else f"Equal.trans(Nat, {self.r(x)}, {mid}, {self.r(out)}, {first}, {dd})"
        return out, proof

    def _divide(self, t):
        """rem/div by a positive constant c of a dividend below 2^31 (signed) or 2^32
        (unsigned): a % c and a // c (f_srem, f_sdiv, f_urem, f_udiv)."""
        op = t[0]
        plain, top = DIVIDE[op]
        a, pa = self.eliminate(t[1])
        b, pb = self.eliminate(t[2])
        if b[0] != "c" or not 0 < b[1] < top or b[1] - 1 > SMALL:
            raise NoProof(f"{op} by {self.r(b)}, which is not a positive constant")
        c = b[1]
        A, pA = self.bound(a)
        code = CODE[op]
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => io({code}n, v, {self.r(t[2])}), {self.r(t[1])}, {self.r(a)}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => io({code}n, {self.r(a)}, v), {self.r(t[2])}, {self.r(b)}, {pb})"
        inner = (f"Equal.trans(Nat, {self.r(t)}, io({code}n, {self.r(a)}, {self.r(t[2])}), io({code}n, {self.r(a)}, {self.r(b)}), "
                 f"{first}, {second})" if first and second else first or second)
        out = (plain, a, c)
        step = (f"{self.schema('f_' + op)}({self.r(a)}, {self.k(c)}, {self.below(self.r(a), A, pA, top)}, "
                f"{self.k_lt(0, c)}, {self.k_lt(c, top)})")
        return out, self._trans(t, (op, a, b), out, inner, step)

    def _remainder(self, t):
        """sub(x, (x // c) c) = x % c (nvcc's i % c after i / c), through f_qr and f_sub."""
        a, pa = self.eliminate(t[1])
        b, pb = self.eliminate(t[2])
        c = b[2][1] if b[0] == "mul" and b[2][0] == "c" else 0
        if c >= 2 and b[1] != ("div", a, c):
            # ((a // c1) // c2) c with c1 c2 = c: one quotient first (f_divdiv)
            flat = self._flat_div(b[1])
            if flat is not None and flat[0] == ("div", a, c):
                b0 = b
                b = ("mul", flat[0], b[2])
                step_b = f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(c)}), {self.r(b0[1])}, {self.r(flat[0])}, {flat[1]})"
                pb = step_b if pb is None else f"Equal.trans(Nat, {self.r(t[2])}, {self.r(b0)}, {self.r(b)}, {pb}, {step_b})"
        if c >= 2 and c - 1 <= SMALL and b[1] != ("div", a, c):
            # a quotient computed through others (nvcc's add-back: ((n - q) // 2 + q) // 4
            # with q = n // 7): each quotient's divisible part taken out, as ints.div does
            q, pq = self._norm_div(b[1])
            if q == ("div", a, c):
                b0 = b
                b = ("mul", q, b[2])
                step_b = f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(c)}), {self.r(b0[1])}, {self.r(q)}, {pq})"
                pb = step_b if pb is None else f"Equal.trans(Nat, {self.r(t[2])}, {self.r(b0)}, {self.r(b)}, {pb}, {step_b})"
        if not (c >= 2 and c - 1 <= SMALL and b[1] == ("div", a, c)):
            raise NoProof("a sub.s32 that is not a remainder")
        out = ("mod", a, c)
        ra, rb, rr = self.r(a), self.r(b), self.r(out)
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => io(10n, v, {self.r(t[2])}), {self.r(t[1])}, {ra}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => io(10n, {ra}, v), {self.r(t[2])}, {rb}, {pb})"
        inner = (f"Equal.trans(Nat, {self.r(t)}, io(10n, {ra}, {self.r(t[2])}), io(10n, {ra}, {rb}), {first}, {second})"
                 if first and second else first or second)
        qr = f"{self.schema('f_qr')}({ra}, {c - 1}n)"           # (a // c) c + a % c == a
        whole = f"Nat.add({rb}, {rr})"
        A, pA = self.bound(a)
        fits = f"Le.eq_lt({whole}, {ra}, {self.k(WORD)}, {qr}, {self.below(ra, A, pA, WORD)})"
        step = (f"Equal.trans(Nat, io(10n, {ra}, {rb}), io(10n, {whole}, {rb}), {rr}, "
                f"Equal.cong(Nat, Nat, v => io(10n, v, {rb}), {ra}, {whole}, Equal.sym(Nat, {whole}, {ra}, {qr})), "
                f"{self.schema('f_sub')}({rb}, {rr}, {fits}))")
        return out, self._trans(t, ("sub", a, b), out, inner, step)

    # -- linear forms: sums of atom * constant, proved equal by the ring laws ------------
    # A linear form is (((atom, coefficient), ...) sorted by the atom's rendering, constant);
    # its canonical tree is atom1 * k1 + (atom2 * k2 + (... + constant)). An atom is any
    # term that is not a sum or a product by a constant (a variable, a quotient, ...).

    def _canon(self, L):
        terms, c0 = L
        out = ("c", c0)
        for a, k in reversed(terms):
            out = ("add", ("mul", a, ("c", k)), out)
        return out

    def _form(self, d: dict, c0: int):
        return tuple(sorted(((a, k) for a, k in d.items() if k), key=lambda t: self.r(t[0]))), c0

    def _pretty(self, L):
        """The form as a plain sum (no `* 1`, no `+ 0`), as literal.of_poly writes one."""
        terms, c0 = L
        out = None
        for a, k in terms:
            t = a if k == 1 else ("mul", a, ("c", k))
            out = t if out is None else ("add", out, t)
        if c0 or out is None:
            out = ("c", c0) if out is None else ("add", out, ("c", c0))
        return out

    def _eq(self, a, b, c, p, q):
        """a == c from a == b (p) and b == c (q); None is a syntactic identity."""
        if p is None:
            return q
        if q is None:
            return p
        r = lambda x: x if isinstance(x, str) else self.r(x)        # a tree, or its rendering
        return f"Equal.trans(Nat, {r(a)}, {r(b)}, {r(c)}, {p}, {q})"

    def _sym(self, a, b, p):
        return None if p is None else f"Equal.sym(Nat, {self.r(a)}, {self.r(b)}, {p})"

    def _lin(self, t):
        """(L, proof of {t == canon(L)})."""
        op = t[0]
        if op == "c":
            return ((), t[1]), None
        if op == "add":
            (L1, p1), (L2, p2) = self._lin(t[1]), self._lin(t[2])
            c1, c2 = self._canon(L1), self._canon(L2)
            L, pg = self._merge(L1, L2)
            return L, self._eq(t, ("add", c1, c2), self._canon(L), self._cong2("add", t[1], t[2], c1, c2, p1, p2), pg)
        if op == "mul" and t[2][0] == "c":
            L1, p1 = self._lin(t[1])
            c1, c = self._canon(L1), t[2][1]
            L, ps = self._scale(L1, c)
            pm = self._cong1(lambda v: f"Nat.mul({v}, {self.k(c)})", t[1], c1, p1)
            return L, self._eq(t, ("mul", c1, t[2]), self._canon(L), pm, ps)
        return (((t, 1),), 0), f"Ring.lin_atom({self.r(t)})"

    def _scale(self, L, c):
        """(L c, proof of {canon(L) * c == canon(L c)})."""
        terms, c0 = L
        src = ("mul", self._canon(L), ("c", c))
        if c == 0:
            return ((), 0), f"Ring.mul_zero_r({self.r(self._canon(L))})"
        if not terms:
            return ((), c0 * c), self.k_mul(c0, c) or "{==}"
        (a, k), rest = terms[0], (terms[1:], c0)
        m, r = ("mul", a, ("c", k)), self._canon(rest)
        mid = ("add", ("mul", m, ("c", c)), ("mul", r, ("c", c)))
        split = f"Ring.add_mul({self.r(m)}, {self.r(r)}, {self.k(c)})"
        kc = ("mul", ("c", k), ("c", c))
        mk = ("mul", a, ("c", k * c))
        pa = self._eq(("mul", m, ("c", c)), ("mul", a, kc), mk, f"Ring.mul_assoc({self.r(a)}, {self.k(k)}, {self.k(c)})",
                      self._cong1(lambda v: f"Nat.mul({self.r(a)}, {v})", kc, ("c", k * c), self.k_mul(k, c) or "{==}"))
        Lr, pr = self._scale(rest, c)
        out = (((a, k * c),) + Lr[0], Lr[1])
        both = self._cong2("add", ("mul", m, ("c", c)), ("mul", r, ("c", c)), mk, self._canon(Lr), pa, pr)
        return out, self._eq(src, mid, self._canon(out), split, both)

    def _merge(self, L1, L2):
        """(L1 + L2, proof of {canon(L1) + canon(L2) == canon(L1 + L2)})."""
        (T1, c1), (T2, c2) = L1, L2
        A, B = self._canon(L1), self._canon(L2)
        src = ("add", A, B)
        key = lambda T: self.r(T[0][0])
        if not T1 and not T2:
            return ((), c1 + c2), self.k_add(c1, c2) or "{==}"
        if not T1 or (T2 and key(T2) < key(T1)):
            (b, l), rest = T2[0], (T2[1:], c2)
            m, r = ("mul", b, ("c", l)), self._canon(rest)
            mid = ("add", m, ("add", A, r))
            step = f"Ring.add_left_comm({self.r(A)}, {self.r(m)}, {self.r(r)})"
            L, p = self._merge(L1, rest)
            out = (((b, l),) + L[0], L[1])
            tail = self._cong1(lambda v: f"Nat.add({self.r(m)}, {v})", ("add", A, r), self._canon(L), p)
            return out, self._eq(src, mid, self._canon(out), step, tail)
        (a, k), rest = T1[0], (T1[1:], c1)
        m, r = ("mul", a, ("c", k)), self._canon(rest)
        if not T2 or key(T1) < key(T2):
            mid = ("add", m, ("add", r, B))
            step = f"Ring.add_assoc({self.r(m)}, {self.r(r)}, {self.r(B)})"
            L, p = self._merge(rest, L2)
            out = (((a, k),) + L[0], L[1])
            tail = self._cong1(lambda v: f"Nat.add({self.r(m)}, {v})", ("add", r, B), self._canon(L), p)
            return out, self._eq(src, mid, self._canon(out), step, tail)
        (_, l), rest2 = T2[0], (T2[1:], c2)
        m2, r2 = ("mul", a, ("c", l)), self._canon(rest2)
        mid = ("add", ("add", m, m2), ("add", r, r2))
        step = f"Ring.add_swap4({self.r(m)}, {self.r(r)}, {self.r(m2)}, {self.r(r2)})"
        kl = ("add", ("c", k), ("c", l))
        ml = ("mul", a, ("c", k + l))
        join = self._eq(("add", m, m2), ("mul", a, kl), ml,
                        f"Equal.sym(Nat, {self.r(('mul', a, kl))}, {self.r(('add', m, m2))}, "
                        f"Ring.mul_add({self.r(a)}, {self.k(k)}, {self.k(l)}))",
                        self._cong1(lambda v: f"Nat.mul({self.r(a)}, {v})", kl, ("c", k + l), self.k_add(k, l) or "{==}"))
        L, p = self._merge(rest, rest2)
        out = (((a, k + l),) + L[0], L[1])
        both = self._cong2("add", ("add", m, m2), ("add", r, r2), ml, self._canon(L), join, p)
        return out, self._eq(src, mid, self._canon(out), step, both)

    def _norm_div(self, t):
        """(t', proof of {t == t'}): every quotient (Y c + R) // c in t written Y + R // c
        (Mg.div_add_mul), and Y where R < c (f_divsmall), innermost first: the part of a
        dividend its divisor divides taken out, as ints.div does. A fallback of
        _remainder, for a quotient nvcc computes through others."""
        op = t[0]
        if op in ("add", "mul"):
            a, pa = self._norm_div(t[1])
            b, pb = self._norm_div(t[2])
            return (op, a, b), self._cong2(op, t[1], t[2], a, b, pa, pb)
        if op == "mod":
            a, pa = self._norm_div(t[1])
            return ("mod", a, t[2]), self._cong1(lambda v: f"io(1n, {v}, {self.k(t[2])})", t[1], a, pa)
        if op != "div":
            return t, None
        x, px = self._norm_div(t[1])
        c = t[2]
        cur = ("div", x, c)
        p0 = self._cong1(lambda v: f"io(0n, {v}, {self.k(c)})", t[1], x, px)
        if c < 2 or c - 1 > SMALL:
            return cur, p0
        L, pL = self._lin(x)
        dq = {a: k // c for a, k in L[0] if k % c == 0}
        dr = {a: k for a, k in L[0] if k % c}
        q0, r0 = divmod(L[1], c)
        if not dq and not q0:
            return cur, p0
        Y, R = self._pretty(self._form(dq, q0)), self._pretty(self._form(dr, r0))
        split = ("add", ("mul", Y, ("c", c)), R)
        Ls, ps = self._lin(split)
        if Ls != L:
            return cur, p0
        to_split = self._eq(x, self._canon(L), split, pL, self._sym(split, self._canon(L), ps))
        facts = [self.schema(n) for n in ("f_floor", "f_qr")]
        law = (f"Mg.div_add_mul(~io, ~{facts[0]}, ~{facts[1]}, ~f_modlt, {self.r(Y)}, {self.r(R)}, {c - 1}n)")
        out = ("add", Y, ("div", R, c))
        split_div = ("div", split, c)
        p = self._eq(cur, split_div, out, self._cong1(lambda v: f"io(0n, {v}, {self.k(c)})", x, split, to_split), law)
        below = self.below_tight(R, c)
        if below is not None:                    # R // c == 0
            zero = f"{self.schema('f_divsmall')}({self.r(R)}, {self.k(c)}, {below})"
            ry = self.r(Y)
            step = (f"Equal.trans(Nat, {self.r(out)}, Nat.add({ry}, 0n), {ry}, Equal.cong(Nat, Nat, "
                    f"v => Nat.add({ry}, v), {self.r(('div', R, c))}, 0n, {zero}), Mg.add_zero_r({ry}))")
            p = self._eq(cur, out, Y, p, step)
            out = Y
        return out, self._eq(t, cur, out, p0, p)

    def _expand(self, x, chain):
        """(E, proof of {x == E}): x in the mixed radix `chain` (ints.digits, least
        significant first), E = ((x // P) c_n + ...) c_1 + x % c_1 with the digits
        (x // P_j) % c_(j+1) and one quotient x // P (P the product of the chain): f_qr at
        each digit, f_divdiv to keep each quotient one atom (as ints.div does)."""
        Ps = [1]
        for ci in chain:
            if ci - 1 > SMALL:
                raise NoProof("a digit above SMALL")
            Ps.append(Ps[-1] * ci)
        ys = [x] + [("div", x, P) for P in Ps[1:]]
        E, pE = ys[-1], None                          # {ys[j] == E}
        for j in range(len(chain), 0, -1):
            ci, y = chain[j - 1], ys[j - 1]
            q_raw = ("div", y, ci)
            to_q = None                               # x // c1 is ys[1] itself
            if j > 1:                                 # (x // P) // ci == x // (P ci)
                prod = ("mul", ("c", Ps[j - 1]), ("c", ci))
                to_q = self._eq(q_raw, f"io(0n, {self.r(x)}, {self.r(prod)})", ys[j],
                                f"{self.schema('f_divdiv')}({self.r(x)}, {self.k(Ps[j - 1])}, {self.k(ci)})",
                                self._cong1(lambda v: f"io(0n, {self.r(x)}, {v})", prod, ("c", Ps[j]),
                                            self.k_mul(Ps[j - 1], ci) or "{==}"))
            p_q = self._eq(q_raw, ys[j], E, to_q, pE)
            whole = ("add", ("mul", q_raw, ("c", ci)), ("mod", y, ci))
            back = f"Equal.sym(Nat, {self.r(whole)}, {self.r(y)}, {self.schema('f_qr')}({self.r(y)}, {ci - 1}n))"
            new = ("add", ("mul", E, ("c", ci)), ("mod", y, ci))
            step = self._cong1(lambda v: f"Nat.add(Nat.mul({v}, {self.k(ci)}), {self.r(('mod', y, ci))})", q_raw, E, p_q)
            E, pE = new, self._eq(y, whole, new, back, step)
        return E, pE

    def _difference(self, a, b):
        """(R, proof of {a == b + R}) for a natural R: the linear forms of a and b
        subtracted, a negative quotient term -k (x // c) cancelled through a x = a c (x // c)
        + a (x % c) with x % c as its digits (ints.split_negative writes the same
        polynomial; literal.LitTerms keeps it)."""
        from . import ints
        (LA, pA), (LB, _) = self._lin(a), self._lin(b)
        D = dict(LA[0])
        for at, k in LB[0]:
            D[at] = D.get(at, 0) - k
        c0 = LA[1] - LB[1]
        rest = dict(LA[0])
        rest_c = LA[1]
        splits = []
        for _ in range(8):
            neg = sorted((at for at, k in D.items() if k < 0), key=self.r)
            if not neg:
                break
            at = neg[0]
            if at[0] != "div" or at[2] - 1 > SMALL:
                raise NoProof(f"a negative term {self.r(at)} in a difference")
            x, c = at[1], at[2]
            Lx, _ = self._lin(x)
            mult = -(-(-D[at]) // c)
            if any(D.get(xa, 0) < mult * xk or rest.get(xa, 0) < mult * xk for xa, xk in Lx[0]) or \
                    c0 < mult * Lx[1] or rest_c < mult * Lx[1]:
                raise NoProof(f"a negative term {self.r(at)} that the difference does not cover")
            for xa, xk in Lx[0]:
                D[xa] -= mult * xk
                rest[xa] -= mult * xk
            c0 -= mult * Lx[1]
            rest_c -= mult * Lx[1]
            chain = ints.digits(c)
            E, pE = self._expand(x, chain)
            LE, _ = self._lin(E)
            for ea, ek in LE[0]:
                D[ea] = D.get(ea, 0) + mult * ek
            c0 += mult * LE[1]
            splits.append((x, mult, E, pE))
        else:
            raise NoProof("too many negative terms in a difference")
        if c0 < 0 or any(k < 0 for k in D.values()):
            raise NoProof("a difference that is not a natural number")
        R = self._pretty(self._form(D, c0))
        target = ("add", b, R)
        Lt_, pT = self._lin(target)
        if not splits:
            if Lt_ != LA:
                raise NoProof("a difference whose linear forms do not match")
            return R, self._eq(a, self._canon(LA), target, pA, self._sym(target, self._canon(LA), pT))
        # a == canon(LA) == x1 m1 + (... + canon(rest)) == E1 m1 + ... == canon(LT) == b + R
        T1 = T2 = self._canon(self._form(rest, rest_c))
        pT12 = None
        for x, mult, E, pE in reversed(splits):
            T1n, T2n = ("add", ("mul", x, ("c", mult)), T1), ("add", ("mul", E, ("c", mult)), T2)
            # (x m + T1) == (E m + T2), from x == E and T1 == T2
            px = self._cong1(lambda v: f"Nat.mul({v}, {self.k(mult)})", x, E, pE)
            pT12 = self._cong2("add", ("mul", x, ("c", mult)), T1, ("mul", E, ("c", mult)), T2, px, pT12)
            T1, T2 = T1n, T2n
        L1, p1 = self._lin(T1)
        L2, p2 = self._lin(T2)
        if L1 != LA or L2 != Lt_:
            raise NoProof("a split difference whose linear forms do not match")
        c_a, c_t = self._canon(LA), self._canon(Lt_)
        chain = self._eq(a, c_a, T1, pA, self._sym(T1, c_a, p1))
        chain = self._eq(a, T1, T2, chain, pT12)
        chain = self._eq(a, T2, c_t, chain, p2)
        return R, self._eq(a, c_t, target, chain, self._sym(target, c_t, pT))

    def _sub_core(self, t, a, b, inner):
        """sub(a, b) == R where a == b + R (f_sub): (R, proof of {t == R}, proof of {a == b + R})."""
        R, p_eq = self._difference(a, b)
        whole = ("add", b, R)
        W_, pW = self.bound(whole)
        fits = self.below(self.r(whole), W_, pW, WORD)
        ra, rb = self.r(a), self.r(b)
        step = self._eq(("sub", a, b), ("sub", whole, b), R,
                        self._cong1(lambda v: f"io(10n, {v}, {rb})", a, whole, p_eq),
                        f"{self.schema('f_sub')}({rb}, {self.r(R)}, {fits})")
        return R, self._trans(t, ("sub", a, b), R, inner, step), p_eq

    def _sub_general(self, t):
        """sub(x, y) of a difference that is a natural number (a sub.s32 or a 16-bit sub
        that literal.LitTerms reads as x - y: the add-back `tx - tx // 7` of nvcc's
        unsigned magic division)."""
        a, pa = self.eliminate(t[1])
        b, pb = self.eliminate(t[2])
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => io(10n, v, {self.r(t[2])}), {self.r(t[1])}, {self.r(a)}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => io(10n, {self.r(a)}, v), {self.r(t[2])}, {self.r(b)}, {pb})"
        inner = (f"Equal.trans(Nat, {self.r(t)}, io(10n, {self.r(a)}, {self.r(t[2])}), {self.r(('sub', a, b))}, {first}, {second})"
                 if first and second else first or second)
        R, proof, _ = self._sub_core(t, a, b, inner)
        return R, proof

    def _negative_word(self, s):
        """For s = x + w with w the word m >= 2^31 of a negative immediate -k (k = 2^32 - m),
        or the wrapped product q m: (x, q or None, m, x's side, whether q is the product's
        right operand), or None."""
        for xi, wi in ((1, 2), (2, 1)):
            w = s[wi]
            if w[0] == "c" and T31 <= w[1] < WORD:
                return s[xi], None, w[1], xi, False
            if w[0] == "wrap" and w[1][0] == "mul":
                u, v = w[1][1], w[1][2]
                if v[0] == "c" and T31 <= v[1] < WORD:
                    return s[xi], u, v[1], xi, False
                if u[0] == "c" and T31 <= u[1] < WORD:
                    return s[xi], v, u[1], xi, True
        return None

    def _wrap_negative(self, t):
        """wrap(x + m) and wrap(wrap(q m) + x) for the word m = 2^32 - k of a negative
        immediate: x - k and x - q k (f_aneg, f_mneg) where that is a natural number, then
        the difference (f_sub): codex mnist_mlp's `mad.lo.s32 %r, c, -3456, i`."""
        X, Q, m, xi, q_right = self._negative_word(t[1])
        k = WORD - m
        x, px = self.eliminate(X)
        rm, rx = self.k(m), self.r(x)
        hk = self.k_add(m, k)
        if Q is None:
            mid = ("wrap", ("add", x, ("c", m)))
            if xi == 1:
                inner = self._cong1(lambda v: f"io(7n, Nat.add({v}, {rm}), 0n)", X, x, px)
            else:                                # wrap(m + X) == wrap(m + x) == wrap(x + m)
                pre = ("wrap", ("add", ("c", m), x))
                inner = self._eq(t, pre, mid, self._cong1(lambda v: f"io(7n, Nat.add({rm}, {v}), 0n)", X, x, px),
                                 f"Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add({rm}, {rx}), Nat.add({rx}, {rm}), "
                                 f"Ring.add_comm({rm}, {rx}))")
            b = ("c", k)
            name, args = "f_aneg", f"{rx}, {rm}, {self.k(k)}"
        else:
            q, pq = self.eliminate(Q)
            rq = self.r(q)
            wq = ("wrap", ("mul", q, ("c", m)))
            mid = ("wrap", ("add", wq, x))
            # the word's product as q m, then the sum as (q m) + x
            prod0 = ("mul", ("c", m), Q) if q_right else ("mul", Q, ("c", m))
            prod1 = ("mul", ("c", m), q) if q_right else ("mul", q, ("c", m))
            ctx_w = (lambda v: f"io(7n, Nat.add(io(7n, {v}, 0n), {self.r(X)}), 0n)") if xi == 2 else \
                    (lambda v: f"io(7n, Nat.add({self.r(X)}, io(7n, {v}, 0n)), 0n)")
            s0 = t
            s1 = ("wrap", ("add", ("wrap", prod1), X) if xi == 2 else ("add", X, ("wrap", prod1)))
            p01 = self._cong1(ctx_w, prod0, prod1, None if pq is None else self._cong1(
                (lambda v: f"Nat.mul({rm}, {v})") if q_right else (lambda v: f"Nat.mul({v}, {rm})"), Q, q, pq))
            s2 = ("wrap", ("add", wq, X) if xi == 2 else ("add", X, wq))
            p12 = None
            if q_right:
                ctx2 = (lambda v: f"io(7n, Nat.add(io(7n, {v}, 0n), {self.r(X)}), 0n)") if xi == 2 else \
                       (lambda v: f"io(7n, Nat.add({self.r(X)}, io(7n, {v}, 0n)), 0n)")
                p12 = (f"Equal.cong(Nat, Nat, v => {ctx2('v')}, Nat.mul({rm}, {rq}), Nat.mul({rq}, {rm}), "
                       f"Ring.mul_comm({rm}, {rq}))")
            s3 = ("wrap", ("add", wq, x) if xi == 2 else ("add", x, wq))
            ctx3 = (lambda v: f"io(7n, Nat.add({self.r(wq)}, {v}), 0n)") if xi == 2 else \
                   (lambda v: f"io(7n, Nat.add({v}, {self.r(wq)}), 0n)")
            p23 = self._cong1(ctx3, X, x, px)
            p34 = None
            if xi == 1:
                p34 = (f"Equal.cong(Nat, Nat, v => io(7n, v, 0n), Nat.add({rx}, {self.r(wq)}), Nat.add({self.r(wq)}, {rx}), "
                       f"Ring.add_comm({rx}, {self.r(wq)}))")
            inner = self._eq(s0, s1, s2, p01, p12)
            inner = self._eq(s0, s2, s3, inner, p23)
            inner = self._eq(s0, s3, mid, inner, p34)
            b = ("mul", q, ("c", k))
            name, args = "f_mneg", f"{rq}, {rx}, {rm}, {self.k(k)}"
        R, p_eq = self._difference(x, b)
        rb, rR = self.r(b), self.r(R)
        whole = ("add", b, R)
        le = (f"Le.le_eq({rb}, {self.r(whole)}, {rx}, Le.le_add_r({rb}, {rR}), "
              f"{self._sym(x, whole, p_eq) or '{==}'})")
        X_, pX = self.bound(x)
        hx = self.below(rx, X_, pX, WORD)
        to_sub = f"{self.schema(name)}({args}, {hk or '{==}'}, {le}, {hx})"
        W_, pW = self.bound(whole)
        fits = self.below(self.r(whole), W_, pW, WORD)
        sub = ("sub", x, b)
        rest = self._eq(sub, ("sub", whole, b), R,
                        self._cong1(lambda v: f"io(10n, {v}, {rb})", x, whole, p_eq),
                        f"{self.schema('f_sub')}({rb}, {rR}, {fits})")
        step = self._eq(mid, sub, R, to_sub, rest)
        return R, self._eq(t, mid, R, inner, step)

    def _as_multiple(self, t, K):
        """(q, proof of {t == q * K}) for a sum of products by multiples of K, or None.
        Proved by NatRing's mul_assoc and add_mul; constants by computation up to CALC,
        above it by a constant fact."""
        rt = self.r(t)
        if t[0] == "c":
            if t[1] % K or (t[1] == 0 and K > CALC):
                return None
            q = ("c", t[1] // K)
            if t[1] <= CALC:
                return q, "{==}"
            return q, f"Equal.sym(Nat, Nat.mul({self.k(q[1])}, {self.k(K)}), {rt}, {self.k_mul(q[1], K)})"
        if t[0] == "mul" and t[2][0] == "c" and t[2][1] % K == 0 and t[2][1]:
            x, c = t[1], t[2][1]
            n = c // K
            q = ("mul", x, ("c", n)) if n > 1 else x
            if n == 1:
                return q, "{==}"
            rx, mq = self.r(x), f"Nat.mul(Nat.mul({self.r(x)}, {self.k(n)}), {self.k(K)})"
            assoc = f"Ring.mul_assoc({rx}, {self.k(n)}, {self.k(K)})"        # mq == x (n K)
            name = self.k_mul(n, K)
            nk = f"Nat.mul({rx}, Nat.mul({self.k(n)}, {self.k(K)}))"
            if name:
                to_c = f"Equal.cong(Nat, Nat, v => Nat.mul({rx}, v), Nat.mul({self.k(n)}, {self.k(K)}), {self.k(c)}, {name})"
                fwd = f"Equal.trans(Nat, {mq}, {nk}, {rt}, {assoc}, {to_c})"
            else:
                fwd = f"Equal.trans(Nat, {mq}, {nk}, {rt}, {assoc}, {{==}})"
            return q, f"Equal.sym(Nat, {mq}, {rt}, {fwd})"
        if t[0] == "mul" and t[2][0] == "c" and t[1][0] == "mul" and t[1][2][0] == "c" and t[2][1] and t[1][2][1]:
            # (x c1) c2 with K | c1 c2 but not c2 (an index scaled twice, 192 then 4): one
            # product x (c1 c2) first (mul_assoc and the constant c1 c2)
            x, c1, c2 = t[1][1], t[1][2][1], t[2][1]
            if (c1 * c2) % K:
                return None
            flat = ("mul", x, ("c", c1 * c2))
            m = self._as_multiple(flat, K)
            if m is None:
                return None
            nk = f"Nat.mul({self.r(x)}, Nat.mul({self.k(c1)}, {self.k(c2)}))"
            name = self.k_mul(c1, c2)
            to_c = (f"Equal.cong(Nat, Nat, v => Nat.mul({self.r(x)}, v), Nat.mul({self.k(c1)}, {self.k(c2)}), "
                    f"{self.k(c1 * c2)}, {name})" if name else "{==}")
            to_flat = (f"Equal.trans(Nat, {rt}, {nk}, {self.r(flat)}, Ring.mul_assoc({self.r(x)}, {self.k(c1)}, "
                       f"{self.k(c2)}), {to_c})")
            q, p = m
            return q, f"Equal.trans(Nat, {rt}, {self.r(flat)}, Nat.mul({self.r(q)}, {self.k(K)}), {to_flat}, {p})"
        if t[0] == "mul" and t[2][0] == "c" and t[1][0] == "add" and t[2][1]:
            # (u + v) c with K | each of u c and v c but not c (attend's byte offset
            # (q 32 + tx 256) 4 under the or with 16): distributed first (add_mul)
            u, v, c = t[1][1], t[1][2], t[2][1]
            dist = ("add", ("mul", u, ("c", c)), ("mul", v, ("c", c)))
            m = self._as_multiple(dist, K)
            if m is None:
                return None
            q, p = m
            return q, (f"Equal.trans(Nat, {rt}, {self.r(dist)}, Nat.mul({self.r(q)}, {self.k(K)}), "
                       f"Ring.add_mul({self.r(u)}, {self.r(v)}, {self.k(c)}), {p})")
        if t[0] == "add":
            u, v = self._as_multiple(t[1], K), self._as_multiple(t[2], K)
            if u is None or v is None:
                return None
            (qu, pu), (qv, pv) = u, v
            q = ("add", qu, qv)
            ku = f"Nat.mul({self.r(qu)}, {self.k(K)})"
            kv = f"Nat.mul({self.r(qv)}, {self.k(K)})"
            first = f"Equal.cong(Nat, Nat, w => Nat.add(w, {self.r(t[2])}), {self.r(t[1])}, {ku}, {pu})"
            second = f"Equal.cong(Nat, Nat, w => Nat.add({ku}, w), {self.r(t[2])}, {kv}, {pv})"
            split = f"Nat.add({ku}, {kv})"
            both = (f"Equal.trans(Nat, {rt}, Nat.add({ku}, {self.r(t[2])}), {split}, {first}, {second})")
            join = (f"Equal.sym(Nat, Nat.mul({self.r(q)}, {self.k(K)}), {split}, "
                    f"Ring.add_mul({self.r(qu)}, {self.r(qv)}, {self.k(K)}))")
            return q, f"Equal.trans(Nat, {rt}, {split}, Nat.mul({self.r(q)}, {self.k(K)}), {both}, {join})"
        return None

    def _multiple(self, t):
        """t spelled as q * 2^k: (q, 2^k), or None."""
        if t[0] == "mul" and t[2][0] == "c" and t[2][1] & (t[2][1] - 1) == 0:
            return t[1], t[2][1]
        if t[0] == "c" and t[1] > 0:
            low = t[1] & -t[1]
            return ("c", t[1] // low), low
        return None

    def _or_fact(self, K, lo_first=True):
        k = K.bit_length() - 1
        if not lo_first:                 # the same schema with the operands of the or swapped
            return self.fact(f"f_orhi{k}", f"@a: Nat -> @b: Nat -> {{Nat.is_lt(b, {self.k(K)}) == True{{}} : Bool}} -> "
                             f"{{io(3n, Nat.mul(a, {self.k(K)}), b) == Nat.add(Nat.mul(a, {self.k(K)}), b) : Nat}}", True)
        return self.fact(f"f_or{k}", f"@a: Nat -> @b: Nat -> {{Nat.is_lt(b, {self.k(K)}) == True{{}} : Bool}} -> "
                         f"{{io(3n, b, Nat.mul(a, {self.k(K)})) == Nat.add(Nat.mul(a, {self.k(K)}), b) : Nat}}", True)

    # -- proof plumbing ------------------------------------------------------------------
    def _cong1(self, ctx, old, new, p):
        if p is None:
            return None
        return f"Equal.cong(Nat, Nat, v => {ctx('v')}, {self.r(old)}, {self.r(new)}, {p})"

    def _cong2(self, op, a0, b0, a1, b1, pa, pb):
        f = "Nat.add" if op == "add" else "Nat.mul"
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => {f}(v, {self.r(b0)}), {self.r(a0)}, {self.r(a1)}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => {f}({self.r(a1)}, v), {self.r(b0)}, {self.r(b1)}, {pb})"
        if first and second:
            return (f"Equal.trans(Nat, {f}({self.r(a0)}, {self.r(b0)}), {f}({self.r(a1)}, {self.r(b0)}), "
                    f"{f}({self.r(a1)}, {self.r(b1)}), {first}, {second})")
        return first or second

    def _cong2_or(self, a0, b0, a1, b1, pa, pb):
        first = None if pa is None else f"Equal.cong(Nat, Nat, v => io(3n, v, {self.r(b0)}), {self.r(a0)}, {self.r(a1)}, {pa})"
        second = None if pb is None else f"Equal.cong(Nat, Nat, v => io(3n, {self.r(a1)}, v), {self.r(b0)}, {self.r(b1)}, {pb})"
        if first and second:
            return (f"Equal.trans(Nat, io(3n, {self.r(a0)}, {self.r(b0)}), io(3n, {self.r(a1)}, {self.r(b0)}), "
                    f"io(3n, {self.r(a1)}, {self.r(b1)}), {first}, {second})")
        return first or second

    def _trans(self, t, mid, out, inner, step, via_hi=None):
        """t == mid (inner, by the children) then mid == out (step)."""
        if via_hi is not None:                 # the high part of an or, spelled q * 2^k
            hi, form, at = via_hi              # `at`: the or operand (1 or 2) the high part is
            if self.r(hi) != self.r(form):
                # a constant: q * 2^k computes to it (both small), or a fact says so
                q, K = form[1][1], form[2][1]
                if q * K > CALC:
                    name = self.k_mul(q, K)
                    other = self.r(mid[3 - at])
                    ctx = (lambda v: f"io(3n, {other}, {v})") if at == 2 else (lambda v: f"io(3n, {v}, {other})")
                    step = (f"Equal.trans(Nat, {self.r(mid)}, {ctx(self.r(form))}, {self.r(out)}, "
                            f"Equal.cong(Nat, Nat, v => {ctx('v')}, {self.r(hi)}, {self.r(form)}, "
                            f"Equal.sym(Nat, {self.r(form)}, {self.r(hi)}, {name})), {step})")
        if inner is None:
            return step
        return f"Equal.trans(Nat, {self.r(t)}, {self.r(mid)}, {self.r(out)}, {inner}, {step})"


ZERO = ("c", 0)


def _one_run(mask):
    run = mask >> ((mask & -mask).bit_length() - 1) if mask > 0 else 0
    return mask > 0 and not run & (run + 1)


def facts(w: Writer):
    return [
    ("f_wrap", f"@x: Nat -> {{Nat.is_lt(x, {w.k(W32)}) == True{{}} : Bool}} -> {{io(7n, x, 0n) == x : Nat}}"),
    ("f_sext", f"@x: Nat -> {{Nat.is_lt(x, {w.k(S31)}) == True{{}} : Bool}} -> {{io(8n, x, 0n) == x : Nat}}"),
    ("f_shl", "@a: Nat -> @k: Nat -> {io(4n, a, k) == Nat.mul(a, Nat.pow(2n, k)) : Nat}"),
    ("f_shr", "@a: Nat -> @k: Nat -> {io(5n, a, k) == io(0n, a, Nat.pow(2n, k)) : Nat}"),
    ("f_low", "@x: Nat -> @k: Nat -> {io(2n, x, Nat.sub(Nat.pow(2n, k), 1n)) == io(1n, x, Nat.pow(2n, k)) : Nat}"),
    ("f_field", "@x: Nat -> @i: Nat -> @j: Nat -> {io(2n, x, Nat.mul(Nat.sub(Nat.pow(2n, j), 1n), Nat.pow(2n, i))) == "
                "Nat.mul(io(1n, io(0n, x, Nat.pow(2n, i)), Nat.pow(2n, j)), Nat.pow(2n, i)) : Nat}"),
    ("f_modlt", "@a: Nat -> @b: Nat -> {Nat.is_lt(io(1n, a, 1n+b), 1n+b) == True{} : Bool}"),
    ("f_divlt", "@a: Nat -> @b: Nat -> @c: Nat -> {Nat.is_lt(a, Nat.mul(c, b)) == True{} : Bool} -> "
                "{Nat.is_lt(io(0n, a, b), c) == True{} : Bool}"),
    ]


def law(name: str, t, bounds: dict[str, int]):
    """A Bend law `t == eliminate(t)`, with its proof, or NoProof."""
    w = Writer(bounds)
    out, proof = w.eliminate(t)
    statement, params = _statement(name, t, out, w, bounds)
    text = statement + f"def {name}({', '.join(params)}):\n  {proof or '{==}'}\n"
    return text, out, w


def _statement(name, t, out, w, bounds):
    lhs, rhs = w.r(t), w.r(out)
    w.k(W32), w.k(S31)
    for limit in bounds.values():
        w.k(limit)
    params, clauses = ["io"], ["  for ~io: Nat -> Nat -> Nat -> Nat"]
    for v, n in sorted(w.consts.items()):          # opaque constants first: facts mention them
        clauses.append(f"  for ~{n}: Nat")
        params.append(n)
    for n, ty in facts(w):
        clauses.append(f"  for ~{n}: {ty}")
        params.append(n)
    for n, ty in w.facts:
        clauses.append(f"  for ~{n}: {ty}")
        params.append(n)
    for v in sorted(bounds):
        clauses.append(f"  for +{v}: Nat")
        clauses.append(f"  for +h_{v}: {{Nat.is_lt({v}, {w.k(bounds[v])}) == True{{}} : Bool}}")
        params += [v, f"h_{v}"]
    return f"law {name}:\n" + "\n".join(clauses) + f"\n  {{{lhs} == {rhs} : Nat}}\n\n", params


def render_arith(t) -> str:
    op = t[0]
    if op == "var": return t[1]
    if op == "c": return str(t[1])
    if op == "add": return f"({render_arith(t[1])} + {render_arith(t[2])})"
    if op == "mul": return f"{render_arith(t[1])} * {render_arith(t[2])}"
    if op == "div": return f"({render_arith(t[1])} // {t[2]})"
    if op == "mod": return f"({render_arith(t[1])} % {t[2]})"
    return f"{op}({', '.join(render_arith(x) if isinstance(x, tuple) else str(x) for x in t[1:])})"


def evaluate(t, env, _memo=None):
    """The term's value at concrete variables, with PTX's meaning for each instruction."""
    if _memo is None:
        _memo = {}
    key = id(t)
    if key in _memo:
        return _memo[key]
    op = t[0]
    if op == "var":
        res = env[t[1]]
    elif op == "c":
        res = t[1]
    else:
        a = evaluate(t[1], env, _memo)
        if op == "add": res = a + evaluate(t[2], env, _memo)
        elif op == "mul": res = a * evaluate(t[2], env, _memo)
        elif op == "shl": res = a << t[2]
        elif op == "shr": res = a >> t[2]
        elif op == "and": res = a & t[2]
        elif op == "or": res = a | evaluate(t[2], env, _memo)
        elif op == "xor": res = a ^ evaluate(t[2], env, _memo)
        elif op == "div": res = a // t[2]
        elif op == "mod": res = a % t[2]
        elif op == "wrap": res = a & 0xFFFFFFFF
        elif op == "sext": res = a if a < 2 ** 31 else a - 2 ** 32
        elif op == "mulhi":
            s = lambda x: x - (x >> 31 << 32)                  # a 32-bit word, signed
            res = ((s(a) * s(t[2])) >> 32) & 0xFFFFFFFF
        elif op == "sub": res = (a - evaluate(t[2], env, _memo)) & 0xFFFFFFFF
        elif op in DIVIDE:
            b = evaluate(t[2], env, _memo)
            if op[0] == "s":                                   # C: truncate toward zero
                s = lambda x: x - (x >> 31 << 32)
                x, y = s(a), s(b)
                q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)
                res = (q if op == "sdiv" else x - q * y) & 0xFFFFFFFF
            else:
                res = a // b if op == "udiv" else a % b
        else:
            raise ValueError(op)
    _memo[key] = res
    return res


def check_bend(source, dependencies, timeout):
    """Replay generated laws and their proof bodies in an isolated Bend module."""
    bend = prove.bend_binary()
    if not bend:
        raise NoProof("Bend is not installed")
    with TemporaryDirectory(prefix="lemma-ptx-") as directory:
        path = Path(directory)
        for name, body in dependencies.items():
            (path / name).write_text(body)
        (path / "Check.bend").write_text(source)
        try:
            ok, log = prove._bend(directory, "Check.bend", timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise NoProof(f"Bend unavailable: {exc}") from exc
        if not ok:
            raise NoProof(f"Bend rejected the integer certificate: {log[:400]}")


def libraries(*names):
    """Snapshot the permitted local libraries, with imports relative to the replay directory."""
    folder = Path(__file__).parent / "bend"
    aliases = {"NatLt": "Lt", "NatLe": "Le", "NatRing": "Ring", "Magic": "Mg", "Prelude": "P",
               "Lemmas": "Lem", "StemModel": "S"}
    imports = {"import Base"} | {f"import ./{n}.bend as {a}" for n, a in aliases.items()}
    files = {}
    for name in names:
        root = Path(prove.HERE) / "bend" if name in ("Lemmas", "Prelude") else folder
        try:
            body = (root / f"{name}.bend").read_text().replace("../../../lemma/bend/", "./")
        except OSError as exc:
            raise NoProof(f"missing Bend library: {exc}") from exc
        problem = prove.screen(body, imports, needs=None)
        if problem:
            raise NoProof(f"{name}: {problem}")
        files[f"{name}.bend"] = body
    return files


BIT_IMPORTS = "import Base\nimport ./NatLt.bend as Lt\nimport ./NatLe.bend as Le\n"
MAGIC_IMPORT = "import ./Magic.bend as Mg\n"
RING_IMPORT = "import ./NatRing.bend as Ring\n"


@dataclass
class CheckedLaw:
    term: tuple
    plain: tuple
    bounds: dict
    source: str


def _checked_statement(name, tree, plain, bounds, proposal):
    """The proposer can select true instances of the bit schemas, never add a premise."""
    w = Writer(bounds)
    for n in proposal.consts:
        w.k(n)
    for fact, _ in proposal.facts:
        arithmetic = re.fullmatch(r"c_(add|mul|lt|le)_(\d+)_(\d+)", fact)
        bits = re.fullmatch(r"f_(orhi|or|shl|shr|low)(\d+)", fact)
        field = re.fullmatch(r"f_field(\d+)_(\d+)", fact)
        inserted = re.fullmatch(r"f_orins(l?)(\d+)_(\d+)", fact)
        masked = re.fullmatch(r"f_and(low|shl)(\d+)_(\d+)", fact)
        cancel = re.fullmatch(r"f_cancel(\d+)_(\d+)", fact)
        xorbits = re.fullmatch(r"f_xorbits(\d+)", fact)
        if arithmetic:
            op, a, b = arithmetic.groups()
            rule = {"add": w.k_add, "mul": w.k_mul, "lt": w.k_lt, "le": w.k_le}[op]
            rule(int(a), int(b))
        elif bits and bits[1] in ("or", "orhi"):
            w._or_fact(1 << int(bits[2]), bits[1] == "or")
        elif bits and bits[1] == "shr":
            w.shr_fact(int(bits[2]))
        elif bits and bits[1] == "low":
            w.low_fact(int(bits[2]))
        elif bits:
            k = int(bits[2])
            w.fact(f"f_shl{k}", f"@a: Nat -> {{io(4n, a, {k}n) == Nat.mul(a, {w.k(1 << k)}) : Nat}}", True)
        elif field:
            w.field_fact(int(field[1]), int(field[2]))
        elif inserted:
            w.orins_fact(int(inserted[2]), int(inserted[3]), not inserted[1])
        elif masked and masked[1] == "low":
            w.andlow_fact(int(masked[2]), int(masked[3]))
        elif masked:
            w.andshl_fact(int(masked[2]), int(masked[3]))
        elif cancel:
            c, D = int(cancel[1]), int(cancel[2])
            if c < 1 or D % c:
                raise NoProof(f"false bit certificate premise {fact}")
            w.fact(fact, f"@x: Nat -> {{io(0n, Nat.mul(x, {w.k(c)}), {w.k(D)}) == io(0n, x, {w.k(D // c)}) : Nat}}", True)
        elif xorbits:
            w.xorbits_fact(int(xorbits[1]))
        elif fact in SCHEMAS:
            w.schema(fact)
        else:
            raise NoProof(f"unrecognized bit certificate premise {fact}")
    return _statement(name, tree, plain, w, bounds)


def check_symbolic(dom, timeout):
    """Check the literal trees against the very polynomials used at loads, jumps and stores."""
    from . import ints
    from . import literal

    aliases = {literal.name(v): v for v in dom.R.r}
    if len(aliases) != len(dom.R.r):
        raise NoProof("integer variable name collision")

    def poly(t):
        op, *a = t
        if op == "var":
            return ints.var(aliases[a[0]])
        if op == "c":
            return ints.const(a[0])
        x = poly(a[0])
        if op == "add":
            return x + poly(a[1])
        if op == "mul":
            return x * poly(a[1])
        if op == "div":
            return ints.div(x, a[1], dom.R)
        if op == "mod":
            return ints.mod(x, a[1], dom.R)
        raise NoProof(f"untranslated integer operator {op}")

    def nodes(t):
        yield t
        for arg in t[1:]:
            if isinstance(arg, tuple):
                yield from nodes(arg)

    deps = libraries("NatLt", "NatLe")
    magic_deps = None
    checked = []
    for t, want in dom.results.items():
        terms = list(nodes(t))
        bounds = {v: dom.R.r[aliases[v]][1] + 1 for op, v, *rest in terms if op == "var"}
        if any(dom.R.r[aliases[v]][0] < 0 for v in bounds):
            raise NoProof("negative variable in a natural-number certificate")
        if all(n[0] in ("c", "var", "add", "mul", "div", "mod") for n in terms):
            plain = t
        else:
            name = f"t{len(checked)}"
            body, plain, writer = law(name, t, bounds)
            goal, params = _checked_statement(name, t, plain, bounds, writer)
            header = goal + f"def {name}({', '.join(params)}):\n"
            if (not body.startswith(header) or not body[len(header):].strip()
                    or re.search(r"^(def|law|type|import)\b", body[len(header):], re.M)
                    or prove.screen(body, allowed=set(), needs=None)):
                raise NoProof(f"missing or mismatched bit certificate for {name}")
            if "Mg." in body or "Ring." in body:    # Magic.bend's law and NatRing, proved once
                magic_deps = magic_deps or libraries("NatLt", "NatLe", "NatRing", "Lemmas", "Prelude", "Magic")
                check_bend(BIT_IMPORTS + MAGIC_IMPORT + RING_IMPORT + body, magic_deps, timeout)
            else:
                check_bend(BIT_IMPORTS + body, deps, timeout)
            checked.append(CheckedLaw(t, plain, bounds, body))
        if ints.normal(poly(plain), dom.R) != want:        # literal.LitTerms keeps this form
            raise NoProof("Bend's arithmetic index differs from the VC index")
    return checked
