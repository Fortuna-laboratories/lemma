"""Proofs, for Bend, that nvcc's integer instructions compute plain arithmetic.

A PTX index term is a tree of what the instructions did: `add`, `mul`, `shl`, `shr`,
`and`, `or`, the 32-bit `wrap` of every 32-bit result and the `sext` of a signed
widening. `eliminate` turns it into arithmetic (+, *, // and % by constants) and writes
a Bend proof that the two are equal, using only

* facts about the instructions, true of all naturals (the trusted part, one line each):
  `f_shl`, `f_shr`, `f_low`, `f_field`, `f_or` (and `f_orhi`, its operands swapped), `f_wrap`,
  `f_sext`, `f_modlt`, `f_divlt`; where a law needs them, `f_mulhi`, `f_mulhis` (nvcc's
  signed multiplier, its dividend added back), `f_sub`, `f_divdiv`, `f_divsmall`, `f_lo`,
  `f_floor` and `f_qr`; all are tested in `schemas.py`;
* facts about the constants above SMALL (Bend counts in unary): each one checked here,
  in Python, on the numbers before it is stated, as Lemma's `sz_` facts are;
* lemmas proved once (NatLt.bend), for the bounds that show nothing wraps, and Magic.bend's
  division by a constant through a magic multiplier.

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

CODE = {"div": 0, "mod": 1, "and": 2, "or": 3, "shl": 4, "shr": 5, "wrap": 7, "sext": 8, "mulhi": 9, "sub": 10}

# The schemas a law states only when it uses them (schemas.py tests each one).
SCHEMAS = {
    "f_mulhi": lambda w: (f"@a: Nat -> @m: Nat -> {{Nat.is_lt(a, {w.k(T31)}) == True{{}} : Bool}} -> "
                          f"{{Nat.is_lt(m, {w.k(T31)}) == True{{}} : Bool}} -> "
                          f"{{io(9n, a, m) == io(0n, Nat.mul(a, m), {w.k(WORD)}) : Nat}}"),
    "f_mulhis": lambda w: (f"@a: Nat -> @m: Nat -> {{Nat.is_lt(a, {w.k(T31)}) == True{{}} : Bool}} -> "
                           f"{{Nat.is_le({w.k(T31)}, m) == True{{}} : Bool}} -> {{Nat.is_lt(m, {w.k(WORD)}) == True{{}} : Bool}} -> "
                           f"{{io(7n, Nat.add(io(9n, a, m), a), 0n) == io(0n, Nat.mul(a, m), {w.k(WORD)}) : Nat}}"),
    "f_sub": lambda w: (f"@b: Nat -> @r: Nat -> {{Nat.is_lt(Nat.add(b, r), {w.k(WORD)}) == True{{}} : Bool}} -> "
                        "{io(10n, Nat.add(b, r), b) == r : Nat}"),
    "f_divdiv": lambda w: "@x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}",
    "f_divsmall": lambda w: "@x: Nat -> @b: Nat -> {Nat.is_lt(x, b) == True{} : Bool} -> {io(0n, x, b) == 0n : Nat}",
    "f_lo": lambda w: "@r: Nat -> @b: Nat -> {Nat.is_lt(r, b) == True{} : Bool} -> {io(1n, r, b) == r : Nat}",
    "f_floor": lambda w: ("@x: Nat -> @D: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, D), x) == True{} : Bool} -> "
                          "{Nat.is_lt(x, Nat.mul(1n+q, D)) == True{} : Bool} -> {io(0n, x, D) == q : Nat}"),
    "f_qr": lambda w: "@k: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, k, 1n+b), 1n+b), io(1n, k, 1n+b)) == k : Nat}",
}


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
        if a + b <= SMALL:
            return None
        return self.fact(f"c_add_{a}_{b}", f"{{Nat.add({self.k(a)}, {self.k(b)}) == {self.k(a + b)} : Nat}}", True)

    def k_mul(self, a: int, b: int):
        if a * b <= SMALL:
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

    def k_le(self, a: int, b: int) -> str:
        """A proof of {a <= b} for constants."""
        if b <= SMALL:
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
        if b <= SMALL:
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
        if op in ("wrap", "sext"):
            return f"io({CODE[op]}n, {self.r(t[1])}, 0n)"
        if op == "mulhi":
            return f"io(9n, {self.r(t[1])}, {self.k(t[2])})"
        if op == "sub":
            return f"io(10n, {self.r(t[1])}, {self.r(t[2])})"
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
            return v + 1, ("{==}" if v + 1 <= SMALL else self.k_lt(v, v + 1))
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
        if C * c <= SMALL:
            return "{==}"
        product = f"Nat.mul({self.k(C)}, {self.k(c)})"
        return (f"Le.le_eq({self.k(a)}, {self.k(C * c)}, {product}, {self.k_le(a, C * c)}, "
                f"Equal.sym(Nat, {product}, {self.k(C * c)}, {self.k_mul(C, c)}))")

    def _big_mod(self, t):
        raise NoProof("remainder by a large constant")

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
            return self._remainder(t)
        if op == "div" or op == "mod":
            a, pa = self.eliminate(t[1])
            out = (op, a, t[2])
            return out, self._cong1(lambda v: f"io({CODE[op]}n, {v}, {self.k(t[2])})", t[1], a, pa)
        if op == "shl":
            a, pa = self.eliminate(t[1])
            k = t[2]
            out = ("mul", a, ("c", 1 << k))
            inner = self._cong1(lambda v: f"io(4n, {v}, {k}n)", t[1], a, pa)
            if (1 << k) <= SMALL:
                step = f"f_shl({self.r(a)}, {k}n)"
            else:
                step = self.fact(f"f_shl{k}", f"@a: Nat -> {{io(4n, a, {k}n) == Nat.mul(a, {self.k(1 << k)}) : Nat}}", True) + f"({self.r(a)})"
            return out, self._trans(t, ("shl", a, k), out, inner, step)
        if op == "shr":
            from literal import high_word
            a, pa = self.eliminate(t[1], high_word(t[1][1] if t[1][0] == "sext" else t[1]) is not None)
            k = t[2]
            out = ("div", a, 1 << k)
            inner = self._cong1(lambda v: f"io(5n, {v}, {k}n)", t[1], a, pa)
            step = f"f_shr({self.r(a)}, {k}n)" if (1 << k) <= SMALL else f"{self.shr_fact(k)}({self.r(a)})"
            proof = self._trans(t, ("shr", a, k), out, inner, step)
            return self._shifted(t, a, k, out, proof)
        if op == "and":
            a, pa = self.eliminate(t[1])
            mask = t[2]
            low = (mask & -mask).bit_length() - 1
            run = mask >> low
            if mask <= 0 or run & (run + 1):
                raise NoProof(f"mask {mask:#x} is not one run of bits")
            j = run.bit_length()
            inner = self._cong1(lambda v: f"io(2n, {v}, {self.k(mask)})", t[1], a, pa)
            if low == 0:
                out = ("mod", a, 1 << j)
                step = f"f_low({self.r(a)}, {j}n)"
            else:
                out = ("mul", ("mod", ("div", a, 1 << low), 1 << j), ("c", 1 << low))
                step = f"f_field({self.r(a)}, {low}n, {j}n)"
            if max(mask, 1 << (low + j)) > SMALL:
                if low == 0 or low + j != 32:
                    raise NoProof("a mask above SMALL needs its own instance")
                # x & -2^low, x a non-negative int: the multiple of 2^low (the mod is idle)
                step = f"{self.field_fact(low, j)}({self.r(a)})"
                q = ("div", a, 1 << low)
                B, pB = self.bound(q)
                if B <= 1 << j:
                    mid = ("mul", ("mod", q, 1 << j), ("c", 1 << low))
                    out = ("mul", q, ("c", 1 << low))
                    lo = (f"{self.schema('f_lo')}({self.r(q)}, {self.k(1 << j)}, "
                          f"{self.below(self.r(q), B, pB, 1 << j)})")
                    step = (f"Equal.trans(Nat, {self.r(('and', a, mask))}, {self.r(mid)}, {self.r(out)}, {step}, "
                            f"Equal.cong(Nat, Nat, v => Nat.mul(v, {self.k(1 << low)}), {self.r(mid[1])}, {self.r(q)}, {lo}))")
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
                    continue
                below = pl if B == K else f"Lt.lt_trans({self.r(lo)}, {self.k(B)}, {self.k(K)}, {pl}, {self.k_lt(B, K)})"
                hi_form = ("mul", q, ("c", K))
                out = ("add", hi_form, lo)
                fact = self._or_fact(K, lo_first)
                mid = ("or", lo, hi) if lo_first else ("or", hi, lo)
                return out, self._trans(t, mid, out, inner, f"{fact}({self.r(q)}, {self.r(lo)}, {below})",
                                        via_hi=(hi, hi_form, 2 if lo_first else 1))
            raise NoProof(f"or of {self.r(a)} and {self.r(b)} that is not an addition")
        if op == "wrap" and t[1][0] == "add" and t[1][1][0] == "mulhi" and t[1][1][1] == t[1][2]:
            return self._word_magic(t, *self._mulhi_added(t), raw)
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

    def _word_magic(self, t, out, proof, raw):
        """(y m) // 2^32 as y // d (Magic.bend's law at S = 2^32), unless `raw`."""
        from literal import magic
        y, m = out[1][1], out[1][2][1]
        Y, pY = self.bound(y)
        d = None if raw else magic(WORD, m, Y)
        if d is None or d - 1 > SMALL:
            return out, proof
        e = m * d - WORD
        law = (f"Mg.magic(~io, ~{self.schema('f_floor')}, ~{self.schema('f_qr')}, ~f_modlt, {self.k(m)}, {d - 1}n, "
               f"{self.k(WORD)}, {self.k(e)}, {self.k(Y)}, {self._magic_premises(m, d, WORD, e, Y)}, {self.r(y)}, {pY})")
        q = ("div", y, d)
        return q, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, {self.r(q)}, {proof}, {law})"

    def _magic_premises(self, m, d, S, e, Y):
        """hp1, hp2, hp3 of Magic.bend's law: m d = S + e, Y e <= S, 0 < S (constant facts)."""
        hp1 = (f"Equal.trans(Nat, Nat.mul({self.k(m)}, {d}n), {self.k(m * d)}, Nat.add({self.k(S)}, {self.k(e)}), "
               f"{self.k_mul(m, d)}, Equal.sym(Nat, Nat.add({self.k(S)}, {self.k(e)}), {self.k(m * d)}, {self.k_add(S, e)}))")
        ae = self.k_mul(Y, e) or "{==}"
        hp2 = (f"Le.eq_le(Nat.mul({self.k(Y)}, {self.k(e)}), {self.k(Y * e)}, {self.k(S)}, {ae}, "
               f"{self.k_le(Y * e, S)})")
        return f"{hp1}, {hp2}, {self.k_lt(0, S)}"

    def _shifted(self, t, a, k, out, proof):
        """After shr by k: 0 when a < 2^k; a // d when a is a high word literal.high_word
        names (Magic.bend's law, under the premises magic() checks); else a // 2^k."""
        from literal import high_word, magic
        A, pA = self.bound(a)
        P = 1 << k
        if A <= P:
            zero = f"{self.schema('f_divsmall')}({self.r(a)}, {self.k(P)}, {self.below(self.r(a), A, pA, P)})"
            return ZERO, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, 0n, {proof}, {zero})"
        x = t[1][1] if t[1][0] == "sext" else t[1]
        if high_word(x) is None or not (a[0] == "div" and a[2] == WORD and a[1][0] == "mul" and a[1][2][0] == "c"):
            return out, proof
        y, m = a[1][1], a[1][2][1]
        Y, pY = self.bound(y)
        S = WORD * P
        d = magic(S, m, Y)
        if d is None or d - 1 > SMALL:
            return out, proof
        e = m * d - S
        hs = self.k_mul(WORD, P)
        facts = [self.schema(n) for n in ("f_floor", "f_qr", "f_divdiv")]
        law = (f"Mg.magic_hi(~io, ~{facts[0]}, ~{facts[1]}, ~f_modlt, ~{facts[2]}, {self.k(m)}, {d - 1}n, "
               f"{self.k(WORD)}, {self.k(P)}, {self.k(S)}, {self.k(e)}, {self.k(Y)}, {hs}, "
               f"{self._magic_premises(m, d, S, e, Y)}, "
               f"{self.r(y)}, {pY})")
        q = ("div", y, d)
        return q, f"Equal.trans(Nat, {self.r(t)}, {self.r(out)}, {self.r(q)}, {proof}, {law})"

    def _remainder(self, t):
        """sub(x, (x // c) c) = x % c (nvcc's i % c after i / c), through f_qr and f_sub."""
        a, pa = self.eliminate(t[1])
        b, pb = self.eliminate(t[2])
        c = b[2][1] if b[0] == "mul" and b[2][0] == "c" else 0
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
                if q * K > SMALL:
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


def evaluate(t, env):
    """The term's value at concrete variables, with PTX's meaning for each instruction."""
    op = t[0]
    if op == "var": return env[t[1]]
    if op == "c": return t[1]
    a = evaluate(t[1], env)
    if op == "add": return a + evaluate(t[2], env)
    if op == "mul": return a * evaluate(t[2], env)
    if op == "shl": return a << t[2]
    if op == "shr": return a >> t[2]
    if op == "and": return a & t[2]
    if op == "or": return a | evaluate(t[2], env)
    if op == "div": return a // t[2]
    if op == "mod": return a % t[2]
    if op == "wrap": return a & 0xFFFFFFFF
    if op == "sext": return a if a < 2 ** 31 else a - 2 ** 32
    if op == "mulhi":
        s = lambda x: x - (x >> 31 << 32)                  # a 32-bit word, signed
        return ((s(a) * s(t[2])) >> 32) & 0xFFFFFFFF
    if op == "sub": return (a - evaluate(t[2], env)) & 0xFFFFFFFF
    raise ValueError(op)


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
        bits = re.fullmatch(r"f_(orhi|or|shl|shr)(\d+)", fact)
        field = re.fullmatch(r"f_field(\d+)_(\d+)", fact)
        if arithmetic:
            op, a, b = arithmetic.groups()
            rule = {"add": w.k_add, "mul": w.k_mul, "lt": w.k_lt, "le": w.k_le}[op]
            rule(int(a), int(b))
        elif bits and bits[1] in ("or", "orhi"):
            w._or_fact(1 << int(bits[2]), bits[1] == "or")
        elif bits and bits[1] == "shr":
            w.shr_fact(int(bits[2]))
        elif bits:
            k = int(bits[2])
            w.fact(f"f_shl{k}", f"@a: Nat -> {{io(4n, a, {k}n) == Nat.mul(a, {w.k(1 << k)}) : Nat}}", True)
        elif field:
            w.field_fact(int(field[1]), int(field[2]))
        elif fact in SCHEMAS:
            w.schema(fact)
        else:
            raise NoProof(f"unrecognized bit certificate premise {fact}")
    return _statement(name, tree, plain, w, bounds)


def check_symbolic(dom, timeout):
    """Check the literal trees against the very polynomials used at loads, jumps and stores."""
    import ints
    import literal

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
            if "Mg." in body:                       # Magic.bend's law, proved once
                magic_deps = magic_deps or libraries("NatLt", "NatLe", "NatRing", "Lemmas", "Prelude", "Magic")
                check_bend(BIT_IMPORTS + MAGIC_IMPORT + body, magic_deps, timeout)
            else:
                check_bend(BIT_IMPORTS + body, deps, timeout)
            checked.append(CheckedLaw(t, plain, bounds, body))
        if poly(plain) != want:
            raise NoProof("Bend's arithmetic index differs from the VC index")
    return checked
