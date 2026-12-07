"""Typed micro-op expressions and the concrete bit-pattern domain.

A node has one result type. Its sources are registers, literals, address/vector
operands or nested expressions. Effects are roots. No temporary is a PTX register.
"""
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

import numpy as np


WIDTH = {"b16": 16, "s16": 16, "u16": 16, "bf16": 16, "b32": 32, "s32": 32, "u32": 32, "f32": 32,
         "b64": 64, "s64": 64, "u64": 64, "pred": 1, "s8": 8, "u8": 8}
SIGNED = {"s8", "s16", "s32", "s64"}


class Refused(Exception):
    pass


class Op(str, Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"  # dtype selects truncating integer or floating division
    MOD = "rem"
    BITAND = "and"
    BITOR = "or"
    BITXOR = "xor"
    NOT = "not"
    SHL = "shl"
    SHR = "shr"
    MIN = "min"
    MAX = "max"
    FMA = "fma"
    UNARY = "unary"
    CMP = "cmp"
    WHERE = "where"
    CAST = "cast"
    BITCAST = "bitcast"
    LOAD = "load"
    STORE = "store"
    BARRIER = "barrier"
    ASYNC_COPY = "async_copy"
    ASYNC_COMMIT = "async_commit"
    ASYNC_WAIT = "async_wait"
    LDMATRIX = "ldmatrix"
    MMA = "mma"


@dataclass(frozen=True, slots=True)
class UOp:
    op: Op
    dtype: str
    src: tuple
    # CAST: input type then rounding. LOAD/STORE: space then memory qualifiers.
    # CMP: relation. UNARY: function then modifiers. Float arithmetic: rounding.
    arg: tuple = ()


@dataclass(frozen=True, slots=True)
class Statement:
    dst: object
    value: UOp
    # Provenance for diagnostics and pre-existing memory/warp callback APIs.
    site: object = field(compare=False, repr=False)


class Bits:
    """Concrete values: registers are unsigned bit patterns, floats are IEEE binary32."""

    @staticmethod
    def wrap(v, w):
        return v & ((1 << w) - 1)

    @staticmethod
    def signed(v, w):
        v &= (1 << w) - 1
        return v - (1 << w) if v >> (w - 1) else v

    def num(self, v, ty):                      # the integer a register holds, read as ty
        w = WIDTH[ty]
        return self.signed(v, w) if ty in SIGNED else self.wrap(v, w)

    @staticmethod
    def f(v):
        return np.uint32(v & 0xFFFFFFFF).view(np.float32)

    @staticmethod
    def bits(x):
        return int(np.float32(x).view(np.uint32))

    def const(self, a):
        if isinstance(a, tuple):
            return a[1]
        return a

    # integers -------------------------------------------------------------------------
    def iop(self, name, ty, args, mods=()):
        if mods:
            raise Refused("integer modifiers must be lowered first")
        w = WIDTH[ty]
        n = [self.num(a, ty) for a in args]
        if name == "add": r = n[0] + n[1]
        elif name == "sub": r = n[0] - n[1]
        elif name == "neg": r = -n[0]
        elif name == "not": r = ~n[0]
        elif name == "and": r = n[0] & n[1]
        elif name == "or": r = n[0] | n[1]
        elif name == "xor": r = n[0] ^ n[1]
        elif name == "min": r = min(n)
        elif name == "max": r = max(n)
        elif name == "shl": r = n[0] << min(self.wrap(args[1], 32), w)
        elif name == "shr": r = n[0] >> min(self.wrap(args[1], 32), w)
        elif name == "div":
            if n[1] == 0: raise Refused("division by zero")
            q = abs(n[0]) // abs(n[1]); r = q if (n[0] >= 0) == (n[1] >= 0) else -q
        elif name == "rem":
            if n[1] == 0: raise Refused("division by zero")
            q = abs(n[0]) // abs(n[1]); q = q if (n[0] >= 0) == (n[1] >= 0) else -q; r = n[0] - q * n[1]
        elif name == "mul": r = n[0] * n[1]
        else:
            raise Refused(f"integer {name}")
        return self.wrap(r, w)

    def setp(self, cmp, ty, a, b):
        if ty == "f32":
            x, y = self.f(a), self.f(b)
        else:
            x, y = self.num(a, ty), self.num(b, ty)
        return int({"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[cmp])

    def select(self, p, a, b):
        return a if p else b

    def pred(self, name, a, b=None):
        if name == "not":
            return 1 - a
        return {"and": a & b, "or": a | b, "xor": a ^ b}[name]

    def cvt(self, to, frm, a, mods=()):
        if "bf16" in (to, frm):
            raise Refused("bf16 conversion in the concrete runner")
        if to == "f32" and frm == "f32":
            x = self.f(a)
            return self.bits(np.clip(x, 0, 1)) if "sat" in mods else a
        if to == "f32":
            return self.bits(np.float32(self.num(a, frm)))
        if frm == "f32":
            raise Refused("float to integer")
        return self.wrap(self.num(a, frm), WIDTH[to])

    # floats -----------------------------------------------------------------------------
    @staticmethod
    def _round(q: Fraction, mode: str) -> np.float32:
        """q rounded to binary32 in mode rn/rz/rm/rp (finite, normal range)."""
        if q == 0:
            return np.float32(0)
        sign, a = (1, q) if q > 0 else (-1, -q)
        e = a.numerator.bit_length() - a.denominator.bit_length() - 24
        while a / Fraction(2) ** e >= 2 ** 24: e += 1
        while a / Fraction(2) ** e < 2 ** 23: e -= 1
        e = max(e, -149)                                 # subnormals keep the last exponent
        m = a / Fraction(2) ** e
        lo = m.numerator // m.denominator
        frac = m - lo
        if mode == "rn": up = frac > Fraction(1, 2) or (frac == Fraction(1, 2) and lo % 2 == 1)
        elif mode == "rz": up = False
        elif mode == "rm": up = frac > 0 and sign < 0
        else: up = frac > 0 and sign > 0
        return np.float32(sign * np.ldexp(np.float32(lo + up), e))

    def fop(self, name, args, mods=()):
        x = [self.f(a) for a in args]
        mode = next((m for m in mods if m in ("rn", "rz", "rm", "rp")), "rn")
        with np.errstate(all="ignore"):
            if name == "add": r = x[0] + x[1]
            elif name == "sub": r = x[0] - x[1]
            elif name == "mul": r = x[0] * x[1]
            elif name in ("fma", "mad"):
                if not all(np.isfinite(v) for v in x): r = x[0] * x[1] + x[2]
                else: r = self._round(Fraction(*x[0].as_integer_ratio()) * Fraction(*x[1].as_integer_ratio()) + Fraction(*x[2].as_integer_ratio()), mode)
            elif name == "div": r = x[0] / x[1]
            elif name == "neg": r = -x[0]
            elif name == "abs": r = np.abs(x[0])
            elif name == "max": r = np.fmax(x[0], x[1])
            elif name == "min": r = np.fmin(x[0], x[1])
            elif name == "sqrt": r = np.sqrt(x[0])
            elif name == "rcp": r = np.float32(1) / x[0]
            elif name == "ex2": r = np.exp2(x[0])
            elif name == "lg2": r = np.log2(x[0])
            else: raise Refused(f"float {name}")
        return self.bits(r)
