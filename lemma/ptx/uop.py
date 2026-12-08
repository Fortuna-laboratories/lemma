"""Typed micro-op expressions and the concrete bit-pattern domain.

A node has one result type. Its sources are registers, literals, address/vector
operands or nested expressions. Effects are roots. No temporary is a PTX register.
"""
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

import numpy as np


WIDTH = {"b16": 16, "s16": 16, "u16": 16, "bf16": 16, "f16": 16, "b32": 32, "s32": 32, "u32": 32, "f32": 32,
         "b64": 64, "s64": 64, "u64": 64, "f64": 64, "pred": 1, "s8": 8, "u8": 8}
SIGNED = {"s8", "s16", "s32", "s64"}
# Floating register types. Lowering keeps the type and every modifier (.rn, .ftz,
# .approx) in the micro-op; each domain decides what they mean. The real-number domain
# (symbolic.Terms) reads all of them as the same real operation, as Lemma's source
# readers do. Bit-exact domains accept only the types listed in their `float_types`.
FLOATS = ("f16", "bf16", "f32", "f64")
# Comparisons that are also true when either operand is NaN (floats only).
UNORDERED = {"equ": "eq", "neu": "ne", "ltu": "lt", "leu": "le", "gtu": "gt", "geu": "ge"}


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
    POPC = "popc"
    # Warp collectives: every lane of the member mask must meet at the same instruction.
    # Their per-lane semantics (sem.shfl_sync, sem.vote_ballot) need a warp scheduler;
    # a single-lane domain refuses them.
    SHFL = "shfl"            # shfl.sync.{up,down,bfly,idx}.b32, arg = (mode,)
    VOTE = "vote"            # vote.sync.ballot.b32 / vote.sync.{all,any,uni}.pred, arg = (mode,)
    WARP_SYNC = "warp_sync"  # bar.warp.sync: orders memory among the warp's lanes, not a CTA barrier
    # Flag accesses between GPUs (multi-GPU step 2, MULTI_GPU_STEP2.md): a strong 32-bit
    # integer load or store of global memory, arg = (semantics, scope), semantics one of
    # acquire / release / relaxed / volatile (volatile has no scope: ""); and a fence,
    # arg = (sc | acq_rel, scope). Only the symbolic memory of a module with flag
    # directives reads them (`symbolic._Mem`, `waits`); every other executor refuses.
    SYNC_LOAD = "sync_load"
    SYNC_STORE = "sync_store"
    FENCE = "fence"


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
    """Concrete values: registers are unsigned bit patterns, floats are IEEE binary32.

    `.ftz` flushes subnormal operands and results to zero as the GPU does; `.approx`
    functions are computed exactly (replay evidence compares with a tolerance, it is not
    a bit-exact model of the hardware tables). Half and bfloat16 registers hold their
    16-bit patterns. Their add, sub, mul, min, max, neg and abs are computed in binary32
    and rounded once to nearest even: binary32 has 24 >= 2p + 2 bits for p = 11 and 8,
    so that double rounding equals one correct rounding for these single operations."""

    float_types = ("f32", "f16", "bf16")
    _TO_INTEGER = {("rni",): np.rint, ("rzi",): np.trunc, ("rmi",): np.floor, ("rpi",): np.ceil}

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
        elif name == "popc": r = bin(self.wrap(args[0], w)).count("1")
        else:
            raise Refused(f"integer {name}")
        return self.wrap(r, w)

    def setp(self, cmp, ty, a, b):
        if ty == "f32":
            x, y = self.f(a), self.f(b)
        elif ty in FLOATS:
            raise Refused(f"{ty} comparison in the concrete runner")
        else:
            if cmp in UNORDERED:
                raise Refused(f"unordered comparison {cmp}.{ty}")
            x, y = self.num(a, ty), self.num(b, ty)
        if cmp in UNORDERED:
            if np.isnan(x) or np.isnan(y):
                return 1
            cmp = UNORDERED[cmp]
        return int({"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[cmp])

    def setp_flags(self, cmp, ty, a, b, flags):
        if ty != "f32" or tuple(flags) != ("ftz",):
            raise Refused(f"comparison modifiers {flags} on {ty}")
        return self.setp(cmp, ty, self._flush(a), self._flush(b))

    @classmethod
    def _flush(cls, bits):
        """.ftz: a subnormal binary32 value becomes a zero of the same sign."""
        return bits & 0x80000000 if not bits & 0x7F800000 else bits

    def select(self, p, a, b):
        return a if p else b

    def pred(self, name, a, b=None):
        if name == "not":
            return 1 - a
        return {"and": a & b, "or": a | b, "xor": a ^ b}[name]

    @staticmethod
    def narrow(x, ty):
        """binary32 value x rounded to nearest even in f16 or bf16: the 16-bit pattern."""
        x = np.float32(x)
        if ty == "f16":
            return int(np.float16(x).view(np.uint16))
        bits = int(x.view(np.uint32))
        if np.isnan(x):
            return (bits >> 16) | 0x40
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF

    @staticmethod
    def widen(h, ty):
        """The f16 or bf16 pattern h as a binary32 value (exact)."""
        if ty == "f16":
            return np.float32(np.uint16(h & 0xFFFF).view(np.float16))
        return np.uint32((h & 0xFFFF) << 16).view(np.float32)

    def cvt(self, to, frm, a, mods=()):
        if "f64" in (to, frm):
            raise Refused("f64 conversion in the concrete runner")
        narrow = {"f16", "bf16"}
        if to in narrow or frm in narrow:
            if to in narrow and frm == "f32" and tuple(mods) == ("rn",):
                return self.narrow(self.f(a), to)
            if to == "f32" and frm in narrow and not mods:
                return self.bits(self.widen(a, frm))
            raise Refused(f"cvt.{'.'.join((*mods, to, frm))} in the concrete runner")
        mods = tuple(mods)
        ftz = mods[1:] == ("ftz",) and mods[:1] in self._TO_INTEGER
        if ftz:
            a, mods = self._flush(a), mods[:1]
        if to == "f32" and frm == "f32":
            x = self.f(a)
            if mods in self._TO_INTEGER:
                # cvt.{rni,rzi,rmi,rpi}.f32.f32 (rintf, truncf, floorf, ceilf): the integral
                # binary32 value in the mode; rint rounds ties to even, as .rni does
                with np.errstate(all="ignore"):
                    return self.bits(self._TO_INTEGER[mods](x))
            if "sat" in mods:
                return self.bits(np.clip(x, 0, 1))
            if mods in ((), ("rn",), ("rz",), ("rm",), ("rp",)):
                return a                         # the same binary32 value
            raise Refused(f"cvt.{'.'.join((*mods, to, frm))} in the concrete runner")
        if to == "f32":
            return self.bits(np.float32(self.num(a, frm)))
        if frm == "f32":
            # cvt.{rni,rzi,rmi,rpi}.<int>.f32: round to an integer in the mode, clamp to the
            # destination's range (saturation is the default for float to integer), NaN is 0
            rnd = self._TO_INTEGER.get(mods)
            if rnd is None or to not in WIDTH or to in FLOATS or to == "pred":
                raise Refused(f"cvt.{'.'.join((*mods, to, frm))} in the concrete runner")
            x = self.f(a)
            if np.isnan(x):
                return 0
            w = WIDTH[to]
            lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if to in SIGNED else (0, (1 << w) - 1)
            v = rnd(np.float64(x))          # exact: every binary32 value is a binary64 value
            return self.wrap(int(min(max(v, lo), hi)), w)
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

    def fop(self, name, args, mods=(), ty="f32"):
        if ty in ("f16", "bf16"):
            if name not in ("add", "sub", "mul", "min", "max", "neg", "abs") or tuple(mods) not in ((), ("rn",)):
                raise Refused(f"{name}.{'.'.join(mods)}.{ty} in the concrete runner")
            wide = [self.bits(self.widen(a, ty)) for a in args]
            return self.narrow(self.f(self.fop(name, wide, ("rn",))), ty)
        if ty != "f32":
            raise Refused(f"{ty} arithmetic in the concrete runner")
        if "ftz" in mods:
            args = [self._flush(a) for a in args]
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
            elif name == "rsqrt": r = np.float32(1) / np.sqrt(x[0])
            elif name == "ex2": r = np.exp2(x[0])
            elif name == "lg2": r = np.log2(x[0])
            else: raise Refused(f"float {name}")
        r = self.bits(r)
        return self._flush(r) if "ftz" in mods else r
