"""What each PTX instruction does, written once over a value domain.

`step(ins, regs, dom, mem)` executes one non-jump instruction. The concrete domain
(`Bits`) holds every register as its bit pattern and rounds floats as the GPU does; the
symbolic domain (`symbolic.Terms`) builds terms. Both see the same instruction table, so
the reading that runs on the CPU here is the reading the verifier reasons about.

Domains implement the arithmetic and memory formats they can represent. The
bounded mode additionally validates exact opcode forms and register widths and
supplies typed bf16 conversions, packed moves and vector memory accesses.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ptx import Instr, Mem, Vector

WIDTH = {"b16": 16, "s16": 16, "u16": 16, "bf16": 16, "b32": 32, "s32": 32, "u32": 32, "f32": 32,
         "b64": 64, "s64": 64, "u64": 64, "pred": 1, "s8": 8, "u8": 8}
SIGNED = {"s8", "s16", "s32", "s64"}


class Refused(Exception):
    pass


def _ty(op):
    for part in reversed(op):
        if part in WIDTH:
            return part
    raise Refused(f"no type in {'.'.join(op)}")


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
        elif name == "mul":
            p = n[0] * n[1]
            if "wide" in mods: return self.wrap(p, 2 * w)
            if "hi" in mods: return self.wrap(p >> w, w)
            r = p
        elif name == "mad":
            p = n[0] * n[1]
            if "wide" in mods: return self.wrap(p + self.num(args[2], {32: "s64" if ty in SIGNED else "u64"}[w]), 2 * w)
            if "hi" in mods: r = (p >> w) + n[2]
            else: r = p + n[2]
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
        return {"and": a & b, "or": a | b, "xor": a ^ b, "not": 1 - a}[name]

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


SPECIAL = {"%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y", "%ntid.z",
           "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z"}


def operand(a, regs, dom, ty):
    if isinstance(a, str):
        if a in regs:
            return regs[a]
        raise Refused(f"{a} read before it is written")
    if isinstance(a, tuple):
        return dom.fconst(a[1]) if hasattr(dom, "fconst") else a[1]
    if isinstance(a, int):
        return dom.iconst(a, WIDTH[ty]) if hasattr(dom, "iconst") else Bits.wrap(a, WIDTH[ty])
    raise Refused(f"operand {a}")


def _base(m: Mem, regs, mem):
    if m.base in regs:
        return regs[m.base]
    if m.base in mem.symbols():
        return mem.symbol(m.base)
    raise Refused(f"address base {m.base}")


def step(ins: Instr, regs: dict, dom, mem):
    """Execute one instruction that is not a jump. `mem` does loads, stores and addresses."""
    op, a = ins.op, ins.args
    name = op[0]
    if ins.guard is not None and name not in ("bra",):
        raise Refused(f"guarded {ins.text}")          # nvcc emits guards on branches only, here
    if name == "cp" and hasattr(mem, "async_step"):
        mem.async_step(ins, regs)
        return
    if op == ("cvt", "rn", "bf16x2", "f32") and hasattr(dom, "term"):
        # PTX puts the last source in the low half.
        regs[a[0]] = tuple(dom.cvt("bf16", "f32", operand(x, regs, dom, "f32"), ("rn",))
                           for x in reversed(a[1:]))
        return
    if any(isinstance(arg, Vector) for arg in a):
        if name == "mov" and hasattr(dom, "vector_mov"):
            dom.vector_mov(ins, regs)
        elif name in ("ld", "st") and hasattr(mem, "vector_access"):
            address = a[1] if name == "ld" else a[0]
            mem.vector_access(ins, regs, _base(address, regs, mem), address.offset)
        else:
            raise Refused(f"vector operands in {ins}")
        return
    if "v2" in op or "v4" in op:
        raise Refused(f"expected vector operands in {ins}")
    if name == "mov":
        ty = _ty(op)
        src = a[1]
        if isinstance(src, str) and (src in SPECIAL):
            regs[a[0]] = mem.special(src)
        elif isinstance(src, str) and src in mem.symbols():
            regs[a[0]] = mem.symbol(src)
        else:
            regs[a[0]] = operand(src, regs, dom, ty)
        return
    if name == "ld":
        space = op[1]
        if space == "param":
            if isinstance(a[1], Mem) and hasattr(mem, "param_load"):
                regs[a[0]] = mem.param_load(a[1], WIDTH[_ty(op)] // 8)
                return
            if not isinstance(a[1], Mem) or a[1].offset:
                raise Refused(f"parameter access {ins}")
            if hasattr(mem, "k") and a[1].base in mem.k.aggregates:
                raise Refused("aggregate load requires a bounded launch ABI")
            regs[a[0]] = mem.param(a[1].base)
            return
        if _ty(op) not in getattr(mem, "scalar_types", ("b32", "f32", "s32", "u32")):
            raise Refused(f"load width in {ins}")
        regs[a[0]] = mem.load(space, _base(a[1], regs, mem), a[1].offset, ins)
        return
    if name == "st":
        if _ty(op) not in getattr(mem, "scalar_types", ("b32", "f32", "s32", "u32")):
            raise Refused(f"store width in {ins}")
        mem.store(op[1], _base(a[0], regs, mem), a[0].offset, operand(a[1], regs, dom, _ty(op)), ins)
        return
    if name == "cvta":
        regs[a[0]] = mem.cvta(op, operand(a[1], regs, dom, "u64"))
        return
    if name == "bar":
        mem.barrier(ins)
        return
    if name == "setp":
        cmp, ty = op[1], op[2]
        if len(op) > 3:
            raise Refused(f"combined setp {ins.text}")
        regs[a[0]] = dom.setp(cmp, ty, operand(a[1], regs, dom, ty), operand(a[2], regs, dom, ty))
        return
    if name == "selp":
        ty = _ty(op)
        regs[a[0]] = dom.select(regs[a[3]], operand(a[1], regs, dom, ty), operand(a[2], regs, dom, ty))
        return
    if name == "cvt":
        types = [p for p in op if p in WIDTH]
        if len(types) != 2 or len(a) != 2:
            raise Refused(f"conversion {ins}")
        to, frm = types[0], types[1]
        mods = tuple(p for p in op[1:] if p not in WIDTH)
        regs[a[0]] = dom.cvt(to, frm, operand(a[1], regs, dom, frm), mods)
        return
    ty = _ty(op)
    mods = tuple(p for p in op[1:] if p not in WIDTH)
    if ty == "pred":
        regs[a[0]] = dom.pred(name, *[regs[x] for x in a[1:]])
        return
    if ty == "f32":
        regs[a[0]] = dom.fop(name, [operand(x, regs, dom, ty) for x in a[1:]], mods)
        return
    srcs = []
    for i, x in enumerate(a[1:]):
        t = "u32" if name in ("shl", "shr") and i == 1 else ty
        if name == "mad" and "wide" in mods and i == 2:
            t = {"s32": "s64", "u32": "u64"}[ty]
        srcs.append(operand(x, regs, dom, t))
    regs[a[0]] = dom.iop(name, ty, srcs, mods)


def ldmatrix_x4(lanes, dst, rows):
    """rows[lane] is the aligned 16-byte row supplied by that address lane."""
    if len(lanes) != 32 or len(rows) != 32 or any(len(row) != 8 for row in rows):
        raise Refused("incomplete ldmatrix warp")
    for lane, regs in enumerate(lanes):
        col = 2 * (lane % 4)
        for matrix, reg in enumerate(dst.regs):
            regs[reg] = tuple(rows[8 * matrix + lane // 4][col:col + 2])


def mma_bf16(ins, lanes, product):
    """Decode A[16,16], transposed B[8,16], and C[16,8], then scatter D.

    product implements D[m,n] = MMA16(A[m,:], B[:,n], C[m,n]) for a
    common PTX-permitted accumulation contract. All sources precede writes.
    """
    if len(lanes) != 32:
        raise Refused("incomplete MMA warp")
    dst, a, b, c = (v.regs for v in ins.args)
    rows = [[None] * 16 for _ in range(16)]
    columns = [[None] * 16 for _ in range(8)]
    acc = [[None] * 8 for _ in range(16)]
    for lane, regs in enumerate(lanes):
        group, thread = divmod(lane, 4)
        for i, reg in enumerate(a + b):
            pair = regs[reg]
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise Refused("unpacked MMA operand")
            if i < 4:
                vector = rows[group + 8 * (i % 2)]
                k = thread * 2 + 8 * (i // 2)
            else:
                vector = columns[group]
                k = thread * 2 + 8 * (i - 4)
            vector[k:k + 2] = pair
        for i, reg in enumerate(c):
            acc[group + 8 * (i // 2)][thread * 2 + i % 2] = regs[reg]
    result = product(rows, columns, acc)
    for lane, regs in enumerate(lanes):
        group, thread = divmod(lane, 4)
        for i, reg in enumerate(dst):
            regs[reg] = result[group + 8 * (i // 2)][thread * 2 + i % 2]
