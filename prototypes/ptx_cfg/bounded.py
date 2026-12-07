"""A finite-launch execution mode for the PTX graph.

Indices use sem.Bits. Data stays symbolic, including PTX rounding operations.
An unresolved byte predicate can skip one straight-line, read-only block. Join
its registers with if-then-else and continue. All other unresolved jumps refuse.
"""
from dataclasses import dataclass
from functools import cache

import ptx
import sem
from wordproof import Replay
from sem import Bits, Refused


@dataclass(frozen=True)
class Address:
    space: str
    buf: str
    offset: int = 0


@dataclass(frozen=True, eq=False, slots=True)
class Term:
    # Interned per CTA. Identical instruction trees share a node, even when both
    # arms of a join mention the previous accumulator.
    op: str
    args: tuple


class Words(Bits):
    def __init__(self, proofs=None):
        self.proofs = proofs if proofs is not None else Replay()
        self.term = cache(lambda op, *args: Term(op, args))

    def iop(self, name, ty, args, mods=()):
        if all(isinstance(a, int) for a in args):
            if name in ("div", "rem") and ty in sem.SIGNED and any(self.num(a, ty) < 0 for a in args):
                raise Refused(f"negative operand of {name}.{ty}")
            result = super().iop(name, ty, args, mods)
            return self.proofs.word((name, *mods, ty), args, result)
        if name == "add" and ty in ("s32", "s64"):
            for ptr, delta in (args, args[::-1]):
                if isinstance(ptr, Address) and isinstance(delta, int):
                    offset = ptr.offset + self.signed(delta, sem.WIDTH[ty])
                    self.proofs.word(("add", ty), (ptr.offset, delta), offset)
                    return Address(ptr.space, ptr.buf, offset)
        if name == "and" and ty == "b32":
            word, mask = args
            if isinstance(word, Term) and word.op == "bytes" and mask in (255, 65280, 16711680, 4278190080):
                return self.term("masked-byte", word, mask)
        raise Refused(f"symbolic operand of {name}.{ty}")

    def setp(self, cmp, ty, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return self.proofs.word(("setp", cmp, ty), (a, b), super().setp(cmp, ty, a, b))
        if isinstance(a, Term):
            if a.op == "masked-byte" and (cmp, ty, b) == ("eq", "b32", 0):
                word, mask = a.args
                buf, offset = word.args
                byte = mask.bit_length() // 8 - 1
                self.proofs.guards.add(("mask", mask, byte))
                return self.term("byte-zero", buf, offset + byte)
            if a.op == "bytes" and (cmp, ty, b) == ("lt", "u32", 1 << 24):
                buf, offset = a.args
                self.proofs.guards.add(("lt", b, 3))
                return self.term("byte-zero", buf, offset + 3)
        raise Refused(f"symbolic comparison setp.{cmp}.{ty}")

    def pred(self, name, a, b):
        if not (isinstance(a, int) and isinstance(b, int)):
            raise Refused(f"symbolic operands of {name}.pred")
        return self.proofs.word((name, "pred"), (a, b), super().pred(name, a, b))

    def fop(self, name, args, mods=()):
        if not all(isinstance(a, (int, Term)) for a in args):
            raise Refused(f"packed value or address in {name}.f32")
        return self.term(".".join((name, *mods, "f32")), *args)

    def cvt(self, to, frm, a, mods=()):
        if "bf16" in (to, frm):
            if not isinstance(a, (int, Term)):
                raise Refused(f"packed value or address in cvt.{to}.{frm}")
            return self.term(".".join(("cvt", *mods, to, frm)), a)
        if not isinstance(a, int):
            raise Refused(f"symbolic operand of cvt.{to}.{frm}")
        return self.proofs.word(("cvt", to, frm), (a,), super().cvt(to, frm, a, mods))

    def vector_mov(self, ins, regs):
        dst, src = ins.args
        if isinstance(src, ptx.Vector):
            if isinstance(dst, ptx.Vector):
                raise Refused(f"vector-to-vector {ins}")
            regs[dst] = tuple(regs[r] for r in src.regs)
        else:
            parts = regs[src]
            if not isinstance(parts, tuple) or len(parts) != len(dst.regs):
                raise Refused(f"unpacking an unknown word in {ins}")
            regs.update(zip(dst.regs, parts))


# Exact instruction forms of this mode. Numbers are register/operand widths.
# P is a whole parameter, M an address, V a four-register vector. The mov
# pack/unpack forms require two half-width registers. Reject relaxed register
# widths, unknown modifiers and unsupported forms before using sem.step.
_FORMS = {
    op: form.split()
    for form, ops in {
        "16 16 16": "add.s16 sub.s16 and.b16 mul.hi.u16 mul.lo.s16 div.u16",
        "16 16 32": "shr.u16",
        "32 32 32": ("add.s32 sub.s32 mul.lo.s32 div.s32 rem.s32 and.b32 or.b32 xor.b32 "
                     "shl.b32 shr.u32 add.f32 sub.f32 max.f32"),
        "32 32 32 32": "mad.lo.s32 fma.rn.f32",
        "64 64 64": "add.s64 and.b64",
        "64 64 32": "shl.b64",
        "32 16 16": "mul.wide.u16",
        "64 32 32": "mul.wide.s32 mul.wide.u32",
        "1 1 1": "or.pred",
        "1 16 16": "setp.eq.b16",
        "1 32 32": "setp.lt.s32 setp.ge.s32 setp.gt.s32 setp.eq.b32 setp.ne.b32 setp.lt.u32",
        "1 64 64": "setp.eq.b64 setp.ne.b64",
        "16 32": "cvt.u16.u32 cvt.rn.bf16.f32",
        "32 16": "cvt.u32.u16 cvt.f32.bf16",
        "64 32": "cvt.u64.u32",
        "32 32": "mov.u32 mov.b32 not.b32",
        "64 64": "cvta.to.global.u64 mov.b64",
        "32 P32": "ld.param.b32",
        "64 P64": "ld.param.b64",
        "16 M64": "ld.global.nc.b16",
        "32 M64": "ld.global.nc.b32",
        "M32 32": "st.shared.b32",
        "V32 M32": "ld.shared.v4.b32",
        "M64 V32": "st.global.v4.b32",
    }.items() for op in ops.split()
}


class Graph:
    def __init__(self, kernel):
        self.k = kernel
        self.params = dict(kernel.params)
        self.checked = set()

    def check(self, ins):
        op = ".".join(ins.op)
        if ins.guard and (op != "bra" or self.k.reg_types.get(ins.guard) != "pred"):
            raise Refused(f"unsupported guard in {ins}")
        if op in ("ret", "bra", "bra.uni") or (op == "bar.sync" and ins.args == (0,)):
            return  # the reader checks the jump/return operands
        form = _FORMS.get(op)
        if form is None or len(form) != len(ins.args):
            raise Refused(f"unsupported instruction {ins}")

        def width(reg):
            return sem.WIDTH.get(self.k.reg_types.get(reg))

        for i, (kind, a) in enumerate(zip(form, ins.args)):
            if kind.startswith("P"):
                ok = isinstance(a, ptx.Mem) and a.offset == 0 and sem.WIDTH.get(self.params.get(a.base)) == int(kind[1:])
            elif kind.startswith("M"):
                ok = isinstance(a, ptx.Mem) and width(a.base) == int(kind[1:])
            elif kind.startswith("V") or isinstance(a, ptx.Vector):
                n, w = (4, int(kind[1:])) if kind.startswith("V") else (2, int(kind) // 2)
                ok = (isinstance(a, ptx.Vector) and (kind.startswith("V") or op in ("mov.b32", "mov.b64"))
                      and len(a.regs) == n and all(width(r) == w for r in a.regs)
                      and (i != 0 or len(set(a.regs)) == n))
            elif isinstance(a, str):
                ok = width(a) == int(kind) or (i == 1 and op in ("mov.u32", "mov.b32")
                                               and (a in sem.SPECIAL or a in self.k.shared))
            else:
                ok = i > 0 and (isinstance(a, int) or (kind == "32" and isinstance(a, tuple) and a[0] == "f32"))
            if not ok:
                raise Refused(f"operand {i + 1} of {ins}")

    def block(self, label):
        block = self.k.blocks[label]
        if label not in self.checked:
            for ins in block.instrs:
                self.check(ins)
            self.checked.add(label)
        return block

    def join_byte_branch(self, block, ins, p, regs, dom, mem):
        target, fallthrough = block.succ
        arm = self.block(fallthrough)
        if not isinstance(p, Term) or p.op != "byte-zero" or arm.succ != [target]:
            raise Refused(f"unresolved branch {ins}")
        other = dict(regs)
        for item in arm.instrs:
            if item.op == ("mul", "hi", "u16"):
                raise Refused("conditional high multiply without a certified quotient")
            if item.op[0] in ("st", "bar", "bra", "ret"):
                raise Refused(f"side effect or jump in conditional arm: {item}")
            sem.step(item, other, dom, mem)
        # A register defined on only one arm remains undefined.
        for r, old in regs.items():
            new = other[r]
            if old != new:
                yes, no = (new, old) if ins.negated else (old, new)
                regs[r] = dom.term("if", p, yes, no)

    def lane(self, dom, mem):
        """Yield the actual (block, instruction) at each barrier. A return ends the lane."""
        regs, label = {}, self.k.entry
        for _ in range(4096):  # termination obligation at this shape, including on mutated graphs
            block = self.block(label)
            quotient = None
            for pc, ins in enumerate(block.instrs):
                if ins.op == ("ret",):
                    return
                if ins.op == ("bar", "sync"):
                    yield label, pc
                elif ins.op[0] == "bra":
                    label = block.succ[0]
                    if ins.guard is None:
                        break
                    p = regs[ins.guard]
                    if isinstance(p, int) and p in (0, 1):
                        if bool(p) == ins.negated:
                            label = block.succ[1]
                        dom.proofs.branches.add((p, int(ins.negated), int(label == block.succ[0])))
                    else:
                        self.join_byte_branch(block, ins, p, regs, dom, mem)
                    break
                else:
                    if ins.op == ("mul", "hi", "u16"):
                        shift = block.instrs[pc + 1] if pc + 1 < len(block.instrs) else None
                        if (shift is None or shift.op != ("shr", "u16") or shift.args[1] != ins.args[0]
                                or not isinstance(shift.args[2], int) or not isinstance(ins.args[2], int)):
                            raise Refused("unpaired high multiply in the division certificate")
                        dividend = sem.operand(ins.args[1], regs, dom, "u16")
                        if not isinstance(dividend, int) or not 0 <= dividend < 65536:
                            raise Refused("divide-by-36 dividend outside u16")
                        dom.proofs.magic.add((ins.args[2] % 65536, shift.args[2]))
                        quotient = pc + 1, dividend
                    sem.step(ins, regs, dom, mem)
                    if quotient and pc == quotient[0]:
                        dom.proofs.quotients.add((quotient[1], regs[ins.args[0]]))
                        quotient = None
            else:
                label = block.succ[0]
        raise Refused("lane exceeded the block visit limit")
