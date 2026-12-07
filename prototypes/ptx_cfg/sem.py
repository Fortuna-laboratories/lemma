"""Interpret canonical micro-ops in the selected value and memory domains.

step is the PTX compatibility entry point. Memory hooks still receive the
original instruction as site metadata for the existing per-launch checks.
"""
from lower_ptx import lower
from ptx import Vector
from uop import Bits, FLOATS, Op, Refused, SIGNED, UOp, WIDTH


SPECIAL = {"%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y", "%ntid.z",
           "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z"}


def operand(a, regs, dom, ty):
    if isinstance(a, str):
        if a in regs:
            return regs[a]
        raise Refused(f"{a} read before it is written")
    if isinstance(a, tuple):
        kind, bits = a
        if not hasattr(dom, "fconst"):
            return bits
        return dom.fconst(bits) if kind == "f32" else dom.fconst(bits, kind)
    if isinstance(a, int):
        return dom.iconst(a, WIDTH[ty]) if hasattr(dom, "iconst") else Bits.wrap(a, WIDTH[ty])
    raise Refused(f"operand {a}")


def _base(m, regs, mem):
    if m.base in regs:
        return regs[m.base]
    if m.base in mem.symbols():
        return mem.symbol(m.base)
    raise Refused(f"address base {m.base}")


def _value(node, regs, dom, mem):
    op, ty, src = node.op, node.dtype, node.src

    def read(v, dtype):
        if isinstance(v, UOp):
            return _value(v, regs, dom, mem)
        return operand(v, regs, dom, dtype)

    if op == Op.BITCAST:
        if node.arg == ("pack",):
            return tuple(read(v, "bf16") for v in src)
        v = src[0]
        if node.arg == ("global",):
            return mem.cvta(("cvta", "to", "global", "u64"), read(v, ty))
        if isinstance(v, str):
            if v in SPECIAL:
                return mem.special(v)
            if v in mem.symbols():
                return mem.symbol(v)
        return read(v, ty)
    if op == Op.CAST:
        frm, *rounding = node.arg
        return dom.cvt(ty, frm, read(src[0], frm), tuple(rounding))
    if op == Op.CMP:
        frm, relation, *flags = node.arg
        a, b = read(src[0], frm), read(src[1], frm)
        if flags:
            if not hasattr(dom, "setp_flags"):
                raise Refused(f"{'.'.join(flags)} comparison in {type(dom).__name__}")
            return dom.setp_flags(relation, frm, a, b, tuple(flags))
        return dom.setp(relation, frm, a, b)
    if op == Op.WHERE:
        return dom.select(read(src[0], "pred"), read(src[1], ty), read(src[2], ty))
    if ty == "pred":
        return dom.pred(op.value, *(read(v, ty) for v in src))
    args = [read(v, "u32" if i == 1 and op in (Op.SHL, Op.SHR) else ty) for i, v in enumerate(src)]
    if ty in FLOATS:
        name, mods = (node.arg[0], node.arg[1:]) if op == Op.UNARY else (op.value, node.arg)
        if ty == "f32":
            return dom.fop(name, args, mods)
        if ty not in getattr(dom, "float_types", ()):
            raise Refused(f"{ty} arithmetic in {type(dom).__name__}")
        return dom.fop(name, args, mods, ty)
    return dom.iop(op.value, ty, args)


def execute(stmt, regs, dom, mem):
    """Apply one lowered root. The scheduler handles converged warp operations."""
    node, dst, site = stmt.value, stmt.dst, stmt.site
    op, src, ty = node.op, node.src, node.dtype
    if op in (Op.ASYNC_COPY, Op.ASYNC_COMMIT, Op.ASYNC_WAIT):
        if not hasattr(mem, "async_step"):
            raise Refused(f"async memory required for {site}")
        mem.async_step(site, regs)
    elif op == Op.BARRIER:
        mem.barrier(site)
    elif op in (Op.LDMATRIX, Op.MMA):
        raise Refused(f"warp rendezvous required for {site}")
    elif op in (Op.LOAD, Op.STORE):
        addr = src[0]
        space = node.arg[0]
        if space == "param":
            if hasattr(mem, "param_load"):
                value = mem.param_load(addr, WIDTH[ty] // 8)
            else:
                if addr.offset or (hasattr(mem, "k") and addr.base in mem.k.aggregates):
                    raise Refused(f"parameter access {site}")
                value = mem.param(addr.base)
            regs[dst] = value
            return
        base = _base(addr, regs, mem)
        if isinstance(dst if op == Op.LOAD else src[1], Vector):
            if not hasattr(mem, "vector_access"):
                raise Refused(f"vector access in {site}")
            mem.vector_access(site, regs, base, addr.offset)
        elif ty not in getattr(mem, "scalar_types", ("b32", "f32", "s32", "u32")):
            raise Refused(f"access width in {site}")
        elif op == Op.LOAD:
            regs[dst] = mem.load(space, base, addr.offset, site)
        else:
            mem.store(space, base, addr.offset, operand(src[1], regs, dom, ty), site)
    elif op == Op.BITCAST and any(isinstance(v, Vector) for v in (dst, *src)):
        if not hasattr(dom, "vector_mov"):
            raise Refused(f"vector move in {site}")
        dom.vector_mov(site, regs)
    else:
        regs[dst] = _value(node, regs, dom, mem)


def step(ins, regs, dom, mem):
    execute(lower(ins), regs, dom, mem)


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
    stmt = lower(ins)
    if stmt.value.op != Op.MMA:
        raise Refused(f"expected a bf16 MMA at {ins}")
    dst = stmt.dst.regs
    a, b, c = (v.regs for v in stmt.value.src)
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
