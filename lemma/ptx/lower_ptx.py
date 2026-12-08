"""Pure decoding of non-control instructions. Unknown spellings fail at lowering."""
from functools import lru_cache

from .ptx import Mem, Pair, Vector
from .uop import FLOATS, Op, Refused, Statement, UOp, UNORDERED, WIDTH

_INTS = {f"{sign}{w}" for sign in "us" for w in (16, 32, 64)}
_BITS = {"b16", "b32", "b64"}
_ROUND = {("rn",), ("rz",), ("rm",), ("rp",)}
_BINARY = {op.value: op for op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.MOD, Op.MIN, Op.MAX,
                                    Op.BITAND, Op.BITOR, Op.BITXOR, Op.SHL, Op.SHR)}
_ALU_TYPES = {
    **dict.fromkeys(("add", "sub", "div", "rem", "min", "max"), _INTS),
    **dict.fromkeys(("and", "or", "xor"), _BITS | {"pred"}),
    "shl": _BITS,
    "shr": _BITS | _INTS,
}
_COMPARE = {("eq",), ("ne",), ("lt",), ("le",), ("gt",), ("ge",)}
_ORDINARY = {()}
_ARITH = _ORDINARY | _ROUND
_APPROX = _ORDINARY | {("approx",)}
# Exact modifier spellings, in PTX order. `.ftz` (flush subnormals) and `.approx`
# (the hardware approximation) are kept in the micro-op: the real-number domain reads
# them as the plain real operation, bit-exact domains must model or refuse them.
_FTZ = {("ftz",)}
_APPROX_FTZ = {("approx", "ftz")}
_FLOAT_MODES = {
    **dict.fromkeys(("add", "sub", "mul"), _ARITH | _FTZ),
    "mad": _ARITH,
    **dict.fromkeys(("abs", "neg", "min", "max"), _ORDINARY | _FTZ),
    **dict.fromkeys(("sqrt", "rcp", "div"), _ARITH | _APPROX | _APPROX_FTZ),
    "rsqrt": {("approx",)} | _APPROX_FTZ,
    **dict.fromkeys(("ex2", "lg2"), _APPROX | _APPROX_FTZ),
    "fma": _ROUND | {("rn", "ftz")},
}
# Half, bfloat16 and double arithmetic: the same operations over the reals. No .ftz or
# .approx forms; division exists for f64 only.
_OTHER_FLOAT_MODES = {
    **dict.fromkeys(("add", "sub", "mul"), _ORDINARY | {("rn",)}),
    **dict.fromkeys(("abs", "neg", "min", "max"), _ORDINARY),
    "fma": {("rn",)},
}
_FLOAT_MODES_BY_TYPE = {"f32": _FLOAT_MODES, "f16": _OTHER_FLOAT_MODES, "bf16": _OTHER_FLOAT_MODES,
                        "f64": {**_OTHER_FLOAT_MODES, "div": {("rn",)}}}
_UNARY = ("abs", "neg", "sqrt", "rcp", "rsqrt", "ex2", "lg2")
# Memory accesses may also move single bytes; `.b8` names no register type, so it is
# accepted by ld/st only (a byte load zero-extends into its wider destination register).
_MEM_TYPES = set(WIDTH) | {"b8"}
# Float to integer: round to an integer in the given mode (cvt.rzi.s32.f32 is C's cast).
# The same modes round a float to an integral float of its own type (cvt.rni.f32.f32 is
# rintf). A binary32 source may also flush subnormals first (.ftz, under fast math).
_TO_INTEGER = {("rni",), ("rzi",), ("rmi",), ("rpi",)}
_TO_INTEGER_FTZ = {(r, "ftz") for r, in _TO_INTEGER}
_SHFL_MODES = ("up", "down", "bfly", "idx")
_FULL_MASK_OPERAND = (int, str)
# Flag accesses (Op.SYNC_LOAD / SYNC_STORE / FENCE): their memory-model semantics and
# scope, read only by the symbolic memory of a module with flag directives. Every scope is
# lowered, so that the VC can name a scope that does not hold the peer GPU in its refusal.
_SYNC_TYPES = ("u32", "b32", "s32")
_SCOPES = ("cta", "gpu", "sys")
_SYNC_SEMANTICS = {"ld": ("acquire", "relaxed", "volatile"), "st": ("release", "relaxed", "volatile")}
_FENCES = {("fence", sem, scope): (sem, scope) for sem in ("sc", "acq_rel") for scope in _SCOPES}
_FENCES.update({("membar", "cta"): ("sc", "cta"), ("membar", "gl"): ("sc", "gpu"), ("membar", "sys"): ("sc", "sys")})
_PRIMITIVES = {
    "bar.sync": (Op.BARRIER, 1),
    "cp.async.cg.shared.global": (Op.ASYNC_COPY, 4),
    "cp.async.commit_group": (Op.ASYNC_COMMIT, 0),
    "cp.async.wait_group": (Op.ASYNC_WAIT, 1),
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16": (Op.LDMATRIX, 2),
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32": (Op.MMA, 4),
}


def _product(ty, src, mode):
    if mode == "lo":
        return UOp(Op.MUL, ty, src)
    wide = ty[0] + str(2 * WIDTH[ty])
    if wide not in WIDTH:
        raise Refused(f"unsupported product width {wide}")
    factors = tuple(UOp(Op.CAST, wide, (v,), (ty,)) for v in src)
    product = UOp(Op.MUL, wide, factors)
    if mode == "wide":
        return product
    high = UOp(Op.SHR, wide, (product, WIDTH[ty]))
    return UOp(Op.CAST, ty, (high,), (wide,))


@lru_cache(maxsize=8192)
def lower(ins):
    """Lower one parsed instruction. Branches and returns belong to the CFG."""
    expr = _expression(ins)
    dst = None if expr.dtype == "void" or expr.op in (Op.STORE, Op.SYNC_STORE) else ins.args[0]
    return Statement(dst, expr, ins)


def _expression(ins):
    name, *suffix = ins.op
    a = ins.args
    if ins.guard:
        raise Refused(f"guarded {ins}")
    primitive = _PRIMITIVES.get(".".join(ins.op))
    if primitive and len(a) == primitive[1]:
        op = primitive[0]
        if op == Op.BARRIER and a != (0,):
            raise Refused(f"unsupported barrier {ins}")
        if op == Op.ASYNC_COPY and not (all(isinstance(p, Mem) for p in a[:2]) and a[2] == 16):
            raise Refused(f"async copy operands {ins}")
        if op == Op.ASYNC_WAIT and a[0] not in range(8):
            raise Refused(f"wait group {ins}")
        if op == Op.LDMATRIX and isinstance(a[0], Vector) and len(a[0].regs) == 4 and isinstance(a[1], Mem):
            return UOp(op, "b32", a[1:])
        if op == Op.MMA and all(isinstance(v, Vector) and len(v.regs) == n for v, n in zip(a, (4, 4, 2, 4))):
            return UOp(op, "f32", a[1:])
        if op not in (Op.LDMATRIX, Op.MMA):
            return UOp(op, "void", a)
        raise Refused(f"warp operands {ins}")

    if ins.op == ("bar", "warp", "sync") and len(a) == 1 and isinstance(a[0], _FULL_MASK_OPERAND):
        return UOp(Op.WARP_SYNC, "void", a)
    if (name == "shfl" and len(ins.op) == 4 and ins.op[1] == "sync" and ins.op[2] in _SHFL_MODES
            and ins.op[3] == "b32" and len(a) == 5 and isinstance(a[0], (str, Pair))
            and all(isinstance(v, (int, str)) for v in a[1:])):
        return UOp(Op.SHFL, "b32", a[1:], (ins.op[2],))
    if name == "vote" and len(ins.op) == 4 and ins.op[1] == "sync" and len(a) == 3 and isinstance(a[0], str) \
            and isinstance(a[1], str) and isinstance(a[2], _FULL_MASK_OPERAND):
        if ins.op[2:] == ("ballot", "b32"):
            return UOp(Op.VOTE, "b32", a[1:], ("ballot",))
        if ins.op[2] in ("all", "any", "uni") and ins.op[3] == "pred":
            return UOp(Op.VOTE, "pred", a[1:], (ins.op[2],))
    if ins.op == ("popc", "b32") and len(a) == 2 and not isinstance(a[1], (Mem, Vector, Pair)):
        return UOp(Op.POPC, "b32", a[1:])
    if any(isinstance(v, Pair) for v in a):
        raise Refused(f"a d|p destination outside shfl.sync: {ins}")

    if ins.op in _FENCES and not a:
        return UOp(Op.FENCE, "void", (), _FENCES[ins.op])
    ty = suffix[-1] if suffix else ""
    mods = tuple(suffix[:-1])
    src = a[1:]
    if name in ("ld", "st") and len(a) == 2 and mods and mods[0] in _SYNC_SEMANTICS[name]:
        # ld.acquire.sys.global.u32 r, [a]; st.release.sys.global.u32 [a], r; .relaxed with a
        # scope; .volatile without one. 32-bit integers of global memory, one register.
        semantics = mods[0]
        scope, rest = ("", mods[1:]) if semantics == "volatile" else (mods[1] if len(mods) > 1 else None, mods[2:])
        address, data = (a[1], a[0]) if name == "ld" else a
        if (scope not in ("", *_SCOPES) or rest != ("global",) or ty not in _SYNC_TYPES
                or not isinstance(address, Mem) or isinstance(data, (Mem, Vector, Pair))
                or (name == "ld" and not isinstance(data, str))):
            raise Refused(f"memory operands {ins}")
        return UOp(Op.SYNC_LOAD if name == "ld" else Op.SYNC_STORE, ty, src if name == "ld" else a,
                   (semantics, scope))
    if name in ("ld", "st") and len(a) == 2 and ty in _MEM_TYPES and mods:
        space, *quals = mods
        address, data = (a[1], a[0]) if name == "ld" else a
        if not isinstance(address, Mem) or space not in ("global", "shared", "param"):
            raise Refused(f"memory operands {ins}")
        vector = isinstance(data, Vector)
        layout = list(quals)
        if name == "ld" and space == "global" and layout[:1] == ["nc"]:
            layout = layout[1:]
        if layout != ([f"v{len(data.regs)}"] if vector else []) or (vector and len(data.regs) not in (2, 4)):
            raise Refused(f"memory qualifiers {ins}")
        if space == "param" and (vector or name == "st"):
            raise Refused(f"parameter access {ins}")
        return UOp(Op.LOAD if name == "ld" else Op.STORE, ty, src if name == "ld" else a, mods)
    if name == "mov" and len(a) == 2 and ty in WIDTH and not mods:
        return UOp(Op.BITCAST, ty, src)
    if any(isinstance(v, (Vector, Mem)) for v in a):
        raise Refused(f"unsupported operands {ins}")
    if ins.op == ("cvta", "to", "global", "u64") and len(src) == 1:
        return UOp(Op.BITCAST, ty, src, ("global",))
    if name == "cvt" and len(src) == 1 and mods:
        to, rounding = mods[-1], mods[:-1]
        if (to in WIDTH and ty in WIDTH and (not rounding or
                (rounding in _ROUND and to in FLOATS) or
                (rounding == ("sat",) and to == ty == "f32") or
                (rounding in (_TO_INTEGER | _TO_INTEGER_FTZ if ty == "f32" else _TO_INTEGER)
                 and ty in ("f32", "f64") and (to == ty or to not in (*FLOATS, "pred"))))):
            return UOp(Op.CAST, to, src, (ty, *rounding))
    if ins.op == ("cvt", "rn", "bf16x2", "f32") and len(src) == 2:
        halves = tuple(UOp(Op.CAST, "bf16", (v,), ("f32", "rn")) for v in reversed(src))
        return UOp(Op.BITCAST, "b32", halves, ("pack",))
    if name == "setp" and len(src) == 2 and ty in ("f32", "f64") and mods and (
            ((mods[0],) in _COMPARE or mods[0] in UNORDERED)
            and mods[1:] in (((), ("ftz",)) if ty == "f32" else ((),))):
        return UOp(Op.CMP, "pred", src, (ty, *mods))
    if name == "setp" and len(src) == 2 and ty in WIDTH and ty not in FLOATS and mods in _COMPARE:
        return UOp(Op.CMP, "pred", src, (ty, mods[0]))
    if name == "selp" and len(src) == 3 and ty in WIDTH and not mods:
        return UOp(Op.WHERE, ty, (src[2], src[0], src[1]))
    if (name in ("mul", "mad") and ty in _INTS and mods in (("lo",), ("hi",), ("wide",))
            and len(src) == (2 if name == "mul" else 3)):
        product = _product(ty, src[:2], mods[0])
        return product if name == "mul" else UOp(Op.ADD, product.dtype, (product, src[2]))
    if name == "not" and ty in _BITS | {"pred"} and not mods and len(src) == 1:
        return UOp(Op.NOT, ty, src)
    if name == "neg" and ty in _INTS and not mods and len(src) == 1:
        return UOp(Op.SUB, ty, (0, src[0]))
    if ty in _ALU_TYPES.get(name, ()) and not mods and len(src) == 2:
        return UOp(_BINARY[name], ty, src)
    if mods in _FLOAT_MODES_BY_TYPE.get(ty, {}).get(name, ()):
        if name in _BINARY and len(src) == 2:
            return UOp(_BINARY[name], ty, src, mods)
        if name in ("fma", "mad") and len(src) == 3:
            return UOp(Op.FMA, ty, src, mods)
        if name in _UNARY and len(src) == 1:
            return UOp(Op.UNARY, ty, src, (name, *mods))
    raise Refused(f"unsupported instruction {ins}")
