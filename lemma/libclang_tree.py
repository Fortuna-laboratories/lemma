"""clang's syntax tree through libclang, the library from PyPI, in the shape of `clang -ast-dump=json`.

`clang.py` reads the JSON that the clang program prints. The `libclang` wheel brings the
same front-end as a library, so Lemma needs no system clang. This module walks the
library's tree and writes the subset of that JSON that `clang._Reader` reads: `kind`,
`inner`, `type.qualType`, `name`, `id`, `referencedDecl`, `opcode`, `value`, `castKind`,
`init`, `storageClass`, `constexpr`, `variadic`, `hasVar`.

It is part of the trusted reader, and it is written to fail closed. A cursor it does not
know becomes a kind that `_Reader` refuses. libclang does not expose an implicit
conversion's kind, so `castKind` is worked out from the two types. Only the conversions
`_Reader` accepts are named, and anything else gets a name it refuses. A float literal's
value is printed as the clang program prints it: nine significant digits, cut off.
"""
from __future__ import annotations

import ctypes
import struct
import os
import tempfile
from functools import lru_cache


@lru_cache(maxsize=1)
def _cindex():
    """The bindings and the few C functions they do not wrap, or None without the wheel."""
    try:
        import clang.cindex as ci
    except ImportError:
        return None
    try:
        lib = ci.conf.lib
    except Exception:                                       # noqa: BLE001 (no usable libclang)
        return None
    c = ctypes.CDLL(lib._name)
    cursor = ci.Cursor
    for name, args, res in (
            ("clang_getCursorBinaryOperatorKind", [cursor], ctypes.c_int),
            ("clang_getBinaryOperatorKindSpelling", [ctypes.c_int], ci._CXString),
            ("clang_getCursorUnaryOperatorKind", [cursor], ctypes.c_int),
            ("clang_getUnaryOperatorKindSpelling", [ctypes.c_int], ci._CXString),
            ("clang_Cursor_Evaluate", [cursor], ctypes.c_void_p),
            ("clang_EvalResult_getKind", [ctypes.c_void_p], ctypes.c_int),
            ("clang_EvalResult_isUnsignedInt", [ctypes.c_void_p], ctypes.c_uint),
            ("clang_EvalResult_getAsUnsigned", [ctypes.c_void_p], ctypes.c_ulonglong),
            ("clang_EvalResult_getAsLongLong", [ctypes.c_void_p], ctypes.c_longlong),
            ("clang_EvalResult_getAsDouble", [ctypes.c_void_p], ctypes.c_double),
            ("clang_EvalResult_dispose", [ctypes.c_void_p], None),
            ("clang_Cursor_getVarDeclInitializer", [cursor], cursor)):
        f = getattr(c, name, None)
        if f is None:
            return None
        f.argtypes, f.restype = args, res
    return ci, c


def available() -> bool:
    return _cindex() is not None


class Unreadable(Exception):
    """libclang reported an error: the text is not valid CUDA for it."""


def tree(src: str, prelude: str, args: list[str]) -> dict:
    ci, c = _cindex()
    with tempfile.TemporaryDirectory(prefix="lemma-libclang-") as tmp:
        with open(os.path.join(tmp, "prelude.h"), "w") as f:
            f.write(prelude)
        path = os.path.join(tmp, "candidate.cu")
        with open(path, "w") as f:
            f.write(src)
        tu = ci.Index.create().parse(path, args=[*args, "-include", os.path.join(tmp, "prelude.h")])
        errors = [d for d in tu.diagnostics if d.severity >= ci.Diagnostic.Error]
        if errors:
            raise Unreadable(f"{errors[0].location.line}:{errors[0].location.column}: error: {errors[0].spelling}")
        return _Walk(ci, c).node(tu.cursor)


_KINDS = {
    "TRANSLATION_UNIT": "TranslationUnitDecl", "FUNCTION_DECL": "FunctionDecl", "PARM_DECL": "ParmVarDecl",
    "VAR_DECL": "VarDecl", "STRUCT_DECL": "CXXRecordDecl", "COMPOUND_STMT": "CompoundStmt",
    "DECL_STMT": "DeclStmt", "NULL_STMT": "NullStmt", "RETURN_STMT": "ReturnStmt", "IF_STMT": "IfStmt",
    "FOR_STMT": "ForStmt", "BINARY_OPERATOR": "BinaryOperator",
    "COMPOUND_ASSIGNMENT_OPERATOR": "CompoundAssignOperator", "UNARY_OPERATOR": "UnaryOperator",
    "CALL_EXPR": "CallExpr", "PAREN_EXPR": "ParenExpr", "CSTYLE_CAST_EXPR": "CStyleCastExpr",
    "CXX_STATIC_CAST_EXPR": "CXXStaticCastExpr", "CXX_FUNCTIONAL_CAST_EXPR": "CXXFunctionalCastExpr",
    "INTEGER_LITERAL": "IntegerLiteral", "FLOATING_LITERAL": "FloatingLiteral",
    "CXX_BOOL_LITERAL_EXPR": "CXXBoolLiteralExpr", "DECL_REF_EXPR": "DeclRefExpr",
    "MEMBER_REF_EXPR": "MemberExpr", "ARRAY_SUBSCRIPT_EXPR": "ArraySubscriptExpr",
    "CONDITIONAL_OPERATOR": "ConditionalOperator", "CUDAGLOBAL_ATTR": "CUDAGlobalAttr",
    "CUDADEVICE_ATTR": "CUDADeviceAttr", "CUDASHARED_ATTR": "CUDASharedAttr",
    "CUDACONSTANT_ATTR": "CUDAConstantAttr", "UNEXPOSED_EXPR": "ImplicitCastExpr",
    # Never accepted by the reader; named as clang names them, for its messages.
    "WHILE_STMT": "WhileStmt", "DO_STMT": "DoStmt", "SWITCH_STMT": "SwitchStmt", "BREAK_STMT": "BreakStmt",
    "CONTINUE_STMT": "ContinueStmt", "GOTO_STMT": "GotoStmt", "TYPEDEF_DECL": "TypedefDecl",
    "INIT_LIST_EXPR": "InitListExpr", "CXX_UNARY_EXPR": "UnaryExprOrTypeTraitExpr",
}
_CASTS = {"CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR", "CXX_FUNCTIONAL_CAST_EXPR", "UNEXPOSED_EXPR"}
_INTEGERS = {"INT", "UINT", "BOOL", "SHORT", "USHORT", "LONG", "ULONG", "LONGLONG", "ULONGLONG",
             "CHAR_S", "CHAR_U", "SCHAR", "UCHAR"}
# The floating types a value may have, as clang spells them canonically: CUDA's half and
# bfloat16 are __fp16 and __bf16 to clang (see `clang.PRELUDE`).
_FLOATING = {"float", "double", "__fp16", "__bf16"}
_EVAL_INT, _EVAL_FLOAT = 1, 2                     # CXEval_Int, CXEval_Float


class _Walk:
    def __init__(self, ci, c):
        self.ci, self.c = ci, c

    @staticmethod
    def _id(cursor) -> str:
        """One name per declaration: where its first declaration starts."""
        d = cursor.canonical
        return f"{d.location.file}:{d.location.offset}:{d.kind.name}"

    def _string(self, s) -> str:
        return self.ci._CXString.from_result(s)

    def _evaluate(self, cursor):
        r = self.c.clang_Cursor_Evaluate(cursor)
        if not r:
            return None
        try:
            kind = self.c.clang_EvalResult_getKind(r)
            if kind == _EVAL_INT:
                if self.c.clang_EvalResult_isUnsignedInt(r):
                    return self.c.clang_EvalResult_getAsUnsigned(r)
                return self.c.clang_EvalResult_getAsLongLong(r)
            if kind == _EVAL_FLOAT:
                return self.c.clang_EvalResult_getAsDouble(r)
            return None
        finally:
            self.c.clang_EvalResult_dispose(r)

    def _cast_kind(self, to, inner) -> str:
        """The implicit or explicit conversion from `inner`'s type to `to`, as clang names it."""
        a, b = inner.get_canonical(), to.get_canonical()
        K = self.ci.TypeKind
        if a.kind == K.CONSTANTARRAY and b.kind == K.POINTER:
            return "ArrayToPointerDecay"
        if a.kind in (K.FUNCTIONPROTO, K.FUNCTIONNOPROTO) and b.kind == K.POINTER:
            return "FunctionToPointerDecay"
        if _bare(a) == _bare(b):
            return "NoOp"                         # the same type, but for const (or an lvalue read)
        if a.kind.name in _INTEGERS and b.kind.name in ("INT", "UINT"):
            return "IntegralCast"
        if a.kind.name in _INTEGERS and b.kind == K.BOOL:
            return "IntegralToBoolean"
        # The binding has no TypeKind for __bf16: floating types are told by their spelling.
        if a.kind.name in _INTEGERS and _bare(b) in _FLOATING:
            return "IntegralToFloating"
        if _bare(a) in _FLOATING and _bare(b) in _FLOATING:
            return "FloatingCast"
        # Refused by the reader; named for its messages.
        if _bare(a) in _FLOATING | {"long double"} and b.kind.name in _INTEGERS:
            return "FloatingToBoolean" if b.kind == K.BOOL else "FloatingToIntegral"
        return f"Unknown({a.spelling} to {b.spelling})"

    def node(self, cur) -> dict:
        name = cur.kind.name
        out = {"kind": _KINDS.get(name, f"Unsupported{name}")}
        if cur.type and cur.type.kind != self.ci.TypeKind.INVALID:
            out["type"] = {"qualType": cur.type.spelling}
        kids = [k for k in cur.get_children() if k.kind.name not in ("TYPE_REF",)]
        if cur.kind.is_declaration():
            out["id"] = self._id(cur)
            if cur.spelling:
                out["name"] = cur.spelling
            storage = cur.storage_class.name if cur.storage_class else "NONE"
            if storage not in ("NONE", "INVALID"):
                out["storageClass"] = storage.lower()
        if name == "FUNCTION_DECL":
            args = ", ".join(a.type.spelling for a in cur.get_arguments())
            out["type"] = {"qualType": f"{cur.result_type.spelling} ({args})"}
            if cur.type.kind == self.ci.TypeKind.FUNCTIONPROTO and cur.type.is_function_variadic():
                out["variadic"] = True
        elif name == "VAR_DECL":
            tokens = list(cur.get_tokens())
            if any(t.spelling == "constexpr" for t in tokens):
                out["constexpr"] = True
            init = self.c.clang_Cursor_getVarDeclInitializer(cur)
            if self.ci.conf.lib.clang_Cursor_isNull(init):
                init = None
            else:
                init._tu = cur._tu
            attrs = [k for k in kids if k.kind.is_attribute()]
            kids = attrs                       # not the array bound: clang's JSON keeps it in the type
            if init is not None:
                # How it is initialized, from the token just before the initializer:
                # `x = v` is "c", `x(v)` is "call", `x{v}` is "list".
                start = init.extent.start.offset
                before = [t.spelling for t in tokens if t.extent.end.offset <= start]
                out["init"] = {"=": "c", "(": "call"}.get(before[-1] if before else "", "list")
                kids = attrs + [init]
        elif name in ("BINARY_OPERATOR", "COMPOUND_ASSIGNMENT_OPERATOR"):
            out["opcode"] = self._string(self.c.clang_getBinaryOperatorKindSpelling(
                self.c.clang_getCursorBinaryOperatorKind(cur)))
        elif name == "UNARY_OPERATOR":
            out["opcode"] = self._string(self.c.clang_getUnaryOperatorKindSpelling(
                self.c.clang_getCursorUnaryOperatorKind(cur)))
        elif name in ("INTEGER_LITERAL", "CXX_BOOL_LITERAL_EXPR"):
            v = self._evaluate(cur)
            if v is None:
                out["kind"] = "UnsupportedLiteral"
            else:
                out["value"] = (v != 0) if name == "CXX_BOOL_LITERAL_EXPR" else str(v)
        elif name == "FLOATING_LITERAL":
            v = self._evaluate(cur)
            if v is None:
                out["kind"] = "UnsupportedLiteral"
            elif not _is_float32(v):
                # A literal whose number no float holds (0.1 without the f): the reader would
                # see another number than the one written, so it is not read.
                out["kind"] = "InexactFloatingLiteral"
            else:
                out["value"] = _nine_digits(v)
        elif name in ("DECL_REF_EXPR", "MEMBER_REF_EXPR"):
            ref = cur.referenced
            if ref is not None and name == "DECL_REF_EXPR":
                out["referencedDecl"] = {"id": self._id(ref), "name": ref.spelling}
            out["name"] = cur.spelling
        elif name in _CASTS:
            exprs = [k for k in kids if k.kind.is_expression()]
            if len(exprs) != 1 or len(kids) != 1 and name == "UNEXPOSED_EXPR":
                out["kind"] = f"Unsupported{name}"
            else:
                kids = exprs
                out["castKind"] = self._cast_kind(cur.type, exprs[0].type)
        elif name == "FOR_STMT":
            # clang's JSON keeps a slot for every part (init, condition variable, condition,
            # increment, body); the library lists only those present.
            if len(kids) == 4 and not kids[1].kind.is_declaration():
                init, cond, step, body = kids
                out["inner"] = [self.node(init), {}, self.node(cond), self.node(step), self.node(body)]
            else:
                # a missing part, or a condition that declares a variable: both refused
                condvar = any(k.kind.is_declaration() for k in kids[1:-1])
                out["inner"] = [{}, {"kind": "VarDecl"} if condvar else {}, {}, {}, {}]
            return out
        elif name == "IF_STMT":
            if any(k.kind.is_declaration() or k.kind.name == "DECL_STMT" for k in kids[:1]):
                out["hasVar"] = True
        out["inner"] = [self.node(k) for k in kids]
        return out


def _is_float32(v: float) -> bool:
    """Whether a float (32 bits) holds exactly the number v."""
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0] == v
    except OverflowError:
        return False


def _nine_digits(v: float) -> str:
    """A float literal's value as the clang program prints it in its JSON: LLVM's
    `IEEEFloat::toString` for a float, ported. It keeps 2 + 24 * 59 / 196 = 9 digits in two
    steps: it first divides away whole powers of ten (truncating), then rounds the digits
    that are left half up. So 0.999f (0.99900001287...) prints as 0.999000012, and 1/6
    (0.16666667163...) as 0.166666672."""
    bits = struct.unpack("<I", struct.pack("<f", v))[0] & 0x7FFFFFFF
    if bits == 0:
        return "0"
    if bits >> 23 == 0xFF:
        raise ValueError("not a finite float")
    m, e = (bits & 0x7FFFFF | 1 << 23, (bits >> 23) - 150) if bits >> 23 else (bits, -149)
    precision = 9
    while m % 2 == 0:                                       # ignore trailing binary zeros
        m, e = m // 2, e + 1
    if e >= 0:
        m, exp = m << e, 0
    else:
        m, exp = m * 5 ** -e, e                             # m 2^e = m 5^-e 10^e
    required = (precision * 196 + 58) // 59                  # AdjustToPrecision on the integer
    if m.bit_length() > required:
        tens = (m.bit_length() - required) * 59 // 196
        m, exp = m // 10 ** tens, exp + tens
    digits = str(m)
    stripped = digits.rstrip("0")
    exp += len(digits) - len(stripped)
    digits = stripped
    if len(digits) > precision:                              # AdjustToPrecision on the digits
        cut = len(digits) - precision
        if digits[precision] < "5":
            digits = digits[:precision]
        else:
            digits = str(int(digits[:precision]) + 1)
        exp += cut
        stripped = digits.rstrip("0")
        exp += len(digits) - len(stripped)
        digits = stripped
    return f"{digits}E{exp}"


def _bare(t) -> str:
    """A canonical type's spelling without any const."""
    return " ".join(w for w in t.spelling.replace("*", " * ").split() if w != "const")
