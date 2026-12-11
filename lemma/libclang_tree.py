"""clang's syntax tree through libclang, the library from PyPI, in the shape of `clang -ast-dump=json`.

`clang.py` reads the JSON that the clang program prints. The `libclang` wheel brings the
same front-end as a library, so Lemma needs no system clang. This module walks the
library's tree and writes the subset of that JSON that `clang._Reader` reads: `kind`,
`inner`, `type.qualType`, `name`, `id`, `referencedDecl`, `opcode`, `value`, `castKind`,
`init`, `storageClass`, `constexpr`, `variadic`, `hasVar`, and for structs `tagUsed`,
`completeDefinition`, `isBitfield`, `hasInClassInitializer`, `mutable`, `isArrow`, and of
`definitionData` `isPOD` and `hasMutableFields`. A struct also carries `size` and `align`,
clang's own layout of it in bytes, which the JSON does not have: the reader works the layout
out for itself and refuses a struct where clang disagrees. A method carries `isConst`, `isStatic`
and `isVirtual` (the clang program says `storageClass` and `virtual`, and `clang._Reader` asks either way).
A call of an `operator()` is a `CXXOperatorCallExpr` listing the operator, the object and the arguments, as
the JSON does; an argument that the call leaves to the callee's default is a `CXXDefaultArgExpr`; and a
static member called through its class is a `CXXMemberCallExpr` here and a `CallExpr` in the JSON, which
the reader takes alike (tests/test_libclang.py compares the two on each shape).

What a declaration is comes from clang's cursor wherever the library answers the question
(`mutable`, a field's initializer, whether a struct is a POD). The few answers it does not
give (`constexpr`, and whether a variable is initialized with `=`) are read from the tokens
of the declaration's own text (`_spelled`); a macro there can only hide the word, and a
declaration without it is read as less, never as more.

Every declaration has one id of its own, and a declaration that a macro expansion produces is
refused (see `_Walk._id`, `_Walk.declaration`): the reader binds every use of a name to the
declaration by its id, and the declarators of one object-like macro (`#define TWO float p, q`)
all stand at the one place the macro is expanded.

It is part of the trusted reader, and it is written to fail closed. A cursor it does not
know becomes a kind that `_Reader` refuses. libclang does not expose an implicit
conversion's kind, so `castKind` is worked out from the two types. Only the conversions
`_Reader` accepts are named, and anything else gets a name it refuses. A float literal's
value is printed as the clang program prints it: nine significant digits, cut off (a
double literal is first rounded to a float; `core.real_literal` reads both as the same real).

Where this tree says more than the clang program's JSON, for what the reader reads of lambdas,
function templates and the library classes (`tests/test_libclang.py` compares the two on the
kinds both have; these exist here only): `sizeof(T)` and `alignof(T)` name the operand as written
(`argType`), as the program's dump does, and are not evaluated; a pointer cast to an integer is `castKind` `PointerToIntegral`; a lambda is a
`LambdaExpr` with its `captureList` (the tokens of the capture list), a `LambdaCapture` child for each
variable it takes, and its `result` type, and a call of its `operator()` is a `LambdaCallExpr` (the closure, then the
arguments); a call of a function template names the instantiation clang made (`instance`, with its
`usr`), and a `FunctionTemplateDecl` is never read, only what clang instantiates from it; a variable
or an alias of a class type carries `canonical`, the spelling clang gives the type regardless of the
alias (`cub::BlockReduce<float, 1024>`), as does the type of an expression of a class type, and a
method call's `referencedDecl` names its class as `parent`. The reader trusts these names only for
the classes it models, and checks that they come from the prelude's declarations.
"""
from __future__ import annotations

import ctypes
import math
import re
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
            ("clang_Cursor_getVarDeclInitializer", [cursor], cursor),
            ("clang_getSpecializedCursorTemplate", [cursor], cursor)):
        f = getattr(c, name, None)
        if f is None:
            return None
        f.argtypes, f.restype = args, res
    if not _macro_ids_are_marked(ci):
        return None                      # `_Walk.declaration` could not tell a name a macro wrote
    return ci, c


# The top bit of a source location's raw encoding (`clang::SourceLocation::MacroIDBit`, which
# `SourceLocation.int_data` carries): set for every token that came out of a macro expansion,
# whether the macro's own text or an argument of it. The library has no call that says so:
# `clang_getSpellingLocation` answers with the place of the macro's expansion for a macro's own
# tokens, as `clang_getExpansionLocation` does, so the two cannot be told apart by it.
_MACRO_ID = 1 << 31


def _macro_ids_are_marked(ci) -> bool:
    """Whether the library marks the name a macro wrote in a declaration as `_MACRO_ID` does,
    and no other name. If a library changed that, the reader would stop looking for macros
    without knowing: it is then taken as not installed."""
    text = "#define V int v\n#define W int a, b\nV;\nW;\nint w;\n"
    try:
        tu = ci.Index.create().parse("probe.c", unsaved_files=[("probe.c", text)])
    except Exception:                                       # noqa: BLE001 (any failure: the probe did not run)
        return False
    found = {k.spelling: bool(k.location.int_data & _MACRO_ID) for k in tu.cursor.get_children()
             if k.kind.name == "VAR_DECL"}
    ids = {k.location.int_data for k in tu.cursor.get_children() if k.kind.name == "VAR_DECL"}
    return found == {"v": True, "a": True, "b": True, "w": False} and len(ids) == 4


def available() -> bool:
    return _cindex() is not None


class Unreadable(Exception):
    """The text cannot be read soundly: libclang reported an error (it is not valid CUDA for it),
    or a declaration's name is written by a macro, or two declarations have one id."""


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
        return _Walk(ci, c, src).node(tu.cursor)


_KINDS = {
    "TRANSLATION_UNIT": "TranslationUnitDecl", "FUNCTION_DECL": "FunctionDecl", "PARM_DECL": "ParmVarDecl",
    "VAR_DECL": "VarDecl", "STRUCT_DECL": "CXXRecordDecl", "COMPOUND_STMT": "CompoundStmt",
    "DECL_STMT": "DeclStmt", "NULL_STMT": "NullStmt", "RETURN_STMT": "ReturnStmt", "IF_STMT": "IfStmt",
    "FOR_STMT": "ForStmt", "BINARY_OPERATOR": "BinaryOperator",
    "COMPOUND_ASSIGNMENT_OPERATOR": "CompoundAssignOperator", "UNARY_OPERATOR": "UnaryOperator",
    "CALL_EXPR": "CallExpr", "PAREN_EXPR": "ParenExpr", "CSTYLE_CAST_EXPR": "CStyleCastExpr",
    "CXX_STATIC_CAST_EXPR": "CXXStaticCastExpr", "CXX_FUNCTIONAL_CAST_EXPR": "CXXFunctionalCastExpr",
    "INTEGER_LITERAL": "IntegerLiteral", "FLOATING_LITERAL": "FloatingLiteral",
    "CXX_BOOL_LITERAL_EXPR": "CXXBoolLiteralExpr", "CXX_NULL_PTR_LITERAL_EXPR": "CXXNullPtrLiteralExpr",
    "DECL_REF_EXPR": "DeclRefExpr",
    "MEMBER_REF_EXPR": "MemberExpr", "ARRAY_SUBSCRIPT_EXPR": "ArraySubscriptExpr",
    "CONDITIONAL_OPERATOR": "ConditionalOperator", "CUDAGLOBAL_ATTR": "CUDAGlobalAttr",
    "CUDADEVICE_ATTR": "CUDADeviceAttr", "CUDASHARED_ATTR": "CUDASharedAttr",
    "CUDACONSTANT_ATTR": "CUDAConstantAttr", "UNEXPOSED_EXPR": "ImplicitCastExpr",
    "TYPEDEF_DECL": "TypedefDecl", "TYPE_ALIAS_DECL": "TypeAliasDecl", "FIELD_DECL": "FieldDecl",
    "ALIGNED_ATTR": "AlignedAttr", "CXX_REINTERPRET_CAST_EXPR": "CXXReinterpretCastExpr",
    # Never accepted by the reader; named as clang names them, for its messages.
    "WHILE_STMT": "WhileStmt", "DO_STMT": "DoStmt", "SWITCH_STMT": "SwitchStmt", "BREAK_STMT": "BreakStmt",
    "CONTINUE_STMT": "ContinueStmt", "GOTO_STMT": "GotoStmt", "CXX_METHOD": "CXXMethodDecl",
    "CONSTRUCTOR": "CXXConstructorDecl", "DESTRUCTOR": "CXXDestructorDecl",
    "INIT_LIST_EXPR": "InitListExpr", "CXX_UNARY_EXPR": "UnaryExprOrTypeTraitExpr",
    "CLASS_DECL": "CXXRecordDecl", "CUDAHOST_ATTR": "CUDAHostAttr", "CXX_BASE_SPECIFIER": "CXXBaseSpecifier",
    "CXX_ACCESS_SPEC_DECL": "AccessSpecDecl", "FUNCTION_TEMPLATE": "FunctionTemplateDecl",
    "LAMBDA_EXPR": "LambdaExpr", "VARIABLE_REF": "LambdaCapture",
}
_CASTS = {"CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR", "CXX_FUNCTIONAL_CAST_EXPR", "UNEXPOSED_EXPR",
          "CXX_REINTERPRET_CAST_EXPR"}
_INTEGERS = {"INT", "UINT", "BOOL", "SHORT", "USHORT", "LONG", "ULONG", "LONGLONG", "ULONGLONG",
             "CHAR_S", "CHAR_U", "SCHAR", "UCHAR"}
# The floating types a value may have, as clang spells them canonically: CUDA's half and
# bfloat16 are __fp16 and __bf16 to clang (see `clang.PRELUDE`).
_FLOATING = {"float", "double", "__fp16", "__bf16"}
_EVAL_INT, _EVAL_FLOAT = 1, 2                     # CXEval_Int, CXEval_Float


# The declarations that code names and that the reader binds a use to, by their id.
_NAMED = {"VAR_DECL": "variable", "PARM_DECL": "parameter", "FIELD_DECL": "field"}


class _Walk:
    def __init__(self, ci, c, src: str = ""):
        self.ci, self.c = ci, c
        self.lines = src.split("\n")
        self.seen: dict = {}             # id -> the declaration that has it
        self.instances: dict[tuple, dict] = {}       # (usr, type) -> the JSON of an instance of a function template

    @staticmethod
    def _by_macro(cursor) -> bool:
        """Whether a macro expansion wrote the cursor's name (`_MACRO_ID`)."""
        return bool(cursor.location.int_data & _MACRO_ID)

    def _id(self, cursor) -> str:
        """One name per declaration: its kind, and where the name of its first declaration is.
        The place `libclang` reports for a name that a macro wrote is where the macro is
        expanded, and every name that expansion writes is there (`#define TWO float p, q`
        declares both at the `TWO`); the id is then taken from the token itself, the one thing
        that tells them apart (`int_data`: one value for each token of each expansion). A macro
        that declares a name is refused all the same (`declaration`), and so is an id that two
        declarations still have."""
        d = cursor.canonical
        where = f"{d.location.file}:{d.location.offset}"
        if self._by_macro(d):
            where += f"@{d.location.int_data:x}"
        instance = self._instance(d)
        if instance is not None:
            where += f"<{instance[0]}|{instance[1]}>"
        return f"{where}:{d.kind.name}"

    def _instance(self, d):
        """(usr, type) of the instance of a function template that a declaration is, or is inside
        (a parameter, a local, a lambda of its body), or None. Every instance has its
        declarations at the places of the template's text, so they would have one id each, the
        same for `f<float>` and `f<int>`; the reader keeps an instance apart by this pair
        (`_Reader.instance`)."""
        while d is not None and d.kind.name != "TRANSLATION_UNIT":
            if (d.kind.name == "FUNCTION_DECL"
                    and not self.ci.conf.lib.clang_Cursor_isNull(self.c.clang_getSpecializedCursorTemplate(d))):
                return d.get_usr(), d.type.spelling
            d = d.semantic_parent
        return None

    def _macro(self, cursor) -> str:
        """The name of the macro whose expansion wrote a cursor's name."""
        at = cursor.location
        line = self.lines[at.line - 1] if 0 < at.line <= len(self.lines) else ""
        m = re.match(r"[A-Za-z_]\w*", line[max(at.column - 1, 0):])
        return f"`{m[0]}`" if m else "a macro"

    def declaration(self, cursor) -> str:
        """The id of a declaration met in the tree, after two checks, each a refusal.

        The reader binds every use of a name to a declaration by its id. A macro's expansion
        gives every name it declares the one place `libclang` reports, and the preprocessor
        can write the name of a variable, a parameter or a field wherever the text names
        something (`#define TWO float p, q`; `#define b a, const float* b`, which makes `b`
        two parameters). What a name means is then not what the text shows at it, and the
        reader cannot tell which declaration a use is of, nor where a `__restrict__` goes. So a
        variable, a parameter or a field whose name a macro writes (the whole name, or an
        argument of the macro) is refused: write the declaration out, an unnamed parameter
        that a macro writes included (`#define X float*,`). A macro that gives only a type
        (`#define scalar_t float`, also on an unnamed parameter) or an initializer is read as
        before: clang resolves each use of the name and the type is clang's own. And two different declarations of the
        text that would still have one id, of whatever kind, are refused too: `_id` tells the names
        a macro wrote apart, so this holds only if that ever fails, and then it fails closed."""
        d = cursor.canonical
        if cursor.kind.name in _NAMED and self._by_macro(cursor):
            at, name = cursor.location, f"`{cursor.spelling}`" if cursor.spelling else "(it has no name)"
            raise Unreadable(f"{at.line}:{at.column}: the {_NAMED[cursor.kind.name]} {name} is declared by the "
                             f"expansion of the macro {self._macro(cursor)}: a macro that writes the name of a "
                             "declaration is not read, write the declaration out")
        id = self._id(cursor)
        if d.location.file is not None and self.seen.setdefault(id, d) != d:
            at = cursor.location
            raise Unreadable(f"{at.line}:{at.column}: the {cursor.kind.name.lower().replace('_', ' ')} "
                             f"`{cursor.spelling}` has the id of another declaration of the text, and the reader "
                             "would take them for one")
        return id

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

    def _spelled(self, cur):
        """The tokens of the text between a cursor's first character and its last, or None if
        that is not a stretch of one file. `cur.get_tokens()` is not used: for a declaration
        whose first token comes from a macro (`#define scalar_t float`, `scalar_t a;`) it
        starts at the macro's definition and takes in everything from there on."""
        start, end = cur.extent.start, cur.extent.end
        if start.file is None or end.file is None or start.file.name != end.file.name or end.offset < start.offset:
            return None
        tu = cur.translation_unit
        extent = self.ci.SourceRange.from_locations(self.ci.SourceLocation.from_offset(tu, start.file, start.offset),
                                                    self.ci.SourceLocation.from_offset(tu, end.file, end.offset))
        return list(tu.get_tokens(extent=extent))

    def _tokens(self, cur):
        """Those tokens as text."""
        tokens = self._spelled(cur)
        return None if tokens is None else [t.spelling for t in tokens]

    def _cast_kind(self, to, inner, how: str = "") -> str:
        """The implicit or explicit conversion from `inner`'s type to `to`, as clang names it.
        `how` is the cursor that converts: only a reinterpret_cast turns one pointer type into
        another."""
        a, b = inner.get_canonical(), to.get_canonical()
        K = self.ci.TypeKind
        if a.kind == K.POINTER and b.kind in (K.ULONG, K.ULONGLONG) and how in (
                "CXX_REINTERPRET_CAST_EXPR", "CSTYLE_CAST_EXPR"):
            return "PointerToIntegral"            # `reinterpret_cast<uintptr_t>(p)`, `(uintptr_t)p`
        if how == "CXX_REINTERPRET_CAST_EXPR":
            if a.kind == K.POINTER and b.kind == K.POINTER:
                return "NoOp" if _bare(a) == _bare(b) else "BitCast"
            return f"Unknown({a.spelling} to {b.spelling})"
        if a.kind == K.CONSTANTARRAY and b.kind == K.POINTER:
            return "ArrayToPointerDecay"
        if a.kind in (K.FUNCTIONPROTO, K.FUNCTIONNOPROTO) and b.kind == K.POINTER:
            return "FunctionToPointerDecay"
        if a.kind == K.NULLPTR and b.kind == K.POINTER:
            return "NullToPointer"                # the literal nullptr, where a pointer is wanted
        if _bare(a) == _bare(b):
            return "NoOp"                         # the same type, but for const (or an lvalue read)
        if a.kind.name in _INTEGERS and b.kind.name in ("INT", "UINT", "LONG", "LONGLONG", "ULONG", "ULONGLONG"):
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

    def _callee(self, call) -> str:
        """What a CALL_EXPR calls: "CONSTRUCTOR", "CXX_METHOD", or "" for a function. Copying
        a struct by its implicit constructor has no declaration to point at: a call with no
        callee among its children whose value is a struct is that."""
        ref = call.referenced
        if ref is not None and ref.kind.name in ("CONSTRUCTOR", "CXX_METHOD"):
            return ref.kind.name
        if ref is None and call.type.get_canonical().kind == self.ci.TypeKind.RECORD:
            return "CONSTRUCTOR"
        return ""

    @staticmethod
    def _names_method(k, spelling: str) -> bool:
        while k.kind.name == "UNEXPOSED_EXPR":
            inner = list(k.get_children())
            if len(inner) != 1:
                return False
            k = inner[0]
        ref = k.referenced if k.kind.name == "DECL_REF_EXPR" else None
        return ref is not None and ref.kind.name == "CXX_METHOD" and ref.spelling == spelling

    @classmethod
    def _names_assignment(cls, k) -> bool:
        return cls._names_method(k, "operator=")

    @staticmethod
    def _names_call_operator(k) -> bool:
        while k.kind.name == "UNEXPOSED_EXPR":
            inner = list(k.get_children())
            if len(inner) != 1:
                return False
            k = inner[0]
        ref = k.referenced if k.kind.name == "DECL_REF_EXPR" else None
        return ref is not None and ref.kind.name == "CXX_METHOD" and ref.spelling == "operator()"

    def node(self, cur) -> dict:
        name = cur.kind.name
        out = {"kind": _KINDS.get(name, f"Unsupported{name}")}
        if cur.type and cur.type.kind != self.ci.TypeKind.INVALID:
            out["type"] = {"qualType": cur.type.spelling}
            if cur.type.get_canonical().kind == self.ci.TypeKind.RECORD:
                out["type"]["canonical"] = cur.type.get_canonical().spelling      # a class: the type it is, whatever it is called
        kids = [k for k in cur.get_children() if k.kind.name not in ("TYPE_REF",)]
        if cur.kind.is_declaration():
            out["id"] = self.declaration(cur)
            if cur.spelling:
                out["name"] = cur.spelling
            storage = cur.storage_class.name if cur.storage_class else "NONE"
            if storage not in ("NONE", "INVALID"):
                out["storageClass"] = storage.lower()
        if name in ("STRUCT_DECL", "CLASS_DECL"):
            out["tagUsed"] = "struct" if name == "STRUCT_DECL" else "class"
            bases = [k for k in kids if k.kind.name == "CXX_BASE_SPECIFIER"]
            if bases:
                out["bases"] = [{"type": {"qualType": b.type.spelling}, "access": b.access_specifier.name.lower(),
                                 "id": self._id(b.type.get_declaration())} for b in bases]
            if cur.is_definition():
                out["completeDefinition"] = True
                out["size"], out["align"] = cur.type.get_size(), cur.type.get_align()
                # What the JSON says of the definition as a whole, as far as the reader asks:
                # whether C++ builds and copies the struct without running anything (a member
                # with an initializer makes it no POD), and whether a field is `mutable`.
                out["definitionData"] = {"isPOD": bool(cur.type.is_pod())}
                if any(k.kind.name == "FIELD_DECL" and k.is_mutable_field() for k in kids):
                    out["definitionData"]["hasMutableFields"] = True
        elif name == "CXX_BASE_SPECIFIER":
            out["access"] = cur.access_specifier.name.lower()
            out["baseId"] = self._id(cur.type.get_declaration())
            return out
        elif name == "CXX_ACCESS_SPEC_DECL":
            out["access"] = cur.access_specifier.name.lower()
            return out
        elif name == "CXX_METHOD":
            # what the reader asks of a method: its access, its result type as the canonical
            # type, and whether it is const, static or virtual
            out["access"] = cur.access_specifier.name.lower()
            out["result"] = cur.result_type.get_canonical().spelling
            out["isConst"], out["isStatic"] = cur.is_const_method(), cur.is_static_method()
            out["isVirtual"] = cur.is_virtual_method()
        elif name in ("TYPEDEF_DECL", "TYPE_ALIAS_DECL"):
            # the type it names, as the JSON gives it; the type's own nodes are not read
            out["type"] = {"qualType": cur.underlying_typedef_type.spelling}
            out["canonical"] = cur.underlying_typedef_type.get_canonical().spelling
            return out
        elif name == "FIELD_DECL":
            # An array bound is in the type, as in the JSON. An initializer of its own and
            # `mutable` are only marked: the reader refuses them. Both are asked of clang's
            # declaration, not of the spelling, which a macro can hide (`#define M mutable`,
            # `#define INIT = 5.0f`): the field's children are one expression for each bound
            # of an array type, and after them its initializer if it has one. The tokens are
            # looked at as well, so that either sign is enough.
            out["access"] = cur.access_specifier.name.lower()
            out["canonical"] = cur.type.get_canonical().spelling
            if cur.is_bitfield():
                out["isBitfield"] = True
            bounds, t = 0, cur.type
            while t.kind == self.ci.TypeKind.CONSTANTARRAY:
                bounds, t = bounds + 1, t.element_type
            tokens = self._tokens(cur)
            if (sum(k.kind.is_expression() for k in kids) != bounds or tokens is None
                    or any(t in ("=", "{") for t in tokens)):
                out["hasInClassInitializer"] = True
            if cur.is_mutable_field() or tokens is None or "mutable" in tokens:
                out["mutable"] = True
            other = [k for k in kids if not k.kind.is_expression()]
            if other:                           # an attribute of the field: refused by the reader
                out["inner"] = [self.node(k) for k in other]
            return out
        if name == "FUNCTION_DECL":
            args = ", ".join(a.type.spelling for a in cur.get_arguments())
            out["type"] = {"qualType": f"{cur.result_type.spelling} ({args})"}
            if cur.type.kind == self.ci.TypeKind.FUNCTIONPROTO and cur.type.is_function_variadic():
                out["variadic"] = True
        elif name == "VAR_DECL":
            out["canonical"] = cur.type.get_canonical().spelling
            tokens = self._spelled(cur)
            if tokens is None:
                out["kind"] = "UnsupportedVAR_DECL"
                tokens = []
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
                if (init.kind.name == "CALL_EXPR" and not list(init.get_children())
                        and not any(t.spelling in ("=", "{", "(") for t in tokens)):
                    out["init"] = "call"        # `T x;` for a struct: its default constructor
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
        elif name == "CXX_UNARY_EXPR":
            # `sizeof(T)`, `alignof(T)`: the name and the operand as it is written, as the clang program's dump
            # gives them (`argType`); the reader knows the size of float, int and unsigned and of nothing else.
            # The constant clang evaluates is not used: for a class that the prelude models it is the model's
            # size and not the header's. Anything that is not `sizeof ( ... )` is a node the reader refuses.
            toks = self._tokens(cur) or []
            if len(toks) >= 4 and toks[0] in ("sizeof", "alignof") and toks[1] == "(" and toks[-1] == ")":
                out["name"] = toks[0]
                out["argType"] = {"qualType": " ".join(toks[2:-1])}
            else:
                out["kind"] = "UnsupportedUnaryExprOrTypeTrait"
        elif name == "FLOATING_LITERAL":
            v = self._evaluate(cur)
            if v is None:
                out["kind"] = "UnsupportedLiteral"
            else:
                out["value"] = _nine_digits(v)
        elif name == "FUNCTION_TEMPLATE":
            return out                              # the pattern is never read: only what clang instantiates from it
        elif name == "VARIABLE_REF":
            ref = cur.referenced
            if ref is not None:
                out["referencedDecl"] = {"id": self._id(ref), "name": ref.spelling,
                                         "kind": _KINDS.get(ref.kind.name, f"Unsupported{ref.kind.name}")}
            return out
        elif name == "LAMBDA_EXPR":
            # the capture list as written (`[&x, y]`), and what the closure's call operator returns and
            # whether it is const (a lambda that is not `mutable`): the body is the last child
            tokens = self._tokens(cur) or []
            depth, close = 0, None
            for i, t in enumerate(tokens):
                depth += t == "["
                depth -= t == "]"
                if depth == 0 and i > 0:
                    close = i
                    break
            out["captureList"] = tokens[1:close] if tokens[:1] == ["["] and close is not None else None
            for k in cur.type.get_declaration().get_children():
                if k.kind.name == "CXX_METHOD" and k.spelling == "operator()":
                    out["result"], out["isConst"] = k.result_type.get_canonical().spelling, k.is_const_method()
        elif name in ("DECL_REF_EXPR", "MEMBER_REF_EXPR"):
            ref = cur.referenced
            if ref is not None and name == "DECL_REF_EXPR":
                out["referencedDecl"] = {"id": self._id(ref), "name": ref.spelling,
                                         "kind": _KINDS.get(ref.kind.name, f"Unsupported{ref.kind.name}")}
                if ref.kind.name == "FUNCTION_DECL":
                    template = self.c.clang_getSpecializedCursorTemplate(ref)
                    if not self.ci.conf.lib.clang_Cursor_isNull(template):
                        # an instance of a function template: what clang made of it, the body with the types
                        # filled in, which is what runs. One instance per (name, types).
                        usr = ref.get_usr()
                        out["referencedDecl"]["usr"] = usr
                        kind = (usr, ref.type.spelling)
                        if kind not in self.instances:
                            self.instances[kind] = {}           # (a call of itself finds this and not a body)
                            self.instances[kind] = self.node(ref)
                        out["referencedDecl"]["instance"] = self.instances[kind]
            if name == "MEMBER_REF_EXPR" and kids:
                out["isArrow"] = kids[0].type.get_canonical().kind == self.ci.TypeKind.POINTER
            out["name"] = cur.spelling
        elif name in _CASTS:
            exprs = [k for k in kids if k.kind.is_expression()]
            if len(exprs) != 1 or len(kids) != 1 and name == "UNEXPOSED_EXPR":
                out["kind"] = f"Unsupported{name}"
            else:
                kids = exprs
                out["castKind"] = self._cast_kind(cur.type, exprs[0].type, name)
                if (name == "CXX_FUNCTIONAL_CAST_EXPR" and exprs[0].kind.name == "CALL_EXPR"
                        and self._callee(exprs[0]) == "CONSTRUCTOR"):
                    out["castKind"] = "ConstructorConversion"      # `T(v)` for a struct
        elif name == "CALL_EXPR":
            # What a struct does is a call to clang: building one is a call of a constructor,
            # assigning one a call of `operator=`. The JSON names them apart.
            callee = self._callee(cur)
            if callee == "CONSTRUCTOR":
                out["kind"] = "CXXConstructExpr"            # its children are its arguments
            elif callee == "CXX_METHOD":
                ref = cur.referenced
                out["referencedDecl"] = {"id": self._id(ref), "name": ref.spelling, "kind": "CXXMethodDecl",
                                         "parent": ref.semantic_parent.type.get_canonical().spelling}
                # `a = b`: the library lists the object, the operator, the argument; the JSON
                # the operator first.
                named = [k for k in kids[1:2] if self._names_assignment(k)]
                if cur.spelling == "operator=" and len(kids) == 3 and named:
                    out["kind"] = "CXXOperatorCallExpr"
                    kids = [kids[1], kids[0], kids[2]]
                elif (cur.spelling == "operator()" and len(kids) >= 2 and self._names_call_operator(kids[1])
                      and "(lambda at" in kids[0].type.spelling):
                    # `closure(args)`: the library lists the object, the operator, the arguments; the JSON
                    # the object and then the arguments
                    out["kind"] = "LambdaCallExpr"
                    kids = [kids[0], *kids[2:]]
                elif cur.spelling == "operator()" and len(kids) >= 2 and self._names_method(kids[1], "operator()"):
                    # `r(a, b)`: the library lists the object, the operator, the arguments; the JSON the
                    # operator, the object, the arguments
                    out["kind"] = "CXXOperatorCallExpr"
                    kids = [kids[1], kids[0], *kids[2:]]
                else:
                    out["kind"] = "CXXMemberCallExpr"       # refused by the reader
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
        out["inner"] = [self._default(cur, k) if name == "CALL_EXPR" else self.node(k) for k in kids]
        return out

    def _default(self, call, k) -> dict:
        """An argument of a call: its tree, or `CXXDefaultArgExpr` where the call leaves the argument out and the
        callee's default stands in. The library gives that as an expression with no children that is written
        outside the call, in the callee's declaration."""
        if k.kind.name == "UNEXPOSED_EXPR" and not list(k.get_children()):
            a, b = call.extent, k.extent
            inside = (a.start.file is not None and b.start.file is not None and a.start.file.name == b.start.file.name
                      and a.start.offset <= b.start.offset and b.end.offset <= a.end.offset)
            if not inside:
                return {"kind": "CXXDefaultArgExpr", "type": {"qualType": k.type.spelling}}
        return self.node(k)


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
