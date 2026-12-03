"""Read CUDA with clang: the libclang library from PyPI (`libclang_tree`), or the clang
program when LEMMA_CLANG names one or the library is not installed.

clang parses the candidate's text and reports a typed syntax tree: macros
expanded, names resolved to their declarations, every implicit conversion
spelled out. This module turns that report into a small tree of `Node`s, the
kernel language the lifter (`kernels`) gives a meaning to. It is a whitelist:
a declaration, statement, expression, type or conversion that is not listed
here is refused, so nothing is read that the lifter does not understand.

What this trusts: that clang reads the text the way NVRTC compiles it. To keep
the two from seeing different programs, the preprocessor is limited to
object-like `#define`, the only names with two leading underscores are CUDA's
own, and the built-in functions and variables are the ones declared in
`PRELUDE`, recognized by declaration and not by spelling.

The tree:

    function   Node("function", kind, name, (params..., body))    kind: "global" | "device"
    statements decl, assign, for, if, return, block, sync, eval
    values     int, float, var, thread, unary, binary, convert, index, call, select

Every value carries its C type: "int", "uint", "bool", "float", "float*",
"const float*", "int*", "const int*", or "float[N]".
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache

from . import libclang_tree


class Reject(Exception):
    """The CUDA is outside the language the front-end can vouch for."""


# What a kernel may assume about CUDA. Declared for clang only: nothing here
# reaches the GPU, where NVRTC supplies the real thing.
PRELUDE = """\
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
extern const __device__ uint3 threadIdx, blockIdx;
extern const __device__ dim3 blockDim, gridDim;
__device__ void __syncthreads();
__device__ float expf(float);
__device__ float logf(float);
__device__ float sqrtf(float);
__device__ float fabsf(float);
__device__ float fmaxf(float, float);
__device__ float fminf(float, float);
__device__ float fmaf(float, float, float);
struct lemma_prelude_ends_here;
"""
SENTINEL = "lemma_prelude_ends_here"
THREAD = ("threadIdx", "blockIdx", "blockDim", "gridDim")
BUILTINS = ("__syncthreads", "expf", "logf", "sqrtf", "fabsf", "fmaxf", "fminf", "fmaf")
_CUDA_WORDS = {"__global__", "__device__", "__shared__", "__forceinline__", "__syncthreads"}
_SCALARS = {"int": "int", "unsigned int": "uint", "float": "float", "bool": "bool", "void": "void"}


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    type: str = ""          # the C type of a value; "" for statements
    value: object = None    # a literal, a variable, an operator, a callee, a field
    kids: tuple = ()

    def text(self, depth: int = 0) -> str:
        head = "  " * depth + self.op
        if self.value is not None:
            head += f" {self.value}"
        if self.type:
            head += f" : {self.type}"
        return "\n".join([head, *(k.text(depth + 1) if isinstance(k, Node) else "  " * (depth + 1) + repr(k)
                                  for k in self.kids)])


@dataclass(frozen=True, slots=True)
class Unit:
    functions: dict          # name -> Node("function", ...), in source order
    launches: tuple          # (kernel, grid, block), in launch order
    shapes: dict             # buffer -> declared layout, from `// lemma: shape NAME n n ...`


def binary() -> str | None:
    """The clang program, when LEMMA_CLANG names one or no libclang wheel is installed."""
    if os.environ.get("LEMMA_CLANG"):
        return os.environ["LEMMA_CLANG"]
    return None if libclang_tree.available() else shutil.which("clang")


def available() -> bool:
    """Whether CUDA can be read: with the libclang wheel, or with the clang program."""
    return binary() is not None or libclang_tree.available()


_ARGS = ["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-std=c++14",
         "-Werror=implicit-function-declaration"]


_LAUNCH = re.compile(r"//[ \t]*lemma:[ \t]*launch[ \t]+(\w+)[ \t]+grid[ \t]+(\d+)[ \t]+block[ \t]+(\d+)[ \t]*$", re.M)
_SHAPE = re.compile(r"//[ \t]*lemma:[ \t]*shape[ \t]+([A-Za-z_]\w*)((?:[ \t]+\d+)+)[ \t]*$", re.M)
_DEFINE = re.compile(r"[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?![\w(])[^\n]*\Z")


def screen(src: str) -> None:
    """Refuse text that clang and NVRTC could read differently."""
    if not src.isascii():
        raise Reject("non-ASCII character")
    for bad, why in (("\\", "no backslashes (line continuations)"), ("??", "no trigraphs"),
                     ("%:", "no digraphs"), ("<%", "no digraphs"), ("%>", "no digraphs"),
                     ("<:", "no digraphs"), (":>", "no digraphs"), ("\r", "no carriage returns"),
                     ("\f", "no form feeds"), ("\v", "no vertical tabs"), ('"', "no string literals"),
                     ("'", "no character literals")):
        if bad in src:
            raise Reject(why)
    code = strip_comments(src)
    for line in code.split("\n"):
        if "#" in line:
            m = _DEFINE.match(line)
            if not m:
                raise Reject("the only preprocessor directive is an object-like `#define NAME value`")
            if m[1].startswith("__") or m[1] in THREAD or m[1] in BUILTINS:
                raise Reject(f"`#define {m[1]}` redefines a reserved name")
    for word in re.findall(r"[A-Za-z_]\w*", code):
        if (word.startswith("__") and word not in _CUDA_WORDS) or word in ("asm", "defined", SENTINEL):
            raise Reject(f"the name {word!r} is reserved")


def strip_comments(src: str) -> str:
    """Remove comments as C does, in one left-to-right scan."""
    out, pos = [], 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            pos = len(src) if end < 0 else end
            out.append(" ")
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            if end < 0:
                raise Reject("unterminated comment")
            pos = end + 2
            out.append(" ")
        else:
            out.append(src[pos])
            pos += 1
    return "".join(out)


@lru_cache(maxsize=64)
def _tree(src: str) -> dict:
    clang = binary()
    if clang is None:
        if not libclang_tree.available():
            raise Reject("clang is not installed, and this CUDA needs it to be read")
        try:
            return libclang_tree.tree(src, PRELUDE, _ARGS)
        except libclang_tree.Unreadable as e:
            raise Reject(f"clang: {e}") from None
    with tempfile.TemporaryDirectory(prefix="lemma-clang-") as tmp:
        with open(os.path.join(tmp, "prelude.h"), "w") as f:
            f.write(PRELUDE)
        with open(os.path.join(tmp, "candidate.cu"), "w") as f:
            f.write(src)
        try:
            r = subprocess.run(
                [clang, *_ARGS, "-fsyntax-only", "-include", "prelude.h", "-Xclang", "-ast-dump=json", "candidate.cu"],
                cwd=tmp, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Reject(f"could not run clang: {e}") from None
    if r.returncode != 0:
        first = next((line for line in r.stderr.splitlines() if "error" in line), r.stderr.strip()[:200])
        raise Reject(f"clang: {first.strip()}")
    try:
        return json.loads(r.stdout)
    except ValueError as e:
        raise Reject(f"clang produced an unreadable syntax tree: {e}") from None


def parse(src: str) -> Unit:
    screen(src)
    return _Reader(src).unit()


def _ctype(qual: str, who: str) -> str:
    """One of the value types, from clang's spelling of a C type."""
    q = " ".join(qual.split())
    m = re.fullmatch(r"(const )?(float|int) \*(?:const)?", q)
    if m:
        return ("const " if m[1] else "") + m[2] + "*"
    m = re.fullmatch(r"(?:const )?float\[(\d+)\]", q)
    if m:
        return f"float[{int(m[1])}]"
    q = q.removeprefix("const ")
    if q in _SCALARS:
        return _SCALARS[q]
    if q == "double":
        raise Reject(f"{who}: double is not supported; write float literals with an f suffix (1.5f)")
    raise Reject(f"{who}: unsupported type `{qual}`")


class _Reader:
    def __init__(self, src: str):
        self.src = src
        self.who = "candidate"
        self.vars: dict[str, str] = {}       # clang declaration id -> our variable name
        self.used: set[str] = set()
        self.thread: dict[str, str] = {}     # declaration id -> threadIdx, blockIdx, ...
        self.builtin: dict[str, str] = {}    # declaration id -> built-in function
        self.user: dict[str, str] = {}       # declaration id -> user function

    def fail(self, why: str):
        raise Reject(f"{self.who}: {why}")

    def unit(self) -> Unit:
        top = _tree(self.src)
        if top.get("kind") != "TranslationUnitDecl":
            self.fail("unexpected syntax tree")
        decls, prelude = [], True
        for d in top.get("inner", []):
            if d.get("isImplicit"):
                continue
            if prelude:
                if d.get("kind") == "VarDecl" and d.get("name") in THREAD:
                    self.thread[d["id"]] = d["name"]
                elif d.get("kind") == "FunctionDecl" and d.get("name") in BUILTINS:
                    self.builtin[d["id"]] = d["name"]
                if d.get("name") == SENTINEL:
                    prelude = False
                continue
            decls.append(d)
        if prelude:
            self.fail("the prelude was not read")
        functions = {}
        for d in decls:
            if d.get("kind") != "FunctionDecl" or not any(k.get("kind") == "CompoundStmt" for k in d.get("inner", [])):
                self.fail(f"only function definitions may appear at the top level, found {d.get('kind')} "
                          f"{d.get('name', '')}".rstrip())
            name = d["name"]
            if name in functions or name in BUILTINS or name in THREAD:
                self.fail(f"{name} is defined twice or redefines a built-in")
            self.user[d["id"]] = name
            functions[name] = self.function(d)
        launches = tuple((m[1], int(m[2]), int(m[3])) for m in _LAUNCH.finditer(self.src))
        shapes = {m[1]: tuple(int(x) for x in m[2].split()) for m in _SHAPE.finditer(self.src)}
        return Unit(functions, launches, shapes)

    def name(self, d: dict) -> str:
        name = base = d["name"]
        k = 1
        while name in self.used:
            k += 1
            name = f"{base}#{k}"
        self.used.add(name)
        self.vars[d["id"]] = name
        return name

    def function(self, d: dict) -> Node:
        self.who = d["name"]
        self.used = set()
        attrs = {k.get("kind") for k in d.get("inner", [])}
        kind = "global" if "CUDAGlobalAttr" in attrs else "device" if "CUDADeviceAttr" in attrs else None
        if kind is None:
            self.fail("a function is `__global__` or `__device__`")
        if d.get("variadic") or d.get("storageClass") not in (None, "static"):
            self.fail("unsupported function declaration")
        result = _ctype(d["type"]["qualType"].split("(")[0].strip(), self.who)
        if kind == "global" and result != "void":
            self.fail("a kernel returns void")
        params, body = [], None
        for k in d.get("inner", []):
            if k.get("kind") == "ParmVarDecl":
                if "name" not in k:
                    self.fail("unnamed parameter")
                params.append(Node("param", _ctype(k["type"]["qualType"], self.who), self.name(k)))
            elif k.get("kind") == "CompoundStmt":
                body = self.stmt(k)
            elif k.get("kind") not in ("CUDAGlobalAttr", "CUDADeviceAttr", "AlwaysInlineAttr"):
                self.fail(f"unsupported {k.get('kind')}")
        return Node("function", result, (kind, d["name"]), (*params, body))

    # -- statements ----------------------------------------------------------

    def stmt(self, s: dict) -> Node:
        kind = s.get("kind")
        kids = s.get("inner", [])
        if kind == "CompoundStmt":
            return Node("block", kids=tuple(self.stmt(k) for k in kids))
        if kind == "DeclStmt":
            decls = tuple(self.decl(k) for k in kids)
            return decls[0] if len(decls) == 1 else Node("block", value="declarations", kids=decls)
        if kind == "NullStmt":
            return Node("block")
        if kind == "ReturnStmt":
            return Node("return", kids=tuple(self.value(k) for k in kids))
        if kind == "IfStmt":
            if s.get("hasInit") or s.get("hasVar") or len(kids) not in (2, 3):
                self.fail("unsupported form of if")
            return Node("if", kids=(self.value(kids[0]), *(self.stmt(k) for k in kids[1:])))
        if kind == "ForStmt":
            if len(kids) != 5 or kids[1]:
                self.fail("unsupported form of for")
            init, _, cond, step, body = kids
            if not init or not cond or not step:
                self.fail("a for loop needs its initializer, condition and increment")
            return Node("for", kids=(self.stmt(init), self.value(cond), self.stmt(step), self.stmt(body)))
        if kind in ("BinaryOperator", "CompoundAssignOperator") and s.get("opcode", "").endswith("="):
            op = s["opcode"]
            if op in ("==", "!=", "<=", ">="):
                self.fail("a comparison is not a statement")
            if op not in ("=", "+=", "-=", "*=", "/="):
                self.fail(f"unsupported assignment {op}")
            return Node("assign", value=op, kids=(self.place(kids[0]), self.value(kids[1])))
        if kind == "UnaryOperator" and s.get("opcode") in ("++", "--"):
            target = self.place(kids[0])
            one = Node("int", target.type, 1)
            return Node("assign", value="+=" if s["opcode"] == "++" else "-=", kids=(target, one))
        if kind == "CallExpr":
            call = self.value(s)
            return Node("sync") if call.value == "__syncthreads" else Node("eval", kids=(call,))
        if kind in ("ExprWithCleanups", "ParenExpr") and len(kids) == 1:
            return self.stmt(kids[0])
        self.fail(f"unsupported statement {kind}")

    def decl(self, d: dict) -> Node:
        if d.get("kind") != "VarDecl" or "name" not in d:
            self.fail(f"unsupported declaration {d.get('kind')}")
        attrs = [k for k in d.get("inner", []) if k.get("kind", "").endswith("Attr")]
        inits = [k for k in d.get("inner", []) if not k.get("kind", "").endswith("Attr")]
        shared = any(k["kind"] == "CUDASharedAttr" for k in attrs)
        # clang gives a __shared__ array static storage; nothing else may be static
        storage = d.get("storageClass")
        if (any(k["kind"] != "CUDASharedAttr" for k in attrs) or d.get("constexpr")
                or storage not in ((None,) if not shared else (None, "static"))):
            self.fail(f"unsupported declaration of {d['name']}")
        ctype = _ctype(d["type"]["qualType"], self.who)
        if shared and "[" not in ctype:
            self.fail("__shared__ declares a float array")
        if ctype in ("void", "bool"):
            self.fail(f"unsupported type for {d['name']}")
        if len(inits) > 1 or (inits and d.get("init") != "c"):
            self.fail(f"unsupported initializer for {d['name']}")
        if inits and "[" in ctype:
            self.fail("an array has no initializer")
        init = tuple(self.value(k) for k in inits)
        return Node("decl", ctype, (self.name(d), shared), init)

    def place(self, e: dict) -> Node:
        """Something assigned to: a variable or an element."""
        node = self.value(e, place=True)
        if node.op not in ("var", "index"):
            self.fail("assignment to something that is neither a variable nor an element")
        if node.op == "index" and node.value == "const":
            self.fail("assignment through a const pointer")
        return node

    # -- values --------------------------------------------------------------

    def value(self, e: dict, place: bool = False) -> Node:
        kind = e.get("kind")
        kids = e.get("inner", [])
        if kind in ("ParenExpr", "ExprWithCleanups", "ConstantExpr") and len(kids) == 1:
            return self.value(kids[0], place)
        if kind == "ImplicitCastExpr" or kind in ("CStyleCastExpr", "CXXStaticCastExpr", "CXXFunctionalCastExpr"):
            return self.cast(e, place)
        ctype = _ctype(e["type"]["qualType"], self.who)
        if kind == "IntegerLiteral":
            if ctype not in ("int", "uint"):
                self.fail("integer literals are int or unsigned")
            return Node("int", ctype, int(e["value"]))
        if kind == "CXXBoolLiteralExpr":
            return Node("int", "bool", int(bool(e["value"])))
        if kind == "FloatingLiteral":
            if ctype != "float":
                self.fail("write float literals with an f suffix (1.5f); double is not supported")
            return Node("float", "float", float(e["value"]))
        if kind == "DeclRefExpr":
            ref = e.get("referencedDecl", {})
            if ref.get("id") in self.vars:
                return Node("var", ctype, self.vars[ref["id"]])
            self.fail(f"{ref.get('name')!r} is not a local variable or a parameter")
        if kind == "MemberExpr":
            base = kids[0] if kids else {}
            ref = base.get("referencedDecl", {})
            if base.get("kind") == "DeclRefExpr" and ref.get("id") in self.thread and e.get("name") in ("x", "y", "z"):
                return Node("thread", "uint", (self.thread[ref["id"]], e["name"]))
            self.fail("the only members are threadIdx, blockIdx, blockDim and gridDim .x .y .z")
        if kind == "ArraySubscriptExpr":
            base, index = self.value(kids[0]), self.value(kids[1])
            if not base.type.endswith("*") or index.type not in ("int", "uint"):
                self.fail("a subscript is pointer[int]")
            # the element's type; `value` records that it may not be assigned
            return Node("index", base.type.removeprefix("const ")[:-1],
                        "const" if base.type.startswith("const ") else None, (base, index))
        if kind == "UnaryOperator":
            op = e.get("opcode")
            a = self.value(kids[0])
            if op == "-" and a.type in ("float", "int"):
                return Node("unary", ctype, "-", (a,))
            if op == "+":
                return a
            if op == "!" and a.type == "bool":
                return Node("unary", "bool", "!", (a,))
            self.fail(f"unsupported unary operator {op} on {a.type}")
        if kind == "BinaryOperator":
            op = e.get("opcode")
            if op not in ("+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||", "<<", ">>"):
                self.fail(f"unsupported operator {op}")
            a, b = self.value(kids[0]), self.value(kids[1])
            return Node("binary", ctype, op, (a, b))
        if kind == "ConditionalOperator":
            c, a, b = (self.value(k) for k in kids)
            return Node("select", ctype, kids=(c, a, b))
        if kind == "CallExpr":
            callee, *args = kids
            while callee.get("kind") == "ImplicitCastExpr":
                callee = callee["inner"][0]
            ref = callee.get("referencedDecl", {})
            if callee.get("kind") != "DeclRefExpr" or ref.get("id") not in {**self.builtin, **self.user}:
                self.fail("a call names a built-in or a function defined earlier in this file")
            name = self.builtin.get(ref["id"]) or self.user[ref["id"]]
            who = "builtin" if ref["id"] in self.builtin else "user"
            result = _ctype(e["type"]["qualType"], self.who)
            values = tuple(self.value(a) for a in args)
            if who == "user" and any(v.op == "convert" for v in values):
                # NVRTC knows functions clang was not shown. An argument of exactly the
                # parameter's type cannot be a better match for one of those.
                self.fail(f"call of {name}: pass each argument with its parameter's own type (no int/float conversion)")
            return Node("call", result, name, (Node(who), *values))
        self.fail(f"unsupported expression {kind}")

    def cast(self, e: dict, place: bool) -> Node:
        kind, inner = e.get("castKind"), e["inner"][0]
        if kind in ("LValueToRValue", "NoOp", "ArrayToPointerDecay"):
            a = self.value(inner, place)
            if kind == "ArrayToPointerDecay":
                if a.op != "var" or "[" not in a.type:
                    self.fail("unsupported array expression")
                return Node("var", "float*", a.value)
            return a
        a = self.value(inner)
        to = _ctype(e["type"]["qualType"], self.who)
        if kind == "IntegralCast" and a.type in ("int", "uint", "bool") and to in ("int", "uint"):
            return Node("convert", to, kids=(a,))
        if kind == "IntegralToFloating" and a.type in ("int", "uint") and to == "float":
            return Node("convert", "float", kids=(a,))
        if kind == "IntegralToBoolean" and a.type in ("int", "uint"):
            return Node("binary", "bool", "!=", (a, Node("int", a.type, 0)))
        self.fail(f"unsupported conversion {kind} from {a.type} to {to}")
