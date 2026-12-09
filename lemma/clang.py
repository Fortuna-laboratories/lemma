"""Read CUDA with clang, through the libclang library from PyPI (`libclang_tree`).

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
"const float*", "int*", "const int*", "float[N]", or "const float**" (a table of
peer pointers, on several GPUs). "float" is every floating type
(float, double, __half, __nv_bfloat16): each holds a real. What a pointer parameter's
elements are stored as is kept apart, on the parameter (`element`).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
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
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
typedef __fp16 __half;
typedef __half half;
typedef __bf16 __nv_bfloat16;
typedef __nv_bfloat16 nv_bfloat16;
__device__ float __half2float(__half);
__device__ __half __float2half(float);
__device__ __half __float2half_rn(float);
__device__ float __bfloat162float(__nv_bfloat16);
__device__ __nv_bfloat16 __float2bfloat16(float);
__device__ __nv_bfloat16 __float2bfloat16_rn(float);
__device__ __half __hadd(__half, __half);
__device__ __half __hsub(__half, __half);
__device__ __half __hmul(__half, __half);
__device__ __half __hdiv(__half, __half);
__device__ __half __hneg(__half);
__device__ __half __hfma(__half, __half, __half);
__device__ __half __hmax(__half, __half);
__device__ __half __hmin(__half, __half);
__device__ __half hexp(__half);
__device__ __half hlog(__half);
__device__ __half hsqrt(__half);
__device__ __nv_bfloat16 __hadd(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hsub(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmul(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hdiv(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hneg(__nv_bfloat16);
__device__ __nv_bfloat16 __hfma(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmax(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmin(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 hexp(__nv_bfloat16);
__device__ __nv_bfloat16 hlog(__nv_bfloat16);
__device__ __nv_bfloat16 hsqrt(__nv_bfloat16);
struct lemma_prelude_ends_here;
"""
# The floating types, by the names a kernel writes them with. Each holds a real number: the
# proof is about reals, so they are one type to the reader ("float"), and differ only in
# the memory a buffer of them takes (`ELEMENT`). clang is shown CUDA's half and bfloat16
# (from cuda_fp16.h and cuda_bf16.h, structs to NVRTC) as its own __fp16 and __bf16, two
# floating types of their own: a pointer to one is no pointer to another, so a buffer is
# never read as another type's bytes. NVRTC computes the same real operations on them,
# each rounded to the type's precision, which the proof does not look at.
FLOATS = {"float": "float", "double": "double", "__half": "half", "half": "half",
          "__nv_bfloat16": "bfloat16", "nv_bfloat16": "bfloat16"}
# Integer element types an index buffer may hold, by clang's spelling, with the largest number
# each holds. A load is promoted to int before any arithmetic, so the reader reads it as an
# int; a value of such a type is never declared, cast to or stored ("narrow" refuses it).
INTEGERS = {"int": ("int", 2**31 - 1), "signed char": ("int8", 127), "unsigned char": ("uint8", 255),
            "short": ("int16", 2**15 - 1), "unsigned short": ("uint16", 2**16 - 1)}
# Conversions between floating types: the same real.
CONVERSIONS = ("__half2float", "__float2half", "__float2half_rn", "__bfloat162float", "__float2bfloat16",
               "__float2bfloat16_rn")
# Half and bfloat16 arithmetic, as the float function or operator it rounds.
HALF_MATH = {"__hadd": "+", "__hsub": "-", "__hmul": "*", "__hdiv": "/", "__hneg": "neg", "__hfma": "fmaf",
             "__hmax": "fmaxf", "__hmin": "fminf", "hexp": "expf", "hlog": "logf", "hsqrt": "sqrtf"}
# The headers that declare them. NVRTC includes them; the reader blanks the line out, since
# the prelude declares what it reads of them (`without_compiler_hints`).
HEADERS = ("cuda_fp16.h", "cuda_bf16.h")
SENTINEL = "lemma_prelude_ends_here"
THREAD = ("threadIdx", "blockIdx", "blockDim", "gridDim")
BUILTINS = ("__syncthreads", "expf", "logf", "sqrtf", "fabsf", "fmaxf", "fminf", "fmaf", *CONVERSIONS, *HALF_MATH)
_CUDA_WORDS = {"__global__", "__device__", "__shared__", "__forceinline__", "__syncthreads", "__half",
               "__nv_bfloat16", *CONVERSIONS, *(f for f in HALF_MATH if f.startswith("__"))}
_SCALARS = {**{i: "narrow" for i in INTEGERS}, "int": "int", "unsigned int": "uint", "bool": "bool", "void": "void",
            **{f: "float" for f in FLOATS}}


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
    launches: tuple          # (kernel, grid, block), in launch order: the numbers as written
    shapes: dict             # buffer -> declared layout as written, from `// lemma: shape NAME n n ...`
    sizes: dict              # name -> (input, axis), from `// lemma: size NAME INPUT AXIS`
    updates: dict            # output -> the input it is, updated in place, from `// lemma: update OUTPUT INPUT`
    # Several GPUs (docs/multi-gpu.md). ranks: ((mesh axis, count), ...) from `// lemma: ranks
    # AXIS N [AXIS N]`, empty on one GPU; splits: buffer -> (tensor axis, mesh axis) from
    # `// lemma: split NAME AXIS MESHAXIS`; rank_params: kernel parameter -> mesh axis from
    # `// lemma: rank NAME [MESHAXIS]`; peers: kernel parameter -> (buffer, {mesh axis: rank as
    # written}) from `// lemma: peer NAME BUFFER AXIS=EXPR ...`, or (buffer, mesh axis) for a
    # table of peer pointers from `// lemma: peers NAME BUFFER AXIS`.
    ranks: tuple = ()
    splits: dict = field(default_factory=dict)
    rank_params: dict = field(default_factory=dict)
    peers: dict = field(default_factory=dict)


def available() -> bool:
    """Whether CUDA can be read: whether the libclang wheel loads."""
    return libclang_tree.available()


# -fnative-half-arguments-and-returns: half values may be passed to and returned from
# functions, as CUDA's __half may (clang otherwise allows __fp16 only behind a pointer).
_ARGS = ["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-std=c++14",
         "-Werror=implicit-function-declaration", "-Xclang", "-fnative-half-arguments-and-returns"]


# A number in a launch or shape line is written without spaces: digits, the name of a size,
# and + - * / with parentheses (`size_value`).
_NUMBER = r"[\w+\-*/()]+"
_LAUNCH = re.compile(rf"//[ \t]*lemma:[ \t]*launch[ \t]+(\w+)[ \t]+grid[ \t]+({_NUMBER})[ \t]+block[ \t]+({_NUMBER})[ \t]*$",
                     re.M)
_SHAPE = re.compile(rf"//[ \t]*lemma:[ \t]*shape[ \t]+([A-Za-z_]\w*)((?:[ \t]+{_NUMBER})+)[ \t]*$", re.M)
_SIZE = re.compile(r"//[ \t]*lemma:[ \t]*size[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]*$", re.M)
_UPDATE = re.compile(r"//[ \t]*lemma:[ \t]*update[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_RANKS = re.compile(r"//[ \t]*lemma:[ \t]*ranks((?:[ \t]+[A-Za-z_]\w*[ \t]+\d+)+)[ \t]*$", re.M)
_SPLIT = re.compile(r"//[ \t]*lemma:[ \t]*split[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_RANK = re.compile(r"//[ \t]*lemma:[ \t]*rank[ \t]+([A-Za-z_]\w*)(?:[ \t]+([A-Za-z_]\w*))?[ \t]*$", re.M)
_PEERS = re.compile(r"//[ \t]*lemma:[ \t]*peers[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$",
                    re.M)
_PEER = re.compile(r"//[ \t]*lemma:[ \t]*peer[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)"
                   r"((?:[ \t]+[A-Za-z_]\w*=[\w+*/%()]+)+)[ \t]*$", re.M)
_DIRECTIVE = re.compile(r"//[ \t]*lemma:[^\n]*$", re.M)


def size_value(text: str, sizes: dict[str, int], who: str) -> int:
    """The natural number a launch or shape line writes: digits, names of sizes, `+ - * /`
    and parentheses. `/` rounds down, and `-` may not go below zero."""
    tokens = re.findall(r"\d+|[A-Za-z_]\w*|[+\-*/()]", text)
    if "".join(tokens) != text:
        raise Reject(f"{who}: `{text}` is not a number")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom() -> int:
        t = peek()
        if t is None:
            raise Reject(f"{who}: `{text}` ends too early")
        take()
        if t == "(":
            v = total()
            if peek() != ")":
                raise Reject(f"{who}: `{text}` has an unclosed parenthesis")
            take()
            return v
        if t.isdigit():
            return int(t)
        if t in sizes:
            return sizes[t]
        raise Reject(f"{who}: `{t}` in `{text}` is not a number or a size declared with `// lemma: size`")

    def product() -> int:
        v = atom()
        while peek() in ("*", "/"):
            op, w = take(), atom()
            if op == "/" and w == 0:
                raise Reject(f"{who}: `{text}` divides by zero")
            v = v * w if op == "*" else v // w
        return v

    def total() -> int:
        v = product()
        while peek() in ("+", "-"):
            op, w = take(), product()
            v = v + w if op == "+" else v - w
            if v < 0:
                raise Reject(f"{who}: `{text}` goes below zero")
        return v

    value = total()
    if pos != len(tokens):
        raise Reject(f"{who}: `{text}` is not a number")
    return value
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
            if m[1].startswith("__") or m[1] in THREAD or m[1] in BUILTINS or m[1] in FLOATS:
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
    """clang's syntax tree of the candidate, in the shape of `clang -ast-dump=json`."""
    if not libclang_tree.available():
        raise Reject("libclang is not installed, and this CUDA needs it to be read")
    try:
        return libclang_tree.tree(src, PRELUDE, _ARGS)
    except libclang_tree.Unreadable as e:
        raise Reject(f"clang: {e}") from None


_PRAGMA_UNROLL = re.compile(r"[ \t]*#[ \t]*pragma[ \t]+unroll(?:[ \t]+[1-9][0-9]{0,3})?[ \t]*\Z")
_INCLUDE = re.compile(r"[ \t]*#[ \t]*include[ \t]*<(?:" + "|".join(re.escape(h) for h in HEADERS) + r")>[ \t]*\Z")
_KERNEL_HEAD = re.compile(r"__global__\s+void\s+[A-Za-z_]\w*\s*\(([^()]*)\)")
_RESTRICT_PARAM = re.compile(r"(?:const\s+)?(?:float|int)\s*\*\s*__restrict__\s+[A-Za-z_]\w*")


def _blank_comments(src: str) -> str:
    """`src` with every comment replaced by spaces, newlines kept: offsets stay the same."""
    out, pos = [], 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            end = len(src) if end < 0 else end
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            end = len(src) if end < 0 else end + 2
        else:
            out.append(src[pos])
            pos += 1
            continue
        out.append("".join(c if c == "\n" else " " for c in src[pos:end]))
        pos = end
    return "".join(out)


def _crossed_lines(src: str) -> set[int]:
    """The lines on which a comment spanning more than one line begins or ends."""
    out, pos = set(), 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            pos = len(src) if end < 0 else end
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            end = len(src) if end < 0 else end + 2
            first, last = src.count("\n", 0, pos), src.count("\n", 0, end)
            if first != last:
                out.update((first, last))
            pos = end
        else:
            pos += 1
    return out


def without_compiler_hints(src: str) -> str:
    """The text the reader reads: hints that change only how NVRTC compiles the CUDA, not
    what it computes, are blanked out with spaces. NVRTC still compiles the text as written.

    - A line that is only `#pragma unroll` or `#pragma unroll N`.
    - `__restrict__` on a pointer parameter of a `__global__` kernel. It promises that no
      two parameters reach the same memory while one of them is written. Lemma launches
      every kernel on distinct buffers: inputs sit at disjoint places of one upload, and
      each output and scratch tensor has its own allocation.

    Any other `#pragma` or `__restrict__` is left in place, and `screen` refuses it."""
    code = _blank_comments(src)
    lines = src.split("\n")
    crossed = _crossed_lines(src)
    for k, line in enumerate(code.split("\n")):
        # A comment that runs on to another line is one space to the preprocessor, so the
        # directive goes on past it: `#pragma unroll /*` + `*/ o[t] = 0.0f;` is one pragma
        # to NVRTC. Such a line is left as it is, and `screen` refuses it.
        if _PRAGMA_UNROLL.match(line) and k not in crossed:
            # Only the pragma itself: a comment on the line stays as written, so the reader
            # and NVRTC still agree on where every comment begins and ends.
            lines[k] = "".join(" " if a == b else a for a, b in zip(lines[k], line))
    src = "\n".join(lines)
    spots = []
    for m in _KERNEL_HEAD.finditer(code):
        start = m.start(1)
        for param in m[1].split(","):
            if "__restrict__" in param and _RESTRICT_PARAM.fullmatch(param.strip()):
                spots.append(start + param.index("__restrict__"))
            start += len(param) + 1
    for at in spots:
        src = src[:at] + " " * len("__restrict__") + src[at + len("__restrict__"):]
    lines = src.split("\n")
    for k, line in enumerate(code.split("\n")):
        # `#include <cuda_fp16.h>` and `<cuda_bf16.h>`, on a line of their own (comments
        # aside): NVRTC reads CUDA's header, the reader the declarations in PRELUDE.
        if _INCLUDE.match(line) and k not in crossed:
            lines[k] = "".join(" " if a == b else a for a, b in zip(lines[k], line))
    return "\n".join(lines)


def parse(src: str) -> Unit:
    src = without_compiler_hints(src)
    screen(src)
    return _Reader(src).unit()


def _ctype(qual: str, who: str) -> str:
    """One of the value types, from clang's spelling of a C type."""
    q = " ".join(qual.split())
    # On several GPUs, a table of peer pointers (docs/multi-gpu.md): `const float* const* parts`
    m = re.fullmatch(r"const (\w+(?: \w+)*) \*const \*(?:const)?", q)
    if m and m[1] in FLOATS:
        return "const float**"
    m = re.fullmatch(r"(const )?(\w+(?: \w+)*) \*(?:const)?", q)
    if m and (m[2] in INTEGERS or m[2] in FLOATS):
        return ("const " if m[1] else "") + ("int" if m[2] in INTEGERS else "float") + "*"
    m = re.fullmatch(r"(?:const )?(\w+)\[(\d+)\]", q)
    if m and m[1] in FLOATS:
        return f"float[{int(m[2])}]"
    q = q.removeprefix("const ")
    if q in _SCALARS:
        return _SCALARS[q]
    raise Reject(f"{who}: unsupported type `{qual}`")


def element(qual: str) -> str:
    """The type of the elements a pointer parameter points to, as stored: "float", "half",
    "bfloat16", "double", "int", or an integer type of another width ("int8", "uint16", ...)."""
    q = " ".join(qual.split()).removeprefix("const ")
    name = q.split(" *", 1)[0].strip()
    return INTEGERS[name][0] if name in INTEGERS else FLOATS[name]


def top(element_type: str) -> int | None:
    """The largest number an integer element type holds (None for a floating type)."""
    return next((t for e, t in INTEGERS.values() if e == element_type), None)


class _Reader:
    def __init__(self, src: str):
        self.src = src
        self.who = "candidate"
        self.vars: dict[str, str] = {}       # clang declaration id -> our variable name
        self.used: set[str] = set()
        self.thread: dict[str, str] = {}     # declaration id -> threadIdx, blockIdx, ...
        self.builtin: dict[str, str] = {}    # declaration id -> built-in function
        self.user: dict[str, str] = {}       # declaration id -> user function
        self.vectors: dict[str, str] = {}    # declaration id of a float4 -> our name for it
        self.inputs: set[str] = set()        # the current kernel's `const float*` parameters, by our name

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
        self.who = "candidate"
        launches = tuple((m[1], m[2], m[3]) for m in _LAUNCH.finditer(self.src))
        shapes = {m[1]: tuple(m[2].split()) for m in _SHAPE.finditer(self.src)}
        sizes = {}
        for m in _SIZE.finditer(self.src):
            if m[1] in sizes or m[1] in functions or m[1] in THREAD or m[1] in BUILTINS:
                self.fail(f"the size {m[1]} is declared twice or takes a name that is in use")
            sizes[m[1]] = (m[2], int(m[3]))
        # A line that begins as one of ours and is none of them would be ignored, and the text
        # would then run with fewer launches or another layout than its author wrote.
        updates = {}
        for m in _UPDATE.finditer(self.src):
            if m[1] in updates or m[2] in updates.values():
                self.fail(f"`{m[0].strip()}`: {m[1]} or {m[2]} is already in an update line")
            updates[m[1]] = m[2]
        ranks, splits, rank_params, peers = self.several_gpus()
        known = {m.start() for pattern in (_LAUNCH, _SHAPE, _SIZE, _UPDATE, _RANKS, _SPLIT, _RANK, _PEER, _PEERS)
                 for m in pattern.finditer(self.src)}
        for m in _DIRECTIVE.finditer(self.src):
            if m.start() not in known:
                self.fail(f"`{m[0].strip()}` is not a launch, shape, size or update line (nor, on several GPUs, "
                          "a ranks, split, rank, peer or peers line)")
        return Unit(functions, launches, shapes, sizes, updates, ranks, splits, rank_params, peers)

    def several_gpus(self):
        """The lines of a text that runs on several GPUs (docs/multi-gpu.md), as written;
        kernels.py gives them their meaning."""
        lines = list(_RANKS.finditer(self.src))
        if len(lines) > 1:
            self.fail("one `// lemma: ranks` line")
        ranks = ()
        if lines:
            words = lines[0][1].split()
            ranks = tuple((words[k], int(words[k + 1])) for k in range(0, len(words), 2))
            if len({a for a, _ in ranks}) != len(ranks) or len(ranks) > 2 or any(n < 1 for _, n in ranks):
                self.fail(f"`{lines[0][0].strip()}`: one or two mesh axes, each named once, of at least one rank")
        axes = {a for a, _ in ranks}
        splits, rank_params, peers = {}, {}, {}
        for m in _SPLIT.finditer(self.src):
            if m[1] in splits or m[3] not in axes:
                self.fail(f"`{m[0].strip()}`: {m[1]} is split once, over an axis of the ranks line")
            splits[m[1]] = (int(m[2]), m[3])
        for m in _RANK.finditer(self.src):
            axis = m[2] or (ranks[0][0] if len(ranks) == 1 else None)
            if m[1] in rank_params or axis not in axes:
                self.fail(f"`{m[0].strip()}`: the parameter is named once, with a mesh axis of the ranks line "
                          "(which may be left out when there is one)")
            rank_params[m[1]] = axis
        for m in _PEER.finditer(self.src):
            coords = dict(w.split("=", 1) for w in m[3].split())
            if m[1] in peers or m[1] in rank_params or not set(coords) <= axes or len(coords) != len(m[3].split()):
                self.fail(f"`{m[0].strip()}`: a parameter named once, and each coordinate an axis of the ranks line, "
                          "given once")
            peers[m[1]] = (m[2], coords)
        for m in _PEERS.finditer(self.src):
            if m[1] in peers or m[1] in rank_params or m[3] not in axes:
                self.fail(f"`{m[0].strip()}`: a parameter named once, and a mesh axis of the ranks line")
            peers[m[1]] = (m[2], m[3])       # a table: entry v is the rank whose coordinate along the axis is v
        if not ranks and (splits or rank_params or peers):
            self.fail("split, rank and peer lines need a `// lemma: ranks` line")
        return ranks, splits, rank_params, peers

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
        if result == "narrow":
            self.fail("a function returns int, not an integer of another width")
        if kind == "global" and result != "void":
            self.fail("a kernel returns void")
        params, body = [], None
        self.inputs = set()
        for k in d.get("inner", []):
            if k.get("kind") == "ParmVarDecl":
                if "name" not in k:
                    self.fail("unnamed parameter")
                ctype = _ctype(k["type"]["qualType"], self.who)
                if ctype == "narrow":
                    self.fail(f"parameter {k['name']}: an integer of another width than int is read only "
                              "from a buffer")
                # a buffer's element type, as stored, for the launcher and across kernels
                held = (element(k["type"]["qualType"]),) if ctype.endswith("*") else ()
                params.append(Node("param", ctype, self.name(k), held))
                if kind == "global" and params[-1].type == "const float*" and held == ("float",):
                    self.inputs.add(params[-1].value)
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
            # The condition and the increment run once an iteration; they are read once, as
            # values. A call there that could store is refused, like one in an arm of `?:`.
            first = self.stmt(init)
            self.unsure += 1
            try:
                test, advance = self.value(cond), self.stmt(step)
            finally:
                self.unsure -= 1
            return Node("for", kids=(first, test, advance, self.stmt(body)))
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
        if " ".join(d["type"]["qualType"].split()).removeprefix("const ") == "float4" and not shared:
            return self.vector(d, inits)
        ctype = _ctype(d["type"]["qualType"], self.who)
        if shared and "[" not in ctype:
            self.fail("__shared__ declares a float array")
        if ctype in ("void", "bool", "narrow"):
            self.fail(f"unsupported type for {d['name']}")
        if len(inits) > 1 or (inits and d.get("init") != "c"):
            self.fail(f"unsupported initializer for {d['name']}")
        if inits and "[" in ctype:
            self.fail("an array has no initializer")
        init = tuple(self.value(k) for k in inits)
        return Node("decl", ctype, (self.name(d), shared), init)

    def vector(self, d: dict, inits: list) -> Node:
        """`float4 v = *(const float4*)(p + i);`, four floats read at once: v.x is p[i], v.y
        is p[i + 1], v.z p[i + 2] and v.w p[i + 3]. It is read as those four reads. p is a
        `const float*` parameter of the kernel, a buffer that no launch writes while it reads
        it, so the four floats are what they were when the kernel began. The address must be
        a multiple of 16 bytes, or the GPU stops the launch with an error: it is never read
        from anywhere else. A float4 is only read, by its parts."""
        why = "a float4 is declared as four floats read from a kernel's const float* parameter: `float4 v = *(const float4*)(p + i);`"
        if len(inits) != 1 or d.get("init") != "c":
            self.fail(why)
        e = inits[0]
        for kinds in (("ExprWithCleanups",), ("CallExpr", "CXXConstructExpr"), ("MaterializeTemporaryExpr",),
                      ("ImplicitCastExpr",)):
            # the copy that initializes it: clang spells it as a construction from the value read
            if e.get("kind") in kinds:
                inner = e.get("inner", [])
                if len(inner) != 1 or (e.get("kind") == "ImplicitCastExpr" and e.get("castKind") != "NoOp"):
                    self.fail(why)
                e = inner[0]
        while e.get("kind") == "ParenExpr" and len(e.get("inner", [])) == 1:
            e = e["inner"][0]
        if e.get("kind") != "UnaryOperator" or e.get("opcode") != "*" or len(e.get("inner", [])) != 1:
            self.fail(why)
        cast = e["inner"][0]
        while cast.get("kind") == "ParenExpr" and len(cast.get("inner", [])) == 1:
            cast = cast["inner"][0]
        if (cast.get("kind") not in ("CStyleCastExpr", "CXXReinterpretCastExpr") or len(cast.get("inner", [])) != 1
                or " ".join(cast["type"]["qualType"].split()) != "const float4 *"):
            self.fail(why)
        pointer = cast["inner"][0]
        if " ".join(pointer.get("type", {}).get("qualType", "").split()) != "const float *":
            self.fail(why)
        base, offset = self.address(self.value(pointer), why)
        stack = [offset]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "call":
                    # The offset is read once by C++ and once for each of the four floats here.
                    self.fail("a float4 is read at an address that calls no function")
                stack.extend(n.kids)
        name = self.name(d)
        self.vectors[d["id"]] = name
        decls = []
        for k, part in enumerate("xyzw"):
            at = Node("int", "int", k) if offset is None else Node("binary", offset.type, "+", (offset, Node("int", offset.type, k)))
            decls.append(Node("decl", "float", (f"{name}.{part}", False), (Node("index", "float", "const", (base, at)),)))
        return Node("block", value="declarations", kids=tuple(decls))

    def address(self, node: Node, why: str) -> tuple[Node, Node | None]:
        """A kernel's `const float*` parameter plus a whole number: the parameter and the number."""
        if node.op == "var" and node.value in self.inputs:
            return node, None
        if node.op == "binary" and node.value == "+":
            a, b = node.kids
            if b.type in ("int", "uint"):
                base, offset = self.address(a, why)
                return base, b if offset is None else Node("binary", b.type, "+", (offset, b))
        self.fail(why)

    def place(self, e: dict) -> Node:
        """Something assigned to: a variable or an element."""
        node = self.value(e, place=True)
        if node.op not in ("var", "index"):
            self.fail("assignment to something that is neither a variable nor an element")
        if node.op == "index" and node.value == "const":
            self.fail("assignment through a const pointer")
        return node

    # -- values --------------------------------------------------------------

    unsure = 0      # how many expressions around this one C++ may evaluate another number of times than once

    def maybe(self, e: dict) -> Node:
        """The value of an arm of `?:`, or of the right side of `&&` or `||`."""
        self.unsure += 1
        try:
            return self.value(e)
        finally:
            self.unsure -= 1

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
            if base.get("kind") == "DeclRefExpr" and ref.get("id") in self.vectors and e.get("name") in ("x", "y", "z", "w"):
                if place:
                    self.fail("a float4 is only read")
                return Node("var", "float", f"{self.vectors[ref['id']]}.{e['name']}")
            self.fail("the only members are threadIdx, blockIdx, blockDim and gridDim .x .y .z, and a float4's .x .y .z .w")
        if kind == "ArraySubscriptExpr":
            base, index = self.value(kids[0]), self.value(kids[1])
            if not base.type.endswith("*") or index.type not in ("int", "uint"):
                self.fail("a subscript is pointer[int]")
            if base.type == "const float**":
                # a table of peer pointers: its element is a pointer to another rank's memory
                return Node("index", "const float*", "const", (base, index))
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
            a = self.value(kids[0])
            b = self.maybe(kids[1]) if op in ("&&", "||") else self.value(kids[1])
            return Node("binary", ctype, op, (a, b))
        if kind == "ConditionalOperator":
            c, a, b = self.value(kids[0]), self.maybe(kids[1]), self.maybe(kids[2])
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
            def converted(a):
                while a.get("kind") == "ParenExpr" and len(a.get("inner", [])) == 1:
                    a = a["inner"][0]
                return a.get("kind") == "ImplicitCastExpr" and a.get("castKind") == "FloatingCast"
            if who == "user" and (any(v.op == "convert" for v in values) or any(converted(a) for a in args)):
                # NVRTC knows functions clang was not shown. An argument of exactly the
                # parameter's type cannot be a better match for one of those.
                self.fail(f"call of {name}: pass each argument with its parameter's own type (no conversion "
                          "between int and float or between floating types)")
            if who == "user" and self.unsure and any(v.type.endswith("*") and not v.type.startswith("const ")
                                                     for v in values):
                # The equations take both arms of `c ? a : b`, both sides of `&&` and `||`, and
                # the condition and increment of a loop, as values read once. C++ runs one arm
                # only, and a loop's header once an iteration: a store made there happens
                # another number of times than the one the equations assume.
                self.fail(f"call of {name} where C++ may not evaluate it exactly once: it is passed memory it can write")
            if who == "builtin" and name in CONVERSIONS:
                return values[0]                # the same real, in another floating type
            if who == "builtin" and name in HALF_MATH:
                op = HALF_MATH[name]
                if op == "neg":
                    return Node("unary", "float", "-", values)
                if op in ("+", "-", "*", "/"):
                    return Node("binary", "float", op, values)
                name = op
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
        if kind == "FloatingCast" and a.type == "float" and to == "float":
            return a                    # from one floating type to another: the same real
        if kind == "IntegralToBoolean" and a.type in ("int", "uint"):
            return Node("binary", "bool", "!=", (a, Node("int", a.type, 0)))
        self.fail(f"unsupported conversion {kind} from {a.type} to {to}")
