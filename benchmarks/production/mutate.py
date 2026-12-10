"""Mutation testing of a proved port: does `lemma verify` refuse the kernel with one token changed?

A proof that still goes through after the kernel's arithmetic, a bound, an index or a barrier
has been changed is a false positive, the one thing Lemma must never have. This tool makes
one-token mutants of a port's `kernel.cu`, keeps those NVIDIA's compiler accepts, and runs
`lemma verify` on each one as `run.py` runs it on the port: the same spec, the same
`--kernel`, a timeout. It is development tooling and not part of the verifier.

    python benchmarks/production/mutate.py vllm-rmsnorm                # every mutant
    python benchmarks/production/mutate.py vllm-rmsnorm --limit 40     # 40 of them, evenly spaced
    python benchmarks/production/mutate.py vllm-rmsnorm --only-curated # only mutants.json
    python benchmarks/production/mutate.py vllm-rmsnorm --list         # print them, run nothing
    python benchmarks/production/mutate.py path/to/dir --json out.json --keep mutants/ -j 4

The argument is a directory of benchmarks/production, or a path to any directory laid out
like one (spec.py, kernel.cu, and a meta.json with the "kernel" to pass to `--kernel`).

Each mutant ends as one of:

    killed      `lemma verify` did not prove it: refused (exit 1, with the stage that stopped
                it), undecided (exit 2) or timeout
    SURVIVED    `lemma verify` proved it, although NVRTC compiles it to another program
    equivalent  NVRTC compiles it to the very PTX of the unmutated kernel, so it is the same
                program on the GPU. It is not run and not counted.
    invalid     NVRTC rejects it: a text that does not compile proves nothing. Not counted.
    declared    proved, and mutants.json declares it equivalent (below). Not counted.

The exit code is 0 when every mutant that ran was killed, 1 when one SURVIVED, and 2 when the
tool cannot say anything: NVRTC is missing or rejects kernel.cu, or the unmutated kernel is
not proved (a kill rate then means nothing).

A SURVIVED mutant is a false positive of the verifier, unless the change happens to leave
what the kernel computes alone (`s * 0.5f` for `0.5f * s`). Read each one. One that is
equivalent goes in mutants.json with "equivalent": true and the reason; it is then reported
as `declared` and no longer fails the run.

The mutants. They are made inside function bodies only, from a C++ token stream: never in a
comment, a `// lemma:` line, a preprocessor line or a string, and never in a `__global__`
function no `// lemma: launch` line launches. There is no randomness: the same file gives
the same mutants with the same ids, in the order of the text.

    aor         + <-> -, * <-> /, / -> %, % -> /, and += -= *= /= likewise
    ror         < <= > >= to the neighbouring bound and to the opposite test, == <-> !=
    logic       && <-> ||
    bit         << <-> >>, & <-> |
    int         an integer literal plus one and minus one (an array is not grown: same program)
    float       a float literal plus one, and halved
    args        two adjacent arguments of a call swapped (not of fmaxf, fminf, max, min)
    index       two adjacent subscripts swapped (a[i][j]), and the leading operands of two
                adjacent terms of an index swapped (x[r * 4 + t] to x[t * 4 + r])
    minmax      fmaxf <-> fminf, max <-> min, __hmax <-> __hmin
    shuffle     __shfl_up_sync <-> __shfl_down_sync, __shfl_xor_sync -> __shfl_down_sync, and
                the offset of a shuffle replaced by 0 and by itself plus one
    thread      threadIdx <-> blockIdx, blockDim <-> gridDim
    lane        .x <-> .y and .z <-> .w
    del-sync    a `__syncthreads();`, `__syncwarp();` or `.sync();` statement removed
    del-store   an assignment through a subscript, a `*p` or a `->` removed
    del-assign  an assignment to a variable or a field removed
    del-call    a call made for its effect removed

`--ops aor,ror` picks some of them. a * b is never turned into b * a.

Curated mutants. `<dir>/mutants.json` is an optional list of

    {"id": "block-of-8", "find": "block 4", "replace": "block 8", "why": "twice the threads"}

`find` must occur exactly once in kernel.cu, anywhere in it (a `// lemma:` line too), and is
replaced by `replace`. Curated mutants always run, whatever `--limit` says, and are never
set aside as equivalent by their PTX: a launch line changes what runs without changing it.
`"equivalent": true` declares that the change leaves the computation alone (see above).

How a mutant is run. As run.py does: `python -m lemma verify spec.py MUTANT --kernel NAME`
in the kernel's directory, with the same environment. The one difference is the cache: every
run gets a private copy of the directory's `.lemma` (so a PROOF.bend written there is
replayed exactly as run.py would replay it) and writes nothing back, which leaves the port's
directory as it was and lets `-j` run several mutants at once.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import nvrtc_check  # noqa: E402  (a sibling file, not part of the lemma package)

OPS = ("aor", "ror", "logic", "bit", "int", "float", "args", "index", "minmax", "shuffle", "thread", "lane",
       "del-sync", "del-store", "del-assign", "del-call")


class Unusable(Exception):
    """The tool cannot give a kill rate for this directory (exit code 2)."""


# ---------------------------------------------------------------------------------------
# Tokens


@dataclass(frozen=True)
class Tok:
    kind: str       # "id", "int", "float", "num" (any other number), "str", "chr", "punct"
    text: str
    start: int      # offsets into the source: text == src[start:end]
    end: int


PUNCTUATORS = ("<<=", ">>=", "...", "->*", "::", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||",
               "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", ".*", "##")
_INT = re.compile(r"(0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*)([uU]?(?:ll|LL|[lL])?|(?:ll|LL|[lL])[uU])")
_FLOAT = re.compile(r"((?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)([fFlL]?)")
_HEXFLOAT = re.compile(r"(0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)[pP][+-]?[0-9]+)([fFlL]?)")


def _spliced(src: str, i: int) -> bool:
    """Whether the backslash at i is followed by the end of its line (the two are then no text at all)."""
    return src.startswith("\n", i + 1) or src.startswith("\r\n", i + 1)


def _end_of_line(src: str, i: int) -> int:
    """The newline that ends the logical line of position i: the first one no backslash splices away."""
    while True:
        j = src.find("\n", i)
        if j < 0:
            return len(src)
        k = j - 2 if src[j - 1:j] == "\r" else j - 1
        if k < i or src[k] != "\\":
            return j
        i = j + 1


def _end_of_directive(src: str, i: int) -> int:
    """The end of the preprocessor line that starts at i. A /* comment on it may cross lines."""
    n = len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            return i
        if c == "\\" and _spliced(src, i):
            i = src.index("\n", i) + 1
        elif src.startswith("//", i):
            return _end_of_line(src, i)
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c == '"':
            i = _quoted(src, i)
        else:
            i += 1
    return n


def _quoted(src: str, i: int) -> int:
    """The end of the string or character literal whose opening quote is at i."""
    quote, j, n = src[i], i + 1, len(src)
    while j < n:
        c = src[j]
        if c == "\\":
            j += 2
        elif c == quote:
            return j + 1
        elif c == "\n":
            return j                    # not closed on its line: no literal a compiler takes
        else:
            j += 1
    return n


def _raw_string(src: str, i: int) -> int:
    """The end of R"delim( ... )delim", whose opening quote is at i."""
    paren = src.find("(", i)
    if paren < 0:
        return len(src)
    close = src.find(")" + src[i + 1:paren] + '"', paren)
    return len(src) if close < 0 else close + (paren - i) + 1


def _number_kind(text: str) -> str:
    plain = text.replace("'", "")
    if _INT.fullmatch(plain):
        return "int"
    if _FLOAT.fullmatch(plain) or _HEXFLOAT.fullmatch(plain):
        return "float"
    return "num"


def _token_end(src: str, i: int) -> tuple[int, str]:
    c, n = src[i], len(src)
    if c.isalpha() or c in "_$":
        j = i + 1
        while j < n and (src[j].isalnum() or src[j] in "_$"):
            j += 1
        word = src[i:j]
        if j < n and src[j] == '"' and word in ("R", "u8R", "uR", "UR", "LR"):
            return _raw_string(src, j), "str"
        if j < n and src[j] in "\"'" and word in ("u8", "u", "U", "L"):
            return _quoted(src, j), "str" if src[j] == '"' else "chr"
        return j, "id"
    if c.isdigit() or (c == "." and src[i + 1:i + 2].isdigit()):
        j = i + 1                       # a preprocessing number: 1e-5f, 0x1p+3, 1'000
        while j < n:
            ch = src[j]
            if ch.isalnum() or ch in "_." or (ch in "+-" and src[j - 1] in "eEpP") \
                    or (ch == "'" and src[j + 1:j + 2].isalnum()):
                j += 1
            else:
                break
        return j, _number_kind(src[i:j])
    if c == '"':
        return _quoted(src, i), "str"
    if c == "'":
        return _quoted(src, i), "chr"
    for p in PUNCTUATORS:
        if src.startswith(p, i):
            return i + len(p), "punct"
    return i + 1, "punct"


def tokenize(src: str) -> list[Tok]:
    """The tokens of a C++ text. Comments and preprocessor lines are not tokens, so nothing
    that works on tokens can change them."""
    toks: list[Tok] = []
    i, n = 0, len(src)
    fresh = True                        # only blanks and comments on this line so far
    while i < n:
        c = src[i]
        if c == "\n":
            fresh, i = True, i + 1
        elif c in " \t\r\f\v":
            i += 1
        elif c == "\\" and _spliced(src, i):
            i = src.index("\n", i) + 1
        elif src.startswith("//", i):
            i = _end_of_line(src, i)
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c == "#" and fresh:
            i = _end_of_directive(src, i)
        else:
            fresh = False
            j, kind = _token_end(src, i)
            toks.append(Tok(kind, src[i:j], i, j))
            i = j
    return toks


def _pairs(toks: list[Tok]) -> dict[int, int]:
    """Every bracket's partner, both ways, by token index. Brackets that do not nest are left out."""
    pair: dict[int, int] = {}
    stack: list[int] = []
    opener = {")": "(", "]": "[", "}": "{"}
    for i, t in enumerate(toks):
        if t.kind != "punct":
            continue
        if t.text in ("(", "[", "{"):
            stack.append(i)
        elif t.text in opener and stack and toks[stack[-1]].text == opener[t.text]:
            j = stack.pop()
            pair[j], pair[i] = i, j
    return pair


# ---------------------------------------------------------------------------------------
# Function bodies

_ATTRIBUTES = ("alignas", "__attribute__", "__declspec", "__align__", "__launch_bounds__", "decltype", "noexcept",
               "throw")
_CLASS_KEYS = ("struct", "class", "union", "enum")
_LAUNCH = re.compile(r"//[ \t]*lemma:[ \t]*launch[ \t]+(\w+)")


@dataclass(frozen=True)
class Body:
    open: int               # token index of the `{`
    close: int              # and of its `}`
    names: tuple[str, ...]  # the function's name, then any other name its declaration gives parentheses to
    kernel: bool            # declared __global__


def _without_template_clauses(header: list[Tok]) -> list[Tok]:
    i = 0
    while i + 1 < len(header) and header[i].text == "template" and header[i + 1].text == "<":
        depth, j = 0, i + 1
        while j < len(header):
            depth += {"<": 1, ">": -1, ">>": -2}.get(header[j].text, 0)
            j += 1
            if depth <= 0:
                break
        i = j
    return header[i:]


def _declaration(header: list[Tok]) -> tuple[str, tuple[str, ...]]:
    """What the `{` after these tokens opens: "function" (with the names that stand before
    its parentheses, its own first), "scope" for a namespace, a class or a linkage block,
    whose members are declarations, or "other" for an initializer."""
    h = _without_template_clauses(header)
    depth, top, names, prev = 0, [], [], None
    for t in h:
        if t.text in ("(", "["):
            if depth == 0 and t.text == "(" and prev is not None and prev.text not in _ATTRIBUTES:
                names.append(prev.text if prev.kind == "id" else "")
            depth += 1
        elif t.text in (")", "]"):
            depth -= 1
        elif depth == 0:
            top.append((t, prev))
        prev = t
    words = [t.text for t, _ in top]
    if "namespace" in words or (h and h[0].text == "extern" and h[-1].kind == "str"):
        return "scope", ()
    if any(t.text == "=" and (p is None or p.text != "operator") for t, p in top):
        return "other", ()
    if any(w in _CLASS_KEYS for w in words):
        # `struct alignas(16) V {` defines a type; `struct V make() {` a function
        if names and h[-1].text in (")", "const", "noexcept", "override", "final"):
            return "function", tuple(names)
        return "scope", ()
    return ("function", tuple(names)) if names else ("other", ())


def _bodies(toks: list[Tok], pair: dict[int, int]) -> list[Body]:
    """The outermost function bodies of the text."""
    out: list[Body] = []
    i = head = 0                        # head: where the declaration that a `{` here would open begins
    while i < len(toks):
        t = toks[i].text
        if t == "{":
            if i not in pair:
                break                   # braces that do not nest: nothing after them is trusted
            kind, names = _declaration(toks[head:i])
            if kind == "function":
                out.append(Body(i, pair[i], names, any(x.text == "__global__" for x in toks[head:i])))
            if kind == "scope":
                i += 1
                head = i
            else:
                i = pair[i] + 1
                head = i if kind == "function" else head
            continue
        if t in (";", "}") or (t == ":" and i and toks[i - 1].text in ("public", "private", "protected")):
            head = i + 1
        i += 1
    return out


# ---------------------------------------------------------------------------------------
# Mutants

_OPEN = ("(", "[", "{")
# Words after which an operator is unary and a `(` is no call.
_KEYWORDS = frozenset("""return if else for while do switch case default break continue goto sizeof alignof alignas
    decltype typedef using new delete throw try catch static_assert template typename struct class union enum
    namespace const volatile static extern inline constexpr co_return co_yield __attribute__ __declspec
    noexcept operator""".split())
_TYPE_WORDS = frozenset("""void bool char short int long float double signed unsigned const volatile auto half
    __half __nv_bfloat16 nv_bfloat16 size_t float2 float3 float4 int2 int3 int4 uint uint2 uint3 uint4 int8_t uint8_t
    int16_t uint16_t int32_t uint32_t int64_t uint64_t static register constexpr typename struct""".split())
_CASTS = ("static_cast", "reinterpret_cast", "const_cast", "dynamic_cast")
_ARITH = {"+": ("-",), "-": ("+",), "*": ("/",), "/": ("*", "%"), "%": ("/",),
          "+=": ("-=",), "-=": ("+=",), "*=": ("/=",), "/=": ("*=",)}
_REL = {"<": ("<=", ">="), "<=": ("<", ">"), ">": (">=", "<="), ">=": (">", "<"), "==": ("!=",), "!=": ("==",)}
_LOGIC = {"&&": "||", "||": "&&"}
_BIT = {"<<": ">>", ">>": "<<", "&": "|", "|": "&"}
_ASSIGN = ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=")
_THREAD = {"threadIdx": "blockIdx", "blockIdx": "threadIdx", "blockDim": "gridDim", "gridDim": "blockDim"}
_LANE = {"x": "y", "y": "x", "z": "w", "w": "z"}
_MINMAX = {"fmaxf": "fminf", "fminf": "fmaxf", "fmax": "fmin", "fmin": "fmax", "max": "min", "min": "max",
           "__hmax": "__hmin", "__hmin": "__hmax"}
# f(a, b) == f(b, a): the swap would be the same program
_COMMUTATIVE = frozenset(_MINMAX) | {"__hadd", "__hmul"}
_SHUFFLE_KIND = {"__shfl_up_sync": "__shfl_down_sync", "__shfl_down_sync": "__shfl_up_sync",
                 "__shfl_xor_sync": "__shfl_down_sync", "__shfl_up": "__shfl_down", "__shfl_down": "__shfl_up",
                 "__shfl_xor": "__shfl_down"}
_SHUFFLES = frozenset(_SHUFFLE_KIND) | {"__shfl_sync", "__shfl"}
_SYNCS = ("__syncthreads", "__syncwarp", "sync")


@dataclass
class Mutant:
    id: str
    op: str
    line: int
    col: int
    what: str                           # the change, in words
    before: str                         # the lines it touches, as they were
    after: str                          # and as they are in the mutant
    text: str                           # the whole mutated file
    why: str = ""                       # of a curated mutant
    curated: bool = False
    declared_equivalent: bool = False   # mutants.json says it computes the same thing


def _ends_operand(t: Tok) -> bool:
    """Whether a value can end at this token, so that a `+ - * & <<` after it is binary and a `[` a subscript."""
    if t.kind == "id":
        return t.text not in _KEYWORDS
    return t.kind != "punct" or t.text in (")", "]")


def _int_literal(text: str):
    """(value, how to write another value in the same base with the same suffix) of an integer literal."""
    digits, suffix = _INT.fullmatch(text.replace("'", "")).groups()
    if digits[:2] in ("0x", "0X"):
        body = digits[2:]
        form = "X" if body != body.lower() else "x"
        return int(body, 16), lambda v: f"{digits[:2]}{v:0{len(body)}{form}}{suffix}"
    if digits[:2] in ("0b", "0B"):
        return int(digits[2:], 2), lambda v: f"{digits[:2]}{v:0{len(digits) - 2}b}{suffix}"
    if len(digits) > 1 and digits[0] == "0":
        return int(digits, 8), lambda v: f"0{v:0{len(digits) - 1}o}{suffix}"
    return int(digits), lambda v: f"{v}{suffix}"


def _float_literal(text: str) -> tuple[float, str]:
    """(value, suffix) of a floating literal."""
    plain = text.replace("'", "")
    m = _FLOAT.fullmatch(plain)
    if m:
        return float(m.group(1)), m.group(2)
    m = _HEXFLOAT.fullmatch(plain)
    return float.fromhex(m.group(1)), m.group(2)


def _same_float(a: float, b: float, suffix: str) -> bool:
    if suffix not in ("f", "F"):
        return a == b
    try:
        return struct.pack("<f", a) == struct.pack("<f", b)
    except OverflowError:
        return True                     # past the largest float: not a literal to write


class Mutator:
    """The mutants of one CUDA text."""

    def __init__(self, src: str):
        self.src = src
        self.toks = toks = tokenize(src)
        self.starts = [t.start for t in toks]
        self.pair = _pairs(toks)
        self.line_starts = [0] + [m.end() for m in re.finditer("\n", src)]
        launched = set(_LAUNCH.findall(src))
        self.bodies = _bodies(toks, self.pair)
        # a kernel no launch line launches does not run: a change to it changes nothing
        idle = [b for b in self.bodies if b.kernel and launched and not launched.intersection(b.names)]
        self.unlaunched = [b.names[0] for b in idle]
        self.inside = [False] * len(toks)       # in a function body that runs
        self.nesting = [0] * len(toks)          # how many ( and [ are open around a token
        self.block = [0] * len(toks)            # the `{` of the innermost block a token stands in
        for b in self.bodies:
            if b not in idle:
                for i in range(b.open + 1, b.close):
                    self.inside[i] = True
        depth, braces = 0, []
        for i, t in enumerate(toks):
            closes = i in self.pair and t.text in (")", "]", "}")
            if closes and t.text == "}":
                braces.pop()
            elif closes:
                depth -= 1
            self.nesting[i], self.block[i] = depth, braces[-1] if braces else 0
            if i in self.pair and t.text == "{":
                braces.append(i)
            elif i in self.pair and t.text in ("(", "["):
                depth += 1
        self.angle = self._template_angles()

    # -- reading the tokens

    def where(self, offset: int) -> tuple[int, int]:
        line = bisect.bisect_right(self.line_starts, offset)
        return line, offset - self.line_starts[line - 1] + 1

    def _body(self, *kinds: str):
        for i, t in enumerate(self.toks):
            if self.inside[i] and t.kind in kinds:
                yield i, t

    def _span(self, a: int, b: int) -> str:
        return self.src[self.toks[a].start:self.toks[b].end]

    def _template_angles(self) -> dict[int, int]:
        """The `<` and `>` that hold template arguments (static_cast<float>, BlockReduce<float, 64>),
        the outer ones mapped to their partners. They are no comparisons."""
        toks, out = self.toks, {}
        for i, t in enumerate(toks):
            if t.text != "<" or i == 0 or i in out or toks[i - 1].kind != "id":
                continue
            depth, j, inner = 0, i, []
            while j < len(toks):
                x = toks[j]
                if x.text == "<":
                    depth += 1
                    inner.append(j)
                elif x.text in (">", ">>"):
                    depth -= len(x.text)
                    inner.append(j)
                elif not (x.kind in ("id", "int") or x.text in ("::", "*", "&", ",", "...")):
                    break               # not what template arguments are made of: a comparison
                if depth <= 0:
                    break
                j += 1
            if j >= len(toks) or depth > 0:
                continue
            after = toks[j + 1] if j + 1 < len(toks) else None
            named = toks[i - 1].text in _CASTS or toks[i - 1].text == "template"
            if named or after is None or after.kind == "id" or after.text in ("(", "::", "{", ">", ">>", ",", ")", ";",
                                                                               "&", "*"):
                out.update({k: k for k in inner})
                out[i], out[j] = j, i
        return out

    def _declarator(self, i: int) -> bool:
        """Whether the * or & at token i belongs to a type (`float* p`, `T* q = ...`), not to a product."""
        toks = self.toks
        prev, nxt = toks[i - 1], toks[i + 1] if i + 1 < len(toks) else None
        if prev.text in _TYPE_WORDS or prev.text in ("*", "&", "::") or (prev.text == ">" and i - 1 in self.angle):
            return True
        if nxt is None or nxt.text in (")", ">", ",", ";", "=", "*", "&", "]", "const", "volatile", "__restrict__",
                                       "__restrict", "restrict"):
            return True
        if prev.kind == "id" and nxt.kind == "id" and i >= 2 and i + 2 < len(toks):
            # `T* p = ...;` where a statement starts: a product there would be thrown away
            return (toks[i - 2].text in (";", "{", "}", "(", "const", "static", "volatile", "constexpr")
                    and toks[i + 2].text in ("=", ";", "["))
        return False

    def _binary(self, i: int) -> bool:
        t = self.toks[i]
        if t.text in _ASSIGN:
            return True
        if not _ends_operand(self.toks[i - 1]):
            return False
        return not (t.text in ("*", "&") and self._declarator(i))

    def _args(self, lo: int) -> list[tuple[int, int]]:
        """The arguments between the bracket at token lo and its partner, each as (first token, last token)."""
        hi = self.pair.get(lo)
        if hi is None:
            return []
        out, start, i = [], lo + 1, lo + 1
        while i < hi:
            if self.toks[i].text in _OPEN and i in self.pair:
                i = self.pair[i]
            elif self.toks[i].text == ",":
                out.append((start, i - 1))
                start = i + 1
            i += 1
        out.append((start, hi - 1))
        return out if all(a <= b for a, b in out) else []

    def _unit(self, a: int, b: int) -> int | None:
        """Where the operand that starts at token a ends, no later than b: a literal, or a name or
        a parenthesis with its member accesses, subscripts, template arguments and calls."""
        toks, t = self.toks, self.toks[a]
        if t.kind in ("int", "float"):
            return a
        if t.text == "(" and a in self.pair:
            i = self.pair[a]
        elif t.kind == "id" and t.text not in _KEYWORDS:
            i = a
        else:
            return None
        while i + 1 <= b:
            x = toks[i + 1]
            if x.text in (".", "->", "::") and i + 2 <= b and toks[i + 2].kind == "id":
                i += 2
            elif x.text in ("(", "[") and i + 1 in self.pair and self.pair[i + 1] <= b:
                i = self.pair[i + 1]
            elif x.text == "<" and i + 1 < self.angle.get(i + 1, 0) <= b:
                i = self.angle[i + 1]
            else:
                break
        return i

    # -- one change: (op, anchor token, tag for the id, the change in words, edits)

    def _replace(self, op: str, i: int, new: str):
        t = self.toks[i]
        return op, i, new, f"`{t.text}` -> `{new}`", [(t.start, t.end, new)]

    def _exchange(self, op: str, first: tuple[int, int], second: tuple[int, int], tag: str):
        a, b = self._span(*first), self._span(*second)
        if [t.text for t in tokenize(a)] != [t.text for t in tokenize(b)]:
            yield (op, first[0], tag, f"`{a}` <-> `{b}`",
                   [(self.toks[first[0]].start, self.toks[first[1]].end, b),
                    (self.toks[second[0]].start, self.toks[second[1]].end, a)])

    def _mutated(self, edits: list[tuple[int, int, str]]) -> str | None:
        """The text with the edits made, or None if they do not give the tokens meant: two
        tokens would run together, or a comment would open. Read from the token before the
        first edit to the token after the last, which is enough to see either."""
        toks = self.toks
        lo = max(bisect.bisect_left(self.starts, edits[0][0]) - 1, 0)
        hi = min(bisect.bisect_left(self.starts, edits[-1][1]), len(toks) - 1)
        expected, at = [], lo
        for start, end, new in edits:
            while toks[at].start < start:
                expected.append(toks[at].text)
                at += 1
            expected += [t.text for t in tokenize(new)]
            while at < len(toks) and toks[at].start < end:
                at += 1
        expected += [t.text for t in toks[at:hi + 1]]
        stop = max(toks[hi].end, edits[-1][1])
        for pad in ("", " "):
            out, pos = [], toks[lo].start
            for start, end, new in edits:
                out += [self.src[pos:start], pad + new + pad if new.strip() else new]
                pos = end
            window = "".join(out) + self.src[pos:stop]
            if [t.text for t in tokenize(window)] == expected:
                return self.src[:toks[lo].start] + window + self.src[stop:]
        return None

    # -- the operators

    def _aor(self):
        for i, t in self._body("punct"):
            if t.text in _ARITH and self._binary(i):
                for new in _ARITH[t.text]:
                    yield self._replace("aor", i, new)

    def _ror(self):
        for i, t in self._body("punct"):
            if t.text in _REL and i not in self.angle:
                for new in _REL[t.text]:
                    yield self._replace("ror", i, new)

    def _logic(self):
        for i, t in self._body("punct"):
            if t.text in _LOGIC:
                yield self._replace("logic", i, _LOGIC[t.text])

    def _bit(self):
        for i, t in self._body("punct"):
            if t.text in _BIT and i not in self.angle and self._binary(i):
                yield self._replace("bit", i, _BIT[t.text])

    def _array_size(self, i: int) -> bool:
        """Whether the literal at token i is a size in the declaration of an array: `float a[4][8]`."""
        toks = self.toks
        if toks[i - 1].text != "[" or self.pair.get(i - 1) != i + 1:
            return False
        j = i - 1
        while toks[j - 1].text == "]" and j - 1 in self.pair:
            j = self.pair[j - 1]
        # a name after a type: in an expression two names never stand side by side
        return j >= 2 and toks[j - 1].kind == "id" and toks[j - 2].kind == "id" and toks[j - 2].text not in _KEYWORDS

    def _int(self):
        for i, t in self._body("int"):
            value, write = _int_literal(t.text)
            # `float a[4]` to `float a[5]` is the same program: only the smaller array is a mutant
            if not self._array_size(i):
                yield self._replace("int", i, write(value + 1))
            if value > 0:
                yield self._replace("int", i, write(value - 1))

    def _float(self):
        for i, t in self._body("float"):
            value, suffix = _float_literal(t.text)
            for other in (value + 1.0, value * 0.5):
                if not _same_float(other, value, suffix):
                    yield self._replace("float", i, repr(other) + suffix)

    def _calls(self):
        """(token of the `(`, name called) of every call in a body."""
        toks = self.toks
        for i, t in self._body("punct"):
            if t.text != "(" or i not in self.pair:
                continue
            callee = toks[i - 1]
            if callee.kind == "id" and callee.text not in _KEYWORDS:
                yield i, callee.text
            elif callee.text == ">" and self.angle.get(i - 1, i) < i - 1:
                yield i, toks[self.angle[i - 1] - 1].text      # min<int>(a, b)

    def _swapped_arguments(self):
        for i, name in self._calls():
            args = self._args(i)
            if name in _COMMUTATIVE and len(args) == 2:
                continue
            for k in range(len(args) - 1):
                yield from self._exchange("args", args[k], args[k + 1], f"{k}<->{k + 1}")

    def _index(self):
        toks = self.toks
        for i, t in self._body("punct"):
            if t.text != "[" or i not in self.pair or not _ends_operand(toks[i - 1]):
                continue
            close = self.pair[i]
            nxt = close + 1
            if nxt in self.pair and toks[nxt].text == "[" and close > i + 1 and self.pair[nxt] > nxt + 1:
                yield from self._exchange("index", (i + 1, close - 1), (nxt + 1, self.pair[nxt] - 1), "dims")
            yield from self._terms(i + 1, close - 1)
            for k in range(i + 1, close):
                if toks[k].text == "(" and k in self.pair:
                    yield from self._terms(k + 1, self.pair[k] - 1)

    def _terms(self, lo: int, hi: int):
        """Swap the leading operands of adjacent terms of the sum in tokens lo..hi."""
        toks, cuts, i = self.toks, [], lo
        while i <= hi:
            x = toks[i]
            if x.text in _OPEN and i in self.pair:
                i = self.pair[i] + 1
                continue
            if x.kind == "punct" and x.text not in ("+", "-", "*", "/", "%", ".", "->", "::"):
                return                  # a comparison, a comma, a shift: not a sum of terms
            if x.text in ("+", "-") and i > lo and _ends_operand(toks[i - 1]):
                cuts.append(i)
            i += 1
        terms = list(zip([lo] + [c + 1 for c in cuts], [c - 1 for c in cuts] + [hi]))
        signs = ["+"] + [toks[c].text for c in cuts]
        for k in range(len(terms) - 1):
            (a1, b1), (a2, b2) = terms[k], terms[k + 1]
            if a1 > b1 or a2 > b2:
                continue
            u1, u2 = self._unit(a1, b1), self._unit(a2, b2)
            if u1 is None or u2 is None or (u1 == b1 and u2 == b2 and signs[k] == signs[k + 1]):
                continue                # i + j to j + i is the same index
            yield from self._exchange("index", (a1, u1), (a2, u2), f"terms{k}")

    def _minmax(self):
        for i, name in self._calls():
            if name in _MINMAX and self.toks[i - 1].text == name:
                yield self._replace("minmax", i - 1, _MINMAX[name])

    def _shuffle(self):
        for i, name in self._calls():
            if name not in _SHUFFLES or self.toks[i - 1].text != name:
                continue
            if name in _SHUFFLE_KIND:
                yield self._replace("shuffle", i - 1, _SHUFFLE_KIND[name])
            args = self._args(i)
            k = 2 if name.endswith("_sync") else 1          # (mask, value, offset) or (value, offset)
            if len(args) <= k:
                continue
            a, b = args[k]
            offset = self._span(a, b)
            edit = (self.toks[a].start, self.toks[b].end)
            if offset != "0":
                yield "shuffle", a, "offset=0", f"offset `{offset}` -> `0`", [(*edit, "0")]
            if not (a == b and self.toks[a].kind == "int"):  # a literal plus one is an `int` mutant
                yield "shuffle", a, "offset+1", f"offset `{offset}` -> `({offset}) + 1`", [(*edit, f"({offset}) + 1")]

    def _thread(self):
        for i, t in self._body("id"):
            if t.text in _THREAD and self.toks[i - 1].text not in (".", "->"):
                yield self._replace("thread", i, _THREAD[t.text])

    def _lane(self):
        for i, t in self._body("id"):
            if t.text in _LANE and self.toks[i - 1].text in (".", "->") and _ends_operand(self.toks[i - 2]):
                yield self._replace("lane", i, _LANE[t.text])

    def _statements(self):
        """(first token, token of the `;`) of every simple statement of a body."""
        toks = self.toks
        for i in range(1, len(toks)):
            if not self.inside[i] or self.nesting[i] != self.nesting[self.block[i]]:
                continue                # between the parentheses of a `for`, say
            prev = toks[i - 1]
            control = prev.text == ")" and i - 1 in self.pair and toks[self.pair[i - 1] - 1].text in (
                "if", "for", "while", "switch")
            if not (prev.text in (";", "{", "}", "else", "do") or control):
                continue
            j = i
            while j < len(toks) and self.inside[j] and toks[j].text not in (";", "{", "}"):
                j = self.pair[j] + 1 if toks[j].text in ("(", "[") and j in self.pair else j + 1
            if i < j < len(toks) and self.inside[j] and toks[j].text == ";":
                yield i, j

    def _deletions(self):
        toks = self.toks
        for s, e in self._statements():
            first = s
            while toks[first].text == "*" and first < e - 1:
                first += 1
            end = self._unit(first, e - 1)
            if end is None:
                continue
            if end == e - 1:
                if toks[end].text != ")" or first != s:
                    continue            # `x;` computes nothing
                op = "del-sync" if toks[self.pair[end] - 1].text in _SYNCS else "del-call"
            elif toks[end + 1].text in _ASSIGN:
                through = first != s or any(t.text in ("[", "->") for t in toks[s:end + 1])
                op = "del-store" if through else "del-assign"
            else:
                continue                # a declaration, or a statement this does not read
            text = self._span(s, e)
            lines = "\n" * text.count("\n")     # the lines below keep their numbers
            yield op, s, "", f"delete `{' '.join(text.split())}`", [(toks[s].start, toks[e].end, ";" + lines)]

    def mutants(self, ops: tuple[str, ...] = OPS) -> list[Mutant]:
        """Every mutant of the classes asked for, in the order of the text, each text once."""
        makers = {"aor": self._aor, "ror": self._ror, "logic": self._logic, "bit": self._bit, "int": self._int,
                  "float": self._float, "args": self._swapped_arguments, "index": self._index,
                  "minmax": self._minmax, "shuffle": self._shuffle, "thread": self._thread, "lane": self._lane}
        changes = [c for op in OPS if op in ops and op in makers for c in makers[op]()]
        if any(op.startswith("del-") for op in ops):
            changes += [c for c in self._deletions() if c[0] in ops]
        found = []
        for op, i, tag, what, edits in changes:
            text = self._mutated(sorted(edits))
            if text is not None and text != self.src:
                found.append((self.toks[i].start, OPS.index(op), tag, op, what, edits, text))
        found.sort(key=lambda f: f[:3])
        out, texts, ids = [], set(), set()
        for start, _, tag, op, what, edits, text in found:
            if text in texts:
                continue
            texts.add(text)
            line, col = self.where(start)
            ident = base = f"{op}:{line}:{col}" + (f":{tag}" if tag else "")
            n = 1
            while ident in ids:
                n += 1
                ident = f"{base}#{n}"
            ids.add(ident)
            first, last = self.where(min(e[0] for e in edits))[0], self.where(max(e[1] for e in edits) - 1)[0]
            out.append(Mutant(ident, op, line, col, what, _lines(self.src, first, last), _lines(text, first, last),
                              text))
        return out


def _lines(text: str, first: int, last: int) -> str:
    return " ".join(" ".join(text.split("\n")[first - 1:last]).split())


def curated(d: Path, src: str) -> list[Mutant]:
    """The mutants of mutants.json. One whose `find` is not in kernel.cu exactly once is an
    error, never a mutant silently dropped."""
    path = d / "mutants.json"
    if not path.is_file():
        return []
    try:
        entries = json.loads(path.read_text())
    except ValueError as e:
        raise Unusable(f"{path}: {e}") from e
    if not isinstance(entries, list):
        raise Unusable(f"{path}: a list of mutants is expected")
    out, starts = [], [0] + [m.end() for m in re.finditer("\n", src)]
    for n, e in enumerate(entries):
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ("id", "find", "replace", "why")):
            raise Unusable(f'{path}: entry {n} needs the strings "id", "find", "replace" and "why"')
        ident, find, new = f"curated:{e['id']}", e["find"], e["replace"]
        if any(m.id == ident for m in out):
            raise Unusable(f"{path}: two mutants are called {e['id']}")
        if not find or src.count(find) != 1:
            raise Unusable(f"{path}: the `find` of {e['id']} occurs {src.count(find) if find else 0} times in "
                           "kernel.cu, and must occur exactly once")
        if new == find:
            raise Unusable(f"{path}: {e['id']} replaces its `find` by itself")
        at = src.index(find)
        text = src[:at] + new + src[at + len(find):]
        first, last = bisect.bisect_right(starts, at), bisect.bisect_right(starts, at + len(find) - 1)
        out.append(Mutant(ident, "curated", first, at - starts[first - 1] + 1, f"`{find}` -> `{new}`",
                          _lines(src, first, last), _lines(text, first, first + new.count("\n")), text,
                          why=e["why"], curated=True, declared_equivalent=e.get("equivalent") is True))
    return out


# ---------------------------------------------------------------------------------------
# Running one text


def command(d: Path, cuda: Path, meta: dict, prover: str | None = None,
            cache: Path | None = None) -> tuple[list[str], dict]:
    """The command and the environment of `lemma verify` for one CUDA file against the spec
    of kernel directory `d`: those of run.py's `verify`, which the tests hold this to.
    `cache`, if given, is the LEMMA_CACHE of this one run."""
    cmd = [sys.executable, "-m", "lemma", "verify", "spec.py", str(cuda)]
    if meta.get("kernel"):
        cmd += ["--kernel", meta["kernel"]]
    if prover:
        cmd += ["--prover", prover]
    env = dict(os.environ)
    env.setdefault("BEND_NO_TELEMETRY", "1")
    env["PATH"] = f"{Path.home() / '.bend' / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env.setdefault("LEMMA_DEVICE", "cpu")
    if cache is not None:
        env["LEMMA_CACHE"] = str(cache)
    return cmd, env


def lemma_verify(d: Path, cuda: Path, meta: dict, timeout: float, prover: str | None = None,
                 cache: Path | None = None) -> dict:
    """What `lemma verify` says of one CUDA file, run in `d` as run.py runs it."""
    cmd, env = command(d, cuda, meta, prover, cache)
    t0 = time.monotonic()
    code, out = _run(cmd, d, env, timeout)
    seconds = round(time.monotonic() - t0, 2)
    verdict = {0: "proved", 1: "refused", 2: "undecided", None: "timeout"}.get(code, f"exit {code}")
    stage = re.search(r"^[ \t]*stage[ \t]+(\S+)[ \t]*\n(.*)$", out, re.M)
    last = next((line.strip() for line in reversed(out.splitlines()) if line.strip()), "")
    return {"verdict": verdict, "seconds": seconds, "stage": stage.group(1) if stage else None,
            "detail": stage.group(2).strip() if stage else ("" if code == 0 else last), "output": out[-4000:]}


def _run(cmd: list[str], cwd: Path, env: dict, timeout: float) -> tuple[int | None, str]:
    """(exit code, output) of a command, or (None, what it printed) when it ran out of time.
    It runs in a process group of its own, so that a prover it started is stopped with it."""
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
            try:
                os.killpg(p.pid, signal.SIGKILL)    # still ours: the leader has not been waited for
            except ProcessLookupError:
                pass
            p.wait()
        log.seek(0)
        return code, log.read().decode(errors="replace")


def _private_cache(d: Path, to: Path) -> Path:
    """A copy of the cache `lemma verify` would use in `d`, for one run to read and write."""
    source = Path(os.environ.get("LEMMA_CACHE") or d / ".lemma")
    if source.is_dir():
        shutil.copytree(source, to, ignore=shutil.ignore_patterns("pi-sessions", "candidate.session", "rejected-*"))
    return to


def kernel_dir(name: str) -> Path:
    for d in (Path(name), HERE / name):
        if (d / "spec.py").is_file() and (d / "kernel.cu").is_file():
            return d.resolve()
    raise Unusable(f"no kernel directory {name}: neither {name} nor benchmarks/production/{name} holds "
                   "spec.py and kernel.cu")


def _evenly(count: int, limit: int | None) -> list[range]:
    """The mutants to try, as buckets of indices: one mutant runs per bucket, the first of it
    that NVRTC accepts and compiles to another program. Without a limit every index is a
    bucket of its own; with one, the buckets start evenly spaced."""
    if limit is None or limit >= count:
        return [range(i, i + 1) for i in range(count)]
    starts = [k * count // limit for k in range(limit)] + [count]
    return [range(starts[k], starts[k + 1]) for k in range(limit)]


# ---------------------------------------------------------------------------------------
# The command


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="a directory of benchmarks/production, or a path to one laid out the same way")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds for one `lemma verify` (default 120)")
    ap.add_argument("--limit", type=int, help="run this many generated mutants, evenly spaced over the text")
    ap.add_argument("--only-curated", action="store_true", help="run only the mutants of mutants.json")
    ap.add_argument("--ops", help=f"comma-separated classes to generate (default all): {', '.join(OPS)}")
    ap.add_argument("--json", help="write every mutant and its result here")
    ap.add_argument("--keep", metavar="DIR", help="write the mutant files that are run here")
    ap.add_argument("--prover", help="a prover overlay directory, as for `lemma verify --prover`")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="how many mutants to verify at once (default 1)")
    ap.add_argument("--list", action="store_true", help="print the mutants and run nothing")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print why each mutant was refused, and the invalid and equivalent ones")
    a = ap.parse_args(argv)
    try:
        return _mutate(a)
    except Unusable as e:
        print(f"mutate: {e}", file=sys.stderr)
        return 2


def _first_error(log: str) -> str:
    return next((line.strip() for line in log.splitlines() if "error" in line), "no error line")[:200]


def _mutate(a) -> int:
    d = kernel_dir(a.name)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").is_file() else {}
    src = (d / "kernel.cu").read_text()
    ops = OPS
    if a.ops:
        ops = tuple(o.strip() for o in a.ops.split(",") if o.strip())
        if set(ops) - set(OPS):
            raise Unusable(f"no such mutant classes: {', '.join(sorted(set(ops) - set(OPS)))}")
    if a.limit is not None and a.limit < 0:
        raise Unusable("--limit is a number of mutants")
    mutator = Mutator(src)
    special = curated(d, src)
    taken = {m.text for m in special}
    generated = [] if a.only_curated else [m for m in mutator.mutants(ops) if m.text not in taken]
    everything = special + generated
    if a.list:
        for m in everything:
            print(f"{m.id:28} L{m.line:<5} {m.what}")
        print(f"\n{len(generated)} generated, {len(special)} curated")
        return 0

    if nvrtc_check.library() is None:
        raise Unusable("NVRTC is not installed, and only a mutant NVIDIA's compiler accepts says anything: "
                       "pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12")
    std = meta.get("std", "c++14")
    ok, log, ptx = nvrtc_check.compile_cuda(src, "kernel.cu", std)
    if not ok:
        raise Unusable(f"NVRTC rejects {d.name}/kernel.cu as it stands, so no proof of it counts: {_first_error(log)}")
    prover = str(Path(a.prover).expanduser().resolve()) if a.prover else None
    keep = Path(a.keep).resolve() if a.keep else None
    if keep:
        keep.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lemma-mutate-") as tmp:
        scratch = Path(tmp)
        base = lemma_verify(d, d / "kernel.cu", meta, a.timeout, prover, _private_cache(d, scratch / "base"))
        if base["verdict"] != "proved":
            print(base["output"].rstrip())
            raise Unusable(f"the unmutated {d.name}/kernel.cu is not proved ({base['verdict']}"
                           f"{', stage ' + base['stage'] if base['stage'] else ''}): a kill rate means nothing")
        limited = a.limit is not None and a.limit < len(generated)
        print(f"{d.name}: kernel.cu is proved ({base['seconds']:.1f}s) and NVRTC accepts it; "
              f"{len(generated)} generated and {len(special)} curated mutants"
              + (f", {a.limit} of the generated ones to run" if limited else ""), flush=True)
        if mutator.unlaunched:
            print(f"  not mutated, no launch line launches them: {', '.join(mutator.unlaunched)}")

        def screen(m: Mutant) -> str:
            """What NVIDIA's compiler makes of a mutant: "ok", "equivalent" or "rejected: ..."."""
            accepted, mlog, mptx = nvrtc_check.compile_cuda(m.text, "kernel.cu", std)
            if not accepted:
                return f"rejected: {_first_error(mlog)}"
            # A launch line changes what runs and leaves the PTX alone: only a mutant made in a
            # function body is the same program when its PTX is the same.
            return "equivalent" if mptx == ptx and not m.curated else "ok"

        def run(n: int, m: Mutant) -> dict:
            home = keep or scratch / f"m{n}"
            home.mkdir(exist_ok=True)
            path = home / (f"{n:04d}-{re.sub(r'[^A-Za-z0-9]+', '_', m.id).strip('_')}.cu" if keep else "mutant.cu")
            path.write_text(m.text)
            cache = _private_cache(d, scratch / f"cache{n}")
            try:
                return lemma_verify(d, path, meta, a.timeout, prover, cache)
            finally:
                shutil.rmtree(cache, ignore_errors=True)
                if not keep:
                    shutil.rmtree(home, ignore_errors=True)

        results: list[dict] = []        # curated mutants first, then in the order of the text
        printed = 0

        def record(m: Mutant, nvrtc: str, future=None) -> None:
            r = {k: v for k, v in asdict(m).items() if k != "text"}
            r.update(nvrtc=nvrtc, status="invalid" if nvrtc.startswith("rejected") else nvrtc, verdict=None,
                     stage=None, seconds=None, detail="", output="", future=future)
            results.append(r)

        def flush(wait: bool) -> None:
            nonlocal printed
            while printed < len(results):
                r = results[printed]
                if r["future"] is not None:
                    if not wait and not r["future"].done():
                        return
                    r.update(r["future"].result())
                    proved = r["verdict"] == "proved"
                    r["status"] = "killed" if not proved else "declared" if r["declared_equivalent"] else "SURVIVED"
                del r["future"]
                _report(r, a.verbose)
                printed += 1

        buckets = [range(n, n + 1) for n in range(len(special))] + [
            range(len(special) + b.start, len(special) + b.stop) for b in _evenly(len(generated), a.limit)]
        with ThreadPoolExecutor(max_workers=max(a.jobs, 1)) as pool:
            for bucket in buckets:
                for n in bucket:
                    nvrtc = screen(everything[n])
                    if nvrtc == "ok":
                        record(everything[n], nvrtc, pool.submit(run, n, everything[n]))
                        break
                    record(everything[n], nvrtc)
                flush(wait=False)
            flush(wait=True)

    return _summary(d.name, base, results, len(generated), a.json)


def _report(r: dict, verbose: bool) -> None:
    deletion = r["op"].startswith("del-")
    shown = r["what"] if deletion else r["after"]      # the mutated line, or what was taken out
    shown = shown if len(shown) <= 110 else shown[:107] + "..."
    if r["status"] in ("invalid", "equivalent"):
        if verbose or r["curated"]:
            note = "NVRTC " + r["nvrtc"] if r["status"] == "invalid" else "the PTX of kernel.cu: not run"
            print(f"{r['status']:10} {'':28} {r['id']:28} {shown}\n{'':10} {note}", flush=True)
        return
    print(f"{r['status']:10} {r['verdict']:9} {r['stage'] or '':9} {r['seconds']:6.1f}s  {r['id']:28} {shown}",
          flush=True)
    if r["status"] != "killed" or verbose:
        if not deletion or r["why"]:
            print(f"{'':10} {r['what']}" + (f"  ({r['why']})" if r["why"] else ""))
        if r["status"] == "SURVIVED" and not deletion:
            print(f"{'':10} was: {r['before']}")
        if r["status"] == "killed" and r["declared_equivalent"]:
            print(f"{'':10} declared equivalent in mutants.json and not proved: not counted")
        if r["detail"]:
            print(f"{'':10} {r['detail']}")


def _summary(name: str, base: dict, results: list[dict], generated: int, json_path: str | None) -> int:
    def count(**want) -> int:
        return sum(all(r[k] == v for k, v in want.items()) for r in results)

    killed, survived = count(status="killed", declared_equivalent=False), count(status="SURVIVED")
    ran = killed + survived
    print()
    if ran:
        ends = {v: count(status="killed", declared_equivalent=False, verdict=v)
                for v in ("refused", "undecided", "timeout")}
        ends["ended otherwise"] = killed - sum(ends.values())
        how = ", ".join(f"{n} {v}" for v, n in ends.items() if n)
        print(f"{name}: {killed}/{ran} mutants killed ({how or 'none'}), kill rate {100.0 * killed / ran:.1f}%"
              + (f"; {survived} SURVIVED" if survived else ""))
    else:
        print(f"{name}: no mutant ran")
    notes = [f"{n} {what}" for n, what in ((count(status="invalid"), "rejected by NVRTC"),
                                           (count(status="equivalent"), "compile to the PTX of kernel.cu"),
                                           (generated - count(curated=False), "left out by --limit")) if n]
    if notes:
        print(f"not run: {', '.join(notes)}")
    declared = count(declared_equivalent=True, status="declared"), count(declared_equivalent=True, status="killed")
    if any(declared):
        print(f"declared equivalent in mutants.json, not counted: {declared[0]} proved, {declared[1]} not proved")
    useless = [r["id"] for r in results if r["curated"] and r["status"] == "invalid"]
    if useless:
        print(f"CURATED MUTANTS THAT NVRTC REJECTS, which test nothing: {', '.join(useless)}")
    if survived:
        print("A SURVIVED mutant was proved although NVRTC compiles it to another program than kernel.cu: a false\n"
              "positive of the verifier, unless the change leaves what the kernel computes alone.")
    if json_path:
        summary = {"ran": ran, "killed": killed, "survived": survived, "kill_rate": killed / ran if ran else None,
                   "invalid": count(status="invalid"), "equivalent": count(status="equivalent"),
                   "declared_equivalent": sum(declared), "left_out": generated - count(curated=False),
                   "generated": generated}
        Path(json_path).write_text(json.dumps({"kernel": name, "baseline": base, "summary": summary,
                                               "mutants": results}, indent=2))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
