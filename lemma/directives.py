"""The `// lemma:` directive grammar a CUDA candidate states its launches with.

    // lemma: launch KERNEL grid G block B     a launch, in launch order
    // lemma: shape NAME n n ...               a buffer's layout
    // lemma: size NAME INPUT AXIS             a by-value `int` parameter: INPUT's extent on AXIS
    // lemma: update OUTPUT INPUT              OUTPUT is INPUT's memory, updated in place

A number in a launch or shape line is written without spaces: digits, the name of a
size, and + - * / with parentheses (`size_value`).

Both front ends read these lines from here: the CUDA reader (`clang`, `kernels`) and the
PTX gate (`ptx_admit`), which reads no CUDA and so does not need `clang`. Nothing here
depends on how a kernel's body is read.
"""
from __future__ import annotations

import re


class Reject(Exception):
    """The CUDA is outside the language the front-end can vouch for."""


_NUMBER = r"[\w+\-*/()]+"
_LAUNCH = re.compile(rf"//[ \t]*lemma:[ \t]*launch[ \t]+(\w+)[ \t]+grid[ \t]+({_NUMBER})[ \t]+block[ \t]+({_NUMBER})[ \t]*$",
                     re.M)
_SHAPE = re.compile(rf"//[ \t]*lemma:[ \t]*shape[ \t]+([A-Za-z_]\w*)((?:[ \t]+{_NUMBER})+)[ \t]*$", re.M)
_SIZE = re.compile(r"//[ \t]*lemma:[ \t]*size[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]*$", re.M)
_UPDATE = re.compile(r"//[ \t]*lemma:[ \t]*update[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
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


def updates(src: str) -> dict[str, str]:
    """The `// lemma: update OUTPUT INPUT` lines, as output -> input. Each output and each
    input is in one line at most."""
    out: dict[str, str] = {}
    for m in _UPDATE.finditer(src):
        if m[1] in out or m[2] in out.values():
            raise Reject(f"`{m[0].strip()}`: {m[1]} or {m[2]} is already in an update line")
        out[m[1]] = m[2]
    return out
