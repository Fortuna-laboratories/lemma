"""The `// lemma:` directive grammar a CUDA candidate states its launches with.

    // lemma: launch KERNEL grid G block B     a launch, in launch order
    // lemma: shape NAME n n ...               a buffer's layout
    // lemma: size NAME INPUT AXIS             a by-value `int` parameter: INPUT's extent on AXIS
    // lemma: update OUTPUT INPUT              OUTPUT is INPUT's memory, updated in place

Several GPUs, synchronized by the host between launches (PTX gate only):

    // lemma: ranks N                         every launch runs on ranks u0 = 0 .. N - 1
    // lemma: sharded NAME                    NAME's leading axis splits into N blocks, rank
                                              u0 holding block u0 (a pointer to NAME is to
                                              the launching rank's block)
    // lemma: peer PARAM [BUFFER] rank R      pointer parameter PARAM is rank R's block of
                                              sharded BUFFER (default: the buffer PARAM names)

Several GPUs that synchronize inside a kernel through flags (MULTI_GPU_STEP2.md):

    // lemma: flag NAME SIZE init N [epoch P]  NAME is a flag buffer, no spec tensor: SIZE
                                              32-bit unsigned flags on each rank, split by
                                              rank as a sharded buffer is, each N when the
                                              module is called; with `epoch P`, the by-value
                                              `unsigned` parameter P is above N and grows on
                                              every call (the host resets the flags once)

A peer line may name a flag buffer as it names a sharded one.

R is an index expression over the launching rank u0, the device variable of the shard_map
reader (docs/xla.md): digits, `u0`, `+ * // %` and parentheses, e.g. `(u0+1)%2`. A load
through a peer pointer is an ordinary `ld.global` on that rank's memory.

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
_RANKS = re.compile(r"//[ \t]*lemma:[ \t]*ranks[ \t]+(\d+)[ \t]*$", re.M)
_SHARDED = re.compile(r"//[ \t]*lemma:[ \t]*sharded[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_PEER = re.compile(r"//[ \t]*lemma:[ \t]*peer[ \t]+([A-Za-z_]\w*)(?:[ \t]+([A-Za-z_]\w*))?[ \t]+rank[ \t]+"
                   r"([\w+*/%()]+)[ \t]*$", re.M)
_FLAG = re.compile(r"//[ \t]*lemma:[ \t]*flag[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]+init[ \t]+(\d+)"
                   r"(?:[ \t]+epoch[ \t]+([A-Za-z_]\w*))?[ \t]*$", re.M)
_EPOCH = re.compile(r"//[ \t]*lemma:[ \t]*epoch[ \t]+([A-Za-z_]\w*)[ \t]*\+[ \t]*(\d+)[ \t]+for[ \t]+(\w+)[ \t]*$",
                    re.M)
_DEVICE_LINE = re.compile(r"//[ \t]*lemma:[ \t]*(?:rank|shard|peer|flag|epoch)[^\n]*$", re.M)
DEVICE_VAR = "u0"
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


def rank_expr(text: str, n: int, who: str):
    """The rank a `// lemma: peer` line names, as a Lemma index expression over the
    launching rank u0: digits, `u0`, `+ * // %` and parentheses (natural numbers: no `-`).
    Checked to name a rank below n for every u0 below n."""
    from lemma.core import IBin, IConst, IVar
    tokens = re.findall(r"\d+|u0|//|[+*%()]", text)
    if "".join(tokens) != text:
        raise Reject(f"{who}: `{text}` is not a rank over {DEVICE_VAR} (digits, {DEVICE_VAR}, + * // % and parentheses)")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def atom():
        nonlocal pos
        t = peek()
        if t is None:
            raise Reject(f"{who}: `{text}` ends too early")
        pos += 1
        if t == "(":
            v = total()
            if peek() != ")":
                raise Reject(f"{who}: `{text}` has an unclosed parenthesis")
            pos += 1
            return v
        if t.isdigit():
            return IConst(int(t))
        if t == DEVICE_VAR:
            return IVar(DEVICE_VAR)
        raise Reject(f"{who}: `{t}` in `{text}` is not a number or {DEVICE_VAR}")

    def product():
        nonlocal pos
        v = atom()
        while peek() in ("*", "//", "%"):
            op = tokens[pos]
            pos += 1
            w = atom()
            if op != "*" and not (isinstance(w, IConst) and w.value > 0):
                raise Reject(f"{who}: `{text}` divides by something other than a positive number")
            v = IBin(op, v, w)
        return v

    def total():
        nonlocal pos
        v = product()
        while peek() == "+":
            pos += 1
            v = IBin("+", v, product())
        return v

    value = total()
    if pos != len(tokens):
        raise Reject(f"{who}: `{text}` is not a rank over {DEVICE_VAR}")

    def at(e, u):
        if isinstance(e, IConst):
            return e.value
        if isinstance(e, IVar):
            return u
        a, b = at(e.a, u), at(e.b, u)
        return {"+": a + b, "*": a * b, "//": a // b, "%": a % b}[e.op]
    for u in range(n):
        if not 0 <= at(value, u) < n:
            raise Reject(f"{who}: rank `{text}` is {at(value, u)} on rank {u}, outside 0 .. {n - 1}")
    return value


def devices(src: str):
    """The `// lemma: ranks / sharded / peer / flag` lines: None without a ranks line, else
    (N, sharded buffer names, {parameter: (buffer, rank expression over u0)}). A sharded,
    peer or flag line without a ranks line, two ranks lines, a parameter in two peer lines
    or a peer line on a buffer that is neither sharded nor a flag buffer is refused. The
    flag buffers themselves: `flags`."""
    lines = [m[0].strip() for m in _DEVICE_LINE.finditer(src)]
    known = {m[0].strip() for r in (_RANKS, _SHARDED, _PEER, _FLAG, _EPOCH) for m in r.finditer(src)}
    for line in lines:
        if line not in known:
            raise Reject(f"`{line}` is not a ranks, sharded or peer line, nor a flag or epoch line")
    counts = _RANKS.findall(src)
    if not counts:
        if lines:
            raise Reject(f"`{lines[0]}` without a `// lemma: ranks N` line")
        return None
    if len(counts) > 1:
        raise Reject("more than one `// lemma: ranks` line")
    n = int(counts[0])
    if n < 2:
        raise Reject(f"`// lemma: ranks {n}`: a launch on several GPUs needs at least 2 ranks")
    flag_names = {m[1] for m in _FLAG.finditer(src)}
    sharded = set()
    for m in _SHARDED.finditer(src):
        if m[1] in sharded:
            raise Reject(f"`{m[0].strip()}`: {m[1]} is already sharded")
        sharded.add(m[1])
    peers = {}
    for m in _PEER.finditer(src):
        param, buf = m[1], m[2] or m[1]
        if param in peers:
            raise Reject(f"`{m[0].strip()}`: {param} is already in a peer line")
        if buf not in sharded and buf not in flag_names:
            raise Reject(f"`{m[0].strip()}`: {buf} is not sharded, so it has no block on rank {m[3]}")
        peers[param] = (buf, rank_expr(m[3], n, f"peer {param}"))
    return n, sharded, peers


def flags(src: str) -> dict:
    """The `// lemma: flag NAME SIZE init N [epoch P]` lines, as NAME -> (SIZE, N, P or
    None). SIZE is the number of 32-bit flags on each rank (at least one), N a 32-bit
    unsigned value. A flag line needs a ranks line (`devices`); a name in two flag lines, a
    flag buffer that is also sharded, or an epoch parameter of two flag buffers is refused."""
    if devices(src) is None:
        return {}
    sharded = {m[1] for m in _SHARDED.finditer(src)}
    out, epochs = {}, set()
    for m in _FLAG.finditer(src):
        name, size, init, epoch = m[1], int(m[2]), int(m[3]), m[4]
        line = m[0].strip()
        if name in out:
            raise Reject(f"`{line}`: {name} is already a flag buffer")
        if name in sharded:
            raise Reject(f"`{line}`: {name} is sharded: a flag buffer is not a spec tensor")
        if size < 1:
            raise Reject(f"`{line}`: a flag buffer of no flags")
        if init >= 1 << 32 or (epoch is not None and init == (1 << 32) - 1):
            raise Reject(f"`{line}`: init {init} leaves no 32-bit value above it")
        if epoch is not None:
            if epoch in epochs:
                raise Reject(f"`{line}`: {epoch} is already the epoch of another flag buffer")
            epochs.add(epoch)
        out[name] = (size, init, epoch)
    return out


def epoch_steps(src: str) -> dict:
    """The `// lemma: epoch P+C for KERNEL` lines, as KERNEL -> (P, C): the host passes the
    epoch P plus C (C >= 1) as KERNEL's parameter P, so that a later launch of one call
    releases a value an earlier launch of the call did not leave (`vc.Held`). P is the
    epoch of a flag line, and its initial value plus 1 plus C stays below 2^32. A kernel
    in two epoch lines is refused."""
    ep_flag = {ep: (name, init) for name, (_, init, ep) in flags(src).items() if ep is not None}
    out = {}
    for m in _EPOCH.finditer(src):
        param, step, kernel = m[1], int(m[2]), m[3]
        line = m[0].strip()
        if param not in ep_flag:
            raise Reject(f"`{line}`: {param} is not the epoch of a flag line")
        if step < 1:
            raise Reject(f"`{line}`: a step of 0 is the epoch itself (no epoch line)")
        if ep_flag[param][1] + 1 + step > (1 << 32) - 1:
            raise Reject(f"`{line}`: {param} + {step} leaves no 32-bit value above init {ep_flag[param][1]}")
        if kernel in out:
            raise Reject(f"`{line}`: {kernel} is already in an epoch line")
        out[kernel] = (param, step)
    return out
