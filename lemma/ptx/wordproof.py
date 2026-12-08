"""Bend obligations for one finite launch. Each distinct PTX operand/result tuple is universal
over its occurrences, including repeats across lanes, loop iterations and CTAs.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched, product
from pathlib import Path
import os
import re

from lemma import prove
from . import bitproof
from .bitproof import NoProof
from .sem import WIDTH

DIV36 = Path(__file__).parent / "bend/StemDiv36.bend"
MASK = 2**32 - 1


def _word(x):
    if not 0 <= x <= MASK:
        raise NoProof(f"value {x} outside the finite U32 certificate domain")
    return str(x)


def _low16(x):
    return f"U32.and({x}, 65535)"


def equation(op, args, result):
    """Emit the equality against the result consumed by sem.step. U32 is Base's Word(32).
    Wider operations here have an explicitly checked exact embedding in U32.
    """
    name, *mods, ty = op
    width = WIDTH[ty]
    for i, x in enumerate(args):
        bits = 32 if name in ("shl", "shr") and i == 1 else width
        if not 0 <= x < (1 << bits):
            raise NoProof(f"operand {i} of {'.'.join(op)} outside its register width")
    a, *rest = map(_word, args)
    b = rest[0] if rest else None
    if name == "setp":
        cmp, = mods
        if ty == "s32" and cmp in ("lt", "gt", "ge"):
            # Unsigned lexicographic comparison after flipping the sign bit.
            a, b = (f"U32.xor({v}, 2147483648)" for v in (a, b))
        if result not in (0, 1):
            raise NoProof("non-boolean predicate")
        return f"U32.is_{cmp}({a}, {b}) == {('False{}', 'True{}')[result]} : Bool"
    if name == "cvt":
        to, = mods
        lhs = _low16(a) if to == "u16" else a
    elif name in ("and", "or", "xor", "add", "sub", "mul"):
        lhs = f"U32.{name}({a}, {b})"
        if width == 64 and name == "add" and sum(args) > MASK:
            raise NoProof("64-bit sum outside the U32 embedding")
        if "wide" in mods and max(args) > 65535:
            raise NoProof("wide multiply requires two nonnegative 16-bit operands in this launch")
        if "hi" in mods:
            if ty != "u16":
                raise NoProof("unsupported high half")
            lhs = f"U32.shrn({lhs}, 16n)"
        elif width == 16 and "wide" not in mods:
            lhs = _low16(lhs)
    elif name == "mad" and op == ("mad", "lo", "s32"):
        lhs = f"U32.add(U32.mul({a}, {b}), {rest[1]})"
    elif name in ("shl", "shr"):
        k = min(args[1], width)
        if width == 64 and args[0] << k > MASK:
            raise NoProof("64-bit shift outside the U32 embedding")
        lhs = f"U32.{name}n({a}, {k}n)"
    elif name == "not":
        lhs = f"U32.not({a})"
    elif name in ("div", "rem"):
        if args[1] == 0 or (ty == "s32" and max(args) >= 2**31):
            raise NoProof("division outside the nonnegative, nonzero-divisor domain")
        lhs = f"U32.{'div' if name == 'div' else 'mod'}({a}, {b})"
    else:
        raise NoProof(f"no word certificate for {'.'.join(op)}")
    return f"{lhs} == {_word(result)} : U32"


def _access(base, displacement, start, size, length):
    # All actual offsets, object lengths and immediates fit signed 32 bits. Modular
    # addition and start <= length-size therefore also rule out under/overflow.
    if not (0 <= base < 2**31 and -2**31 <= displacement < 2**31 and 0 <= size <= length < 2**31):
        raise NoProof("memory offset outside the checked range")
    at = f"U32.add({base}, {displacement & MASK})"
    return (f"{at} == {_word(start)} : U32",
            f"U32.is_le({start}, {length-size}) == True{{}} : Bool",
            f"U32.and({start}, {size-1}) == 0 : U32")


# Interface of the natural floor/remainder model used by StemDiv36 and Magic.
_DIVISION = """  for ~io: Nat -> Nat -> Nat -> Nat
  for ~floor: @x: Nat -> @d: Nat -> @q: Nat -> {Nat.is_le(Nat.mul(q, d), x) == True{} : Bool} -> {Nat.is_lt(x, Nat.mul(1n+q, d)) == True{} : Bool} -> {io(0n, x, d) == q : Nat}
  for ~qr: @x: Nat -> @b: Nat -> {Nat.add(Nat.mul(io(0n, x, 1n+b), 1n+b), io(1n, x, 1n+b)) == x : Nat}
  for ~lt: @x: Nat -> @b: Nat -> {Nat.is_lt(io(1n, x, 1n+b), 1n+b) == True{} : Bool}
  for ~dd: @x: Nat -> @b: Nat -> @c: Nat -> {io(0n, io(0n, x, b), c) == io(0n, x, Nat.mul(b, c)) : Nat}
"""


def _quotient(name, callee, width, multiplier, scale, parameters=""):
    """Bend checks the exact required type and its application at the PTX immediates."""
    bind = "W, M, " if parameters else ""
    return f"""
law {name}:
{_DIVISION}{parameters}  for +hm: {{Nat.mul({multiplier}, 36n) == Nat.add(Nat.mul({width}, 32n), 28n) : Nat}}
  for +he: {{Nat.is_le(Nat.mul({width}, 28n), Nat.mul({width}, 32n)) == True{{}} : Bool}}
  for +hs: {{Nat.is_lt(0n, Nat.mul({width}, 32n)) == True{{}} : Bool}}
  for +i: Nat
  for +hi: {{Nat.is_lt(i, {width}) == True{{}} : Bool}}
  {{io(0n, io(0n, Nat.mul(i, {multiplier}), {width}), {scale}n) == io(0n, i, 36n) : Nat}}

def {name}(io, floor, qr, lt, dd, {bind}hm, he, hs, i, hi):
  {callee}(~io, ~floor, ~qr, ~lt, ~dd, {width}, {multiplier}, hm, he, hs, i, hi)
"""


def check_div36(path, multiplier, shift, timeout):
    if not (0 <= multiplier < 65536 and 0 <= shift < 16):
        raise NoProof("divide-by-36 operands outside u16")
    try:
        body = Path(path).read_text()
    except OSError as exc:
        raise NoProof(f"missing division certificate: {exc}") from exc
    allowed = {"import Base", "import ./Magic.bend as Mg"}
    bad = prove.screen(body, allowed, needs="import ./Magic.bend as Mg")
    # Accept a certificate implementing only the requested theorem and verify its type at use.
    code = "\n".join(line.partition("#")[0] for line in body.splitlines())
    if (bad or re.findall(r"^\s*(law|def|type)\s+([^\s(:]+)", code, re.M)
            != [("law", "stem_div36"), ("def", "stem_div36")]):
        raise NoProof(f"missing or invalid division proof definition: {bad or path}")
    deps = bitproof.libraries("Magic", "NatLt", "NatLe", "NatRing", "Lemmas", "Prelude")
    deps["StemDiv36.bend"] = body
    scale = 1 << shift
    checks = [
        f"U32.mul({multiplier}, 36) == U32.add(U32.mul(65536, {scale}), 28) : U32",
        f"U32.is_le(U32.mul(65536, 28), U32.mul(65536, {scale})) == True{{}} : Bool",
        f"U32.is_lt(0, U32.mul(65536, {scale})) == True{{}} : Bool",
    ]
    # Each product and the sum are < 2^32 for a u16 multiplier and shift < 16.
    source = "import Base\nimport ./StemDiv36.bend as D\n"
    source += _quotient("quotient", "D.stem_div36", "W", "M", scale, "  for +W: Nat\n  for +M: Nat\n")
    source += _quotient("emitted", "quotient", "65536n", f"{multiplier}n", scale)
    bitproof.check_bend(source + _definitions(checks), deps, timeout)


def _definitions(eqs):
    return "".join(f"\ndef fact{i}() -> {{{eq}}}:\n  {{==}}\n" for i, eq in enumerate(eqs))


def _check_closed(equations, *, header, label, bend, timeout):
    source = header + _definitions(equations)
    # Lemma caches only the complete regenerated module, dependencies, checker and timeout.
    ok, detail = prove.check_generated("Words.bend", source, (), bend, timeout)
    if not ok:
        raise NoProof(f"Bend rejected the {label} certificate: {detail[:400]}")


class Replay:
    def __init__(self):
        self.words = defaultdict(set)
        self.accesses = set()
        self.guards = set()
        self.magic = set()
        self.quotients = set()
        self.layout = set()
        self.elements = set()
        self.phases = set()
        self.branches = set()
        self.coverage = set()

    def sequence(self, actual, expected):
        # The sequence has one entry per observed event. Duplicate and missing
        # writes survive sorting. Chunking limits type-checker recursion depth.
        actual, expected = list(actual), list(expected)
        self.coverage.add(f"{len(actual)} == {len(expected)} : U32")
        for a, b in zip(batched(actual, 32), batched(expected, 32)):
            self.coverage.add(f"{list(a)} == {list(b)} : List<U32>")

    def word(self, op, args, value):
        self.words[op].add((*args, value))
        return value

    def check(self, div36, timeout):
        if not self.magic or not self.quotients:
            raise NoProof("missing divide-by-36 evidence from execution")
        for multiplier, shift in sorted(self.magic):
            check_div36(div36, multiplier, shift, timeout)
        eqs = self.coverage.copy()
        for flat, row, stride, col in self.layout:
            if not (0 <= row * stride + col <= MASK and 0 <= col < stride):
                raise NoProof("flat buffer coordinate outside the U32 embedding")
            eqs.add(f"U32.add(U32.mul({_word(row)}, {_word(stride)}), {_word(col)}) == {_word(flat)} : U32")
        for start, offset, width, element in self.elements:
            eqs.add(f"U32.add({_word(start)}, {_word(offset)}) == U32.mul({_word(width)}, {_word(element)}) : U32")
        for phase, needed in self.phases:
            eqs.add(f"{phase} == {needed} : U32")
        for guard, negate, taken in self.branches:
            eqs.add(f"U32.xor({guard}, {negate}) == {taken} : U32")
        for op, cases in self.words.items():
            for *args, value in cases:
                eqs.add(equation(op, args, value))
        for i, q in self.quotients:
            eqs.add(f"U32.div({i}, 36) == {_word(q)} : U32")
        for access in self.accesses:
            eqs.update(_access(*access))
        for kind, literal, byte in self.guards:
            for bs in product(range(2), repeat=4):  # entire domain of the traced binary observation
                packed = int.from_bytes(bytes(bs), "little")
                cond = (f"U32.is_eq(U32.and({packed}, {literal}), 0)" if kind == "mask"
                        else f"U32.is_lt({packed}, {literal})")
                eqs.add(f"{cond} == {('True{}' if bs[byte] == 0 else 'False{}')} : Bool")
        return check_closed(eqs, timeout)


def check_closed(equations, timeout, *, header="import Base\n", label="word", batch_size=2048):
    if not equations:
        raise NoProof(f"empty {label} certificate")
    bend = prove.bend_binary()
    if not bend:
        raise NoProof("Bend is not installed")
    # Independent closed modules. Limit peak memory and require a successful
    # verdict from every worker before returning the count.
    with ThreadPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as workers:
        for _ in workers.map(partial(_check_closed, header=header, label=label, bend=bend, timeout=timeout),
                             batched(sorted(equations), batch_size)):
            pass
    return len(equations)
