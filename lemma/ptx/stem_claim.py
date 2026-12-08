"""Trace the binary-image stem and lift the actual packed stores into flat Lemma IR.

The numerical interpretation is Lemma's real algebra: bf16 casts are identities,
FMA is multiply then add, and max(x, +0) is ReLU. The ordered word-level check
in run_stem separately retains every cast and instruction.
"""
from functools import cache
import re

import numpy as np

from . import bitproof
from . import wordproof
import lemma as lm
from lemma import core, prove
from lemma.nn import functional as F
from lemma.tensor import Tensor, build
from .sem import Refused

SIDE, CH, TAPS = 9, 128, 36
ROWS = SIDE * SIDE
R, N, K = map(core.IVar, ("r", "n", "k"))
C = core.IConst
INPUTS = [core.Input("obs", (ROWS, 4), "index", 2), core.Input("w", (CH, TAPS)),
          core.Input("vec", (52, CH))]


def _div(i, d):
    return core.IBin("//", i, C(d))


def _mod(i, d):
    return core.IBin("%", i, C(d))


def _padded(pixel, y, x, c):
    """Read the 11x11 zero-padded board. Modulo keeps even unselected reads in bounds."""
    sy, sx = (_mod(core.iadd(i, C(SIDE - 1)), SIDE) for i in (y, x))
    e = core.Read(pixel, (core.iadd(core.imul(sy, C(SIDE)), sx), c))
    for i in (y, x):
        for edge in (0, SIDE + 1):
            e = core.Select(i, C(edge), core.ZERO, e)
    return e


def stem(obs, w, vec):
    # The two-entry lookup makes the byte contract an input bound of the traced IR.
    bits = Tensor(build((2,), lambda b: core.Select(b, C(0), core.ZERO, core.ONE), []))
    pixels = F.embedding(bits, obs)
    padded = Tensor(build((SIDE + 2, SIDE + 2, 4),
                          lambda y, x, c: _padded(pixels._v.name, y, x, c), [pixels._v]))

    def patch(r, k):
        return core.Read(padded._v.name, (core.iadd(_div(r, SIDE), _div(k, 12)),
                                          core.iadd(_mod(r, SIDE), _mod(_div(k, 4), 3)), _mod(k, 4)))
    patches = Tensor(build((ROWS, TAPS), patch, [padded._v]))
    xo = F.linear(patches, w) + vec[0]
    zo = ((xo - vec[1]) * vec[2] + vec[3]).relu()
    return xo, zo


def trace(fn=stem):
    """Use Lemma's flat compiler trace, without looking up or installing saved CUDA."""
    tensors = [lm.tensor(np.zeros(i.shape, dtype=np.uint8 if i.kind == "index" else np.float32))
               for i in INPUTS]
    compiled = lm.compile(fn, loops=False)
    _, kernel = compiled._trace(tuple(tensors), {}, dict(zip(compiled.sig.parameters, tensors, strict=True)), [])
    return kernel.ir


def _origin(e):
    """Print the candidate stencil in Bend Nat. Zero tags padding, 1 + byte offset tags an input."""
    if isinstance(e, core.IConst):
        return f"{e.value}n"
    if isinstance(e, core.IVar) and e in (R, K):
        return e.name
    if isinstance(e, core.IBin):
        op = {"+": "add", "*": "mul", "//": "div", "%": "mod"}[e.op]
        return f"Nat.{op}({_origin(e.a)}, {_origin(e.b)})"
    if e == core.ZERO:
        return "0n"
    if isinstance(e, core.Read) and e.tensor == "pixel":
        pixel, channel = map(_origin, e.idx)
        return f"1n+Nat.add(Nat.mul({pixel}, 4n), {channel})"
    if isinstance(e, core.Select):
        return f"pick(Nat.is_eq({_origin(e.i)}, {_origin(e.j)}), {_origin(e.a)}, {_origin(e.b)})"
    raise Refused("unsupported stencil element")


class Stores:
    """Fold identical store equations across coordinates, validating the fold at EVERY store."""
    def __init__(self, proofs):
        self.proofs = proofs
        self.patch = _padded("pixel", core.iadd(_div(R, SIDE), _div(K, 12)),
                             core.iadd(_mod(_div(K, 4), 3), _mod(R, SIDE)), _mod(K, 4))
        self.observed = set()
        self.roots = {}

    def dot(self, value, row, n):
        # Read the complete PTX chain backwards. Discover the footprint from
        # actual guard/weight pairs; a skipped spatial tap contributes zero.
        origins = [0] * TAPS
        before = TAPS
        while getattr(value, "op", None) == "if":
            guard, previous, taken = value.args
            if (getattr(guard, "op", None) != "byte-zero" or guard.args[0] != "obs"
                    or getattr(taken, "op", None) != "add.f32"
                    or taken.args[1] is not previous):
                raise Refused("unexpected PTX byte guard or conditional add")
            weight = taken.args[0]
            if getattr(weight, "op", None) != "cvt.f32.bf16" or getattr(weight.args[0], "op", None) != "w":
                raise Refused("expected a widened convolution weight")
            index, = weight.args[0].args
            channel, k = divmod(index, TAPS)
            if channel != n or k >= before:
                raise Refused("convolution weights out of order or in the wrong channel")
            byte = guard.args[1]
            pixel, c = divmod(byte, 4)
            self.proofs.layout.add((byte, pixel, 4, c))
            self.proofs.layout.add((index, n, TAPS, k))
            origins[k] = 1 + byte
            before, value = k, previous
        if value != 0:
            raise Refused("nonzero or unknown convolution initializer")
        self.observed.add((row, tuple(origins)))
        return core.Read("acc", (R, N))

    def lifter(self):
        # Per CTA, like the register-term interner. xo and zo share a convolution.
        @cache
        def lift(value, row, n):
            if value == 0:
                return core.ZERO
            op, args = value.op, value.args
            if op == "if":
                return self.dot(value, row, n)
            if op == "vec":
                v, channel = divmod(args[0], CH)
                if channel != n:
                    raise Refused("channel-dependent vec read in stem output")
                self.proofs.layout.add((args[0], v, CH, n))
                return core.Read("vec", (C(v), N))
            xs = [lift(a, row, n) for a in args]
            if op in ("cvt.rn.bf16.f32", "cvt.f32.bf16"):
                return xs[0]
            if op == "add.f32":
                return core.Add(*xs)
            if op == "sub.f32":
                return core.Add(xs[0], core.Neg(xs[1]))
            if op == "fma.rn.f32":
                return core.Add(core.Mul(*xs[:2]), xs[2])
            if op == "max.f32" and xs[1] == core.ZERO:
                return core.Fn("relu", xs[0])
            raise Refused(f"no real interpretation of {op}")
        return lift

    def record(self, buf, body):
        if self.roots.setdefault(buf, body) != body:
            raise Refused(f"nonuniform PTX output equation for {buf}")

    def check_stencil(self, timeout):
        if {r for r, _ in self.observed} != set(range(ROWS)):
            raise bitproof.NoProof("incomplete stencil observations")
        header = """import Base
def pick(b: Bool, x: Nat, y: Nat) -> Nat:
  match b:
    case True{}:
      x
    case False{}:
      y

def origin(+r: Nat, +k: Nat) -> Nat:
  """ + _origin(self.patch) + "\n"
        equations = {f"origin({r}n, {k}n) == {tag}n : Nat"
                     for r, origins in self.observed for k, tag in enumerate(origins)}
        return wordproof.check_closed(equations, timeout, header=header, label="stencil", batch_size=256)

    def program(self):
        b = core.IRead("obs", (R, K))
        defs = [core.Def("pixel", ("r", "k"), (ROWS, 4), core.Select(b, C(0), core.ZERO, core.ONE)),
                core.Def("stencil", ("r", "k"), (ROWS, TAPS), self.patch),
                core.Def("acc", ("r", "n"), (ROWS, CH),
                         core.Sum("k", TAPS, core.Mul(core.Read("w", (N, K)), core.Read("stencil", (R, K)))))]
        for name, buf in (("ret0", "xo"), ("ret1", "zo")):
            defs.append(core.Def(name, ("r", "n"), (ROWS, CH), self.roots[buf]))
        return core.Program(list(INPUTS), defs, ["ret0", "ret1"])


def check_fold(timeout):
    """Check the proof of the separately declared sparse-to-dense fold used by dot()."""
    deps = bitproof.libraries("StemModel", "StemFold", "Prelude", "Lemmas")
    proof = deps.pop("StemFold.bend")
    if ("import ./StemModel.bend as S" not in proof.splitlines()
            or re.findall(r"^def S\.(\w+)\(", proof, re.M) != ["fold"]):
        raise bitproof.NoProof("missing proof of StemModel.fold")
    bitproof.check_bend(proof, deps, timeout)
