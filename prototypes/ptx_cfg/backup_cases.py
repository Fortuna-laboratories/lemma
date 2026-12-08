"""Specs and launches for the float-comparison kernels (k/select.cu) and the backup kernel's
stage-2 diamond. The specs are written as masks: `where(c, a, b)` is
`step-indicator * a + (1 - step-indicator) * b`, a different spelling from the one the PTX
reader builds (`b + ind * (a - b)`), so Bend has to show the two equal."""
import os

os.environ.setdefault("LEMMA_LLM", "0")

from lemma.core import Add, Const, Def, Fn, IConst, IVar, Input, Max, Mul, Neg, Program, Read

import symbolic

N = 8                                   # 2 blocks of 4 threads
FLT_MIN = float.fromhex("0x1p-126")      # FLT_MIN, jnp.finfo(float32).tiny: 2^-126 exactly
ONE = Const(1.0)
i = IVar("i")


def at(buf, *idx):
    return Read(buf, tuple(IConst(k) if isinstance(k, int) else k for k in idx))


def gt(x, y):
    """x > y as a 0/1 real."""
    return Fn("step", x if y == Const(0.0) else Add(x, Neg(y)))


def where(c, a, b):
    return Add(Mul(c, a), Mul(Add(ONE, Neg(c)), b))


def maximum(x, y):
    """max(x, y) as a spec writes it: a one-term max with x as its start."""
    return Max(symbolic.MAX_VAR, 1, y, x)


def divide(x, y):
    return Mul(x, Fn("recip", y))


def select_spec(flip=False, ge=False):
    """ret[i] = x[i] > y[i] ? a[i] : b[i]. `flip` swaps the arms, `ge` asks for >= (a
    different function at x == y), both wrong for select_gt."""
    x, y, a, b = (at(n, i) for n in "xyab")
    c = Add(ONE, Neg(gt(y, x))) if ge else gt(x, y)
    body = where(c, b, a) if flip else where(c, a, b)
    return Program([Input(n, (N,)) for n in "xyab"], [Def("ret", ("i",), (N,), body)], ["ret"])


def fire_spec(threshold=1.0):
    """ret[i] = s[i] - threshold > 0 ? 1 : 0, the spike of lif's spec: step(s + (-threshold))."""
    return Program([Input("s", (N,))],
                   [Def("ret", ("i",), (N,), Fn("step", Add(at("s", i), Const(-threshold))))], ["ret"])


def normalise_spec(swap=False, tiny=FLT_MIN):
    """ret[i] = tot > 0 ? sqrt(w[i]) / max(tot, tiny) : uniform, backup_lane.cuh's stage 2."""
    t = at("tot", 0)
    good = gt(t, Const(0.0))
    share = divide(Fn("sqrt", at("w", i)), maximum(t, Const(tiny)))
    u = at("uniform", 0)
    body = where(good, u, share) if swap else where(good, share, u)
    return Program([Input("w", (N,)), Input("tot", (1,)), Input("uniform", (1,))],
                   [Def("ret", ("i",), (N,), body)], ["ret"])


def relation_spec(rel, flip=False):
    """ret[i] = rel(x[i], y[i]) ? a[i] : b[i] for rel in lt, ge, eq, ne, its mask written from
    `>` alone: x < y is y > x, x >= y is not y > x, x == y is neither x > y nor y > x."""
    x, y, a, b = (at(n, i) for n in "xyab")
    no = lambda c: Add(ONE, Neg(c))
    eq = Mul(no(gt(x, y)), no(gt(y, x)))
    c = {"lt": gt(y, x), "ge": no(gt(y, x)), "eq": eq, "ne": no(eq)}[rel]
    body = where(c, b, a) if flip else where(c, a, b)
    return Program([Input(n, (N,)) for n in "xyab"], [Def("ret", ("i",), (N,), body)], ["ret"])


NAMES = {
    **{f"select_{rel}": ("ret", "x", "y", "a", "b") for rel in ("lt", "ge", "eq", "ne")},
    "select_gt": ("ret", "x", "y", "a", "b"),
    "fire": ("ret", "s"),
    "normalise": ("ret", "w", "tot", "uniform"),
}


def names(kernel):
    return {p: n for (p, _), n in zip(kernel.params, NAMES[kernel.name])}


# --- the backup kernel's stage-2 normalisation, as a fragment of the real PTX ---------------

BACKUP_PTX = "k/backup_kernel.ptx"
K9 = "backup_kernelILi9E"          # backup_kernel<9>: the instantiation the search uses (K = 9)


def round4(x):
    return (x + 3) & ~3


def offsets(A, K):
    """make_offsets(make_dims(A, K)) of backup_lane.cuh: float offsets in one warp's region."""
    Q = (A + 1) // 2
    KS = K if K & 1 else K + 1
    NP = (Q + 8) // 9
    QJ = round4(NP * 9)
    o, x = {}, 0
    for name, n in (("h", round4(A * KS)), ("w", round4(A)), ("ordw", 2 * round4(A)), ("vlist", round4(A)),
                    ("wv", round4(A)), ("pts", round4(K)), ("tq", QJ), ("wq", QJ)):
        o[name], x = x, x + n
    o["regionA"] = x
    return o


def entry(kernels, tag=K9):
    found = [k for name, k in kernels.items() if tag in name]
    if len(found) != 1:
        raise KeyError(tag)
    return found[0]


def normalise_values(nv, tiny=FLT_MIN, swap=False):
    """S.wv[v] after stage 2: tot > 0 ? wv[v] / max(tot, tiny) : 1 / max(nv, 1)."""
    t = at("tot", 0)
    good = gt(t, Const(0.0))
    uniform = symbolic.recip(Const(float(max(nv, 1))))   # 1 / max(nv, 1) in Lemma's normal form
    out = []
    for v in range(nv):
        share = divide(at("wv", v), maximum(t, Const(tiny)))
        out.append(where(good, uniform, share) if swap else where(good, share, uniform))
    return out
