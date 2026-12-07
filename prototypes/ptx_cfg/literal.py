"""Keep, beside each integer's exact value, the tree of instructions that computed it, and
collect every such tree a kernel's paths compute (for bitproof.py)."""
from __future__ import annotations

import re

import sem
import symbolic
from symbolic import I


def name(v: str) -> str:
    return re.sub(r"\W", "_", {"@": "p", "&": "s"}.get(v[0], "") + v[1:] if v[0] in "@&" else v)


def of_poly(p) -> tuple:
    out = None
    for mono, c in sorted(p.terms, key=lambda t: t[0] == ()):
        t = ("c", c)
        for a in mono:
            if a.kind == "var":
                at = ("var", name(a.name))
            else:
                at = ("div" if a.kind == "div" else "mod", of_poly(a.arg), a.c)
            t = at if t == ("c", 1) else ("mul", at, t)
        if c < 0:
            raise symbolic.Unknown("negative coefficient in a natural-number certificate")
        out = t if out is None else ("add", out, t)
    return out if out is not None else ("c", 0)


def tree(x: I):
    return x.t if x.t is not None else of_poly(x.p)


class LitTerms(symbolic.Terms):
    def __init__(self, ranges):
        super().__init__(ranges)
        self.results = {}

    def iconst(self, v, w):
        if v < 0:
            raise symbolic.Unknown("negative immediate in a natural-number certificate")
        return I(super().iconst(v, w).p, w, ("c", v))

    def iop(self, name_, ty, args, mods=()):
        out = super().iop(name_, ty, args, mods)
        w = sem.WIDTH[ty]
        a = [tree(x) for x in args]
        signed = ty in sem.SIGNED
        def k(i):
            v = args[i].p.const()
            if v is None:
                raise symbolic.Unknown("a shift by a variable")
            return v
        if name_ == "add": t = ("add", a[0], a[1])
        elif name_ == "mul" and "wide" in mods:
            t = ("mul", ("sext", a[0]) if signed else a[0], ("sext", a[1]) if signed else a[1])
            return self._keep(I(out.p, out.w, t))
        elif name_ == "mul": t = ("mul", a[0], a[1])
        elif name_ == "mad": t = ("add", ("mul", a[0], a[1]), a[2])
        elif name_ == "shl": t = ("shl", a[0], k(1))
        elif name_ == "shr": t = ("shr", a[0] if not signed else ("sext", a[0]), k(1))
        elif name_ == "and":
            m = args[1].p.const()
            t = ("and", a[0], m) if m is not None else ("and?", a[0], a[1])
        elif name_ == "or": t = ("or", a[0], a[1])
        else:
            t = (name_ + "?",) + tuple(a)
        if name_ in ("add", "mul", "mad", "shl") and w == 32:
            t = ("wrap", t)
        return self._keep(I(out.p, out.w, t))

    def cvt(self, to, frm, a, mods=()):
        out = super().cvt(to, frm, a, mods)
        if not isinstance(out, I):          # a float conversion: a real, no integer tree
            return out
        t = tree(a)
        if frm in sem.SIGNED and sem.WIDTH[to] > sem.WIDTH[frm]:
            t = ("sext", t)
        return self._keep(I(out.p, out.w, t))

    def _keep(self, x):
        if self.results.setdefault(x.t, x.p) != x.p:
            raise symbolic.Unknown("one literal tree produced different index polynomials")
        return x
