"""Untrusted: peel a sum of a + 1 terms again and again (8 * m + 1 + 1 + 1 -> ... -> 8 * m)."""
from lemma import autoprove

_peel = autoprove._Prover.peel


def peel_all(self, x):
    new, p = _peel(self, x)
    if p is None:
        return x, None
    newer, q = peel_all(self, new)
    if q is None:
        return new, p
    return newer, self.chain([x, new, newer], [p, q])


autoprove._Prover.peel = peel_all
