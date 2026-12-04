"""An online softmax: a loop over the keys that carries a running maximum m, a running sum
l and a running output o, rescaling both by exp(m_old - m_new) whenever the maximum grows,
and divides once at the end. The spec writes the softmax as written in the textbook: the
maximum, the exponentials, their sum, the weights, the weighted sum.

The reader reads the three floats as recurrences, l and o reading m (one way only). The
proof writer finds their closed forms: m is the maximum of the first t scores, and l and
o are sums of exp(s_j - m[t]): that holds whatever m is, since the exponentials of m cancel
(exp(a) exp(b) = exp(a + b)). With m started at the first score, as the spec's maximum is,
the two sides then meet.

The kernels are written by hand, so they are read and proved on the CPU only.
"""
import numpy as np
import pytest

from lemma import clang, core, kernels, prove
from lemma.core import Add, Def, Fn, IConst, IVar, Input, Max, Mul, Neg, Program, Read, Sum

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
N = 80                                         # longer than the reader executes iteration by iteration


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")


def spec(n=N):
    j = IVar("j")
    return Program([Input("s", (n,)), Input("v", (n,))], [
        Def("m", (), (), Max("j", n, Read("s", (j,)), Read("s", (IConst(0),)))),
        Def("e", ("j",), (n,), Fn("exp", Add(Read("s", (j,)), Neg(Read("m", ()))))),
        Def("l", (), (), Sum("j", n, Read("e", (j,)))),
        Def("p", ("j",), (n,), Mul(Read("e", (j,)), Fn("recip", Read("l", ())))),
        Def("ret", ("i",), (1,), Sum("j", n, Mul(Read("p", (j,)), Read("v", (j,)))))], ["ret"])


ONLINE = f"""\
// lemma: launch f grid 1 block 1
__global__ void f(float* ret, const float* s, const float* v) {{
    float m = s[0];
    float l = 0.0f;
    float o = 0.0f;
    for (int j = 0; j < {N}; j++) {{
        float mn = fmaxf(m, s[j]);
        float sc = expf(m - mn);
        float e = expf(s[j] - mn);
        l = l * sc + e;
        o = o * sc + e * v[j];
        m = mn;
    }}
    ret[0] = o / l;
}}
"""


def run(cand, p):
    rng = np.random.default_rng(0)
    data = {"s": rng.normal(size=N) * 0.3, "v": rng.normal(size=N)}
    return float(np.abs(core.run(cand, data)["ret"] - core.run(p, data)["ret"]).max())


def test_an_online_softmax_is_read_as_three_recurrences():
    cand, _ = kernels.lift(ONLINE, spec())
    assert cand.text().count("recur(") == 3
    assert run(cand, spec()) < 1e-5


def test_an_online_softmax_is_proved(strict):
    cand, _ = kernels.lift(ONLINE, spec())
    r = prove.check(spec(), cand)
    assert r.ok and r.claim, r.reason
    assert r.claim.count("K.Rec{") == 3


WRONG = {
    "the output is not rescaled": ("o = o * sc + e * v[j];", "o = o + e * v[j];"),
    "the sum starts at one": ("float l = 0.0f;", "float l = 1.0f;"),
    "the new term is taken against the old maximum": ("float e = expf(s[j] - mn);", "float e = expf(s[j] - m);"),
    "the sum is rescaled the wrong way": ("float sc = expf(m - mn);", "float sc = expf(mn - m);"),
    "a value is weighted twice": ("o = o * sc + e * v[j];", "o = o * sc + e * v[j] * 2.0f;"),
}


@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_online_softmax_is_refused(what, strict):
    old, new = WRONG[what]
    assert ONLINE.count(old) == 1
    cand, _ = kernels.lift(ONLINE.replace(old, new), spec())
    assert run(cand, spec()) > 1e-3
    r = prove.check(spec(), cand)
    assert not r.ok and r.claim is None


def test_floats_whose_updates_read_each_other_are_refused():
    text = ONLINE.replace("        m = mn;\n", "        m = mn + 0.0f * l;\n")
    with pytest.raises(clang.Reject, match="read each other"):
        kernels.lift(text, spec())
