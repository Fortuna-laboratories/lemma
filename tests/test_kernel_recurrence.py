"""Kernel.bend's recurrence, pinned in Bend itself, with no Python between.

`K.Rec{base, step, before}` is a tensor whose first index counts rows: row 0 is `base`,
and row p + 1 is `step`, read with p, the row before, as its first index variable; there
`K.Local{0n, at}` is row p of the same tensor and `K.Local{1n+j, at}` the definition j
places below. These tests state small claims over it by hand: what its rows are, that a
claim about every row is proved by induction on the row, and that a wrong one is refused.
"""
import shutil
import subprocess

import pytest

from lemma import prove

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")

A = prove.PRE_ARGS
FOR = "\n".join(f"  for ~{a}: {ty}" for a, ty in prove.PRE)
PARAMS = ", ".join(a for a, _ in prove.PRE)
X = "K.Input{0n, K.ICons{K.IVar{0n}, K.INil{}}}"            # x at the first index variable
PREV = "K.Local{0n, K.INil{}}"                               # in a step: the row before


def check(tmp_path, text) -> tuple[bool, str]:
    for name in ("Prelude.bend", "Kernel.bend"):
        shutil.copy(f"{prove.HERE}/bend/{name}", tmp_path)
    (tmp_path / "T.bend").write_text("import Base\nimport ./Kernel.bend as K\n\n" + text)
    r = subprocess.run([prove.bend_binary(), "T.bend", "--check-only"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=120)
    out = r.stdout + r.stderr
    return "ALL PROOFS CHECK" in r.stdout and "SOME PROOFS FAIL" not in out, out


def running(base="K.Const{1n}", step=f"K.Add{{{PREV}, {X}}}") -> str:
    """s[0] = base, s[p + 1] = s[p] + x[p]."""
    return f"def system() -> K.Defs:\n  K.Rec{{{base}, {step}, K.End{{}}}}\n\n"


def row(k: str, value: str) -> str:
    return (f"law row:\n{FOR}\n  {{K.value({A}, system(), 0n, [{k}]) == {value} : R}}\n\n"
            f"def row({PARAMS}):\n  {{==}}\n")


def test_the_laws_hold_for_programs_with_recurrences(tmp_path):
    ok, out = check(tmp_path, "")
    assert ok, out
    kernel = (tmp_path / "Kernel.bend").read_text()
    for stated in ("Rec{base: Exp, step: Exp, before: Defs}", "law under_ext:", "law scan_ext:", "law ext:",
                   "law climb:", "law solves:", "def below_row("):
        assert stated in kernel
    assert "?" not in "\n".join(line.split("#")[0] for line in kernel.splitlines()) and "@unsafe" not in kernel


def test_row_zero_is_the_base_and_a_step_reads_the_row_before(tmp_path):
    ok, out = check(tmp_path, running() + row("0n", "c(1n)"))
    assert ok, out
    # row 2 is ((base + x[0]) + x[1]): each step reads x at the row before it
    ok, out = check(tmp_path, running() + row("2n", "add(add(c(1n), t(0n, [0n])), t(0n, [1n]))"))
    assert ok, out
    # ... and not at its own row
    ok, out = check(tmp_path, running() + row("2n", "add(add(c(1n), t(0n, [1n])), t(0n, [2n]))"))
    assert not ok and "SOME PROOFS FAIL" in out
    # the base is not a step
    ok, out = check(tmp_path, running() + row("0n", "add(c(1n), t(0n, [0n]))"))
    assert not ok


def test_a_step_reads_the_definitions_below_one_place_further(tmp_path):
    """Under a recurrence, in a step, place 0 is the row before and place 1 the definition
    below; in its base, as in any definition, place 0 is the definition below."""
    below = f"K.Def{{K.Mul{{{X}, {X}}}, K.End{{}}}}"                 # sq[i] = x[i] * x[i]
    at = "K.ICons{K.IVar{0n}, K.INil{}}"
    system = (f"def system() -> K.Defs:\n  K.Rec{{K.Local{{0n, {at}}}, "
              f"K.Add{{{PREV}, K.Local{{1n, {at}}}}}, {below}}}\n\n")
    sq = "mul(t(0n, [{0}]), t(0n, [{0}]))"
    ok, out = check(tmp_path, system + row("0n", sq.format("0n")))
    assert ok, out
    ok, out = check(tmp_path, system + row("1n", f"add({sq.format('0n')}, {sq.format('0n')})"))
    assert ok, out


SUM_AGAINST_RECURRENCE = """\
def system() -> K.Defs:
  # 0n: s[0] = {base}, s[p + 1] = s[p] + x[p]
  K.Rec{{{base}, K.Add{{{prev}, {x}}},
  # 1n: the sum of the first k terms of x
  K.Def{{K.Sum{{K.IVar{{0n}}, K.Const{{0n}}, {x}}},
  K.End{{}}}}}}

law same:
{quantified}
  for +k: Nat
  {{K.value({args}, system(), 1n, [k]) == K.value({args}, system(), 0n, [k]) : R}}

def same({params}, k):
  match k:
    case 0n:
      {{==}}
    case 1n+p:
      +s = K.value({args}, system(), 1n, [p])
      %same({args}, p) : {{add(s, t(0n, [p])) == add(_, t(0n, [p])) : R}}
      {{==}}
"""


@pytest.mark.parametrize("base, proved", [("K.Const{0n}", True), ("K.Const{1n}", False)])
def test_a_claim_about_every_row_is_proved_by_induction_on_the_row(tmp_path, base, proved):
    text = SUM_AGAINST_RECURRENCE.format(base=base, prev=PREV, x=X, quantified=FOR, args=A, params=PARAMS)
    ok, out = check(tmp_path, text)
    assert ok is proved, out


def test_without_the_induction_hypothesis_the_step_is_not_proved(tmp_path):
    text = SUM_AGAINST_RECURRENCE.format(base="K.Const{0n}", prev=PREV, x=X, quantified=FOR, args=A, params=PARAMS)
    cut = text.replace(text[text.index("      +s ="):text.rindex("      {==}")], "")
    assert cut != text
    ok, out = check(tmp_path, cut)
    assert not ok
