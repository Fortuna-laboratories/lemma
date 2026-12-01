"""7. The gate: a candidate runs only if Bend accepts a proof that it equals the spec."""
import os

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, prove
import lemma.nn.functional as F

from conftest import HAVE_BEND, T, close

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed (looked in $LEMMA_BEND, PATH, ~/.bend/bin)")

HEAD = ("import Base\n"
        "import ./Prelude.bend as P\n"
        "import ./Lemmas.bend as Lem\n"
        "import ./LAWS.bend as L\n\n")
PROLOGUE = "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i >= {n}) return;\n"


def spec_fn(a, b):
    return (a + b) * a


def trace(fn=spec_fn, *args):
    c = lm.compile(fn)
    c(*(args or (lm.rand(3, 4), lm.rand(4))))
    return c.last


def ret_kernel(expr):
    return ("__global__ void ret(float* out, const float* a, const float* b) {\n" + PROLOGUE.format(n=12)
            + "    int r = i / 4;\n    int c = i % 4;\n"
            + f"    out[i] = {expr};\n}}\n")


FUSED = ret_kernel("(a[r * 4 + c] + b[c]) * a[r * 4 + c]")
SWAPPED = ret_kernel("(b[c] + a[r * 4 + c]) * a[r * 4 + c]")
DROPPED = ret_kernel("a[r * 4 + c] * a[r * 4 + c]")
WRONG_OPERAND = ret_kernel("(a[r * 4 + c] + b[c]) * b[c]")
DISTRIBUTED = ret_kernel("a[r * 4 + c] * a[r * 4 + c] + b[c] * a[r * 4 + c]")

# the two tensors as the laws name them: t(id, i0, i1, i2, i3)
A_ = "t(0n, v0, v1, 0n, 0n)"
B_ = "t(1n, v1, 0n, 0n, 0n)"
BY_REFL = "{==}"
BY_ADD_COMM = f"%add_comm({A_}, {B_}) : {{mul(add({A_}, {B_}), {A_}) == mul(_, {A_}) : R}}\n  {{==}}"
BY_DISTRIB = (f"%mul_comm({A_}, {B_}) : {{mul(add({A_}, {B_}), {A_}) == add(mul({A_}, {A_}), _) : R}}\n"
              f"  %distrib({A_}, {A_}, {B_}) : {{mul(add({A_}, {B_}), {A_}) == _ : R}}\n"
              f"  %mul_comm(add({A_}, {B_}), {A_}) : {{mul(add({A_}, {B_}), {A_}) == _ : R}}\n"
              "  {==}")


def proof_of(l: prove.Laws, body: str, name="ret") -> str:
    params = ", ".join(l.params + l.vars[name])
    return HEAD + f"def L.eq_{name}({params}):\n  {body}\n"


def gate(src, body, k=None):
    k = k or trace()
    cand = cuda.lift(src, k.ir)
    l = prove.laws(k.ir, cand)
    return prove.check(k.ir, cand, proof_of(l, body))


# -- the claim --------------------------------------------------------------------------------

def test_tensor_ids_match_the_proof_terms():
    """A_ and B_ above are what the generated laws call a and b."""
    k = trace()
    l = prove.laws(k.ir, cuda.lift(SWAPPED, k.ir))
    assert "#   0n  a[3, 4]" in l.text and "#   1n  b[4]" in l.text


def test_laws_for_a_verbatim_candidate():
    k = trace()
    cand = cuda.lift(cuda.emit(k.ir), k.ir)
    l = prove.laws(k.ir, cand)
    assert l.names == [] and l.identical == ["t0", "ret"]
    assert "law " not in l.text


def test_laws_for_a_fused_candidate():
    k = trace()
    l = prove.laws(k.ir, cuda.lift(SWAPPED, k.ir))
    assert l.names == ["eq_ret"] and l.identical == []
    assert l.vars == {"ret": ["v0", "v1"]}
    assert "law eq_ret:" in l.text
    assert "def S_t0(" in l.text and "def S_ret(" in l.text and "def C_ret(" in l.text
    assert "def C_t0(" not in l.text                      # the candidate has no t0
    # the spec's t0 is unfolded on the left, the candidate's equation is on the right
    assert f"add({A_}, {B_})" in l.text and f"mul(add({B_}, {A_}), {A_})" in l.text
    for name, _ in prove.AXIOMS:
        assert f"for ~{name}:" in l.text
    assert l.params[:10] == ["R", "add", "mul", "neg", "fn", "c", "t", "ix", "io", "n"]
    sk = prove.skeleton(l)
    assert "def L.eq_ret(" in sk and "?TODO" in sk


def test_laws_know_index_bounds_and_size_products():
    def f(a, y):
        return a.flatten(1).pick(y)

    k = trace(f, lm.rand(4, 3, 3), lm.tensor([0, 8, 2, 2]))
    src = ("__global__ void ret(float* out, const float* a, const int* y) {\n" + PROLOGUE.format(n=4)
           + "    out[i] = a[i * 9 + y[i]];\n}\n")
    cand = cuda.lift(src, k.ir)
    l = prove.laws(k.ir, cand)
    assert l.names == ["eq_ret"]
    assert "for ~lt_y:" in l.text and "index tensors, as ix(id, i0, i1):" in l.text
    assert k.ir.input("y").bound == 9
    assert "for ~sz_9_3_3:" in l.text                    # 9 == 3 * 3, the fact a proof about the merged axis needs
    assert "lt_y" in l.params and "sz_9_3_3" in l.params


def test_laws_refuse_what_they_cannot_state():
    k = trace()
    with pytest.raises(prove.Unsupported, match="does not compute ret"):
        prove.laws(k.ir, core.Program(k.ir.inputs, [k.ir.defs[0]], k.ir.outputs))
    k5 = trace(lambda a: a * 2.0, lm.rand(2, 2, 2, 2, 2))
    with pytest.raises(prove.Unsupported, match="5 axes"):
        prove.laws(k5.ir, k5.ir)
    r = prove.check(k5.ir, k5.ir, "")
    assert not r.ok and "unsupported" in r.reason


def test_laws_refuse_a_claimed_tensor_of_another_shape():
    k = trace()
    d = k.ir.get("ret")
    wrong = core.Def("ret", ("v0",), (12,), core.Read("a", (core.IBin("//", core.IVar("v0"), core.IConst(4)),
                                                         core.IBin("%", core.IVar("v0"), core.IConst(4)))))
    with pytest.raises(prove.Unsupported, match="shape"):
        prove.laws(k.ir, core.Program(k.ir.inputs, [wrong], k.ir.outputs))
    assert d.shape == (3, 4)


# -- screening (no Bend needed: these are refused before it runs) -------------------------------

def screened(body=BY_ADD_COMM, edit=lambda p: p):
    k = trace()
    cand = cuda.lift(SWAPPED, k.ir)
    l = prove.laws(k.ir, cand)
    return prove.check(k.ir, cand, edit(proof_of(l, body)))


def test_open_goal_is_refused():
    r = screened("?TODO")
    assert not r.ok and "open goals" in r.reason and r.laws == ["eq_ret"]


def test_named_hole_is_refused():
    r = screened("?goal")
    assert not r.ok and "`?`" in r.reason


def test_skeleton_is_refused():
    k = trace()
    cand = cuda.lift(SWAPPED, k.ir)
    r = prove.check(k.ir, cand, prove.skeleton(prove.laws(k.ir, cand)))
    assert not r.ok and "open goals" in r.reason


def test_unsafe_is_refused():
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "@unsafe\ndef L.eq_ret("))
    assert not r.ok and "@unsafe" in r.reason
    r = screened(edit=lambda p: p + "\n@unsafe\ndef loop(x: Nat) -> Nat:\n  loop(x)\n")
    assert not r.ok and "@unsafe" in r.reason


def test_unchecked_def_is_refused():
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "def L.eq_ret?("))
    assert not r.ok and "`?`" in r.reason
    r = screened(edit=lambda p: p + "\ndef helper?(x: Nat) -> Nat:\n  x\n")
    assert not r.ok and "`?`" in r.reason


def test_foreign_import_is_refused():
    for extra in ['import "libcheat.so" as C\n', "import 'cheat.js' as C\n", 'def s() -> String:\n  "ALL PROOFS CHECK"\n']:
        r = screened(edit=lambda p: p + "\n" + extra)
        assert not r.ok and "string or foreign-import" in r.reason, extra


def test_extra_import_is_refused():
    for extra in ["import ./Other.bend as O", "import ../Elsewhere.bend as E", "import Base as B",
                  "import ./LAWS.bend as M", "import   ./Cheat.bend   as   C"]:
        r = screened(edit=lambda p: p.replace("import Base\n", "import Base\n" + extra + "\n", 1))
        assert not r.ok and "may not" in r.reason, extra


def test_missing_laws_import_is_refused():
    r = screened(edit=lambda p: p.replace("import ./LAWS.bend as L\n", ""))
    assert not r.ok and "does not import ./LAWS.bend" in r.reason
    r = screened(edit=lambda p: p.replace("import ./LAWS.bend as L\n", "# import ./LAWS.bend as L\n"))
    assert not r.ok and "does not import ./LAWS.bend" in r.reason


def test_missing_law_def_is_refused():
    r = screened(edit=lambda p: HEAD)
    assert not r.ok and r.reason == "no proof of eq_ret"
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "def L.eq_other("))
    assert not r.ok and r.reason == "no proof of eq_ret"
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "def eq_ret("))
    assert not r.ok and r.reason == "no proof of eq_ret"
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "# def L.eq_ret("))
    assert not r.ok and r.reason == "no proof of eq_ret"


def test_empty_or_missing_proof_is_reported_as_no_proof():
    for empty in ("", "\n", "   \n\t\n"):
        r = screened(edit=lambda p: empty)
        assert not r.ok and r.reason == "no PROOF.bend (1 laws to prove)", repr(empty)
        assert r.laws == ["eq_ret"] and r.identical == [] and r.output == ""
    # a file with only comments is a file: it is told what it lacks
    r = screened(edit=lambda p: "# nothing yet\n")
    assert not r.ok and r.reason != "no PROOF.bend (1 laws to prove)"


def test_empty_proof_counts_the_laws():
    k = trace(lambda a: (F.softmax(a), a * 2.0 + 1.0), lm.rand(2, 5))
    src = (SOFTMAX_FUSED.replace("void ret(", "void ret0(")
           + "__global__ void ret1(float* out, const float* a) {\n" + PROLOGUE.format(n=10)
           + "    out[i] = 1.0f + a[i] * 2.0f;\n}\n")
    cand = cuda.lift(src, k.ir)
    r = prove.check(k.ir, cand, "")
    assert not r.ok and r.reason == "no PROOF.bend (2 laws to prove)" and r.laws == ["eq_ret0", "eq_ret1"]


MAIN_OR_IO = ["def main() -> Nat:\n  1n\n", "def Main() -> Nat:\n  1n\n", "def  main():\n  1n\n", "def\tmain() -> Nat:\n  1n\n",
              "def helper(x: IO) -> Nat:\n  1n\n", "def helper() -> IO(Nat):\n  wrap(1n)\n",
              "def helper() -> Nat:\n  do x\n", "def helper() -> Nat:\n  with IO:\n    1n\n"]


@pytest.mark.parametrize("extra", MAIN_OR_IO)
def test_main_or_io_is_refused(extra, monkeypatch):
    """A proof file only proves: nothing in it may be an entry point or perform effects.
    Refused by the screen, before Bend is run at all."""
    def no_bend(*a, **kw):
        raise AssertionError("bend must not run on a screened-out proof")

    monkeypatch.setattr(prove.subprocess, "run", no_bend)
    r = screened(edit=lambda p: p + "\n" + extra)
    assert not r.ok and r.reason == "the proof defines a main or uses IO; a proof only proves"
    assert prove.screen(HEAD + extra) == r.reason


def test_names_that_only_contain_main_or_do_pass_the_screen():
    for extra in ["def mainly() -> Nat:\n  1n\n", "def domain(x: Nat) -> Nat:\n  x\n", "def redo(x: Nat) -> Nat:\n  x\n",
                  "def remain(BIO: Nat) -> Nat:\n  BIO\n", "# def main() uses IO, do not\n"]:
        assert prove.screen(HEAD + extra) is None, extra


def test_bend_is_run_check_only(monkeypatch, tmp_path):
    """The proof is checked, never executed: `bend PROOF.bend --check-only`, in a directory holding
    exactly the prelude, the lemmas, the regenerated laws and the proof."""
    import subprocess
    calls = []

    def fake_run(argv, **kw):
        files = {}
        for name in sorted(os.listdir(kw["cwd"])):
            with open(os.path.join(kw["cwd"], name)) as fh:
                files[name] = fh.read()
        calls.append((list(argv), files))
        return subprocess.CompletedProcess(argv, 0, stdout="ALL PROOFS CHECK\n", stderr="")

    monkeypatch.setenv("LEMMA_BEND", "/somewhere/bend")
    monkeypatch.setattr(prove.subprocess, "run", fake_run)
    k = trace()
    cand = cuda.lift(SWAPPED, k.ir)
    l = prove.laws(k.ir, cand)
    proof = proof_of(l, BY_ADD_COMM)
    r = prove.check(k.ir, cand, proof)
    assert r.ok and r.reason == "ALL PROOFS CHECK"
    (argv, files), = calls
    assert argv == ["/somewhere/bend", "PROOF.bend", "--check-only"]
    assert sorted(files) == ["LAWS.bend", "Lemmas.bend", "PROOF.bend", "Prelude.bend"]
    assert files["PROOF.bend"] == proof and files["LAWS.bend"] == l.text


def test_no_bend_no_candidate(monkeypatch):
    monkeypatch.setenv("LEMMA_BEND", "/bin/false")
    r = screened()
    assert not r.ok and r.reason == "bend rejected the proof"
    monkeypatch.setenv("LEMMA_BEND", "/bin/true")       # exit status 0 alone is not a verdict
    r = screened()
    assert not r.ok


def test_verbatim_candidate_needs_no_proof(monkeypatch):
    monkeypatch.setenv("LEMMA_BEND", "/bin/false")
    k = trace()
    r = prove.check(k.ir, cuda.lift(cuda.emit(k.ir), k.ir), "")
    assert r.ok and r.laws == [] and r.identical == ["t0", "ret"]


# -- Bend ---------------------------------------------------------------------------------------------

@needs_bend
def test_fused_candidate_passes_by_computation():
    r = gate(FUSED, BY_REFL)
    assert r.ok and r.reason == "ALL PROOFS CHECK"
    assert r.laws == ["eq_ret"] and r.identical == []      # Bend really had something to check


@needs_bend
@pytest.mark.parametrize("src", [DROPPED, WRONG_OPERAND, SWAPPED, DISTRIBUTED],
                         ids=["dropped term", "wrong operand", "swapped operands", "distributed"])
def test_different_equation_fails_by_computation(src):
    r = gate(src, BY_REFL)
    assert not r.ok and r.reason == "bend rejected the proof"
    assert "SOME PROOFS FAIL" in r.output


@needs_bend
def test_swapped_operands_proven_with_add_comm():
    r = gate(SWAPPED, BY_ADD_COMM)
    assert r.ok, r.output
    assert r.laws == ["eq_ret"]


@needs_bend
def test_distributed_product_proven_with_ring_laws():
    r = gate(DISTRIBUTED, BY_DISTRIB)
    assert r.ok, r.output


@needs_bend
@pytest.mark.parametrize("src", [DROPPED, WRONG_OPERAND, DISTRIBUTED], ids=["dropped term", "wrong operand", "distributed"])
def test_a_proof_of_one_candidate_does_not_prove_another(src):
    r = gate(src, BY_ADD_COMM)
    assert not r.ok and "SOME PROOFS FAIL" in r.output
    r = gate(src if src is not DISTRIBUTED else SWAPPED, BY_DISTRIB)
    assert not r.ok


@needs_bend
def test_misapplied_axiom_fails():
    wrong = BY_ADD_COMM.replace(f"add_comm({A_}, {B_})", f"add_comm({A_}, {A_})")
    assert wrong != BY_ADD_COMM
    assert not gate(SWAPPED, wrong).ok
    wrong = BY_ADD_COMM.replace("add_comm(", "mul_comm(")
    assert not gate(SWAPPED, wrong).ok


@needs_bend
def test_comments_with_question_marks_are_fine():
    r = screened(edit=lambda p: p.replace("def L.eq_ret(", "# why does this hold? add is commutative\ndef L.eq_ret("))
    assert r.ok, r.reason


@needs_bend
def test_circular_proof_fails():
    k = trace()
    cand = cuda.lift(DROPPED, k.ir)
    l = prove.laws(k.ir, cand)
    args = ", ".join(l.params + l.vars["ret"])
    r = prove.check(k.ir, cand, proof_of(l, f"L.eq_ret({args})"))
    assert not r.ok and r.reason == "bend rejected the proof"
    assert "a call smaller than" in r.output            # refused by the termination check, not by a typo


@needs_bend
def test_assuming_a_helper_law_without_proving_it_fails():
    k = trace()
    cand = cuda.lift(DROPPED, k.ir)
    l = prove.laws(k.ir, cand)
    helper = "law anything:\n  for R: Data\n  for x: R\n  for y: R\n  {x == y : R}\n\n"
    body = f"anything(R, mul(add({A_}, {B_}), {A_}), mul({A_}, {A_}))"
    proof = proof_of(l, body).replace("def L.eq_ret(", helper + "def L.eq_ret(")
    r = prove.check(k.ir, cand, proof)
    assert not r.ok and r.reason == "bend rejected the proof"
    assert "unfilled law" in r.output and "anything" in r.output   # refused because the helper law is open


@needs_bend
def test_the_laws_come_from_the_programs_not_from_the_proof_directory():
    """check() regenerates the claim; a proof cannot bring an easier LAWS.bend with it."""
    k = trace()
    good = cuda.lift(FUSED, k.ir)
    bad = cuda.lift(DROPPED, k.ir)
    proof = proof_of(prove.laws(k.ir, good), BY_REFL)
    assert prove.check(k.ir, good, proof).ok
    assert not prove.check(k.ir, bad, proof).ok


SOFTMAX_FUSED = ("// lemma: shape 2 1\n"
                 "__global__ void denom(float* out, const float* a) {\n" + PROLOGUE.format(n=2)
                 + "    float s = 0.0f;\n    for (int k = 0; k < 5; k++) {\n        s += expf(a[i * 5 + k]);\n    }\n"
                 "    out[i] = s;\n}\n"
                 "__global__ void ret(float* out, const float* a, const float* denom) {\n" + PROLOGUE.format(n=10)
                 + "    out[i] = expf(a[(i / 5) * 5 + i % 5]) / denom[i / 5];\n}\n")


@needs_bend
def test_fused_softmax_with_a_temporary_and_a_sum():
    k = trace(lambda a: F.softmax(a), lm.rand(2, 5))
    assert len(k.ir.defs) == 3
    cand = cuda.lift(SOFTMAX_FUSED, k.ir)
    assert len(cand.defs) == 2
    l = prove.laws(k.ir, cand)
    assert l.names == ["eq_ret"] and "P.sum(" in l.text and "def C_denom(" in l.text
    r = prove.check(k.ir, cand, proof_of(l, BY_REFL))
    assert r.ok, r.output
    # one loop iteration short, or the wrong row's denominator: not the same function
    for old, new in [("k < 5;", "k < 4;"), ("denom[i / 5]", "denom[0]")]:
        assert SOFTMAX_FUSED.count(old) == 1
        bad = cuda.lift(SOFTMAX_FUSED.replace(old, new), k.ir)
        r = prove.check(k.ir, bad, proof_of(prove.laws(k.ir, bad), BY_REFL))
        assert not r.ok, (old, new)


# -- end to end: the cache directory ------------------------------------------------------------------

def install(k, candidate=None, proof=None):
    if candidate is not None:
        with open(os.path.join(k.dir, "candidate.cu"), "w") as f:
            f.write(candidate)
    if proof is not None:
        with open(os.path.join(k.dir, "PROOF.bend"), "w") as f:
            f.write(proof)


def run_with(candidate, body, rng):
    """Trace once to learn the directory, drop the files in, and compile the same function again."""
    k0 = trace()
    cand_proof = None
    if body is not None:
        cand_proof = proof_of(prove.laws(k0.ir, cuda.lift(candidate, k0.ir)), body)
    install(k0, candidate, cand_proof)
    f = lm.compile(spec_fn)
    results = []
    for _ in range(3):
        a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
        results.append((f(T(a), T(b)).numpy(), (a + b) * a))
    assert f.last.dir == k0.dir
    return f, results


@needs_bend
def test_proven_candidate_is_installed(rng):
    f, results = run_with(SWAPPED, BY_ADD_COMM, rng)
    assert f.status == "verified", f.last.detail
    assert f.last.executor is not None and f.last.candidate is not None
    assert len(f.last.candidate.defs) == 1
    for got, want in results:
        np.testing.assert_allclose(got, want, rtol=1e-12)
    files = set(os.listdir(f.last.dir))
    assert {"spec.lm", "spec.cu", "candidate.cu", "candidate.lm", "PROOF.bend", "LAWS.bend", "report.txt"} <= files
    with open(os.path.join(f.last.dir, "report.txt")) as fh:
        report = fh.read()
    assert "ALL PROOFS CHECK" in report and "status: verified" in report


@needs_bend
def test_fused_candidate_is_installed(rng):
    f, results = run_with(FUSED, BY_REFL, rng)
    assert f.status == "verified"
    for got, want in results:
        np.testing.assert_allclose(got, want, rtol=1e-12)


@needs_bend
@pytest.mark.parametrize("src,body", [(DROPPED, BY_REFL), (DROPPED, BY_ADD_COMM), (WRONG_OPERAND, BY_REFL),
                                      (SWAPPED, BY_REFL), (SWAPPED, "?TODO")],
                         ids=["dropped", "dropped+add_comm", "wrong operand", "swapped unproven", "swapped todo"])
def test_unproven_candidate_never_runs(rng, src, body):
    f, results = run_with(src, body, rng)
    assert f.status == "reference" and "candidate not proven" in f.last.detail
    assert f.last.executor is None and f.last.candidate is None
    for got, want in results:                    # the function still computes what is written
        np.testing.assert_allclose(got, want, rtol=1e-12)


def test_candidate_without_a_proof_never_runs(rng):
    f, results = run_with(DROPPED, None, rng)
    assert f.status == "reference" and "candidate not proven" in f.last.detail
    assert f.last.executor is None
    for got, want in results:
        np.testing.assert_allclose(got, want, rtol=1e-12)
    assert f.last.detail == "candidate not proven: no PROOF.bend (1 laws to prove)"
    files = set(os.listdir(f.last.dir))
    assert {"LAWS.bend", "PROOF.skeleton.bend", "candidate.lm"} <= files and "PROOF.bend" not in files
    with open(os.path.join(f.last.dir, "report.txt")) as fh:
        assert "status: reference (candidate not proven: no PROOF.bend (1 laws to prove))" in fh.read()


def test_empty_proof_file_is_reported_like_a_missing_one(rng):
    k0 = trace()
    install(k0, DROPPED, "\n")
    f = lm.compile(spec_fn)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
    close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "reference" and f.last.detail == "candidate not proven: no PROOF.bend (1 laws to prove)"


def test_skeleton_is_written_on_every_run(rng):
    """PROOF.skeleton.bend always states the current laws: it is rewritten whenever a candidate is
    looked at, whether or not a PROOF.bend is there, and whatever happened to the old skeleton."""
    k0 = trace()
    path = os.path.join(k0.dir, "PROOF.skeleton.bend")
    assert not os.path.exists(path)                       # no candidate, no laws, no skeleton
    install(k0, SWAPPED)
    want = prove.skeleton(prove.laws(k0.ir, cuda.lift(SWAPPED, k0.ir)))
    assert "def L.eq_ret(" in want and "?TODO" in want

    def run():
        f = lm.compile(spec_fn)
        a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
        close(f(T(a), T(b)), (a + b) * a)
        assert f.last.dir == k0.dir
        with open(path) as fh:
            return f, fh.read()

    f, got = run()                                        # no proof yet
    assert got == want and "no PROOF.bend" in f.last.detail
    with open(path, "w") as fh:
        fh.write("stale\n")
    install(k0, proof=want)                               # a proof file exists now (the skeleton itself: refused)
    f, got = run()
    assert got == want and "open goals" in f.last.detail and f.status == "reference"
    os.remove(path)
    f, got = run()
    assert got == want
    # a different candidate has different laws, and the skeleton follows
    install(k0, FUSED + "// lemma: shape 12\n__global__ void extra(float* out, const float* b) {\n" + PROLOGUE.format(n=12)
            + "    out[i] = b[i % 4];\n}\n")
    f, got = run()
    assert got == want                                    # same claimed tensor, same law to fill


@needs_bend
def test_skeleton_is_written_next_to_an_accepted_proof(rng):
    k0 = trace()
    l = prove.laws(k0.ir, cuda.lift(SWAPPED, k0.ir))
    install(k0, SWAPPED, proof_of(l, BY_ADD_COMM))
    f = lm.compile(spec_fn)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
    close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "verified", f.last.detail
    with open(os.path.join(k0.dir, "PROOF.skeleton.bend")) as fh:
        assert fh.read() == prove.skeleton(l)


@needs_bend
@pytest.mark.parametrize("extra", MAIN_OR_IO[:2])
def test_a_correct_proof_with_a_main_never_installs_the_candidate(rng, extra):
    k0 = trace()
    l = prove.laws(k0.ir, cuda.lift(SWAPPED, k0.ir))
    install(k0, SWAPPED, proof_of(l, BY_ADD_COMM) + "\n" + extra)
    f = lm.compile(spec_fn)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
    close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "reference" and "defines a main or uses IO" in f.last.detail
    assert f.last.executor is None and f.last.candidate is None


def test_candidate_outside_the_subset_never_runs(rng):
    bad = FUSED.replace("    out[i] =", "    out[0] = 0.0f;\n    out[i] =")
    k0 = trace()
    install(k0, bad, "")
    f = lm.compile(spec_fn)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
    for _ in range(2):
        close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "reference" and "rejected by the front-end" in f.last.detail
    assert f.last.executor is None


def test_accepted_candidate_that_computes_other_numbers_is_never_installed(rng, monkeypatch):
    """Defence in depth: even with a verdict from the gate (here a forged one, for a candidate
    that drops a term), the candidate is run on the first call's inputs and compared with what
    the function returned before it may be installed."""
    monkeypatch.setattr(prove, "check", lambda spec, cand, proof, **kw: prove.Result(True, "ALL PROOFS CHECK", ["eq_ret"], []))
    k0 = trace()
    install(k0, DROPPED, "")
    f = lm.compile(spec_fn)
    for _ in range(3):
        a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
        close(f(T(a), T(b)), (a + b) * a)
    assert f.last.dir == k0.dir
    assert f.status == "reference" and "disagree with the reference numerically" in f.last.detail
    assert f.last.executor is None
    with open(os.path.join(f.last.dir, "report.txt")) as fh:
        assert "NUMERIC MISMATCH against the reference: ret differs" in fh.read()
    # the same forged verdict for a candidate that does compute the function installs it
    k1 = trace(spec_fn, lm.rand(2, 4), lm.rand(4))
    install(k1, FUSED.replace("i >= 12", "i >= 8"), "")
    g = lm.compile(spec_fn)
    a, b = rng.normal(size=(2, 4)), rng.normal(size=(4,))
    close(g(T(a), T(b)), (a + b) * a)
    assert g.last.dir == k1.dir and g.status == "verified" and g.last.executor is not None


def test_verbatim_candidate_is_installed_without_a_proof(rng, monkeypatch):
    monkeypatch.setenv("LEMMA_BEND", "/bin/false")
    k0 = trace()
    with open(os.path.join(k0.dir, "spec.cu")) as fh:
        install(k0, fh.read())
    f = lm.compile(spec_fn)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4,))
    for _ in range(2):
        close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "verified" and f.last.executor is not None


@needs_bend
def test_a_proof_for_other_shapes_is_not_reused(rng):
    """Each shape specialization has its own directory, claim and proof."""
    f, _ = run_with(SWAPPED, BY_ADD_COMM, rng)
    assert f.status == "verified"
    a, b = rng.normal(size=(2, 4)), rng.normal(size=(4,))
    close(f(T(a), T(b)), (a + b) * a)
    assert f.status == "reference" and f.last.detail == "no candidate"
