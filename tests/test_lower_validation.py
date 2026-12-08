"""Whole-tensor operational semantics and translation validation through the real compiler."""
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

import lemma as lm
from examples import neurons, running, transformer
from lemma import control, control_frontend, core, kernels, loops, lower_claim, lower_glue, lower_verify, prove, verify
from lemma.compiler import Compiled, Kernel
from lemma.control import Bind, Expr
from lemma.control_compile import ControlKernel
from lemma.core import Add, Const, Def, IBin, IConst, Input, IVar, Prev, Program, Read, Scan, Sum
from lemma.lower_claim import LoweringCandidate
from lemma.source import Unsupported
import test_loops as legacy
import test_neurons as neuron_kernels


BEND = Path(prove.HERE) / "bend"


def running_sum(x, acc):
    outputs = []
    for row in x:
        acc = acc + row
        outputs.append(acc)
    return tuple(outputs)


def commuted(x, acc):
    out = []
    for row in x:
        acc = row + acc
        out.append(acc)
    return tuple(out)


def augmented(x, acc):
    out = []
    for row in x:
        acc += row
        out.append(acc)
    return tuple(out)


def indexed(x, acc):
    out = []
    for t in range(x.shape[0]):
        acc = acc + x[t]
        out.append(acc)
    return tuple(out)


def temporaries(x, acc):
    total = acc
    out = []
    for t in range(0, x.shape[0]):
        row = x[t]
        updated = row + total
        total = updated
        out.append(updated)
    return tuple(out)


def exclusive(x, acc):
    out = []
    for row in x:
        out.append(acc)
        acc = acc + row
    return tuple(out)


def exclusive_indexed(x, acc):
    out = []
    for t in range(x.shape[0]):
        old = acc
        acc += x[t]
        out.append(old)
    return tuple(out)


def with_seed(x, a, b):
    acc = a + b
    out = []
    for row in x:
        acc = row + acc
        out.append(acc)
    return tuple(out)


def flat(x, acc):
    return x + acc


def inputs(shape):
    x = np.arange(np.prod(shape), dtype=float).reshape(shape) % 7 - 2
    acc = np.arange(np.prod(shape[1:], dtype=int), dtype=float).reshape(shape[1:]) + 3
    return {"x": lm.tensor(x), "acc": lm.tensor(acc)}


def capture(fn, bound):
    return control_frontend.capture(fn, bound, [])


def proposed(fn, bound):
    cap = capture(fn, bound)
    interpreter = ControlKernel(fn, cap, None)
    candidate = lm.compile(fn)._propose_lowering(cap, interpreter, bound, [], normalize=True)
    return cap.program, candidate


def check_rows(rows, bound):
    assert type(rows) is tuple and len(rows) == bound["x"].shape[0]
    want = bound["acc"].numpy() + np.cumsum(bound["x"].numpy(), axis=0)
    np.testing.assert_array_equal(np.stack([r.numpy() for r in rows]), want)


def checked(compiled):
    k = compiled.last
    assert isinstance(k, Kernel) and k.lowering == "checked", k.detail
    assert k.lowering_claim and "law preserves:" in k.lowering_claim
    assert k.lowering_certificate.startswith(lower_verify.LOWER_MARK)
    assert "def C.preserves(" in k.lowering_certificate
    return k


def assert_lowering_rejected(fn, bound, reason):
    compiled = lm.compile(fn)
    with pytest.raises(verify.Rejected, match=reason) as err:
        compiled(**bound)
    kernel = err.value.kernel
    assert kernel.status == "rejected" and "tensor IR" in kernel.detail
    assert str(err.value) == f"{fn.__name__}: {kernel.detail}"
    assert compiled.last is None and not compiled.kernels


def test_stock_lowering_semantics_checks():
    src = (BEND / "Lower.bend").read_text()
    assert "?" not in src and "@unsafe" not in src
    for name in ("shift_succ", "shift_zero", "loop_collect", "run_collect", "lt_one_zero", "lt_one_zero_n"):
        assert f"law {name}:" in src and f"def {name}(" in src
    ok, output = prove._bend(BEND, "Lower.bend", 60)
    assert ok, output


@pytest.mark.parametrize("fn", [running_sum, indexed, exclusive, exclusive_indexed])
def test_srun_executes_the_control_program(fn, tmp_path):
    """Both coordinates of each row, for every length, using a concrete U32 model."""
    bound = {"x": lm.ones(6, 2), "acc": lm.ones(2)}
    program = capture(fn, bound).program
    _, candidate = proposed(running_sum, bound)
    stated = lower_claim.claim(program, bound, {}, candidate)
    assert lower_claim.supports_checked_lowering(program, bound, {})
    for name in ("Prelude.bend", "Kernel.bend", "Loop.bend", "Lower.bend"):
        shutil.copy(BEND / name, tmp_path)
    (tmp_path / "SOURCE.bend").write_text(stated.text.split("law preserves:")[0])
    sizes = [1, 2, 4, 6]
    runs = ", ".join(f"out(~{n}n, {v}n)" for n in sizes for v in range(2))
    (tmp_path / "RUN.bend").write_text(f"""import Base
import ./SOURCE.bend as C
import ./Kernel.bend as K
import ./Loop.bend as L
import ./Lower.bend as Lw

def num(i: Nat) -> U32:
  match i:
    case 0n: 0
    case 1n+p: (1 + num(p) : U32)

def add32(a: U32, b: U32) -> U32:
  (a + b : U32)

def tensor(id: Nat, at: +List<Nat>) -> U32:
  match id at:
    case 0n Con{{j, rest}}: (3 * num(j) + num(K.get(rest, 0n)) + 1 : U32)
    case 1n+p Con{{v, rest}}: (8 + num(v) : U32)
    case id Nil{{}}: 0

def out(~n: Nat, v: Nat) -> L.Hist<U32>:
  Lw.srun(~U32, ~add32, ~U32.mul, ~(+x => U32.sub(0, x)), ~(+code => +x => x),
          ~(id => 0), ~tensor, ~(id => n), C.source(), [v])

def main() -> List<L.Hist<U32>>:
  [{runs}]
""")
    run = subprocess.run([prove.bend_binary(), "RUN.bend"], cwd=tmp_path, text=True, capture_output=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    want = []
    for n in sizes:
        x = lm.tensor(3 * np.arange(n)[:, None] + np.arange(2)[None, :] + 1.)
        rows = control.run(control.lower(program), (x, lm.tensor([8., 9.])), {})
        assert type(rows) is tuple and len(rows) == n
        for v in range(2):
            history = "Loop.Empty{}"
            for row in rows:
                history = f"Loop.Snoc{{{history}, {int(row.numpy()[v])}}}"
            want.append(history)
    assert run.stdout.strip().splitlines()[-1] == "[" + ", ".join(want) + "]"


@pytest.mark.parametrize("fn,shape", [
    (running_sum, (1, 3)), (running_sum, (4, 3)), (running_sum, (9, 3)), (running_sum, (70, 3)),
    (running_sum, (1,)), (running_sum, (4,)), (running_sum, (4, 2, 3)),
    (running_sum, (4, 1, 3)), (running_sum, (1, 1, 3)), (indexed, (4, 1, 1)),
    (commuted, (4, 3)), (augmented, (4, 3)), (indexed, (4, 3)), (temporaries, (4, 3)),
])
def test_compiled_inclusive_sum(fn, shape):
    bound = inputs(shape)
    compiled = lm.compile(fn)
    check_rows(compiled(**bound), bound)
    k = checked(compiled)
    assert k.ir == k.spec
    if shape[0] > 1:
        assert "Lw.run_collect(" in k.lowering_certificate
    if 1 in shape[1:]:
        assert "Lw.lt_one_zero_n(" in k.lowering_certificate


def test_the_induction_proof_is_independent_of_large_lengths():
    proofs = []
    for n in (70, 7000):
        bound = inputs((n, 3))
        p, cand = proposed(running_sum, bound)
        r = lower_verify.check(p, bound, {}, cand)
        assert r.ok and r.claim, (r.reason, r.output)
        proofs.append(r.certificate)
    assert proofs[0] == proofs[1]


def alternative(shape, form, *, renamed=True):
    """Another producer. It only shares the argument bindings with loops.lower."""
    seq, seed, out = ("seq", "init", "answer") if renamed else ("x", "acc", "ret")
    vs = tuple(f"v{i}" for i in range(len(shape)))
    idx = tuple(map(IVar, vs))
    j, *at = idx
    last = IBin("+", j, IConst(1))
    inputs_ = [Input(seed, shape[1:]), Input(seq, shape)]
    base, row = Read(seed, tuple(at)), Read(seq, idx)
    defs = []
    if form.startswith("sum"):
        summand = Read(seq, (IVar("k"), *at))
        prefix = Sum("k", last, summand, base if form == "sum" else Const(0.))
        body = prefix
        if form == "sum outside":
            body = Add(base, prefix)
        if form == "sum first":
            body = Add(prefix, base)
    else:
        defs += [Def("current", vs, shape, row),
                 Def("s", vs, (shape[0] + 1, *shape[1:]), Scan(base, Add(Read("current", idx), Prev(tuple(at)))))]
        if form == "reassociated":
            # A cancelling pair survives normalization. Proving the output uses the group laws.
            body = Add(Read("s", idx), Add(Add(row, row), core.Neg(row)))
        elif form == "commuted":
            body = Add(Read("current", idx), Read("s", idx))
        else:
            body = Read("s", (j if form == "previous" else last, *at))
    defs += [Def("result", vs, shape, body), Def(out, vs, shape, Read("result", idx))]
    p = core.normalize(core.live(Program(inputs_, defs, [out])))
    return LoweringCandidate(p, [("arg", "acc"), ("arg", "x")], [("ret", 0)], "one", shape[0])


@pytest.mark.parametrize("form", ["post-state", "commuted", "reassociated", "sum", "sum outside", "sum first"])
@pytest.mark.parametrize("shape", [(1, 1, 3), (4, 3), (70, 1, 3)])
def test_a_replacement_producer_can_prove_the_lowering(form, shape, monkeypatch):
    bound = inputs(shape)
    candidate = alternative(shape, form)
    def propose(self, general, interpreter, bound, cells, *, normalize):
        assert normalize
        return candidate
    monkeypatch.setattr(Compiled, "_propose_lowering", propose)
    monkeypatch.setattr(loops, "lower", lambda *a: pytest.fail("the source reader called loops.lower"))
    compiled = lm.compile(running_sum)
    check_rows(compiled(**bound), bound)
    k = checked(compiled)
    assert k.ir == candidate.program and k.spec.outputs == ["answer"]


def test_scan_selection_checks_the_recurrence_even_with_a_hint():
    bound = inputs((4, 3))
    p = capture(running_sum, bound).program
    cand = alternative((4, 3), "commuted")
    ir = cand.program
    scan = ir.get("s")
    decoy = replace(scan, name="other", body=Scan(Const(0.), scan.body.step))
    # This producer only needs four recurrence rows: it computes its last update in the output.
    defs = list(ir.defs)
    i = defs.index(scan)
    defs[i:i+1] = [decoy, replace(scan, shape=(4, 3))]
    cand = replace(cand, program=Program(ir.inputs, defs, ir.outputs), hints={"scan": "other"})
    r = lower_verify.check(p, bound, {}, cand)
    assert r.ok and r.claim, (r.reason, r.output)


CUDA = """// lemma: size n x 0
// lemma: launch running grid 1 block 3
__global__ void running(float* ret, const float* x, const float* acc, int n) {
    int c = threadIdx.x;
    float s = acc[c];
    for (int t = 0; t < n; t++) {
        s = s + x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
}
"""


def cache_cuda(fn, k, cuda):
    path = Path(verify.kernel_dir(fn, k))
    path.mkdir(parents=True, exist_ok=True)
    (path / "spec.lm").write_text(k.ir.text())
    (path / "candidate.cu").write_text(cuda)


def test_saved_cuda_runs_only_after_the_lowering_proof(monkeypatch):
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_LLM", "0")
    compiled = lm.compile(running_sum)
    compiled(**inputs((4, 3)))
    cache_cuda(running_sum, checked(compiled), CUDA)
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran the Python loop with saved CUDA"))
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("unrolled the loop with saved CUDA"))
    for n in (1, 4, 10):
        bound = inputs((n, 3))
        compiled = lm.compile(running_sum)
        check_rows(compiled(**bound), bound)
        assert compiled.status == "verified", compiled.last.detail
        checked(compiled)


def test_explicit_cuda_for_scalar_rows_uses_the_checked_lowering(monkeypatch):
    bound = inputs((4,))
    control_kernel = ControlKernel(running_sum, capture(running_sum, bound), None)
    path = Path(verify.kernel_dir(running_sum, control_kernel))
    path.mkdir(parents=True)
    cuda = CUDA.replace("block 3", "block 1").replace("acc[c]", "acc[0]").replace("t * 3 + c", "t")
    (path / "candidate.cu").write_text(cuda)
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("unrolled an explicitly supplied checked loop"))
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran the loop with explicit CUDA"))
    compiled = lm.compile(running_sum)
    check_rows(compiled(**bound), bound)
    assert compiled.status == "verified"
    checked(compiled)


def test_cuda_saved_under_a_flat_hash_can_prove_the_checked_equations(monkeypatch):
    bound = inputs((4, 3))
    flat = lm.compile(running_sum, loops=False)
    flat(**bound)
    fixed_size = CUDA.split("\n", 1)[1].replace(", int n)", ")").replace("t < n", "t < 4")
    cache_cuda(running_sum, flat.last, fixed_size)
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("unrolled the loop for a saved kernel"))
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran the loop for a saved kernel"))
    compiled = lm.compile(running_sum)
    check_rows(compiled(**bound), bound)
    assert compiled.status == "verified" and checked(compiled).key != flat.last.key


@pytest.mark.parametrize("n", [1, 4])
def test_a_well_typed_exclusive_candidate_is_rejected_fresh_and_on_replay(n, monkeypatch):
    bound = inputs((n, 3))
    p = capture(running_sum, bound).program
    good = alternative((n, 3), "commuted")
    bad = alternative((n, 3), "previous")
    prove._wellformed(bad.program, "candidate")
    # Only the emitted expression changes. Both laws quantify the same model and bounds.
    before, after = [lower_claim.claim(p, bound, {}, c).text.split("law preserves:") for c in (good, bad)]
    assert before[0] != after[0] and before[1] == after[1]
    good = lower_verify.check(p, bound, {}, good)
    assert good.ok and good.certificate, (good.reason, good.output)
    assert not lower_verify.check(p, bound, {}, bad).ok
    monkeypatch.setattr(lower_glue, "derive", lambda *a: pytest.fail("synthesized during certificate replay"))
    r = lower_verify.check(p, bound, {}, bad, proof=good.certificate)
    assert not r.ok and r.claim is None and "Bend rejected" in r.reason


@pytest.mark.parametrize("n,replay,zeros,saved", [
    (1, False, False, False), (1, True, False, False), (4, False, False, False), (4, True, False, False),
    (4, False, True, False), (4, True, True, False), (1, True, False, True), (4, False, False, True), (4, True, True, True),
])
def test_compile_rejects_wrong_lowering_before_using_cuda(n, replay, zeros, saved, monkeypatch):
    bound = {"x": lm.zeros(n, 3), "acc": lm.ones(3)} if zeros else inputs((n, 3))
    p, good = proposed(running_sum, bound)
    bad = alternative((n, 3), "previous", renamed=False)
    if replay:
        good = lower_verify.check(p, bound, {}, good)
        assert good.ok and good.certificate
        bad = replace(bad, certificate=good.certificate)
    if saved:
        # Valid CUDA for the *wrong* equations, under their actual cache key.
        cuda = CUDA.replace("        s = s + x[t * 3 + c];\n        ret[t * 3 + c] = s;",
                            "        ret[t * 3 + c] = s;\n        s = s + x[t * 3 + c];")
        lifted, _ = kernels.lift(cuda, bad.program)
        verdict = prove.strict(prove.check(bad.program, lifted))
        assert verdict.ok, (verdict.reason, verdict.output)
        k = Kernel("running_sum", bad.program, bad.sources, bad.sinks, bad.ret, rows=n)
        cache_cuda(running_sum, k, cuda)
        assert verify.has_saved_text(running_sum, k)
    monkeypatch.setattr(Compiled, "_propose_lowering", lambda *a, **kw: bad)
    monkeypatch.setattr(verify, "has_saved_text", lambda *a: pytest.fail("consulted CUDA after rejecting the lowering"))
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran the loop after rejecting its lowering"))
    reason = r"Bend rejected.*C\.preserves" if replay else "no loop-lowering derivation.*differ as sums of rows"
    assert_lowering_rejected(running_sum, bound, reason)


@pytest.mark.parametrize("binary,reason", [
    ("/bin/true", "Bend returned no passing proof verdict.*LEMMA_BEND"),
    ("/bin/false", "Bend returned no passing proof verdict.*LEMMA_BEND"),
    ("/bin/echo", "Bend returned no passing proof verdict.*Bend output: GLUE.bend"),
    ("/nonexistent/lemma-test-bend", "could not check the lowering with Bend.*lemma-test-bend"),
    (None, "Bend is not installed.*LEMMA_BEND"),
])
def test_a_checked_case_requires_bends_verdict(binary, reason, monkeypatch):
    monkeypatch.setenv("LEMMA_BEND", binary or "")
    if binary is None:
        monkeypatch.setattr(prove, "bend_binary", lambda: None)
    monkeypatch.setattr(verify, "has_saved_text", lambda *a: pytest.fail("continued after missing the Bend verdict"))
    assert_lowering_rejected(running_sum, inputs((4, 3)), reason)


def test_validation_must_return_the_lowering_claim(monkeypatch):
    monkeypatch.setattr(lower_verify, "check", lambda *a, **kw: prove.Result(True, "incomplete verdict"))
    assert_lowering_rejected(running_sum, inputs((4, 3)), r"no proof of the C\.preserves claim.*incomplete verdict")


@pytest.mark.parametrize("produced", ["none", "changes on installation"])
def test_only_the_validated_equations_can_be_installed(produced, monkeypatch):
    bound = inputs((4, 3))
    p, good = proposed(running_sum, bound)
    candidate, reason = None, "no lowering candidate"
    if produced == "changes on installation":
        # A dead definition above the output changes its place in K.Defs. The proof
        # is valid for this exact stack, and Kernel would drop it on installation.
        ir = good.program
        dead = Def("dead", (), (), Const(17.))
        candidate = replace(good, program=Program(ir.inputs, [*ir.defs, dead], ir.outputs))
        r = lower_verify.check(p, bound, {}, candidate)
        assert r.ok and lower_claim.claim(p, bound, {}, candidate).ret_place == 1
        reason = "differ from the validated candidate"
    monkeypatch.setattr(Compiled, "_propose_lowering", lambda *a, **kw: candidate)
    monkeypatch.setattr(verify, "has_saved_text", lambda *a: pytest.fail("looked up unvalidated equations"))
    assert_lowering_rejected(running_sum, bound, reason)


def test_lowering_requires_a_binding_for_each_input(monkeypatch):
    lower = loops.lower

    def unbound_seed(program, args, cells):
        x, seed = args
        return lower(program, (x, lm.zeros(seed.shape)), cells)

    monkeypatch.setattr(loops, "lower", unbound_seed)
    assert_lowering_rejected(running_sum, inputs((4, 3)), r"tensor of shape \(3,\) has no input binding.*argument")


def test_lowering_rejects_random_equations(monkeypatch):
    definition = loops.Lowered.definition

    def random_result(self, value, name):
        d = definition(self, value, name)
        return replace(d, body=core.Rand(0, IConst(0))) if value is self.result else d

    monkeypatch.setattr(loops.Lowered, "definition", random_result)
    assert_lowering_rejected(running_sum, inputs((4, 3)), "lm.rand.*Generate the random tensor before the call")


@pytest.mark.parametrize("output,reason", [
    (lambda x: list(x), "must return a tuple of tensor rows, but returned list"),
    (lambda x: tuple(x)[:1], "expects 4 rows, but the loop returned 1"),
    (lambda x: (x,) * 4, r"output row 0.*shape \(4, 3\).*expects a real tensor of shape \(3,\)"),
])
def test_loop_cross_check_rejects_the_wrong_return_signature(output, reason, monkeypatch):
    monkeypatch.setattr(ControlKernel, "run", lambda self, bound: output(bound["x"]))
    assert_lowering_rejected(running_sum, inputs((4, 3)), reason)


def test_certificate_screen_and_replay(monkeypatch):
    bound = inputs((4, 3))
    p, cand = proposed(running_sum, bound)
    r = lower_verify.check(p, bound, {}, cand)
    assert r.ok and r.certificate and r.claim
    monkeypatch.setattr(lower_glue, "derive", lambda *a: pytest.fail("replaced a supplied proof"))
    assert lower_verify.check(p, bound, {}, cand, proof=r.certificate).claim == r.claim
    proofs = [r.certificate + "\n?TODO", r.certificate + "\n@unsafe", r.certificate.split("def C.preserves(")[0],
              r.certificate.replace("import Base", "import ./foreign.bend as F"), r.certificate.replace(
                  "import ./CLAIM.bend as C", "  import ./CLAIM.bend as C")]
    for proof in proofs:
        bad = lower_verify.check(p, bound, {}, cand, proof=proof)
        assert not bad.ok and bad.certificate is None and bad.claim is None


def test_wrong_interfaces_are_refused():
    bound = inputs((4, 3))
    p, cand = proposed(running_sum, bound)
    ir = cand.program
    wrong_shape = replace(ir.defs[-1], shape=(3, 3))
    bad = [replace(cand, sources=cand.sources[::-1]), replace(cand, sources=[("arg", "x")]),
           replace(cand, sources=[("arg", "x"), ("arg", "missing")]),
           replace(cand, sources=[("arg", "x"), ("const", bound["acc"].numpy())]),
           replace(cand, sources=[("arg", "x"), ("cell", lm.ones(3))]),
           replace(cand, rows=3), replace(cand, ret=1), replace(cand, sinks=[("ret", 1)]),
           replace(cand, sinks=[("ret", False)]),
           replace(cand, program=Program(ir.inputs, [*ir.defs[:-1], wrong_shape], ir.outputs)),
           replace(cand, program=Program(ir.inputs, ir.defs, [ir.outputs[0], ir.defs[0].name])),
           replace(cand, program=Program(ir.inputs, ir.defs + [ir.defs[-1]], ir.outputs))]
    for other in bad:
        verdict = lower_verify.check(p, bound, {}, other)
        assert not verdict.ok and verdict.reason.startswith("unsupported:"), verdict
    bound = inputs((1, 3))
    p, cand = proposed(running_sum, bound)
    assert not lower_verify.check(p, bound, {}, replace(cand, rows=True)).ok


def test_a_candidate_that_drops_the_seed_cannot_replay_the_proof():
    bound = inputs((4, 3))
    p = capture(running_sum, bound).program
    cand = alternative((4, 3), "sum")
    good = lower_verify.check(p, bound, {}, cand)
    assert good.ok and good.certificate
    ir = cand.program
    prefix, ret = ir.defs
    defs = [replace(prefix, body=replace(prefix.body, init=Const(0.))), ret]
    without_seed = replace(cand, program=core.live(Program(ir.inputs, defs, ir.outputs)), sources=[("arg", "x")])
    assert len(without_seed.program.inputs) == 1
    assert not lower_verify.check(p, bound, {}, without_seed).ok
    assert not lower_verify.check(p, bound, {}, without_seed, proof=good.certificate).ok


def test_shared_inputs_and_untrusted_proof_metadata():
    # Two distinct handles for one value must denote one input in both models.
    bound = inputs((4, 3))
    p, cand = proposed(running_sum, bound)
    alias = lm.Tensor(bound["acc"]._v)
    cells = {"seed": alias}
    bindings = [("cell", bound["acc"]) if b == ("arg", "acc") else b for b in cand.sources]
    via_cell = replace(cand, sources=bindings)
    stated = lower_claim.claim(p, bound, cells, cand).text
    assert stated == lower_claim.claim(p, bound, cells, replace(via_cell, hints={"scan": "wrong"}, certificate="?")).text
    assert lower_verify.check(p, bound, cells, via_cell).ok
    other = lm.tensor(bound["acc"].numpy())
    # A different real input of the same shape changes the law, even on identical data.
    r = lower_verify.check(p, bound, cells, cand)
    assert r.ok
    assert not lower_verify.check(p, bound, {"seed": other}, replace(via_cell, sources=[
        ("cell", other) if b[0] == "cell" else b for b in bindings]), proof=r.certificate).ok


def test_aliased_row_parameters_share_an_input_only_at_that_specialization():
    x, seed = lm.ones(4, 3), lm.ones(3)
    bound = {"x": x, "a": seed, "b": lm.Tensor(seed._v)}
    p, cand = proposed(with_seed, bound)
    r = lower_verify.check(p, bound, {}, cand)
    assert r.ok, (r.reason, r.output)
    assert len(cand.program.inputs) == 2
    separate = dict(bound, b=lm.ones(3))
    # The same numerical values now belong to independent input tensors.
    assert not lower_verify.check(p, separate, {}, cand).ok
    assert not lower_verify.check(p, separate, {}, cand, proof=r.certificate).ok
    compiled = lm.compile(with_seed)
    for args in (bound, separate):
        rows = compiled(**args)
        np.testing.assert_array_equal(np.stack([v.numpy() for v in rows]), 2 + np.cumsum(x.numpy(), axis=0))
        checked(compiled)


def test_unchecked_constructs_never_select_the_checked_gate():
    bound = inputs((4, 3))
    p = capture(indexed, bound).program
    fn = p.functions[0]
    new, fold, ret = fn.body
    length = fold.iterable.args[0]
    x, j = Expr("local", arg="x"), Expr("local", arg="t")
    false = Expr("literal", arg=False)
    get = Expr("index", (x, j))
    alias = Bind("alias", Expr("local", arg="out"))
    for body in [
        (new, replace(fold, iterable=Expr("range", (false, length))), ret),
        (new, replace(fold, iterable=Expr("range", (Expr("index", (length.args[0], false)),))), ret),
        (new, replace(fold, target="acc"), ret), (new, replace(fold, otherwise=(ret,)), ret),
        (new, replace(fold, body=iter(fold.body)), ret), (new, replace(fold, otherwise=None), ret),
        (new, Bind("bad", Expr("local", None, "acc")), fold, ret),
        (new, replace(fold, body=(*fold.body, Bind("x", get))), ret),
        (new, replace(fold, body=(*fold.body, Bind("t", get))), ret),
        (new, replace(fold, body=(Bind("z", Expr("local", arg="unknown")), *fold.body)), ret),
        (new, alias, fold, ret), (new, new, fold, ret), (new, fold.body[-1], fold, ret),
        (new, Bind("a", Expr("call", (x,), 0)), fold, ret),
        (new, Bind("a", Expr("capture", arg="x")), fold, ret),
        (new, replace(fold, body=(*fold.body, new)), ret),
        (new, replace(fold, body=(control.Exit("continue"), *fold.body)), ret),
        (new, replace(fold, body=(control.If(x, (), ()), *fold.body)), ret),
        (new, fold, control.Return(Expr("local", arg="out"))),
    ]:
        other = control.Program((replace(fn, body=body),))
        with pytest.raises(Unsupported):
            lower_claim.read_source(other, bound, {})
        assert not lower_claim.supports_checked_lowering(other, bound, {})
    for other in [control.Program(()), control.Program((fn, fn)), control.Program((replace(fn, params=("x", "x")),))]:
        with pytest.raises(Unsupported):
            lower_claim.read_source(other, bound, {})
    for args in [{}, dict(bound, x=lm.ones(0, 3)), dict(bound, x=lm.ones(4, 0)), dict(bound, acc=lm.ones(1)),
                 dict(bound, acc=lm.tensor([1, 2, 3]))]:
        with pytest.raises(Unsupported):
            lower_claim.read_source(p, args, {})
    # An additional independent state is supported. A second append is outside the gate.
    for supported, extra in [(False, (fold.body[-1],)), (True, (Bind("b", Expr("add", (Expr("local", arg="b"), get))),))]:
        other = control.Program((replace(fn, params=("x", "acc", "b"), body=(new, replace(
            fold, body=fold.body + extra), ret)),))
        args = dict(bound, b=bound["acc"])
        lower_claim.read_source(other, args, {})
        assert lower_claim.supports_checked_lowering(other, args, {}) == supported


def test_unsupported_loops_and_flat_functions_stay_outside_checked_lowering():
    x, a = lm.ones(4, 3), lm.ones(3)
    for fn, bound in [(legacy.listed, dict(x=x)), (legacy.crossed, dict(x=x, a=a, b=a))]:
        assert not lower_claim.supports_checked_lowering(capture(fn, bound).program, bound, {})
    compiled = lm.compile(flat)
    compiled(x, a)
    assert compiled.last.lowering is None and compiled.last.lowering_claim is None


def map_rows(x):
    out = []
    for row in x:
        out.append((row * row).relu())
    return tuple(out)


def affine_mean(x, first, second):
    out = []
    for row in x:
        y = second(first(row))
        out.append(y - y.mean(-1, keepdim=True))
    return tuple(out)


def pointwise(x, bias):
    out = []
    for row in x:
        v = -row
        v += bias
        v -= 1
        v *= 2
        v /= 3.0
        out.append(+(v.exp().log().relu().sqrt() + v.step()))
    return tuple(out)


def columns(x, y):
    out = []
    for t in range(1, x.shape[1]):
        out.append(x[:, t] + y[:, 0])
    return tuple(out)


PHASE_ONE = [running_sum, commuted, augmented, indexed, temporaries, exclusive, exclusive_indexed, map_rows,
             running.smooth, legacy.running, neurons.lif, neurons.gated, legacy.carried_twice, legacy.used_after,
             legacy.rebinds_what_it_runs_over, legacy.reads_all_of_its_state, affine_mean]


def phase_inputs(fn, n, zeros=False):
    if fn is affine_mean:
        return dict(x=lm.ones(n, 2, 3), first=lm.nn.Linear(3, 4, bias=False), second=lm.nn.Linear(4, 3))
    bound = {}
    for i, p in enumerate(lm.compile(fn).positional):
        shape = (n, 3) if p in ("current", "x", "a") else (3,)
        values = (np.arange(np.prod(shape)).reshape(shape) % 7 + i + 1) / 32
        if fn is neurons.lif:
            values = values * 4 + 0.875
        bound[p] = lm.zeros(shape) if zeros else lm.tensor(values)
    return bound


def assert_compiled(fn, bound):
    compiled = lm.compile(fn)
    rows = compiled(**bound)
    k = checked(compiled)
    assert k.ir == k.spec
    expected = fn(**bound)
    assert type(rows) is tuple and len(rows) == len(expected)
    ir_rows = core.run(k.ir, k.inputs(bound))[k.ir.outputs[0]]
    want = np.stack([r.numpy() for r in expected])
    np.testing.assert_allclose(np.stack([r.numpy() for r in rows]), want, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(ir_rows, want, rtol=2e-5, atol=1e-6)
    return k


@pytest.mark.parametrize("fn", PHASE_ONE)
@pytest.mark.parametrize("n", [1, 4, 70])
def test_phase_one_compiler(fn, n, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    k = assert_compiled(fn, phase_inputs(fn, n))
    if fn is neurons.lif:
        assert "for ~neg_const_" in k.lowering_claim
    if fn is legacy.reads_all_of_its_state and n > 1:
        assert "K.sum_ext(" in k.lowering_certificate
    if fn is affine_mean:
        assert "Lw.SLinear{" in k.lowering_claim and "Lw.SDiv{" in k.lowering_claim
        assert sum(b[0] == "cell" for b in k.sources) == 3


def test_tensor_operations_and_index_shapes():
    assert_compiled(pointwise, dict(x=lm.ones(4, 2, 3), bias=lm.tensor([1., 2., 3.])))
    assert_compiled(columns, dict(x=lm.rand(3, 5, 2), y=lm.rand(3, 2, 2)))

    def slice_and_max(x, bias):
        out = []
        for row in x:
            out.append(lm.nn.functional._maximum(row[:, 1:3], bias))
        return tuple(out)
    assert_compiled(slice_and_max, dict(x=lm.rand(4, 3, 4), bias=lm.rand(3, 1)))

    def reduce_row(x):
        out = []
        for row in x:
            out.append(row.mean(dim=None, keepdim=True) - row.sum(dim=0))
        return tuple(out)
    assert_compiled(reduce_row, dict(x=lm.rand(4, 2, 3)))


def test_captured_weights_and_exact_reciprocals():
    weight, bias = lm.rand(4, 3), lm.rand(4)
    def weighted(x):
        out = []
        for row in x:
            out.append(lm.nn.functional.linear(row, weight, bias=bias).mean(-1))
        return tuple(out)
    k = assert_compiled(weighted, dict(x=lm.rand(4, 2, 3)))
    assert "Lw.SDiv{" in k.lowering_claim and "0.25" in k.ir.text()
    assert "recip_const_" in k.lowering_certificate


def test_functional_linear_specializes_an_optional_bias():
    def weighted(x, weight, bias):
        out = []
        for row in x:
            out.append(lm.nn.functional.linear(row, weight, bias=bias))
        return tuple(out)
    x, w = lm.rand(4, 2, 3), lm.rand(2, 3)
    for bias in (None, lm.rand(2)):
        assert_compiled(weighted, dict(x=x, weight=w, bias=bias))


def test_cached_lowering_rechecks_its_captured_linear_implementation(monkeypatch):
    def weighted(x, w):
        out = []
        for row in x:
            out.append(lm.nn.functional.linear(row, w))
        return tuple(out)
    x, w = lm.ones(4, 3), lm.ones(2, 3)
    compiled = lm.compile(weighted)
    compiled(x, w)
    old = checked(compiled)
    linear = lm.nn.functional._linear
    monkeypatch.setattr(lm.nn.functional, "_linear", lambda row, weight: linear(row, weight) + 1.)
    rows = compiled(x, w)
    assert compiled.last is not old
    np.testing.assert_array_equal(np.stack([v.numpy() for v in rows]), np.full((4, 2), 4.))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("fn", [neurons.lif, transformer.replay])
def test_checked_lowering_rounds_real_literals(fn, dtype, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", dtype)
    if fn is neurons.lif:
        bound = phase_inputs(fn, 4)
    else:
        bound = dict(x=lm.rand(2, 3, 16), layer=transformer.TransformerLayer(16, 8, 32))
    assert_compiled(fn, bound)


@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_checked_lowering_rejects_out_of_range_real_literals(scale):
    def scaled(x, scale):
        out = []
        for row in x:
            out.append(row * scale)
        return tuple(out)

    bound = dict(x=lm.ones(2, 3), scale=scale)
    with pytest.raises(Unsupported, match="scalar outside the real literal range"):
        lower_claim.read_source(capture(scaled, bound).program, bound, {})
    assert_lowering_rejected(scaled, bound, "constant .* is not a finite real")


@pytest.mark.parametrize("fn,cuda", [
    (running.smooth, (Path(__file__).parents[1] / "examples/proposals/recurrence/smooth_n.cu").read_text()),
    (neurons.lif, neuron_kernels.LIF), (neurons.gated, neuron_kernels.GATED)])
def test_saved_phase_one_cuda_skips_the_python_loop(fn, cuda, monkeypatch):
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    monkeypatch.setenv("LEMMA_LLM", "0")
    compiled = lm.compile(fn)
    compiled(**phase_inputs(fn, 4))
    cache_cuda(fn, checked(compiled), cuda)
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("executed the structured loop"))
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("traced the Python loop"))
    for n in (1, 4, 70):
        bound = phase_inputs(fn, n)
        want = np.stack([r.numpy() for r in fn(**bound)])
        fresh = lm.compile(fn)
        got = np.stack([r.numpy() for r in fresh(**bound)])
        assert fresh.status == "verified", fresh.last.detail
        assert checked(fresh).ir == fresh.last.spec
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-6)


def _bits(value):
    return int(np.float32(value).view(np.uint32))


def _lookup(name, table, result):
    return [f"def {name}(id: Nat) -> {result}:", "  match id:",
            *(f"    case {i}n: {v}" for i, v in table.items()), f"    case id: {0 if result == 'U32' else '0n'}", ""]


def _tensor_model(stated, values):
    cases, lines = [], []
    for value in values:
        tid = stated.src.input_ids[id(value._v)]
        axes = [f"i{i}" for i in range(value.ndim)]
        coords = ", ".join(f"K.get(at, {i}n)" for i in range(value.ndim))
        cases.append(f"    case {tid}n: tensor_{tid}({coords})")
        lines.append(f"def tensor_{tid}(" + ", ".join(f"{i}: Nat" for i in axes) + ") -> U32:")
        if axes:
            lines.append("  match " + " ".join(axes) + ":")
            for idx, x in np.ndenumerate(value.numpy()):
                lines.append("    case " + " ".join(f"{i}n" for i in idx) + f": {_bits(x)}")
            lines.append("    case " + " ".join(axes) + ": 0")
        else:
            lines.append(f"  {_bits(value.item())}")
        lines.append("")
    return [*lines, "def tensor(id: Nat, +at: +List<Nat>) -> U32:", "  match id:", *cases, "    case id: 0", ""]


def _prefix_stats(rows):
    peak, total = rows[0], rows[0]
    for score in rows[1:]:
        peak = lm.nn.functional._maximum(peak, score)
    for row in rows[1:]:
        total = total + row
    return peak, total


def _prefix_result(x):
    rows = tuple(x[:, j] for j in range(x.shape[1]))
    peak, total = _prefix_stats(rows)
    return peak + total


def prefix_stats(x):
    out = []
    for end in range(1, x.shape[1] + 1):
        out.append(_prefix_result(x[:, :end]))
    return tuple(out)


def _update(s, row):
    return s * 0.5 + row


def helper_carries(x):
    s = x[0]
    h = x[-1]
    history = []
    for row in x:
        history.append(s + h)
        s = _update(s, row)
        h = h - row
    out = []
    for v in history:
        out.append(v + s)
    return tuple(out)


def shifted_rows(x):
    rows = tuple(x[j] for j in range(x.shape[0]))
    total = sum(rows[3:])
    out = []
    for end in range(4, x.shape[0] + 1):
        prefix = rows[:end]
        out.append(sum(prefix[1:4]) + prefix[-4] + total)
    return tuple(out)


def doubled_bound(x):
    n, width = x.shape
    out = []
    for end in range(1, n // 2 + 1):
        rows = tuple(x[t] for t in range(end + end))
        out.append(sum(rows) + rows[-1])
    return tuple(out)


def adjacent_rows(x):
    rows = tuple(x[t] for t in range(x.shape[0]))
    out = []
    for t in range(x.shape[0] - 1):
        pair = tuple(x[j] for j in range(t, t + 2))
        out.append(sum(pair) + sum(rows[:t]))
    return tuple(out)


def projected_rows(x):
    weight = x.select(0, 0)
    out = []
    for row in x:
        part = (row @ weight).narrow(1, 0, 2)
        out.append(part.flatten())
    return tuple(out)


def reversed_reductions(x):
    peak, total = x[0], x[0]
    for row in x:
        peak = lm.nn.functional._maximum(row, peak)
    for row in x:
        total = row + total
    out = []
    for row in x:
        out.append(row + peak + total)
    return tuple(out)


def reused_iterator(x):
    rows = tuple(x[t] for t in range(x.shape[0]))
    pairs = zip(rows, rows, strict=True)
    first = tuple(a + b for a, b in pairs)
    second = tuple(a + b for a, b in pairs)
    return tuple(a + b for a, b in zip(first, second, strict=True))


@pytest.mark.parametrize("fn", [running.smooth, neurons.lif, neurons.gated, legacy.carried_twice, legacy.used_after,
                                legacy.rebinds_what_it_runs_over, legacy.reads_all_of_its_state, affine_mean, columns,
                                running.cumsum, legacy.first_two_of_three, prefix_stats, helper_carries])
def test_whole_tensor_srun_matches_control(fn, tmp_path, monkeypatch):
    """Run Bend's executable source evaluator with binary32 values encoded as U32 words."""
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    if fn is prefix_stats:
        bound = dict(x=lm.tensor(np.arange(24, dtype=float).reshape(2, 4, 3) % 7 - 2))
    elif fn in (running.cumsum, legacy.first_two_of_three, helper_carries):
        bound = dict(x=lm.tensor(np.arange(15, dtype=float).reshape(5, 3) % 7 - 2))
    elif fn is columns:
        bound = dict(x=lm.rand(2, 4, 3), y=lm.rand(2, 3, 3))
    else:
        bound = phase_inputs(fn, 3)
    if fn is legacy.reads_all_of_its_state:
        # Distinct extents catch reversal of the two bound indices in sum().
        bound = dict(x=lm.tensor(np.arange(18).reshape(3, 2, 3) / 32), state=lm.ones(2, 3))
    if fn is affine_mean:
        for layer in (bound["first"], bound["second"]):
            w = layer.weight
            w.assign(lm.tensor(np.arange(np.prod(w.shape)).reshape(w.shape) / 32))
    compiled = lm.compile(fn)
    cells, _, _ = compiled._discover(bound)
    cap = control_frontend.capture(fn, bound, cells)
    candidate = compiled._propose_lowering(cap, ControlKernel(fn, cap, None), bound, cells, normalize=True)
    stated = lower_claim.claim(cap.program, bound, cap.cells, candidate)
    for name in ("Prelude.bend", "Kernel.bend", "Loop.bend", "Lower.bend"):
        shutil.copy(BEND / name, tmp_path)
    (tmp_path / "SOURCE.bend").write_text(stated.text.split("law preserves:")[0])
    funcs = """def bits(x: F32) -> U32:
  match x:
    case F32{word}: U32{word}

def val(x: U32) -> F32:
  match x:
    case U32{word}: F32{word}

def fun(code: Nat, x: U32) -> U32:
  match code:
    case 0n: bits(F32.exp(val(x)))
    case 1n: bits(F32.log(val(x)))
    case 2n: bits(F32.div(1.0, val(x)))
    case 3n: bits(F32.sqrt(val(x)))
    case 4n: bits(F32.max(0.0, val(x)))
    case 5n+p: Bool.pick(U32, F32.is_gt(val(x), 0.0), bits(1.0), bits(0.0))
"""
    values = [v for v in [*bound.values(), *cap.cells.values()] if type(v) is lm.Tensor]
    idx = list(np.ndindex(stated.src.row_shape))
    runs = ["out([" + ", ".join(f"{i}n" for i in at) + "])" for at in idx]
    lines = ["import Base", "import ./SOURCE.bend as C", "import ./Kernel.bend as K", "import ./Lower.bend as Lw",
             "import ./Loop.bend as L", "", funcs, *_tensor_model(stated, values),
             *_lookup("constant", {i: _bits(v) for v, i in stated.cid.items()}, "U32"),
             *_lookup("size", {i: f"{v}n" for v, i in stated.sid.items()}, "Nat"),
             "def out(at: +List<Nat>) -> L.Hist<U32>:",
             "  Lw.srun(~U32, ~(+x => +y => bits(F32.add(val(x), val(y)))), ~(+x => +y => bits(F32.mul(val(x), val(y)))),",
             "          ~(+x => bits(F32.neg(val(x)))), ~fun, ~constant, ~(+id => +at => tensor(id, at)), ~size, C.source(), at)", "",
             "def main() -> List<L.Hist<U32>>:", "  [" + ", ".join(runs) + "]"]
    (tmp_path / "RUN.bend").write_text("\n".join(lines) + "\n")
    # Bend implements F32 primitives in its compiled backends.
    for command in ([prove.bend_binary(), "RUN.bend", "-o", "run.js"], ["node", "run.js"]):
        run = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=60)
        assert run.returncode == 0, run.stderr + run.stdout
    rows = control.run(control.lower(cap.program), tuple(bound[p] for p in compiled.positional), cap.cells)
    want = []
    for at in idx:
        history = "Loop.Empty{}"
        for row in rows:
            history = f"Loop.Snoc{{{history}, {_bits(row.numpy()[at])}}}"
        want.append(history)
    assert run.stdout.strip() == "[" + ", ".join(want) + "]"


RECURRENCES = [running.smooth, neurons.lif, neurons.gated, legacy.carried_twice, legacy.used_after,
               legacy.rebinds_what_it_runs_over, legacy.reads_all_of_its_state]


def _bad_recurrence(fn, candidate):
    ir = candidate.program
    defs = list(ir.defs)
    scans = [d for d in defs if isinstance(d.body, Scan)]
    if fn is legacy.used_after:
        scan, = scans
        last = next(d for d in defs if isinstance(d.body, Read) and d.body.tensor == scan.name)
        defs[defs.index(last)] = replace(last, body=Read(scan.name, (IConst(0), *last.body.idx[1:])))
    else:
        scan = next(d for d in scans if len(scans) == 1 or 0.5 in core.consts_of(d.body.step))
        step = scan.body.step
        if fn in (running.smooth, legacy.carried_twice):
            wrong = replace(step, a=replace(step.a, a=Const(0.25)))
        elif fn is neurons.lif:
            wrong = step.a                         # no spike reset
        elif fn is neurons.gated:
            wrong = core.map_reads(step, lambda r: Read(r.tensor, (IConst(0), *r.idx[1:])) if r.tensor == "a" else r, lambda i: i)
        elif fn is legacy.rebinds_what_it_runs_over:
            wrong = step.a                         # the full iterable is never doubled
        else:
            wrong = replace(step, b=replace(step.b, a=Prev(tuple(map(IVar, scan.vars[1:])))))
        defs[defs.index(scan)] = replace(scan, body=Scan(scan.body.base, wrong))
    return replace(candidate, program=Program(ir.inputs, defs, ir.outputs))


@pytest.mark.parametrize("fn", RECURRENCES)
def test_wrong_recurrences_fail_fresh_and_on_replay(fn, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    bound = phase_inputs(fn, 4)
    program, good = proposed(fn, bound)
    r = lower_verify.check(program, bound, {}, good)
    assert r.ok and r.certificate, (r.reason, r.output)
    bad = _bad_recurrence(fn, good)
    prove._wellformed(bad.program, "candidate")
    data = {i.name: bound[p].numpy() for i, (_, p) in zip(good.program.inputs, good.sources, strict=True)}
    assert not np.array_equal(core.run(bad.program, data)["ret"], core.run(good.program, data)["ret"])
    assert not lower_verify.check(program, bound, {}, bad).ok
    monkeypatch.setattr(lower_glue, "derive", lambda *a: pytest.fail("synthesized a proof on replay"))
    rejected = lower_verify.check(program, bound, {}, bad, proof=r.certificate)
    assert not rejected.ok and rejected.claim is None and "Bend rejected" in rejected.reason


@pytest.mark.parametrize("fn", RECURRENCES)
def test_zero_inputs_and_saved_cuda_cannot_admit_a_bad_lowering(fn, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    bound = phase_inputs(fn, 4, zeros=True)
    program, good = proposed(fn, bound)
    r = lower_verify.check(program, bound, {}, good)
    assert r.ok and r.certificate
    # Copying the input agrees on this call. The saved CUDA really implements
    # these well-formed but wrong equations, under their own cache key.
    x = "current" if fn is neurons.lif else "x"
    ir = Program([Input(x, (4, 3))], [Def("ret", ("v0", "v1"), (4, 3), Read(x, (IVar("v0"), IVar("v1"))))], ["ret"])
    bad = replace(good, program=ir, sources=[("arg", x)], certificate=r.certificate)
    cuda = f"""// lemma: launch copy grid 4 block 3
__global__ void copy(float* ret, const float* {x}) {{
    int i = blockIdx.x * 3 + threadIdx.x;
    ret[i] = {x}[i];
}}
"""
    lifted, _ = kernels.lift(cuda, ir)
    verdict = prove.strict(prove.check(ir, lifted))
    assert verdict.ok, (verdict.reason, verdict.output)
    k = Kernel(fn.__name__, ir, bad.sources, bad.sinks, bad.ret, rows=4)
    cache_cuda(fn, k, cuda)
    assert verify.has_saved_text(fn, k)
    monkeypatch.setattr(Compiled, "_propose_lowering", lambda *args, **kw: bad)
    monkeypatch.setattr(verify, "has_saved_text", lambda *args: pytest.fail("looked up CUDA after a rejected proof"))
    assert_lowering_rejected(fn, bound, r"Bend rejected.*C\.preserves")


def test_reader_checks_every_index_broadcast_and_reduction():
    b = phase_inputs(neurons.gated, 4)
    p = capture(neurons.gated, b).program
    fn, = p.functions
    new, loop, ret = fn.body
    h, x, t = (Expr("local", arg=k) for k in ("h", "x", "t"))
    def literal(v):
        return Expr("literal", arg=v)
    def subscript(index):
        return Expr("index", (x, index))
    for expression in [subscript(literal(4)), subscript(literal(-5)), subscript(literal(True)),
                       subscript(Expr("add", (t, literal(1)))), Expr("mean", (h, literal(True)), ()),
                       Expr("sum", (h, literal(-2)), ()), Expr("sum", (h, literal(0), literal(1)), ()),
                       Expr("mean", (h, literal(0), literal(0)), ("dim",)), Expr("mul", (h, literal(False)))]:
        other = replace(loop, body=(Bind("h", expression), loop.body[-1]))
        bad = control.Program((replace(fn, body=(new, other, ret)),))
        with pytest.raises(Unsupported):
            lower_claim.read_source(bad, b, {})
        assert not lower_claim.supports_checked_lowering(bad, b, {})
    for a in (lm.ones(3, 3), lm.ones(4, 2), lm.tensor(np.ones((4, 3), dtype=int))):
        assert not lower_claim.supports_checked_lowering(p, {**b, "a": a}, {})


def test_sequential_loops_can_have_different_counts():
    def phases(x, state):
        half = 0.5
        end = x.shape[0]
        unused = []
        for t in range(1, end):
            state = half * state + x[t-1]
            unused.append(state)
        out = []
        for row in x:
            out.append(row + state)
        return tuple(out)
    for n in (2, 5):
        assert_compiled(phases, {"x": lm.rand(n, 3), "state": lm.rand(3)})


def test_captured_input_binding_tracks_reassignment(monkeypatch):
    weight = lm.ones(3)
    def weighted(x):
        out = []
        for row in x:
            out.append(row * weight)
        return tuple(out)
    propose = Compiled._propose_lowering
    def with_temporary_handles(*args, **kwargs):
        cand = propose(*args, **kwargs)
        return replace(cand, sources=[(how, lm.Tensor(v._v) if how == "cell" else v) for how, v in cand.sources])
    monkeypatch.setattr(Compiled, "_propose_lowering", with_temporary_handles)
    b = dict(x=lm.rand(4, 3))
    compiled = lm.compile(weighted)
    compiled(**b)
    k = checked(compiled)
    weight.assign(lm.tensor([3., 4., 5.]))
    compiled(**b)
    assert compiled.last is k
    for inp, (how, _) in zip(k.spec.inputs, k.sources, strict=True):
        if how == "cell":
            np.testing.assert_array_equal(k.inputs(b)[inp.name], weight.numpy())


def structured_proposal(fn, bound):
    compiled = lm.compile(fn)
    cells, _, _ = compiled._discover(bound)
    cap = control_frontend.capture(fn, bound, cells)
    interpreter = ControlKernel(fn, cap, None)
    candidate = compiled._propose_lowering(cap, interpreter, bound, cells, normalize=True)
    return cap, candidate


def test_stock_sequence_fusion_checks():
    name = "LowerLemmas.bend"
    text = (BEND / name).read_text()
    assert "?" not in text and "@unsafe" not in text
    assert not re.search(r"^\s*(axiom|law)\s", text, re.M)
    for operation in ("range", "map", "zip", "slice", "append_loop"):
        assert f"def len_{operation}(" in text and f"def nth_{operation}(" in text
    assert prove.screen(text, set(lower_verify._LOWER_IMPORTS) | {"import ./Lower.bend as W"}, needs=None) is None
    ok, output = prove._bend(BEND, name, 60)
    assert ok, output


@pytest.mark.parametrize("fn,n", [
    *((running.cumsum, n) for n in (1, 2, 4, 40, 70)),
    *((legacy.first_two_of_three, n) for n in (3, 4, 10)),
    *((transformer.replay, n) for n in (1, 2, 3, 8, 13)),
    (prefix_stats, 4), (helper_carries, 1), (helper_carries, 4), (helper_carries, 70),
    (shifted_rows, 70), (doubled_bound, 8), (reversed_reductions, 5), (adjacent_rows, 10), (projected_rows, 4),
])
def test_structured_lowering_through_compiler(fn, n, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    if fn is transformer.replay:
        bound = dict(x=lm.rand(2, n, 16), layer=transformer.TransformerLayer(16, 8, 32))
    elif fn is prefix_stats:
        bound = dict(x=lm.rand(2, n, 3))
    elif fn is projected_rows:
        bound = dict(x=lm.rand(n, 3, 3))
    else:
        bound = dict(x=lm.rand(n, 3))
    k = assert_compiled(fn, bound)
    assert {line for line in k.lowering_claim.splitlines() if line.startswith("import")} == {
        "import Base", "import ./Kernel.bend as K", "import ./Loop.bend as L", "import ./Lower.bend as Lw"}
    assert "K.Holds(" in k.lowering_certificate and "K.solves(" in k.lowering_certificate
    assert k.lowering_certificate.count("def step_") == len(k.ir.defs)
    if fn is transformer.replay:
        assert len([b for b in k.sources if b[0] == "cell"]) == 6


def test_eager_cumsum_certificate_is_independent_of_length():
    certificates = []
    for n in (70, 700):
        bound = dict(x=lm.ones(n, 3))
        cap, candidate = structured_proposal(running.cumsum, bound)
        result = lower_verify.check(cap.program, bound, cap.cells, candidate)
        assert result.ok, (result.reason, result.output)
        certificates.append(result.certificate)
    assert certificates[0] == certificates[1]


def test_saved_cumsum_skips_python(monkeypatch):
    fn = running.cumsum
    compiled = lm.compile(fn)
    compiled(lm.ones(4, 3))
    path = Path(__file__).parents[1] / "examples/proposals/recurrence/cumsum_n.cu"
    cache_cuda(fn, checked(compiled), path.read_text())
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("traced saved cumsum"))
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran cumsum's Python loops"))
    for n in (1, 4, 10):
        compiled = lm.compile(fn)
        x = lm.rand(n, 3)
        rows = compiled(x)
        assert checked(compiled).status == "verified"
        np.testing.assert_allclose(np.stack([v.numpy() for v in rows]), x.numpy().cumsum(axis=0), rtol=2e-6)


@pytest.mark.parametrize("fn", [
    legacy.clipped, legacy.past_the_end, legacy.last_two, legacy.centered_replay,
    legacy.windows, legacy.listed, legacy.crossed, legacy._reads_its_own_list,
    legacy._short_prefix_out_of_one_iteration, reused_iterator,
])
def test_source_reader_refuses_invalid_structured_programs(fn, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    b = dict(x=lm.ones(4, 3))
    if fn is legacy.centered_replay:
        b = dict(x=lm.ones(2, 4, 16), layer=legacy.SequenceCentered(16, 8, 32))
    elif fn is legacy.crossed:
        b.update(a=lm.zeros(3), b=lm.ones(3))
    elif fn in (legacy._reads_its_own_list, legacy._short_prefix_out_of_one_iteration):
        b.update(state=lm.zeros(3))
    compiled = lm.compile(fn)
    cells, _, _ = compiled._discover(b)
    cap = control_frontend.capture(fn, b, cells)
    with pytest.raises(Unsupported):
        lower_claim.read_source(cap.program, b, cap.cells)
    assert not lower_claim.supports_checked_lowering(cap.program, b, cap.cells)


def corrupt_sequence(candidate, fault):
    ir = candidate.program
    defs = list(ir.defs)
    if fault == "swapped weights":
        sources = list(candidate.sources)
        q, k = [next(i for i, t in enumerate(ir.inputs) if t.name == name)
                for name in ("layer_q_weight", "layer_k_weight")]
        sources[q], sources[k] = sources[k], sources[q]
        return replace(candidate, sources=sources)
    if fault in ("short cumsum", "short attention"):
        d = next(d for d in reversed(defs) if isinstance(d.body, Sum) and isinstance(d.body.size, IBin))
        change = replace(d.body, size=d.body.size.a)
    elif fault == "negative index":
        d = next(d for d in defs if isinstance(d.body, Read) and len(d.body.idx) == 3 and
                 d.body.idx[1] == IVar(d.vars[0]))
        change = replace(d.body, idx=(d.body.idx[0], IBin("+", d.body.idx[1], IConst(1)), d.body.idx[2]))
    else:
        d = next(d for d in reversed(defs) if isinstance(d.body, Add))
        change = d.body.b
    defs[defs.index(d)] = replace(d, body=change)
    return replace(candidate, program=Program(ir.inputs, defs, ir.outputs))


@pytest.mark.parametrize("fn,fault", [
    (running.cumsum, "short cumsum"), (legacy.first_two_of_three, "negative index"),
    (transformer.replay, "short attention"), (transformer.replay, "swapped weights"),
    (transformer.replay, "dropped residual"),
])
def test_bad_structured_lowering_fails_fresh_replayed_and_with_saved_cuda(fn, fault, monkeypatch):
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    b = (dict(x=lm.rand(2, 4, 16), layer=transformer.TransformerLayer(16, 8, 32))
         if fn is transformer.replay else dict(x=lm.rand(4, 3)))
    cap, good = structured_proposal(fn, b)
    bad = corrupt_sequence(good, fault)
    prove._wellformed(bad.program, "candidate")
    r = lower_verify.check(cap.program, b, cap.cells, good)
    assert r.ok, (r.reason, r.output)
    for proof in (None, r.certificate):
        rejected = lower_verify.check(cap.program, b, cap.cells, bad, proof=proof)
        assert not rejected.ok and rejected.claim is None and "Bend rejected" in rejected.reason, rejected.reason
    bad = replace(bad, certificate=r.certificate)
    k = Kernel(fn.__name__, bad.program, bad.sources, bad.sinks, bad.ret, rows=bad.rows)
    if fn is transformer.replay:
        path = Path(__file__).parents[1] / "examples/.lemma/replay-d8be962d093e/candidate.cu"
    else:
        path = Path(__file__).parents[1] / "examples/proposals/recurrence/cumsum_n.cu"
    cache_cuda(fn, k, path.read_text())
    assert verify.has_saved_text(fn, k)
    monkeypatch.setattr(Compiled, "_propose_lowering", lambda *a, **kw: bad)
    monkeypatch.setattr(verify, "has_saved_text", lambda *a: pytest.fail("consulted CUDA after proof rejection"))
    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("traced after proof rejection"))
    assert_lowering_rejected(fn, b, r"Bend rejected.*C\.preserves")


def test_the_derivation_cannot_change_the_claim(monkeypatch):
    """`lower_glue` is untrusted (Tier 1). It works on a copy of the claim, so whatever it
    does to it, Bend checks the stock claim and the proposed candidate is the one installed."""
    bound = inputs((4, 3))
    p, cand = proposed(running_sum, bound)
    honest = lower_verify.check(p, bound, {}, cand)
    assert honest.ok and honest.claim
    derive = lower_glue.derive

    installed = cand.program.text()

    def tampering(stated, hints):
        proof = derive(stated, hints)
        stated.text, stated.law = "# not the claim\n", "other"
        stated.candidate.program.defs.clear()
        return proof

    monkeypatch.setattr(lower_glue, "derive", tampering)
    r = lower_verify.check(p, bound, {}, cand)
    assert r.ok and r.claim == honest.claim and r.laws == honest.laws
    assert cand.program.text() == installed


def test_a_crash_in_the_derivation_is_a_missing_proof(monkeypatch):
    bound = inputs((4, 3))
    p, cand = proposed(running_sum, bound)
    monkeypatch.setattr(lower_glue, "derive", lambda stated, hints: [][0])
    r = lower_verify.check(p, bound, {}, cand)
    assert not r.ok and r.claim is None and r.reason.startswith("no loop-lowering derivation")
