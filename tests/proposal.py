"""Supply deterministic backend proposals and exercise the real compiler proof gates."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

import lemma as lm
from lemma import (control, control_compile, control_frontend, control_proof, core, llm, prove, relational, relational_proof,
                   structured_proposal, verify)
from lemma.compiler import Compiled
from lemma.source import Unsupported
import saved_cuda


def square_cu(n=1):
    """CUDA for `x * x` over n elements, written by hand: it stands in for an LLM's reply."""
    return ("__global__ void ret(float* out, const float* x) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"    if (i >= {n}) return;\n"
            "    out[i] = (x[i] * x[i]);\n}\n")


def supply_agent(monkeypatch, candidate):
    """Drive the public check/submit lifecycle without contacting a model."""
    def run(work, options, prompt, tools, *, workspace):
        (work / "transcript" / "fixture.jsonl").write_text("{}\n")
        ok, _ = tools.call("check_kernel", candidate(prompt))
        if ok:
            assert tools.call("submit_kernel")[0]
    monkeypatch.setattr(llm, "_run_pi", run)


def trace_program(fn, args):
    compiled = lm.compile(fn, loops=False, model="test/model", effort="high")
    compiled(*args)
    return compiled


def candidate_source(streaming, args):
    candidate = trace_program(streaming, args).last.ir
    # Keep the independent traces in separate private namespaces.
    private = {d.name: "stream_" + d.name for d in candidate.defs if d.name not in candidate.outputs}

    def rename(read):
        return replace(read, tensor=private.get(read.tensor, read.tensor))

    defs = [replace(d, name=private.get(d.name, d.name), body=core.map_reads(d.body, rename, rename))
            for d in candidate.defs]
    return saved_cuda.for_program(core.Program(candidate.inputs, defs, candidate.outputs), shaped=True)


def compile_proposal(reference, streaming, args, monkeypatch):
    """Give the cache-miss proposer a deterministic CUDA reply and let compile verify it."""
    source = candidate_source(streaming, args)
    with monkeypatch.context() as patch:
        patch.setenv("LEMMA_LLM", "1")
        supply_agent(patch, lambda _: source)
        return trace_program(reference, args)


def refused_proposal(reference, streaming, args, monkeypatch):
    """Return the refused specialization after a session ends without a passing check."""
    with pytest.raises(verify.Rejected) as e:
        compile_proposal(reference, streaming, args, monkeypatch)
    return e.value.kernel


# ---------------------------------------------------------------------------------------------
# The loop provers, driven from tests.
#
# The loop provers compare structured programs directly. Their tests run a
# ControlKernel with the same argument binding and guards as a compiled call.
# ---------------------------------------------------------------------------------------------

class StructuredRunner(Compiled):
    install = staticmethod(control_compile.install)

    def __init__(self, fn):
        super().__init__(fn, options=llm.Options("test/model", "high"))

    def _compile(self, args, kwargs, bound, cells):
        capture = control_frontend.capture(self.fn, bound, cells)
        assert capture is not None
        if self.last is not None and self.last.matches(capture, bound):
            return self.last.run(bound), self.last
        kernel = control_compile.ControlKernel(self.fn, capture, self.pi_options)
        return self.install(self.fn, bound, kernel)


def _check_outputs(expected, actual):
    if type(actual) is not tuple or type(expected) is not tuple or len(actual) != len(expected):
        raise Unsupported('proposal changed the output signature')
    for a, b in zip(expected, actual, strict=True):
        if (a.shape != b.shape or not np.isfinite(a._v.data).all() or not np.isfinite(b._v.data).all()
                or not np.allclose(a._v.data, b._v.data, rtol=2e-5, atol=2e-6)):
            raise Unsupported('proposal disagrees with reference on the compilation input')


def _try_rewrite(bound, kernel, directory):
    domain = control_compile._domain(bound, kernel.params)
    if domain is None or not any(isinstance(s, control.Fold) for s in kernel.spec.functions[0].body):
        return None
    path = directory / 'candidate.loop.json'
    raw = verify._read(path)
    if raw is None and os.environ.get('LEMMA_LLM', '1') == '0':
        return None
    if not relational.supports_reference(kernel.spec):
        return None
    kernel.input_domain = domain
    kernel.executor = control.lower(kernel.spec)
    backend = kernel.detail
    expected = kernel.run(bound)
    generated = raw is None

    def evaluate(source):
        program, hints = structured_proposal.decode(kernel.spec, source)
        verdict = prove.strict(relational.check(kernel.spec, program, hints))
        if not verdict.ok:
            raise Unsupported(verdict.reason)
        graph = control.lower(program)
        actual = kernel._execute(bound, graph)
        _check_outputs(expected, actual)
        return program, verdict, graph, actual

    def check(source):
        _, verdict, _, _ = evaluate(source)
        return f"PASS. {verdict.reason}. Tracing outputs verified."

    try:
        if generated:
            raw, session = llm.generate(directory, kernel.pi_options, kernel.spec.text(), check)
            raw = json.dumps({**json.loads(raw), "pi_session": session}, ensure_ascii=False, separators=(",", ":"))
        program, verdict, graph, actual = evaluate(raw)
    except (OSError, subprocess.SubprocessError, ArithmeticError, ValueError, IndexError, KeyError,
            TypeError, SyntaxError, RuntimeError) as e:
        kernel.status = 'rejected'
        kernel.detail = f'structured proposal rejected ({e})'
        raise verify.Rejected(kernel.detail, kernel) from e
    kernel.executor = graph
    kernel.relational_candidate, kernel.candidate = program, graph
    kernel.status, kernel.detail = 'verified', f'{verdict.reason}, {backend}'
    directory.mkdir(parents=True, exist_ok=True)
    if generated:
        path.write_text(raw)
    verify._write(directory / 'candidate.control.lm', program.text())
    verify._write(directory / 'Equivalence.bend', verdict.certificate)
    verify._write(directory / 'Relational.bend', relational_proof.LIBRARY.read_text())
    verify._write(directory / 'Fold.bend', relational_proof.fold_coverage.LIBRARY.read_text())
    for name, source in verdict.auxiliary_files.items():
        verify._write(directory / name, source)
    return actual


def _install_proved(fn, bound, kernel):
    """Install a proved rewrite, or prove that the control graph takes the spec's steps."""
    kernel.relational_candidate = None
    kernel.dir = verify.kernel_dir(fn, kernel)
    directory = Path(kernel.dir)
    result = _try_rewrite(bound, kernel, directory)
    if result is not None:
        directory.mkdir(parents=True, exist_ok=True)
        verify._write(directory / 'control.lm', kernel.spec.text())
        verify._write(directory / 'report.txt', kernel.detail + '\n')
        return result, kernel
    verdict = prove.strict(control_proof.check(kernel.spec, kernel.executor))
    if verdict.ok:
        kernel.candidate = kernel.executor
        kernel.status = 'verified'
        proof = 'control-flow induction' if verdict.certificate else verdict.reason
        kernel.detail = f'{proof}, {kernel.detail}'
    else:
        kernel.executor = control.lower(kernel.spec)
        kernel.detail += f' ({verdict.reason})'
    directory.mkdir(parents=True, exist_ok=True)
    verify._write(directory / 'control.lm', kernel.spec.text())
    verify._write(directory / 'report.txt', kernel.detail + '\n')
    if verdict.certificate:
        verify._write(directory / 'Equivalence.bend', verdict.certificate)
        verify._write(directory / 'Control.bend', control_proof.LIBRARY.read_text())
        for name, source in verdict.auxiliary_files.items():
            verify._write(directory / name, source)
    return kernel.run(bound), kernel


def supply_rewrite(monkeypatch, propose):
    """Hand the loop provers a Python rewrite of a loop: `propose` gets the spec's text and
    returns the rewrite as JSON. The compiler itself never asks for one."""
    supply_agent(monkeypatch, propose)
    monkeypatch.setattr(StructuredRunner, "install", staticmethod(_install_proved))


def group_iterations(monkeypatch, factor):
    """Give `control_proof` a partially unrolled graph to prove against the spec."""
    def install_grouped(fn, bound, kernel):
        kernel.executor = control.lower(kernel.spec, unroll=factor)
        return _install_proved(fn, bound, kernel)

    monkeypatch.setattr(StructuredRunner, "install", staticmethod(install_grouped))
