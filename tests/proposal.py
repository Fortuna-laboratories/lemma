"""Supply deterministic backend proposals and exercise the real compiler proof gates."""
from dataclasses import replace

import pytest

import lemma as lm
from lemma import control, control_compile, core, cuda, llm, verify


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
    shapes = {i.name: i.shape for i in candidate.inputs} | {d.name: d.shape for d in defs}
    kinds = {i.name: i.kind for i in candidate.inputs} | {d.name: "real" for d in defs}
    return "\n".join(
        "// lemma: shape " + " ".join(map(str, d.shape)) + "\n" + cuda.emit_kernel(d, shapes, kinds)
        for d in defs
    )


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


def group_iterations(monkeypatch, factor):
    """Submit a partially unrolled graph at the structured backend's proof gate."""
    install = control_compile.install

    def install_grouped(fn, bound, kernel):
        kernel.executor = control.lower(kernel.spec, unroll=factor)
        return install(fn, bound, kernel)

    monkeypatch.setattr(control_compile, "install", install_grouped)
