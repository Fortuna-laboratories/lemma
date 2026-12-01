"""Submit a deterministic, independently traced CUDA proposal through lm.compile."""
from dataclasses import replace

import lemma as lm
from lemma import core, cuda, llm


def trace_program(fn, args):
    compiled = lm.compile(fn)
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
        patch.setattr(llm, "propose", lambda fn, ir, baseline: source)
        return trace_program(reference, args)
