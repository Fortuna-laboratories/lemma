"""PyTorch as a front end: two PyTorch functions proved to compute the same reals.

    import torch
    from lemma import torch as lt

    def naive(x, w):
        return torch.softmax(x @ w, -1)

    def fast(x, w):
        e = (x @ w - (x @ w).amax(-1, keepdim=True)).exp()
        return e / e.sum(-1, keepdim=True)

    x, w = torch.randn(8, 16), torch.randn(16, 4)
    lt.prove_pair(naive, fast, (x, w))         # raises verify.Rejected when not proved

Each function is exported with torch.export at the given example arguments and decomposed to
Core ATen (`aten.export`); `aten.lift`, the trusted reader, reads each into Lemma's IR, and Bend
proves the claim that both compute the same reals at every index of every output. The example
arguments give only the shapes and the element types: real inputs are FP32 tensors, index
inputs int64 (or int32) tensors whose bound every value is below is given in `bounds`.

What the proof covers is the Core ATen program torch.export records. PyTorch's kernels, which
compute its operations, are trusted, as nvcc is for CUDA and XLA for JAX.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import aten, prove as _prove, verify
from .core import Program


@dataclass
class Pair:
    """Two PyTorch programs Bend proved equal: each as the reader read it, the exported
    programs it was read from, and the result with its claim."""
    reference: Program
    candidate: Program
    reference_program: object
    candidate_program: object
    result: _prove.Result


class Unread(Exception):
    """The reference side could not be exported or read, so there is nothing to compare with."""


def check(spec: Program, program, params: list[str], who: str, against: str = "the reference"):
    """Read an exported program against the spec and prove it; the program read and Bend's
    result, or `verify.Rejected`."""
    try:
        read = aten.lift(program, spec, params)
    except aten.Reject as e:
        raise verify.Rejected(f"{who} is not read: {e}") from e
    result = _prove.check(spec, read)
    if not result.ok:
        raise verify.Rejected(f"{who} is not proved equal to {against}: {result.reason}"
                              + (f"\n{verify._explain(spec, read, result) or ''}"))
    if result.claim is None:
        raise verify.Rejected(f"{who}: {verify.NO_CLAIM}")
    return read, result


def binding(reference: list[str], ref_inputs, cand_holders) -> list[str]:
    """The reference input each input of the candidate is: by name when both name the same
    inputs (a module's parameters, say), else by position."""
    names = [n for n, _, _ in cand_holders]
    if sorted(names) == sorted(reference):
        return names
    if len(names) != len(reference):
        raise verify.Rejected(f"the candidate takes {len(names)} inputs ({', '.join(names)}), the reference "
                              f"{len(reference)} ({', '.join(reference)}): inputs are matched by name, or by position")
    return list(reference)


def prove_programs(reference, candidate, bounds: dict[str, int] | None = None,
                   who: tuple[str, str] = ("the reference", "the candidate")) -> Pair:
    """Prove two exported programs (`aten.export`) compute the same reals. Raises `Unread`
    when the reference is not read, `verify.Rejected` when the candidate is not read or not
    proved."""
    try:
        ref, params = aten.read_reference(reference, bounds)
    except aten.Reject as e:
        raise Unread(f"{who[0]} is not read: {e}") from e
    try:
        holders = aten.placeholders(candidate)
    except aten.Reject as e:
        raise verify.Rejected(f"{who[1]} is not read: {e}") from e
    params_c = binding(params, ref.inputs, holders)
    read, result = check(ref, candidate, params_c, who[1])
    return Pair(ref, read, reference, candidate, result)


def prove_pair(reference, candidate, args, kwargs=None, bounds: dict[str, int] | None = None) -> Pair:
    """Prove two PyTorch functions (or modules) compute the same reals at the shapes of
    `args`, with no Lemma function on either side; see the module's documentation."""
    name = getattr(reference, "__name__", type(reference).__name__)
    try:
        ref = aten.export(reference, args, kwargs)
    except Exception as e:
        raise Unread(f"torch.export of {name} failed: {type(e).__name__}: {e}") from e
    cname = getattr(candidate, "__name__", type(candidate).__name__)
    try:
        cand = aten.export(candidate, args, kwargs)
    except Exception as e:
        raise verify.Rejected(f"torch.export of {cname} failed: {type(e).__name__}: {e}") from e
    return prove_programs(ref, cand, bounds, (name, cname))


@dataclass
class Proved:
    """A PyTorch function Bend proved equal to a Lemma spec: the exported program, the program
    read from it, the input of the spec each of its inputs is, and the result with its claim."""
    exported: object
    program: Program
    params: list[str]
    result: _prove.Result


def prove(spec: Program, fn, args, kwargs=None) -> Proved:
    """Prove `fn`, a PyTorch function or module, equal to a Lemma spec (`lm.compile(f).spec`,
    say) at the shapes of `args`; raise `verify.Rejected` when it is not.

    Each input of the exported program binds the spec's input of its name: a function's
    arguments by their names, a module's parameters and buffers as Lemma names a module's
    tensors (`self.fc.weight` is `self_fc_weight`)."""
    from . import compiler
    who = getattr(fn, "__name__", type(fn).__name__)
    try:
        exported = aten.export(fn, args, kwargs)
        names = [n for n, _, _ in aten.placeholders(exported)]
    except aten.Reject as e:
        raise verify.Rejected(f"{who} is not read: {e}") from e
    except Exception as e:
        raise verify.Rejected(f"torch.export of {who} failed: {type(e).__name__}: {e}") from e
    inputs = {i.name for i in spec.inputs}
    # an argument named like the Lemma function's is that input, under the name the tracer
    # gives it (`k1` is `k1_`)
    params = [n if n in inputs else compiler._ident(n) for n in names]
    unknown = [n for n in params if n not in inputs]
    if unknown:
        raise verify.Rejected(f"{who} takes {', '.join(unknown)}, which the spec has no input for; "
                              f"its inputs are {', '.join(sorted(inputs))}")
    program, result = check(spec, exported, params, who, "the spec")
    return Proved(exported, program, params, result)
