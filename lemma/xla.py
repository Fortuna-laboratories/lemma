"""XLA as a backend: a JAX function proved equal to a Lemma function, and run as XLA compiles it.

    import jax
    import lemma.nn.functional as F
    from lemma import xla

    def mlp(x, w, b, v):                                   # the spec, in Lemma
        return F.softmax((x @ w + b).relu() @ v)

    def mlp_jax(x, w, b, v):                               # the candidate, in JAX
        return jax.nn.softmax(jax.nn.relu(x @ w + b) @ v)

    fast = xla.compile(mlp, mlp_jax)
    fast(x, w, b, v)

The first call traces `mlp` at the shapes it is given, lowers `mlp_jax` to StableHLO at the
same shapes, reads the StableHLO back into Lemma's IR (`stablehlo.lift`, the trusted reader)
and asks Bend for the claim that both compute the same reals. Only then does it compile that
same lowered module with XLA; later calls at those shapes run it. A candidate that is not
proved raises `verify.Rejected`: nothing unproved runs in its place.

The JAX function names its parameters after the spec's inputs: the arguments of the Lemma
function, and `self.w`-style captured tensors as `self_w`, each as the tracer names it (an
argument `k1` is the input `k1_`, and either name binds it). Real inputs are FP32 arrays, index
inputs int32 arrays. It returns what the Lemma function returns, in the same order.

What the proof covers is the StableHLO that JAX emits. XLA's passes run after it, and are
trusted, as nvcc is for CUDA. Matrix products are lowered at precision HIGHEST, so that XLA
does not round FP32 inputs to TF32 on NVIDIA GPUs; the reader refuses any other precision.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect

import numpy as np

from . import compiler, control_frontend, prove as _prove, stablehlo, verify
from .core import Program


@dataclass
class Proved:
    """A candidate Bend proved: the text that was read, the program read from it, the result
    with its claim, and XLA's executable compiled from the very module that was printed."""
    text: str
    program: Program
    result: _prove.Result
    params: list[str]
    executable: object


def lower(fn, spec: Program, params: list[str] | None = None):
    """`fn` lowered by JAX at the shapes of the spec's inputs, and the input each argument is."""
    import jax
    import jax.numpy as jnp

    params = list(inspect.signature(fn).parameters) if params is None else list(params)
    inputs = {i.name: i for i in spec.inputs}
    # A parameter named like the Lemma function's argument is that input, under the name the
    # tracer gives it (`k1` is `k1_`, as k1 looks like a name Lemma generates).
    params = [p if p in inputs else compiler._ident(p) for p in params]
    unknown = [p for p in params if p not in inputs]
    if unknown:
        raise verify.Rejected(f"{fn.__name__} takes {', '.join(unknown)}, which the spec has no input for; "
                              f"its inputs are {', '.join(inputs)}")
    if jax.config.jax_enable_x64:
        raise verify.Rejected("jax_enable_x64 is on: Lemma reads FP32 programs only")
    structs = [jax.ShapeDtypeStruct(inputs[p].shape, jnp.float32 if inputs[p].kind == "real" else jnp.int32)
               for p in params]
    with jax.default_matmul_precision("highest"):
        # keep_unused: every parameter stays an argument of @main, even one fn does not read
        return jax.jit(fn, keep_unused=True).lower(*structs), params


def prove(spec: Program, fn, params: list[str] | None = None) -> Proved:
    """Prove `fn`, a JAX function, equal to the spec; raise `verify.Rejected` with the reason
    when it is not."""
    lowered, params = lower(fn, spec, params)
    text = lowered.as_text()
    try:
        program = stablehlo.lift(text, spec, params)
    except stablehlo.Reject as e:
        raise verify.Rejected(f"the StableHLO of {fn.__name__} is not read: {e}") from e
    result = _prove.check(spec, program)
    if not result.ok:
        raise verify.Rejected(f"{fn.__name__} is not proved equal to the spec: {result.reason}")
    if result.claim is None:
        raise verify.Rejected(f"{fn.__name__}: {verify.NO_CLAIM}")
    return Proved(text, program, result, params, lowered.compile())


def install(kernel, fn) -> Proved:
    """Prove `fn` against a traced kernel and make the kernel run it."""
    if kernel.ir is None:
        raise verify.Rejected(f"{kernel.name}: {kernel.unsupported}", kernel)
    try:
        proved = prove(kernel.ir, fn)
    except verify.Rejected as e:
        kernel.status, kernel.detail = "reference", str(e)
        raise verify.Rejected(str(e), kernel) from e
    executable, params, outputs = proved.executable, proved.params, kernel.ir.outputs
    given = {i.name: i for i in kernel.ir.inputs}

    def argument(name, value):
        if given[name].kind == "real":
            return np.asarray(value, dtype=np.float32)
        # The proof reads index inputs as natural numbers below their bound, where XLA's
        # clamping of lookups never acts: any other index is refused, as the CUDA path does.
        a = np.asarray(value)
        top = given[name].bound if given[name].bound is not None else 2**31
        if a.size and (a.min() < 0 or a.max() >= top):
            raise IndexError(f"input {name}: values must be in [0, {top})")
        return a.astype(np.int32)

    def executor(inputs: dict) -> dict:
        args = [argument(p, inputs[p]) for p in params]
        out = executable(*args)
        out = out if isinstance(out, (tuple, list)) else (out,)
        return {name: np.asarray(value) for name, value in zip(outputs, out, strict=True)}

    kernel.candidate, kernel.executor = proved.program, executor
    kernel.status, kernel.detail = "verified", f"StableHLO proved equal ({proved.result.reason}), run by XLA"
    return proved


class Compiled(compiler.Compiled):
    """`compiler.Compiled` with a JAX function as the candidate for every shape it is called at."""

    def __init__(self, fn, candidate, *, loops=True):
        super().__init__(fn, loops=loops, options=None)
        self.candidate = candidate

    def _compile(self, args, kwargs, bound, cells):
        general = control_frontend.capture(self.fn, bound, cells) if self.loops else None
        if general is not None:
            # A function that keeps its loops: its equations, read once for all iterations.
            from .control_compile import ControlKernel
            lowered = self._lowered(general, ControlKernel(self.fn, general, None), bound, cells)
            if lowered is None:
                raise verify.Rejected(f"{self.fn.__name__}: its loops are not read as equations")
            k, run_loops = lowered
            out = run_loops()
            if out is None:
                raise verify.Rejected(f"{self.fn.__name__}: its loops are not read as equations")
            install(k, self.candidate)
            return out, k
        out, k = self._trace(args, kwargs, bound, cells)
        install(k, self.candidate)
        return out, k


def compile(fn=None, candidate=None, *, loops=True):
    """`fn` (Lemma) computed by `candidate` (JAX) once Bend proves the two equal at each shape."""
    if fn is None or candidate is None:
        raise TypeError("xla.compile(spec_function, jax_function)")
    return Compiled(fn, candidate, loops=loops)
