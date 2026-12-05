"""`jax.jit`, with Lemma swapping in a faster version once Bend proves it equal.

    import lemma.jax

    @lemma.jax.jit(model="openai-codex/gpt-6.2-sol")      # or lemma.jax.jit(step, model=...)
    def step(params, x):
        ...

Every call runs `jax.jit(step)` exactly as before until something is proved. The reference
is what XLA compiles for `step`: on the first call at a signature, the function is lowered
(matrix products at precision HIGHEST, the only precision the reader reads) and that
StableHLO is read into Lemma's IR. No Lemma code is involved.

With a model, pi writes JAX for `candidate(...)` in a background thread. The candidate's
arguments are the reference's arguments flattened and named by pytree path (`params['w']`
is `params_w`), and it returns the flattened results. Each check lowers it in a process of
its own and Bend must prove it equal to the reference. Once a candidate is proved, later
calls at that signature run the proved StableHLO as XLA compiles it, and the results are
put back in the original pytree. The candidate is saved under `.lemma/jax/` and is proved
again in a later process before it runs. Without a model, such a saved candidate is used if
it is proved. Otherwise the function stays `jax.jit`'s.

Nothing unproved runs in place of the user's function. A function whose StableHLO is not
read (a comparison of floats, a custom call, an int argument with no bound in `bounds`)
just stays `jax.jit`'s, and `status(...)` says why.
"""
from __future__ import annotations

import functools
import hashlib
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import stablehlo, verify, xla
from .core import Program


@dataclass
class Specialization:
    """One signature of a jitted function: its reference, and the proved candidate once
    there is one."""
    text: str
    out_tree: object
    reference: Program | None = None
    params: list[str] = field(default_factory=list)       # reference input of each flattened argument
    directory: Path | None = None
    note: str = ""
    run: object = None                                    # the proved executable, once there is one
    order: list[str] = field(default_factory=list)        # the candidate's argument order
    thread: threading.Thread | None = None


PROMPT_HEAD = """The correctness reference below (spec.lm) is not Lemma code: it was read from the
StableHLO that XLA compiles for the user's JAX function, shown after it. Write a faster
JAX version. Its parameters are the reference's inputs, each a flattened argument of the
user's function named by its pytree path; it returns the reference's outputs, flattened,
in order.
"""


class Jitted:
    def __init__(self, fn, model: str | None, effort: str, token_budget: int | None,
                 bounds: dict[str, int] | None):
        import jax
        from . import llm
        self.fn = fn
        self.jitted = jax.jit(fn)
        self.options = llm.Options(model, effort, token_budget) if model is not None else None
        self.bounds = dict(bounds or {})
        self.specs: dict = {}
        self.lock = threading.Lock()
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        import jax
        if kwargs:
            return self.jitted(*args, **kwargs)
        leaves, tree = jax.tree.flatten(args)
        key = (tree, tuple((np.shape(x), np.result_type(x).str) for x in leaves))
        with self.lock:
            s = self.specs.get(key)
            if s is None:
                s = self.specs[key] = self._specialize(args)
        run = s.run
        if run is None:
            return self.jitted(*args)
        by_name = dict(zip(s.params, leaves))
        out = run(*[self._argument(s, name, by_name[name]) for name in s.order])
        return jax.tree.unflatten(s.out_tree, out)

    def _argument(self, s: Specialization, name: str, value):
        given = s.reference.input(name)
        if given.kind == "index":
            # The proof reads indices below their bound, where XLA's clamping never acts.
            a = np.asarray(value)
            if a.size and (a.min() < 0 or a.max() >= given.bound):
                raise IndexError(f"argument {name}: values must be in [0, {given.bound})")
        return value

    def _specialize(self, args) -> Specialization:
        import jax
        with jax.default_matmul_precision("highest"):
            lowered = jax.jit(self.fn, keep_unused=True).lower(*args)
        # with locations: each argument's is its pytree path, which names it
        text = lowered.as_text(debug_info=True)
        s = Specialization(text, lowered.out_tree)
        try:
            s.reference, s.params = xla.read_reference(text, self.bounds)
        except stablehlo.Reject as e:
            s.note = f"stays jax.jit's: its StableHLO is not read ({e})"
            warnings.warn(f"lemma.jax.jit({self.fn.__name__}): {s.note}", stacklevel=3)
            return s
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        s.directory = verify._cache_base(self.fn) / "jax" / f"{self.fn.__name__}-{digest}"
        saved = s.directory / "candidate.py"
        if saved.is_file():
            try:
                self._install(s, xla.prove_source(s.reference, saved.read_text(), numpy=False))
                return s
            except verify.Rejected as e:
                s.note = f"the saved candidate is not proved again: {e}"
        if self.options is None:
            s.note = s.note or "stays jax.jit's: no proved candidate, and no model to ask"
            return s
        s.note = "pi is writing a candidate"
        s.thread = threading.Thread(target=self._propose, args=(s,), daemon=True,
                                    name=f"lemma.jax.jit({self.fn.__name__})")
        s.thread.start()
        return s

    def _install(self, s: Specialization, proved: xla.Proved) -> None:
        s.order = proved.params
        s.note = f"runs a candidate Bend proved equal ({proved.result.reason})"
        s.run = proved.executable                         # the last step: calls switch here

    def _propose(self, s: Specialization) -> None:
        from . import llm
        spec = s.reference

        def check(source):
            try:
                text, params = xla.lower_source(source, spec)
                _, result = xla._check_text(spec, text, params, "candidate")
            except verify.Rejected as e:
                raise ValueError(str(e)) from e
            return f"PASS: proved equal ({result.reason})."

        prompt = PROMPT_HEAD + xla.PROMPT.format(
            inputs=", ".join(i.name for i in spec.inputs), outputs=", ".join(spec.outputs),
            source=llm._source(self.fn), spec=spec.text())
        prompt += f"\nThe StableHLO XLA compiles for it:\n{s.text}\n"
        prompt += ("check_kernel and submit_kernel take the complete Python module as text; a check lowers "
                   "and proves it and says why when it is refused.\n")
        try:
            s.directory.mkdir(parents=True, exist_ok=True)
            (s.directory / "reference.mlir").write_text(s.text)
            source, _ = llm.generate(s.directory, self.options, prompt, check)
            proved = xla.prove_source(spec, source, numpy=False)
            (s.directory / "candidate.py").write_text(source)
            (s.directory / "candidate.mlir").write_text(proved.text)
            self._install(s, proved)
        except Exception as e:                            # noqa: BLE001 (pi, or a refusal)
            s.note = f"stays jax.jit's: no candidate was proved ({type(e).__name__}: {e})"

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the candidates being written (the calls do not wait)."""
        for s in list(self.specs.values()):
            if s.thread is not None:
                s.thread.join(timeout)

    def status(self) -> list[str]:
        """What runs at each signature seen so far, and why."""
        return [s.note for s in self.specs.values()]


def jit(fn=None, *, model: str | None = None, effort: str = "high", token_budget: int | None = None,
        bounds: dict[str, int] | None = None):
    """`jax.jit(fn)`, until a JAX candidate is proved equal to what XLA compiles for `fn`;
    then the proved candidate, compiled by XLA. `bounds` gives each int32 argument (by its
    flattened name) the bound its values are below."""
    if fn is None:
        return lambda f: jit(f, model=model, effort=effort, token_budget=token_budget, bounds=bounds)
    return Jitted(fn, model, effort, token_budget, bounds)
