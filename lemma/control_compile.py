"""Run a function that keeps its loops: the structured specialization and its CPU interpreter."""
from hashlib import sha256
import inspect
import os
from pathlib import Path

import numpy as np

from . import control, core, types, verify
from .nn import Module
from .tensor import Tensor, Value


class ControlKernel:
    def __init__(self, fn, capture, options):
        self.pi_options = options
        self.dtype = core.real_dtype()
        self.spec = self.ir = capture.program
        self.modules = capture.modules
        self.guards = capture.guards
        self.params = self.spec.functions[0].params
        self.sig = inspect.signature(fn)
        self.checked = types.checked(fn, implementation=self._call) if fn.__annotations__ else None
        self.encoding = repr(self.spec)
        # Preserve the cache address of existing default structured specializations.
        self.key = sha256(('control\n' + self.encoding + 'unroll=1').encode()).hexdigest()[:12]
        self.executor = control.lower(self.spec)
        self.cells = {i.arg: capture.cells[i.arg] for i in self.executor.code if i.op == 'capture'}
        self.candidate = None
        self.input_domain = None
        self.status = 'reference'
        self.detail = 'structured CPU interpreter'
        self.dir = None

    def valid(self, bound):
        return (self.dtype is core.real_dtype() and self.guards.valid() and all(bound.get(n) is obj for n, obj in self.modules.items())
                and (self.input_domain is None or self.input_domain == _domain(bound, self.params)))

    def matches(self, capture, bound):
        return (self.valid(bound)
                and self.encoding == repr(capture.program)
                and all(capture.cells.get(n) is t for n, t in self.cells.items()))

    def run(self, bound):
        if self.checked is not None:
            args = inspect.BoundArguments(self.sig, bound)
            return self.checked(*args.args, **args.kwargs)
        return self._run(bound)

    def _call(self, *args, **kwargs):
        return self._run(self.sig.bind(*args, **kwargs).arguments)

    def _run(self, bound):
        return self._execute(bound, self.executor)

    def _execute(self, bound, graph):
        args = tuple(bound[p] for p in self.params)
        result = control.run(graph, args, self.cells)
        def output(t):
            if type(t) is not Tensor:
                raise TypeError('a compiled function returns a tensor, a tuple of tensors, or None')
            if t.kind != 'real':
                raise TypeError('only real outputs are supported')
            return Tensor(Value(t.shape, t.kind, np.asarray(t._v.data, dtype=self.dtype)))
        if result is None:
            return None
        return tuple(map(output, result)) if type(result) is tuple else output(result)


def _domain(bound, params):
    if not params:
        return None
    x = bound.get(params[0])
    if (type(x) is Tensor and x.kind == 'real' and x.ndim == 3 and
            all(isinstance(bound.get(k), Module) for k in params[1:])):
        return x.shape[0], x.shape[2]
    return None


def install(fn, bound, kernel):
    """A function that keeps its loops runs as written, on the CPU interpreter. Nothing is
    verified here and nothing is asked of the LLM: its CUDA is the only candidate Lemma
    accepts, and CUDA is read only against a flat trace so far (`loops=False`)."""
    if verify.CLI_HOOK is not None:
        verify.CLI_HOOK.control(kernel, fn)
    if os.environ.get('LEMMA_DEVICE', 'auto') == 'gpu':
        # Lemma writes no CUDA of its own, so there is nothing to run on the GPU, and the
        # call does not move to the CPU quietly.
        kernel.status = 'rejected'
        kernel.detail = ('LEMMA_DEVICE=gpu, but a function that keeps its loops runs on the CPU interpreter only. '
                         'Compile it with loops=False to unroll it at the called shape and let the LLM write its CUDA')
        raise verify.Rejected(f'{fn.__name__}: {kernel.detail}', kernel)
    kernel.dir = verify.kernel_dir(fn, kernel)
    try:
        directory = Path(kernel.dir)
        directory.mkdir(parents=True, exist_ok=True)
        verify._write(directory / 'control.lm', kernel.spec.text())
        verify._write(directory / 'report.txt', kernel.detail + '\n')
    except OSError:
        kernel.dir = None
    return kernel.run(bound), kernel
