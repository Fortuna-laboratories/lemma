"""Install a structured specialization and keep its executable proof artifacts."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import control, control_proof, core, cuda, gpu, llm, prove, types, verify
from .nn import Module
from .source import Unsupported
from .tensor import Tensor, Value, _array_module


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
        self.relational_candidate = None
        self.input_domain = None
        self.native = None
        self.native_origin = None
        self.native_by_shape = {}
        self.device = None
        if os.environ.get('LEMMA_DEVICE', 'auto') != 'cpu' and gpu.available():
            import cupy
            self.device = cupy
        self.status = 'reference'
        self.detail = 'structured CPU interpreter' if self.device is None else 'host control flow with GPU tensor operations'
        self.dir = None

    def valid(self, bound):
        return (self.dtype is core.real_dtype() and self.guards.valid() and all(bound.get(n) is obj for n, obj in self.modules.items())
                and (self.input_domain is None or self.input_domain == _domain(bound, self.params)))

    def matches(self, capture, bound):
        return (self.status == 'verified' and self.valid(bound)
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
        if self.device is not None and self.relational_candidate is not None:
            result = self._run_native(bound)
            if result is not None:
                return result
        return self._execute(bound, self.executor)

    def _run_native(self, bound, expected=None):
        # The relational proof is length-independent; grid layout, buffer sizes
        # and the CUDA proof specialize on the concrete shape and current device.
        from . import native_loop, native_schedule
        from cupy.cuda.compiler import CompileException
        shape = bound[self.params[0]].shape
        key = self.device.cuda.runtime.getDevice(), shape
        errors = (cuda.Reject, CompileException, ArithmeticError, ValueError, TypeError,
                  IndexError, RuntimeError, OSError, RecursionError)
        try:
            if key not in self.native_by_shape:
                base = native_loop.build(self.relational_candidate, self.executor, bound, self.cells)
                if base is None:
                    self.native_by_shape[key] = (None, None, 'shape outside native lowering')
                else:
                    path = Path(self.dir) / ('native-' + native_schedule.key(base.flat)) if self.dir else None
                    if expected is None:
                        expected = self._execute(bound, self.executor)
                    self.native_by_shape[key] = _admit_native(base, path, bound, self.cells, expected, self.pi_options)
        except verify.Rejected:
            raise
        except errors as e:
            self.native, self.native_origin = None, None
            self.detail = f'relational loop induction, native CUDA unavailable ({e})'
            self.native_by_shape[key] = (None, None, self.detail)
        self.native, self.native_origin, self.detail = self.native_by_shape[key]
        if self.native is not None:
            return self.native.run(bound, self.cells)
        return expected

    def _execute(self, bound, graph):
        args = tuple(bound[p] for p in self.params)
        xp = self.device
        if xp is None:
            result = control.run(graph, args, self.cells)
        else:
            transferred = {}
            def to_device(value):
                if type(value) is tuple:
                    return tuple(map(to_device, value))
                if type(value) is Tensor:
                    if value not in transferred:
                        data = xp.asarray(value._v.data, dtype=self.dtype if value.kind == 'real' else None)
                        transferred[value] = Tensor(Value(value.shape, value.kind, data), value.axes)
                    return transferred[value]
                return value
            token = _array_module.set(xp)
            try:
                result = control.run(graph, tuple(map(to_device, args)),
                                     {n: to_device(v) for n, v in self.cells.items()})
            finally:
                _array_module.reset(token)
        def output(t):
            if type(t) is not Tensor:
                raise TypeError('a compiled function returns a tensor, a tuple of tensors, or None')
            if t.kind != 'real':
                raise TypeError('only real outputs are supported')
            data = t._v.data if xp is None else xp.asnumpy(t._v.data)
            return Tensor(Value(t.shape, t.kind, np.asarray(data, dtype=self.dtype)))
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


def _check_outputs(expected, actual):
    if type(actual) is not tuple or type(expected) is not tuple or len(actual) != len(expected):
        raise Unsupported('proposal changed the output signature')
    for a, b in zip(expected, actual, strict=True):
        if (a.shape != b.shape or not np.isfinite(a._v.data).all() or not np.isfinite(b._v.data).all()
                or not np.allclose(a._v.data, b._v.data, rtol=2e-5, atol=2e-6)):
            raise Unsupported('proposal disagrees with reference on the compilation input')


def _admit_native(base, path, bound, cells, expected, options):
    from . import native_proof, native_schedule
    from cupy.cuda.compiler import CompileException

    def evaluate(source):
        groups, threads = native_schedule.decode(source, len(base.flat.defs))
        native = base.with_schedule(groups, threads)
        cert = native_schedule.certify(native)
        _check_outputs(expected, native.run(bound, cells))
        return native, cert

    def check(source):
        evaluate(source)
        return "PASS. Schedule, native CUDA, and tracing outputs verified."

    raw = verify._read(path / 'candidate.schedule') if path else None
    origin = 'saved'
    if raw is None and os.environ.get('LEMMA_LLM', '1') == '0':
        native, origin = base, 'compiler'
        cert = native_schedule.certify(base)
        _check_outputs(expected, base.run(bound, cells))
    else:
        try:
            if raw is None:
                if path is None:
                    raise OSError("the Pi session needs a writable specialization directory")
                prompt = llm.native_prompt(native_schedule.describe(base.flat))
                raw, session = llm.generate(path, options, prompt, check)
                raw = f"// Pi session: {session}\n{raw}"
                origin = 'model'
            native, cert = evaluate(raw)
        except (cuda.Reject, CompileException, subprocess.SubprocessError, OSError, ArithmeticError, ValueError,
                TypeError, RuntimeError) as e:
            raise verify.Rejected(f"native schedule rejected: {e}") from e
    detail = f'relational loop induction, verified native CUDA, one block of {native.threads} threads ({origin})'
    if path:
        try:
            path.mkdir(parents=True, exist_ok=True)
            if origin == 'model':
                with tempfile.NamedTemporaryFile(mode='w', dir=path) as draft:
                    draft.write(raw)
                    draft.flush()
                    try:
                        os.link(draft.name, path / 'candidate.schedule')
                    except FileExistsError:
                        pass
            header = raw.splitlines()[0] + '\n' if origin != 'compiler' and raw.startswith('// Pi session: ') else ''
            verify._write(path / 'kernel.cu', header + native.source)
            verify._write(path / 'spec.lm', native.flat.text())
            verify._write(path / 'Schedule.bend', cert)
            for name, content in base.specialization_files.items():
                verify._write(path / name, content)
            for name, content in native_proof.dependencies():
                verify._write(path / name, content)
            verify._write(path / 'report.txt', detail + '\n')
        except OSError:
            pass
    return native, origin, detail


def _try_relational(bound, kernel, directory):
    from . import relational, relational_proof, structured_proposal
    domain = _domain(bound, kernel.params)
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
            raw, session = llm.generate(directory, kernel.pi_options, llm.control_prompt(kernel.spec.text()), check)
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
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if generated:
            with tempfile.NamedTemporaryFile(mode='w', dir=directory) as draft:
                draft.write(raw)
                draft.flush()
                try:
                    os.link(draft.name, path)
                except FileExistsError:
                    pass
        verify._write(directory / 'candidate.control.lm', program.text())
        verify._write(directory / 'Equivalence.bend', verdict.certificate)
        verify._write(directory / 'Relational.bend', relational_proof.LIBRARY.read_text())
        verify._write(directory / 'Fold.bend', relational_proof.fold_coverage.LIBRARY.read_text())
        for name, source in verdict.auxiliary_files.items():
            verify._write(directory / name, source)
    except OSError:
        pass
    if kernel.device is not None:
        return kernel._run_native(bound, expected=actual)
    return actual


def install(fn, bound, kernel):
    kernel.dir = verify.kernel_dir(fn, kernel)
    directory = Path(kernel.dir)
    result = _try_relational(bound, kernel, directory)
    if result is not None:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            verify._write(directory / 'control.lm', kernel.spec.text())
            verify._write(directory / 'report.txt', kernel.detail + '\n')
        except OSError:
            kernel.dir = None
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
    try:
        directory.mkdir(parents=True, exist_ok=True)
        verify._write(directory / 'control.lm', kernel.spec.text())
        verify._write(directory / 'report.txt', kernel.detail + '\n')
        if verdict.certificate:
            verify._write(directory / 'Equivalence.bend', verdict.certificate)
            verify._write(directory / 'Control.bend', control_proof.LIBRARY.read_text())
            for name, source in verdict.auxiliary_files.items():
                verify._write(directory / name, source)
    except OSError:
        kernel.dir = None
    return kernel.run(bound), kernel
