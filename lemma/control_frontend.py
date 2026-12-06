"""Read pure Python control flow once from bytecode-matched source."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import inspect
from types import CodeType, FunctionType, MethodType, ModuleType

from . import control as ir
from . import nn
from .source import MISSING, Bindings, Unsupported, source
from .tensor import Tensor, ones, tensor, zeros


_BINARY = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div', ast.FloorDiv: 'floordiv',
           ast.Mod: 'mod', ast.Pow: 'pow', ast.MatMult: 'matmul', ast.Eq: 'eq', ast.NotEq: 'ne',
           ast.Lt: 'lt', ast.LtE: 'le', ast.Gt: 'gt', ast.GtE: 'ge'}
_BUILTINS = {range: 'range', len: 'len', tuple: 'tuple', sum: 'builtin_sum', zip: 'zip',
             nn.functional._linear: 'linear', nn.functional._affine: 'affine',
             nn.functional._maximum: 'maximum', zeros: 'zeros', ones: 'ones', tensor: 'tensor'}
_LINEAR_CALL = nn.Linear.__call__
_SCALARS = (type(None), bool, int, float)
_AXIS_SIZES = nn.Module._axis_sizes


def _target(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, (ast.Tuple, ast.List)):
        return tuple(_target(e) for e in n.elts)
    raise Unsupported('assignment outside local variables')


def _safe_arg(x):
    return type(x) in (*_SCALARS, Tensor) or (type(x) is tuple and all(map(_safe_arg, x)))


@dataclass
class Capture:
    program: ir.Program
    guards: Bindings
    cells: dict[str, Tensor]
    modules: dict[str, nn.Module]


class _Reader:
    def __init__(self, cells):
        self.paths = {id(t): path for path, t in cells}
        self.guards = Bindings()
        self.functions = []
        self.ids = {}
        self.calls = []
        self.control = False

    def function(self, fn, modules=None):
        from .compiler import Compiled
        if type(fn) is Compiled:
            if fn.fn.__annotations__:
                raise Unsupported('nested compiled call with runtime type checks')
            fn = fn.fn
        if type(fn) is not FunctionType:
            raise Unsupported('unsupported callable')
        modules = modules or {}
        key = fn, tuple((name, id(obj)) for name, obj in modules.items())
        if key in self.ids:
            return self.ids[key]
        sig = inspect.signature(fn, follow_wrapped=False)
        if any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
               for p in sig.parameters.values()):
            raise Unsupported('variadic functions')
        i = self.ids[key] = len(self.functions)
        self.functions.append(None)
        self.guards.code[fn] = fn.__code__
        stmts = source(fn.__code__)
        reader = _Function(self, fn, fn.__code__, i, modules=modules)
        params = tuple(p for p in sig.parameters if i == 0 or p not in modules)
        self.functions[i] = ir.Function(fn.__name__, params, reader.body(stmts))
        return i

    def recursive(self):
        graph = TopologicalSorter()
        for caller, callee in self.calls:
            graph.add(caller, callee)
        try:
            graph.prepare()
        except CycleError:
            return True
        return False


class _Function:
    def __init__(self, reader, fn, code, index, nested=None, captures=(), modules=None):
        self.reader, self.fn, self.code, self.index = reader, fn, code, index
        self.locals = set(code.co_varnames) | set(code.co_cellvars)
        self.closure = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        self.nested = {} if nested is None else nested
        self.captures = {name: '$' + name for name in captures}
        self.modules = modules or {}
        self.comprehension_locals = set()

    def body(self, stmts):
        # Lift a group of local helpers with a shared lexical environment.
        # The additional arguments are private and are forwarded through
        # sibling and recursive calls, even if a helper shadows an outer name.
        stmts = list(stmts)
        if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant):
            if type(stmts[0].value.value) is str:
                stmts.pop(0)
        group = []
        while stmts and isinstance(stmts[0], ast.FunctionDef):
            group.append(stmts.pop(0))
        if group:
            self.helpers(group, stmts)
        if any(isinstance(n, ast.Name) and n.id in self.modules and isinstance(n.ctx, ast.Store)
               for s in stmts for n in ast.walk(s)):
            raise Unsupported('rebound module parameter')
        return self.block(stmts)

    def helpers(self, group, rest):
        if self.nested:
            raise Unsupported('nested groups of local functions')
        names = {node.name for node in group}
        if len(names) != len(group) or any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                                           and n.id in names for s in rest for n in ast.walk(s)):
            raise Unsupported('rebound local function')
        codes = {c.co_firstlineno: c for c in self.code.co_consts if isinstance(c, CodeType)}
        definitions = []
        captures = set()
        for n in group:
            a = n.args
            if (n.decorator_list or n.type_params or a.defaults or a.kw_defaults or a.kwarg or a.vararg
                    or n.lineno not in codes):
                raise Unsupported('unsupported local function signature')
            code = codes[n.lineno]
            params = tuple(p.arg for p in (*a.posonlyargs, *a.args))
            captures.update(set(code.co_freevars) & self.locals - names)
            definitions.append((n, code, params))
        if not captures.issubset(self.code.co_varnames[:self.code.co_argcount + self.code.co_kwonlyargcount]):
            raise Unsupported('local function captures a possibly unbound local')
        if captures.intersection(self.modules):
            raise Unsupported('local function captures a module parameter')
        captures = tuple(sorted(captures))
        for n, code, params in definitions:
            self.nested[n.name] = len(self.reader.functions), len(params), captures
            self.reader.functions.append(None)
        for n, code, params in definitions:
            i = self.nested[n.name][0]
            nested = _Function(self.reader, self.fn, code, i, self.nested, captures)
            hidden = tuple(nested.captures.values())
            self.reader.functions[i] = ir.Function(n.name, params + hidden, nested.body(n.body))

    def static(self, n):
        if isinstance(n, ast.Attribute):
            obj = self.static(n.value)
            if type(obj) is ModuleType and n.attr in vars(obj):
                value = vars(obj)[n.attr]
                self.reader.guards.member(obj, n.attr, value)
                return value
            if isinstance(obj, nn.Module):
                return self.member(obj, n.attr)
        if isinstance(n, ast.Name) and n.id in self.modules:
            return self.modules[n.id]
        if isinstance(n, ast.Name) and n.id in self.comprehension_locals:
            return MISSING
        if not isinstance(n, ast.Name) or n.id in self.locals or n.id in self.captures or n.id in self.nested:
            return MISSING
        if n.id in self.closure:
            cell = self.closure[n.id]
            value = cell.cell_contents
            self.reader.guards.closures.append((cell, value))
            return value
        value = self.fn.__globals__.get(n.id, self.fn.__builtins__.get(n.id, MISSING))
        self.reader.guards.names[self.fn, n.id] = value
        return value

    def member(self, obj, name):
        cls = type(obj)
        if (inspect.getattr_static(cls, '__getattribute__') is not object.__getattribute__
                or inspect.getattr_static(cls, '__getattr__', MISSING) is not MISSING):
            raise Unsupported('dynamic module attribute')
        self.reader.guards.member(cls, '__getattribute__', object.__getattribute__)
        self.reader.guards.member(cls, '__getattr__', MISSING)
        value = inspect.getattr_static(obj, name, MISSING)
        if value is MISSING:
            raise Unsupported('missing module attribute')
        self.reader.guards.member(obj, name, value)
        if name in vars(obj):
            if value is not vars(obj)[name]:
                raise Unsupported('module data descriptor')
            return value
        if type(value) is FunctionType:
            return MethodType(value, obj)
        if type(value) in _SCALARS:
            return value
        raise Unsupported('module descriptor')

    def constant(self, value):
        if type(value) in _SCALARS:
            return ir.Expr('literal', arg=value)
        if type(value) is Tensor and id(value) in self.reader.paths:
            return ir.Expr('capture', arg=self.reader.paths[id(value)])
        raise Unsupported('unsupported Python value')

    def expr(self, n):
        if n is None:
            return self.constant(None)
        if isinstance(n, ast.Name):
            if n.id in self.comprehension_locals:
                return ir.Expr('local', arg=n.id)
            if n.id in self.modules:
                raise Unsupported('module used as a dynamic value')
            if n.id in self.nested and (self.code is self.fn.__code__ or n.id not in self.locals):
                raise Unsupported('escaping local function')
            if n.id in self.locals:
                return ir.Expr('local', arg=n.id)
            if n.id in self.captures:
                return ir.Expr('local', arg=self.captures[n.id])
            return self.constant(self.static(n))
        if isinstance(n, ast.Constant):
            return self.constant(n.value)
        if isinstance(n, (ast.List, ast.Tuple)):
            if any(isinstance(v, ast.Starred) for v in n.elts):
                chunks = tuple(ir.Expr('tuple', (self.expr(v.value),)) if isinstance(v, ast.Starred)
                               else ir.Expr('pack', (self.expr(v),)) for v in n.elts)
                packed = ir.Expr('concat', chunks)
            else:
                packed = ir.Expr('pack', tuple(map(self.expr, n.elts)))
            return ir.Expr('list', (packed,)) if isinstance(n, ast.List) else packed
        if isinstance(n, ast.BinOp) and type(n.op) in _BINARY:
            return ir.Expr(_BINARY[type(n.op)], (self.expr(n.left), self.expr(n.right)))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _BINARY:
            return ir.Expr(_BINARY[type(n.ops[0])], (self.expr(n.left), self.expr(n.comparators[0])))
        if isinstance(n, ast.UnaryOp):
            op = {ast.USub: 'neg', ast.UAdd: 'pos', ast.Not: 'not'}.get(type(n.op))
            if op:
                return ir.Expr(op, (self.expr(n.operand),))
        if isinstance(n, ast.IfExp):
            return ir.Expr('choose', tuple(map(self.expr, (n.test, n.body, n.orelse))))
        if isinstance(n, ast.BoolOp):
            return ir.Expr('and' if isinstance(n.op, ast.And) else 'or', tuple(map(self.expr, n.values)))
        if isinstance(n, ast.Slice):
            return ir.Expr('slice', tuple(map(self.expr, (n.lower, n.upper, n.step))))
        if isinstance(n, ast.Subscript):
            return ir.Expr('index', (self.expr(n.value), self.expr(n.slice)))
        if isinstance(n, ast.Attribute):
            value = self.static(n)
            if value is not MISSING:
                return self.constant(value)
            if n.attr in ('shape', 'ndim'):
                return ir.Expr(n.attr, (self.expr(n.value),))
        if isinstance(n, ast.Call):
            return self.call(n)
        if isinstance(n, ast.ListComp):
            return ir.Expr('list', (self.comprehension(n),))
        raise Unsupported(f'unsupported expression {type(n).__name__}')

    def comprehension(self, n):
        if len(n.generators) != 1 or n.generators[0].ifs or n.generators[0].is_async:
            raise Unsupported('unsupported comprehension clauses')
        clause = n.generators[0]
        target = _target(clause.target)
        iterable = self.expr(clause.iter)
        outer = self.comprehension_locals
        self.comprehension_locals = outer | {v.id for v in ast.walk(clause.target) if isinstance(v, ast.Name)}
        try:
            element = self.expr(n.elt)
        finally:
            self.comprehension_locals = outer
        self.reader.control = True
        return ir.Expr('map', (iterable, element), target)

    def operand(self, n):
        obj = self.static(n)
        return obj if isinstance(obj, nn.Module) else self.expr(n)

    def call(self, n):
        if any(k.arg is None for k in n.keywords):
            raise Unsupported('dynamic keyword arguments')
        callee = self.static(n.func)
        if len(n.args) == 1 and isinstance(n.args[0], ast.GeneratorExp) and not n.keywords and (
                callee is tuple or callee is sum):
            return ir.Expr(_BUILTINS[callee], (self.comprehension(n.args[0]),))
        args = tuple(map(self.operand, n.args))
        kw = {k.arg: self.operand(k.value) for k in n.keywords}
        module_args = any(isinstance(v, nn.Module) for v in (*args, *kw.values()))
        if (isinstance(n.func, ast.Name) and n.func.id in self.nested
                and (self.code is self.fn.__code__ or n.func.id in self.code.co_freevars)):
            i, arity, captures = self.nested[n.func.id]
            if module_args or kw or len(args) != arity:
                raise Unsupported('local functions require positional arguments')
            self.reader.calls.append((self.index, i))
            hidden = tuple(ir.Expr('local', arg=self.captures.get(k, k)) for k in captures)
            return ir.Expr('call', args + hidden, i)
        if not module_args and callee is MISSING and isinstance(n.func, ast.Attribute) and n.func.attr in ir.METHODS:
            return ir.Expr(n.func.attr, (self.expr(n.func.value), *args, *kw.values()), tuple(kw))
        if callee is ir._PRIMITIVES['functional_linear'] and not module_args:
            if len(args) == 2 and tuple(kw) == ('bias',):
                args, kw = (*args, kw['bias']), {}
            if not kw and len(args) in (2, 3):
                for op in ('linear', 'affine'):
                    impl = getattr(nn.functional, '_' + op)
                    if impl is not ir._PRIMITIVES[op]:
                        raise Unsupported('custom linear implementation')
                    self.reader.guards.member(nn.functional, '_' + op, impl)
                return ir.Expr('functional_linear', args)
        for obj, op in _BUILTINS.items():
            if not module_args and callee is obj and not kw:
                return ir.Expr(op, args)
        if not module_args and callee is zip and tuple(kw) == ('strict',):
            return ir.Expr('zip_strict', (*args, kw['strict']))
        if isinstance(callee, nn.Module):
            obj = callee
            if '__call__' in vars(obj):
                raise Unsupported('instance shadows special method')
            callee = self.member(obj, '__call__')
            if type(obj) is nn.Linear and callee.__func__ is _LINEAR_CALL:
                if len(args) != 1 or kw or module_args:
                    raise Unsupported('unsupported linear call')
                sizes = self.member(obj, '_axis_sizes')
                if type(sizes) is not MethodType or sizes.__func__ is not _AXIS_SIZES:
                    raise Unsupported('custom linear axis sizes')
                weight = self.member(obj, 'weight')
                bias = inspect.getattr_static(obj, 'bias', MISSING)
                self.reader.guards.member(obj, 'bias', bias)
                if type(weight) is not Tensor or (bias is not MISSING and type(bias) is not Tensor):
                    raise Unsupported('unsupported linear parameters')
                op = 'linear' if bias is MISSING else 'affine'
                impl = getattr(nn.functional, '_' + op)
                if impl is not ir._PRIMITIVES[op]:
                    raise Unsupported('custom linear implementation')
                self.reader.guards.member(nn.functional, '_' + op, impl)
                params = (weight,) if bias is MISSING else (weight, bias)
                return ir.Expr(op, (*args, *map(self.constant, params)))
        if type(callee) is MethodType and isinstance(callee.__self__, nn.Module):
            args = (callee.__self__, *args)
            callee = callee.__func__
        from .compiler import Compiled
        if type(callee) in (FunctionType, Compiled):
            fn = callee.fn if type(callee) is Compiled else callee
            sig = inspect.signature(fn, follow_wrapped=False)
            try:
                bound = sig.bind(*args, **kw)
            except TypeError as e:
                raise Unsupported('unsupported helper arguments') from e
            # Reordering evaluation of keyword expressions can change Python
            # exceptions or termination. Only reorder already-available values.
            if (list(kw) != [k for k in bound.arguments if k in kw]
                    and any(isinstance(e, ir.Expr) and e.op not in ('literal', 'local', 'capture') for e in kw.values())):
                raise Unsupported('evaluation order of helper keyword arguments')
            modules = {p: v for p, v in bound.arguments.items() if isinstance(v, nn.Module)}
            entry = self.reader.function(callee, modules)
            self.reader.calls.append((self.index, entry))
            ordered = tuple(self.constant(None) if p in modules else
                            bound.arguments[p] if p in bound.arguments else self.constant(v.default)
                            for p, v in sig.parameters.items() if entry == 0 or p not in modules)
            return ir.Expr('call', ordered, entry)
        raise Unsupported('unknown function call')

    def block(self, stmts):
        out = []
        for n in stmts:
            if isinstance(n, ast.Return):
                out.append(ir.Return(self.expr(n.value)))
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                out.append(ir.Bind(_target(n.targets[0]), self.expr(n.value)))
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and type(n.op) in _BINARY:
                op = 'i' + _BINARY[type(n.op)]
                out.append(ir.Bind(n.target.id, ir.Expr(op, (self.expr(n.target), self.expr(n.value)))))
            elif isinstance(n, ast.For):
                self.reader.control = True
                out.append(ir.Fold(_target(n.target), self.expr(n.iter), self.block(n.body), self.block(n.orelse)))
            elif isinstance(n, ast.While):
                self.reader.control = True
                out.append(ir.While(self.expr(n.test), self.block(n.body), self.block(n.orelse)))
            elif isinstance(n, ast.If):
                out.append(ir.If(self.expr(n.test), self.block(n.body), self.block(n.orelse)))
            elif isinstance(n, (ast.Break, ast.Continue)):
                out.append(ir.Exit('break' if isinstance(n, ast.Break) else 'continue'))
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                c = n.value
                if (isinstance(c.func, ast.Attribute) and c.func.attr == 'append'
                        and isinstance(c.func.value, ast.Name) and c.func.value.id in self.locals
                        and len(c.args) == 1 and not c.keywords):
                    row = c.func.value
                    out.append(ir.Bind(row.id, ir.Expr('append', (self.expr(row), self.expr(c.args[0])))))
                else:
                    raise Unsupported('effectful statement')
            elif isinstance(n, ast.Pass) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                             and type(n.value.value) is str):
                continue
            else:
                raise Unsupported(f'unsupported statement {type(n).__name__}')
        return tuple(out)


def capture(fn, bound, cells):
    modules = {p: v for p, v in bound.items() if isinstance(v, nn.Module)}
    if not all(_safe_arg(v) for p, v in bound.items() if p not in modules) or len(dict(cells)) != len(cells):
        return None
    reader = _Reader(cells)
    try:
        reader.function(fn, modules)
    except Unsupported:
        return None
    if reader.control or reader.recursive():
        return Capture(ir.Program(tuple(reader.functions)), reader.guards, dict(cells), modules)
    return None
