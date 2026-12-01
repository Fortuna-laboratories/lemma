"""Source and binding checks for the structured Python frontend."""
import ast
import builtins
from functools import lru_cache
import inspect
import tokenize
from types import CodeType


MISSING = object()


class Unsupported(ValueError):
    """This Python construct requires the ordinary tracer."""


def _fingerprint(code):
    constants = tuple(_fingerprint(x) if isinstance(x, CodeType) else (type(x), repr(x)) for x in code.co_consts)
    return (code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            code.co_exceptiontable, code.co_flags, code.co_argcount, code.co_kwonlyargcount, code.co_posonlyargcount)


@lru_cache(maxsize=256)
def source(code):
    # A file may have changed since import. Only consume its AST if compiling
    # it reproduces the executing function, including nested comprehensions.
    try:
        with tokenize.open(code.co_filename) as source:
            tree = ast.parse(source.read())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                    and n.name == code.co_name
                    and min([n.lineno, *(d.lineno for d in n.decorator_list)]) == code.co_firstlineno)
        compiled = builtins.compile(tree, code.co_filename, "exec", dont_inherit=True)
        scope = [compiled]
        while scope:
            other = scope.pop()
            if other.co_qualname == code.co_qualname and other.co_firstlineno == code.co_firstlineno:
                break
            scope.extend(c for c in other.co_consts if isinstance(c, CodeType))
        else:
            raise Unsupported("function is absent from its source")
    except (OSError, TypeError, ValueError, SyntaxError, StopIteration) as e:
        raise Unsupported("function source is unavailable") from e
    if _fingerprint(code) != _fingerprint(other):
        raise Unsupported("source does not reproduce the loaded function")
    return node.body


class Bindings:
    """The specific Python definitions that justified this specialization."""
    def __init__(self):
        self.code = {}
        self.members = {}
        self.names = {}
        self.closures = []

    def member(self, obj, name, value):
        self.members[id(obj), name] = (obj, name, value)

    def valid(self):
        return (all(fn.__code__ is code for fn, code in self.code.items())
                and all(inspect.getattr_static(obj, name, MISSING) is value for obj, name, value in self.members.values())
                and all(fn.__globals__.get(n, fn.__builtins__.get(n, MISSING)) is value for (fn, n), value in self.names.items())
                and all(cell.cell_contents is value for cell, value in self.closures))
