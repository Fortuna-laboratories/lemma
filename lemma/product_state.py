"""Model-proposed loop-carried tensor values, evaluated on immutable original inputs."""
import ast

from . import relational_terms as rt
from .relational_eval import Evaluator, _tensor
from .source import Unsupported
from .structured_proposal import Reader


def value(rule, program, inputs_env, iteration, bounds):
    if (type(rule) is not dict or set(rule) != {'value'} or type(rule['value']) is not str
            or 'i' in inputs_env):
        raise Unsupported('a tensor value invariant uses the reserved iteration index i')
    expr = Reader(program).expr(ast.parse(rule['value'], mode='eval').body)
    v = Evaluator(program, bounds=bounds, canonical_indices=True).expr(expr, dict(inputs_env, i=iteration))
    if not _tensor(v):
        raise Unsupported('a value invariant must denote a tensor on the original inputs')
    return rt.normalize(v, bounds)
