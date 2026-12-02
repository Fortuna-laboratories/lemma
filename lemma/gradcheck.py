"""Numerically audit a scalar backward pass with independent forward-mode AD."""
import numpy as np

from . import core


def _tangent(expr, active):
    """Linearize a forward equation in place, keeping all its original indices."""
    if isinstance(expr, core.Read):
        return core.Read("d_" + expr.tensor, expr.idx) if expr.tensor in active else core.ZERO
    if isinstance(expr, (core.Const, core.Rand)):
        return core.ZERO
    if isinstance(expr, core.Add):
        return core.add(_tangent(expr.a, active), _tangent(expr.b, active))
    if isinstance(expr, core.Mul):
        return core.add(core.mul(_tangent(expr.a, active), expr.b), core.mul(expr.a, _tangent(expr.b, active)))
    if isinstance(expr, core.Neg):
        return core.neg(_tangent(expr.a, active))
    if isinstance(expr, core.Sum):
        return core.Sum(expr.var, expr.size, _tangent(expr.body, active), _tangent(expr.init, active))
    if isinstance(expr, core.Select):
        return core.Select(expr.i, expr.j, _tangent(expr.a, active), _tangent(expr.b, active))
    if isinstance(expr, core.Fn):
        x = expr.a
        if expr.name == "exp":
            slope = expr
        elif expr.name == "log":
            slope = core.Fn("recip", x)
        elif expr.name == "recip":
            slope = core.neg(core.mul(expr, expr))
        elif expr.name == "sqrt":
            slope = core.mul(core.Const(0.5), core.Fn("recip", expr))
        elif expr.name == "relu":
            slope = core.Fn("step", x)
        elif expr.name == "step":
            return core.ZERO
        else:
            raise ValueError(f"unknown scalar function {expr.name}")
        return core.mul(slope, _tangent(x, active))
    raise TypeError(f"cannot linearize {type(expr).__name__}")


def check_backward(root, parameters, gradients):
    """Compare two independent JVPs with projections of the new reverse gradients.

    Walk the forward graph from the loss independently of reverse dependency
    discovery. Only numeric arrays are allocated, including during tracing.
    """
    rng = np.random.default_rng(42)
    dtype = core.real_dtype()
    rtol, atol = (1e-5, 1e-6) if dtype is np.float32 else (1e-8, 1e-10)
    for _ in range(2):
        tangents = {}
        projections = []

        def visit(value):
            if value.name in tangents:
                return tangents[value.name]
            if value.name in parameters:
                delta = rng.standard_normal(value.shape, dtype=dtype)
                grad = gradients.get(value.name)
                if grad is not None:
                    projections.append(float(np.vdot(grad.data, delta)))
            elif value.body is None or value.stop_gradient:
                delta = None
            else:
                env = {name: parent.data for name, parent in value.parents.items()}
                active = set()
                for name, parent in value.parents.items():
                    if parent.kind == "real" and (direction := visit(parent)) is not None:
                        active.add(name)
                        env["d_" + name] = direction
                delta = None
                if active:
                    equation = core.Def(value.name, value.vars, value.shape, _tangent(value.body, active))
                    delta = core.evaluate(equation, env)
            tangents[value.name] = delta
            return delta

        direction = visit(root)
        forward = 0.0 if direction is None else float(direction)
        reverse = sum(projections)
        if not (np.isfinite(forward) and np.isfinite(reverse)
                and np.isclose(forward, reverse, rtol=rtol, atol=atol)):
            raise ArithmeticError(f"gradient check failed: forward derivative {forward}, reverse projection {reverse}")
