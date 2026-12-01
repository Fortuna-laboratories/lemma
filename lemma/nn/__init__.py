"""Modules.  `Linear` below is the spec people read: it is ordinary lemma code."""

from .. import types
from ..tensor import PARAMS, Tensor, rand, zeros
from ..types import einsum


class Module:
    """A container of parameters and submodules.

    Subclasses define `__call__` directly.  There is no `forward`, because
    there are no hooks.
    """

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        call = cls.__dict__.get("__call__")
        if call is not None:
            cls.__call__ = types.checked(call, self_sizes=lambda self: self._axis_sizes())

    def __init__(self):
        pass

    def __setattr__(self, name, value):
        if isinstance(value, Tensor):
            value.is_param = True
            value.axes = types.attr_labels(self, name, value)
            PARAMS.add(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Tensor):
                    item.is_param = True
                    PARAMS.add(item)
        object.__setattr__(self, name, value)

    def _axis_sizes(self):
        return types.instance_sizes(self)

    def named_parameters(self, prefix: str = ""):
        for name, value in vars(self).items():
            if isinstance(value, Tensor):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix + name + ".")
            elif isinstance(value, (list, tuple)):
                for k, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{prefix}{name}.{k}.")
                    elif isinstance(item, Tensor):
                        yield f"{prefix}{name}.{k}", item

    def parameters(self) -> list[Tensor]:
        seen, out = set(), []
        for _, p in self.named_parameters():
            if id(p) not in seen:                   # a tied weight is one parameter
                seen.add(id(p))
                out.append(p)
        return out


class Linear[I, O](Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.weight: Tensor[O, I] = (rand(o, i) * 2 - 1) / i ** 0.5
        self.bias: Tensor[O] = zeros(o)

    def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]:
        return einsum[*Bs, O](x, self.weight) + self.bias


from . import functional  # noqa: E402,F401
