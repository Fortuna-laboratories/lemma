"""Modules.  `Linear` below is the spec people read: it is ordinary lemma code."""

import weakref

from .. import types
from ..tensor import PARAMS, Tensor, rand, zeros
from ..types import einsum
from . import functional


# Python lists can be mutated through aliases without going through __setattr__.
_list_owners = weakref.WeakValueDictionary()


def _register(parameter):
    parameter.is_param = True
    PARAMS.add(parameter)


def _refresh_list_parameters():
    for module in list(_list_owners.values()):
        for value in vars(module).values():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, Tensor) and not item.is_param:
                        _register(item)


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
            value.axes = types.attr_labels(self, name, value)
            _register(value)
        elif isinstance(value, (list, tuple)):
            if isinstance(value, list):
                _list_owners[id(self)] = self
            for item in value:
                if isinstance(item, Tensor):
                    _register(item)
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
                        if not item.is_param:
                            _register(item)
                        yield f"{prefix}{name}.{k}", item

    def parameters(self) -> list[Tensor]:
        seen, out = set(), []
        for _, p in self.named_parameters():
            if id(p) not in seen:                   # a tied weight is one parameter
                seen.add(id(p))
                out.append(p)
        return out


class Linear[I, O](Module):
    def __init__(self, i: int, o: int, bias: bool = True):
        super().__init__()
        self.weight: Tensor[O, I] = (rand(o, i) * 2 - 1) / i ** 0.5
        if bias:
            self.bias: Tensor[O] = zeros(o)

    def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]:
        # Keep the original affine equation (and its existing CUDA cache key).
        if hasattr(self, "bias"):
            return functional._affine(x, self.weight, self.bias)
        return functional._linear(x, self.weight)
