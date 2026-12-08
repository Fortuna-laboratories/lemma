"""Compatibility shim: `multi_gpu` now lives in `lemma.ptx.multi_gpu`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.multi_gpu')
_sys.modules[__name__] = _mod
