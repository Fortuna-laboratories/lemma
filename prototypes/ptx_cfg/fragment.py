"""Compatibility shim: `fragment` now lives in `lemma.ptx.fragment`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.fragment')
_sys.modules[__name__] = _mod
