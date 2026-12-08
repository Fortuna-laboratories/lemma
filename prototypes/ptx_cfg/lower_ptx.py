"""Compatibility shim: `lower_ptx` now lives in `lemma.ptx.lower_ptx`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.lower_ptx')
_sys.modules[__name__] = _mod
