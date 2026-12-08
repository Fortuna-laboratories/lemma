"""Compatibility shim: `ptx` now lives in `lemma.ptx.ptx`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.ptx')
_sys.modules[__name__] = _mod
