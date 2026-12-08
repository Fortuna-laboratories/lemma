"""Compatibility shim: `bitproof` now lives in `lemma.ptx.bitproof`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.bitproof')
_sys.modules[__name__] = _mod
