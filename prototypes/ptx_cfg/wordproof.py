"""Compatibility shim: `wordproof` now lives in `lemma.ptx.wordproof`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.wordproof')
_sys.modules[__name__] = _mod
