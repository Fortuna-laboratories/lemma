"""Compatibility shim: `uop` now lives in `lemma.ptx.uop`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.uop')
_sys.modules[__name__] = _mod
