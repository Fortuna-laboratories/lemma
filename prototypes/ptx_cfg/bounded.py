"""Compatibility shim: `bounded` now lives in `lemma.ptx.bounded`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.bounded')
_sys.modules[__name__] = _mod
