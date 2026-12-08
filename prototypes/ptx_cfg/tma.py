"""Compatibility shim: `tma` now lives in `lemma.ptx.tma`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.tma')
_sys.modules[__name__] = _mod
