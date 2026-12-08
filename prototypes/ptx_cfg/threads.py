"""Compatibility shim: `threads` now lives in `lemma.ptx.threads`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.threads')
_sys.modules[__name__] = _mod
