"""Compatibility shim: `literal` now lives in `lemma.ptx.literal`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.literal')
_sys.modules[__name__] = _mod
