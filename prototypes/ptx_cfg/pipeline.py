"""Compatibility shim: `pipeline` now lives in `lemma.ptx.pipeline`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.pipeline')
_sys.modules[__name__] = _mod
