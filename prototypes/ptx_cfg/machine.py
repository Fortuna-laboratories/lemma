"""Compatibility shim: `machine` now lives in `lemma.ptx.machine`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.machine')
_sys.modules[__name__] = _mod
