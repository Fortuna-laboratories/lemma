"""Compatibility shim: `sem` now lives in `lemma.ptx.sem`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.sem')
_sys.modules[__name__] = _mod
