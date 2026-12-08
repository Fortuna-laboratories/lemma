"""Compatibility shim: `ints` now lives in `lemma.ptx.ints`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.ints')
_sys.modules[__name__] = _mod
