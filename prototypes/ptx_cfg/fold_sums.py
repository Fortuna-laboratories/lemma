"""Compatibility shim: `fold_sums` now lives in `lemma.ptx.fold_sums`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.fold_sums')
_sys.modules[__name__] = _mod
