"""Compatibility shim: `stem_claim` now lives in `lemma.ptx.stem_claim`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.stem_claim')
_sys.modules[__name__] = _mod
