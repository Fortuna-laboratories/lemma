"""Compatibility shim: `vc` now lives in `lemma.ptx.vc`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.vc')
_sys.modules[__name__] = _mod
