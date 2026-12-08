"""Compatibility shim: `warp` now lives in `lemma.ptx.warp`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.warp')
_sys.modules[__name__] = _mod
