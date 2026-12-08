"""Compatibility shim: `infer_loops` now lives in `lemma.ptx.infer_loops`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.infer_loops')
_sys.modules[__name__] = _mod
