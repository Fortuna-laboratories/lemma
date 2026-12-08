"""Compatibility shim: `schemas` now lives in `lemma.ptx.schemas`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.schemas')
_sys.modules[__name__] = _mod
