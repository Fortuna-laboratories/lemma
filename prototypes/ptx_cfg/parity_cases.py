"""Compatibility shim: `parity_cases` now lives in `lemma.ptx.parity_cases`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.parity_cases')
_sys.modules[__name__] = _mod
