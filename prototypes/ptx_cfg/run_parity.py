"""Compatibility shim: `run_parity` now lives in `lemma.ptx.run_parity`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.run_parity')
_sys.modules[__name__] = _mod
