"""Compatibility shim: `parity_report` now lives in `lemma.ptx.parity_report`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.parity_report')
_sys.modules[__name__] = _mod
