"""Compatibility shim: `prover_patch` now lives in `lemma.ptx.prover_patch`."""
import importlib as _importlib, sys as _sys
_mod = _importlib.import_module('lemma.ptx.prover_patch')
_sys.modules[__name__] = _mod
