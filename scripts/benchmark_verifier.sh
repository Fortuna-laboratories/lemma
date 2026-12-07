#!/usr/bin/env bash
# Run from the checkout being measured. Base and PR use the same test selection.
set -eu
exec python -m pytest -q -p no:cacheprovider \
  tests/test_small_architectures.py::test_architecture_candidate_replay \
  tests/test_stablehlo.py::test_compile_proves_once_then_runs_xla \
  tests/test_stablehlo.py::test_compile_runs_a_scan_for_a_function_that_keeps_its_loop \
  tests/test_stablehlo.py::test_compile_raises_for_a_wrong_candidate \
  'tests/test_shipped_candidate.py::test_replay_runs_the_cuda_the_llm_wrote_for_it[cpu]' \
  'tests/test_shipped_candidate.py::test_decode_runs_the_cuda_the_llm_wrote_for_it[cpu]' \
  "$@"
