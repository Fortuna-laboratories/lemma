#!/usr/bin/env bash
# Run from the checkout being measured. Base and PR use the same test selection; a test
# whose file the checkout does not have yet (one a PR adds) is left out of that run.
set -eu
tests=(
  tests/test_small_architectures.py::test_architecture_candidate_replay
  tests/test_stablehlo.py::test_compile_proves_once_then_runs_xla
  tests/test_stablehlo.py::test_compile_runs_a_scan_for_a_function_that_keeps_its_loop
  tests/test_stablehlo.py::test_compile_raises_for_a_wrong_candidate
  'tests/test_shipped_candidate.py::test_replay_runs_the_cuda_the_llm_wrote_for_it[cpu]'
  'tests/test_shipped_candidate.py::test_decode_runs_the_cuda_the_llm_wrote_for_it[cpu]'
  # attention over 4, 8 and 64 tiles of keys: proved by induction, the time should stay flat
  'tests/test_tiled_attention_induction.py::test_tiled_attention_is_proved_by_induction[32-8]'
  'tests/test_tiled_attention_induction.py::test_tiled_attention_is_proved_by_induction[128-16]'
  'tests/test_tiled_attention_induction.py::test_tiled_attention_is_proved_by_induction[1024-16]'
)
present=()
for t in "${tests[@]}"; do
  if [ -f "${t%%::*}" ]; then present+=("$t"); fi
done
exec python -m pytest -q -p no:cacheprovider "${present[@]}" "$@"
