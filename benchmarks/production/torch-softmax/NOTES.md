# torch-softmax: PyTorch persistent (warp-per-row) softmax forward

## Provenance

- Kernel: `aten/src/ATen/native/cuda/PersistentSoftmax.cuh` @ `7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962`,
  lines 73-218 (`softmax_warp_forward`).
- Helpers inlined from the same file and commit: `Add` (lines 19-24), `Max` (lines 26-31),
  `warp_reduce` (lines 39-50). From `aten/src/ATen/cuda/DeviceUtils.cuh` (same commit), `WARP_SHFL_XOR`
  (lines 39-47, the non-ROCm branch).
- Host launcher: `dispatch_softmax_forward` (PersistentSoftmax.cuh lines 310-377), called from `host_softmax`
  in `aten/src/ATen/native/cuda/SoftMax.cu` lines 1344-1349 (`!half_to_float`,
  `use_persistent_softmax_forward(dim_size, sizeof(scalar_t))`, i.e. dim_size <= 2048 and
  dim_size * elem_size <= 8192, inner_size == 1) with `mask = nullptr`, so `chunk_size = -1` and
  `is_transformer_mask = false` by default arguments.
- License: BSD-3-Clause (PyTorch).

## Instantiation and shapes

`softmax_warp_forward<input_t=float, output_t=float, acc_t=float, log2_elements=6, is_log_softmax=false,
is_masked=false, WARP_SIZE_PARAM=32>`: fp32 `torch.softmax(x, -1)` (AT_DISPATCH_FLOATING_TYPES_AND2 covers
float; `acc_type<float, true>` = float), CUDA build (not USE_ROCM, so the warp-size-32 launch).

Shapes: src [16, 64], ret [16, 64]. softmax_elements = stride = 64 -> log2_elements = 6, next_power_of_two = 64,
WARP_SIZE = 32, WARP_ITERATIONS = 2, WARP_BATCH = 2. The launcher uses threads_per_block = 128, so
warps_per_block = 4, batches_per_block = 8, blocks = (16 + 7) / 8 = 2, threads = dim3(32, 4, 1), no dynamic shared
memory. Why: the smallest row length with WARP_ITERATIONS > 1 and a full 32-lane warp (rows of 32 would give
WARP_ITERATIONS = 1, rows < 32 a sub-warp), WARP_BATCH = 2 (two rows per warp), every one of the 4 warps of a block
populated, and 2 blocks. batch_count = 16 is a multiple of WARP_BATCH, so `local_batches` is 2 for every warp.

## Flattening changes (check against upstream)

1. Template header dropped; `input_t`, `output_t`, `acc_t` -> `float`; `log2_elements` -> `6`,
   `WARP_SIZE_PARAM` -> `32` in the two constexpr lines (`1 << 6`, `(next_power_of_two < 32) ? next_power_of_two : 32`).
   `std::numeric_limits<acc_t>` -> `std::numeric_limits<float>`.
2. Kernel parameters: `dst` renamed `ret` (spec output), `src` kept (spec input). The scalar runtime parameters
   `batch_size`, `stride`, `element_count`, `head_chunk_size`, `is_transformer_mask` became const locals at the top
   of the body with the values the launch passes (16, 64, 64, -1, false). The pointer parameter `mask` (passed as
   `nullptr` by host_softmax) became the local `const bool *mask = nullptr;` (pointer to const, not a const pointer,
   since the body does `mask += ...`); this is outside rule 3's letter (it is a pointer, not a scalar) but is the
   only way to keep its uses verbatim without inventing a spec buffer.
3. `if (is_masked)` / `if (!is_masked)` / `if (is_log_softmax)` branches resolved for is_masked = false,
   is_log_softmax = false (template constants), dead branches dropped:
   - max loop: only `max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];` kept; the
     trailing `if (is_masked) { if (!is_meaningful_max) ... }` dropped. `bool is_meaningful_max = false;` and the
     (now unused) `int batch_element_count` locals are kept verbatim.
   - sum loop: only `elements[i][it] = std::exp(elements[i][it] - max_value[i]); sum[i] += elements[i][it];` kept.
   - store loop: `if (is_log_softmax) sum[i] = std::log(sum[i]);` dropped; `if (is_log_softmax) {...} else if
     (sum[i] == 0) {...} else {...}` -> `if (sum[i] == 0) {...} else {...}`.
   The runtime `if (is_transformer_mask) {...} else { mask += idx_offset; }` is kept verbatim (it is reachable).
4. `warp_reduce<float, 2, 32, Max>` and `warp_reduce<float, 2, 32, Add>` inlined as two instantiated device
   functions `warp_reduce_Max` / `warp_reduce_Add` (bodies verbatim with `WARP_SIZE` -> 32, `WARP_BATCH` -> 2,
   `ReduceOp<acc_t> r;` -> `Max_float r;` / `Add_float r;`); call sites `warp_reduce<acc_t, WARP_BATCH, WARP_SIZE,
   Max>(max_value)` -> `warp_reduce_Max(max_value)`, same for Add. `Add<float>` / `Max<float>` instantiated as
   structs `Add_float` / `Max_float` with their `operator()` verbatim. `WARP_SHFL_XOR<float>` instantiated, non-ROCm
   `#if` branch kept (`__shfl_xor_sync(mask, value, laneMask, width)`), with its `warpSize` default argument.
5. Includes: kept `<cfloat>`, `<limits>`, `<stdint.h>`, `<cuda_fp16.h>` as upstream; dropped
   `<c10/macros/Macros.h>` and `<ATen/cuda/DeviceUtils.cuh>` (what is used from them is inlined). Upstream gets
   `std::exp` transitively; no `<cmath>` was added. `#pragma once`, the anonymous namespace, host code
   (`log2_ceil`, dispatchers), `softmax_warp_backward` and `log_softmax_backward_element` removed.
6. Launch: `// lemma: launch softmax_warp_forward grid 2 block 128`. Upstream launches block dim3(32, 4, 1);
   the lemma launch grammar has a 1-D block only, so the 128 threads are written as `block 128`. This is NOT a
   faithful launch: read 1-D, threadIdx.y = 0 and threadIdx.x runs to 127 (see blockers).

Nothing else changed: loops, `#pragma unroll`, `break`s, bounds checks, the `sum[i] == 0` NaN branch, the
`-infinity` padding and the pointer bumps `src += idx_offset; ret += idx_offset;` are as upstream.

## Spec

`spec.py`: `F.softmax(src, -1)` on src [16, 64], which is exactly PyTorch's reference decomposition
(`torch/_refs` softmax: exp(a - amax(a)) / sum(exp(a - amax(a)))). No spec gap for this instantiation over the reals.
(The kernel's `sum == 0 -> NaN` and `-inf` padding have no real-number counterpart, but neither is reachable at these
shapes over the reals: every row is full and sum > 0.)

Numerical check: the front end refuses, so the lifted candidate could not be evaluated. Instead a numpy emulation of
the instantiated kernel (2 blocks x dim3(32, 4), butterfly xor reduction = full-warp reduction, same index
arithmetic) was compared against the spec on random input: max abs difference 0.0
(scratch: emu.py). The index arithmetic of the port therefore matches the spec.

## Baseline verdict

`python benchmarks/production/run.py torch-softmax -v --timeout 300`: **refused**, stage front-end, 0.2 s.

First failure: `candidate rejected by the front-end: the only preprocessor directive is an object-like
`#define NAME value`` (the `#include <cfloat>` / `<limits>` / `<stdint.h>` lines and `#pragma unroll`).

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu), in order:
includes and `#pragma unroll` removed -> `the name '__shfl_xor_sync' is reserved`; shuffle stubbed ->
`use of undeclared identifier 'warpSize'`; -> `use of undeclared identifier 'std'` (`std::exp`,
`std::numeric_limits<float>::infinity()` / `quiet_NaN()`); -> `only function definitions may appear at the top
level, found CXXRecordDecl Add_float`; -> `unsupported expression UnsupportedUNEXPOSED_EXPR` (default argument
`mask = 0xffffffff` of WARP_SHFL_XOR, a CXXDefaultArgExpr) and then `pass each argument with its parameter's own
type` (`0xffffffff` int literal into `unsigned int`); -> `unsupported type const bool *` (mask); ->
`unsupported declaration of next_power_of_two` (constexpr locals); -> `unsupported type float[2][2]`; ->
`unsupported type for is_meaningful_max` (bool local); -> `unsupported initializer for sum` (`{ 0.0f }`); ->
`unsupported statement BreakStmt`; -> `a conditional expression chooses between two floats` (raised for the int
ternaries `(i >= local_batches) ? 0 : element_count` and `(next_power_of_two < 32) ? ... : 32`; the message is
misleading); -> `a subtraction may go below zero` (`batch_size - first_batch`); -> `unsupported assignment to src`
(pointer bump); -> `a loop runs while its counter is below a bound: k < n` (`for (offset = 16; offset > 0;
offset /= 2)`); with the reductions removed altogether -> `a condition on the thread compares one index with a
constant` (`element_index < element_count`, lane + it*32); -> `a thread's own array is read at a constant position
inside it ...` (elements / max_value / sum read and rewritten across loops). Probing stopped there.

## Blockers (whole kernel)

1. Warp shuffles: `__shfl_xor_sync(0xffffffff, value, offset, 32)` butterfly all-reduce over 32 lanes, 5 rounds
   (`offset = 16, 8, 4, 2, 1`, loop `offset /= 2` while `offset > 0`), for max and for sum, two rows at a time
   (`WARP_BATCH = 2` inner loop). Needs a trusted model of the xor butterfly (every lane ends with the reduction of
   all 32 lanes' values) and a prover rule that the butterfly max/sum equals the spec's `max[v2:64]` / `sum[v2:64]`
   split as lane + 32 * it. `warpSize` and `__shfl_xor_sync` are not in the reader's prelude.
2. 2-D thread block: `threadIdx.y`, `blockDim.y` (`first_batch = (blockDim.y * blockIdx.x + threadIdx.y) *
   WARP_BATCH`) with upstream `dim3(32, 4, 1)`; the `// lemma: launch` grammar only states a 1-D block.
3. Device functors and C++ structure: structs `Add_float` / `Max_float` with `operator()`, a functor local `r`
   called as `r(a, b)`, `Max` written as `a < b ? b : a` through the functor; device helper with a default argument
   (`int width = warpSize, unsigned int mask = 0xffffffff`) and an unsigned hex literal; `constexpr int` locals.
4. Spin/structured control flow: `break` in the store loops (`if (i >= local_batches) break;` and
   `else { break; }`), and the non-canonical loop `for (int offset = 16; offset > 0; offset /= 2)`.
5. Data-dependent / thread-dependent bounds: `local_batches = batch_size - first_batch` clamped by
   `if (local_batches > WARP_BATCH)`, `batch_element_count = (i >= local_batches) ? 0 : element_count`,
   `element_index < batch_element_count` choosing between a load and `-infinity` padding, and the store guard
   `element_index < element_count` with `element_index = local_idx + it * WARP_SIZE`. Needs interval/relational
   reasoning that these are always true at the chosen shapes (first_batch <= 14 < 16, lane + 32*it < 64).
6. IEEE specials and float equality: `-std::numeric_limits<float>::infinity()` padding (and `exp(-inf - max) = 0`),
   `sum[i] == 0 ? quiet_NaN() : elements / sum` (a float equality test selecting a store). Over the reals Lemma would
   need to show the padding branch is unreachable and that `sum > 0` (sum of exps), or model the guard.
7. Register arrays: 2-D `float elements[2][2]`, `max_value[2]`, `sum[2] { 0.0f }` (aggregate initializer), each
   read and rewritten in place across successive loops (elements overwritten by its exp; max_value seeded from
   `elements[i][0]` then updated; arrays passed by pointer `float* sum` into the reduction helpers which write them).
8. Pointer arithmetic on parameters: `src += idx_offset; ret += idx_offset;` (and `mask += idx_offset` on a null
   pointer local of type `const bool *`), then subscripts relative to the bumped pointers. `bool` locals
   (`is_meaningful_max`, `is_transformer_mask`).
9. Front-end text: `#include <cfloat>`, `<limits>`, `<stdint.h>`, `#pragma unroll`, and `std::` (std::exp,
   std::numeric_limits) are refused by the screen/clang prelude.
10. Prover/claim (expected once the reader works): the max must be matched as a max over 2 per-lane values then a
    32-lane butterfly, starting from `elements[i][0]` (the spec's `init=src[v0, 0]`); the sum likewise as a split sum
    lane + 32 * it, each term exp(x - max) stored back and divided by the warp total.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/torch-softmax/kernel.cu` says ok under `--std=c++14`.
Scaffolding changes only (no statement of the kernel or the inlined helpers was touched):

- Removed the host includes `<cfloat>`, `<limits>`, `<stdint.h>` (no fixed-width integer or FLT_* is used in the text).
  Kept `<cuda_fp16.h>` as upstream has it.
- Added `#include <cuda/std/limits>` and `namespace std { using namespace ::cuda::std; using ::exp; }`, so
  `std::numeric_limits<float>` is libcudacxx's and `std::exp(float)` is CUDA's own float overload of `exp`
  (`using ::exp` re-exports the global device overloads; upstream gets `std::exp` from `<cmath>`).
