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
6. Launch: `// lemma: launch softmax_warp_forward grid 2 block dim3(32, 4, 1)`, upstream's own launch
   (`blocks = 2`, `threads = dim3(32, 4, 1)`), written in the launch grammar's `dim3(x, y, z)` form. The block is read
   with `threadIdx.x` the lane and `threadIdx.y` the warp of the block, as CUDA numbers them; swapping X and Y
   (`dim3(4, 32, 1)`) is refused, and so is a `.y` or `.z` that the launch line does not state (`block 128`).

Nothing else changed: loops, `#pragma unroll`, `break`s, bounds checks, the `sum[i] == 0` NaN branch, the
`-infinity` padding and the pointer bumps `src += idx_offset; ret += idx_offset;` are as upstream.

## Spec

`spec.py`: `F.softmax(src, -1)` on src [16, 64], which is exactly PyTorch's reference decomposition
(`torch/_refs` softmax: exp(a - amax(a)) / sum(exp(a - amax(a)))). No spec gap for this instantiation over the reals.
(The kernel's `sum == 0 -> NaN` and `-inf` padding have no real-number counterpart, but neither is reachable at these
shapes over the reals: every row is full and sum > 0.)

Numerical check: the lifted candidate (`.lemma/softmax-*/candidate.lm`) is exactly
`exp(src[v0, v1] - max[v2:64](init=src[v0, 0], src[v0, v2])) / sum[v3:64](exp(src[v0, v3] - max[v4:64](init=src[v0, 0],
src[v0, v4])))`: the spec's own equation, so the stock Tier 1 prover closes it with no prover change. Earlier, a numpy
emulation of the instantiated kernel (2 blocks x dim3(32, 4), butterfly xor reduction = full-warp reduction, same index
arithmetic) was compared against the spec on random input: max abs difference 0.0.

## Verdict

`python benchmarks/production/run.py torch-softmax`: **proved**, `nvrtc:ok`, about 1.3 s, by the stock Tier 1 prover
(`bend: ALL PROOFS CHECK`). `tests/test_production_torch_softmax.py` holds the kernel as it stands, its mutants (each
refused at the stage and with the message asserted) and its equivalents (proved), all compiled under NVRTC.

History. The first verdict was **refused**, stage front-end, 0.2 s: `the only preprocessor directive is an object-like
#define NAME value` (the `#include`s and `#pragma unroll`). Probing past each refusal in scratch copies listed the
blockers below, in the order the reader met them.

## Blockers, and the reading that resolved each

Each reading is a class, not this kernel's text; the class is written in the docstrings of `lemma/clang.py` and
`lemma/kernels.py`, and `tests/test_warp_softmax_readings.py` proves 14 kernels (five warp shapes that are not this one: rows of 32, 64, 128 and
256 columns, 1 and 2 rows a warp, 4 and 8 warps a block; and mini-kernels for default arguments, function objects,
moved pointers, `break`, 2-D arrays, a null `bool*`) with 51 faithful variants that PROVE and 71 one-token mutants
that stay refused, each asserting stage and message; `tests/test_production_torch_softmax.py` adds this kernel, 10
variants that compute the same, 3 shifts over the reals (see Doubts) and 31 mutants. All compile under NVRTC.

1. Warp shuffles (`__shfl_xor_sync` butterfly for max and sum, 2 rows at a time): the existing `_Warps` reader (32
   lanes, folds), now with the mask as a parameter (`unsigned int mask = 0xffffffff`, the literal only: `_MASK`), the
   width as a parameter (default `warpSize` = 32, or an explicit 32), a maximum written `a < b ? b : a` or
   `a > b ? a : b` as a fold, and the loop `for (offset = 16; offset > 0; offset /= 2)` (`stepped`, the reader of loops whose
   counter is halved, doubled or counted down: it came in with the merge of vllm-rmsnorm's work, and replaces my own `counted`).
2. 2-D block: the launch grammar's `dim3` (already pushed as I10, `tests/test_launch_geometry.py`).
3. Functors and C++ structure: a struct with one `operator()` (`functor`); a local of it called as `r(a, b)`; default
   arguments (`CXXDefaultArgExpr`); `constexpr` scalar locals; `warpSize`.
4. Control flow: `break` in loops that run iteration by iteration (only where the condition is decided at every
   iteration; refused under a condition on the thread); `stepped` loops (`/=`, `*=`, `-=`, `<<=`, `>>=`, `<`, `<=`, `>`, `>=`, `!=`,
   simulated with C int arithmetic, at most the unrolling limit).
5. Thread-dependent bounds (`local_batches`, `batch_element_count`, `element_index < ...`): the integer `?:` takes the
   arm its decided condition names (any other is refused), and conditions on the lane and the warp are decided or
   split by the existing branch machinery.
6. IEEE specials: `-std::numeric_limits<float>::infinity()` is the start of a maximum and nothing else (as
   `-1 * CUDART_INF_F`); `quiet_NaN()` is refused wherever it would be evaluated; the float guard `sum[i] == 0` is
   decided only for a number that is positive by its shape (`_positive`: an exponential, a sum or a product of such,
   a maximum of such) against the literal 0, so the NaN arm is not taken and not read; any other float guard is refused.
7. Register arrays: `float a[M][N]` (read as `float[M*N]`, each index checked against its own axis), `float a[N] { 0.0f }`
   (the rest zero), arrays passed by pointer to the reduction helpers (existing).
8. Pointer arithmetic: `src += idx_offset; ret += idx_offset;` is a NEW reading of mine (a pointer, a parameter or a local,
   moved on by `p += n` as `p + n` among the statements every thread runs alike; not in a loop or under a condition on the
   thread, not negative; `kernels._Kernel.assign`); the null `bool*` is its sibling: `const bool* mask = nullptr; mask += n`
   (a moved null pointer: nothing may read, compare or pass it); `bool` locals as before (`is_transformer_mask` is a constant
   condition, folded).
9. Front-end text: `#include <cuda/std/limits>` and the one line `namespace std { using namespace ::cuda::std; using ::exp; }`
   are blanked, and the prelude declares `std::numeric_limits<float>` (`infinity`, `quiet_NaN`) and `std::exp`.
10. Prover/claim: nothing needed. The 64 elements of a row are the stores of the 32 lanes' 4 elements (2 halves x 2
    rows): `_Warps.stored` puts them together as one store with the lane as a variable, and `warp.by_index` writes the
    arms that differ by a digit of the occurrence as one formula. The candidate is the spec's equation verbatim.

## Refused constructs (what the readings do not cover)

- The partial warp: rows that are not a multiple of `WARP_BATCH * warps` (`softmax_warp_forward` with `batch_size` 14 of
  16 rows): `local_batches` differs between warps and the reader refuses ("the integer local_batches is changed under a
  condition on the thread"); this port has every row complete.
- A lane that stores the same formula to several places a step apart (`o[j] = x[j % 32] * s` for `j = lane, lane + 32`):
  the stores are put together only when they read other elements, a digit apart (`warp.by_index`); the broadcast is
  refused at the front end as it was before (`tests/test_vllm_rotary_lanes.py` pins it). Sound to refuse, and a class
  that is not read.
- A shuffle repeated until its terms double each time (`for (m = 1; m < 32; m += 1)`) is refused once a fold would
  hold more than 32768 terms (`warp.MAX_LEAVES`); it used to run out of memory.
- `__shared__` 2-D arrays, a row of a 2-D array used as a pointer, `float a[M][N] { ... }`, a `continue`, a `break`
  under a condition on the thread or in a loop that runs symbolically, a functor with a field or two operators, a
  `std::numeric_limits` of another type or another member, `mask` read, compared or passed once moved.
- Another default mask than the literal `0xffffffff` (written `0xffffffff`, `0xffffffffU`, `4294967295u`), a mask
  held in a local, added to or passed with another type, a width other than 32 or `warpSize`.
- Readings of one exact form, by design (the class cannot be read soundly in general):
  - the line `namespace std { using namespace ::cuda::std; using ::exp; }` after `#include <cuda/std/limits>` is
    blanked as that text and no other `namespace std`; a kernel that opens `std` any other way is refused;
  - `std::numeric_limits<float>` only: `infinity()` as the start of a maximum and `quiet_NaN()` as a store in an arm
    the reals do not take; another type or member is refused;
  - `bool*` is read only as `const bool* p = nullptr` (and `bool*`) moved by `+=` (a `bool` scalar is read as it always was:
    a local that every thread decides alike is folded); a store through the pointer, a read, a
    comparison or a call with it is refused ("a null pointer is not stored through" and its neighbours);
  - a functor is a struct with one `operator()` called as `Name r; r(a, b)`; `Add()(a, b)`, a field, a copy, a
    function that takes one and a call as a statement are refused;
  - a default argument is an int or unsigned constant of a `__device__` function, written as one number.

## Doubts (what is assumed, for the reviewer)

- `warpSize` is read as 32 (every NVIDIA GPU so far).
- `sum[i] == 0` is decided false because a sum of exponentials is positive over the reals. A float sum of `expf`s can
  underflow to 0 (and then the kernel stores NaN); that is outside the model, as overflow is
  (`docs/verification-boundaries.md`). In this kernel the maximum element gives `expf(0) = 1`, so the guard is dead on
  the GPU too, except for NaN or infinite input.
- **The lead doubt: shift invariance.** Floats are reals here (`docs/verification-boundaries.md`), and over the reals
  softmax(x + c) = softmax(x) for any c that is one number per row. So a port whose "maximum" is any row-uniform
  number (no maximum at all, the first element of each lane, `exp(x + max)`) is PROVED, although fp32 `exp` of a large
  element is infinity on the GPU and the row is NaN. This is the model and the stock prover, not something the new
  readings add; the new readings only let this kernel's maximum be read as a fold of the row. It is a false positive
  in the sense of the GPU. Tests make it visible (`SHIFTS_THE_REAL_MODEL_CANNOT_SEE` in
  `tests/test_production_torch_softmax.py`) and `mutants.json` leaves those four mutants undeclared, so `mutate.py`
  reports them as SURVIVED and exits 1. Closing it needs a numeric-range claim; none is built.
- `nullptr += n` on a `const bool*` is undefined in C++ (NVRTC compiles it as an add); the reader treats the result as
  a pointer that nothing may use, so it cannot change a value.
- The `dim3` launcher (`gpu.py`) is untested on a GPU (no GPU here).
- The padding arm (`-infinity`, `element_index < batch_element_count`) and the NaN arm are dead at these shapes (every
  warp has two complete rows); the reader does not read an arm that its decided condition does not take, so a mutant
  that changes only a dead arm is proved (listed below).

## Target layout (review finding FP-1)

`float a[2][32 / sizeof(long double)]` once proved: libclang's nvptx64 model has `long double` 8 bytes, NVRTC 16, and
the per-axis `inrange` check trusted clang's folded bound. The class (every constant clang folds from the target's
layout) is closed at the text: `sizeof`/`alignof` only of `float`, `int`, `unsigned` written out, `alignas`/`__align__`
a number, no `long double`, no float suffix `L`, no `__int128`, no wide character types, wherever they stand and
whether or not a library header is included. `lemma verify` writes `agreed.cu` and `run.py` compiles it.
`tests/test_target_layout.py` pins the reproducers (ld1, ld2, ld3, ld7, ld10) and variants.

## mutate.py

`python benchmarks/production/mutate.py torch-softmax -j 3` prints (on the tree that was pushed): "170 generated and 38
curated mutants"; 4 not run because NVRTC rejects them and 37 because they compile to the PTX of kernel.cu; **135 of 139
killed** (133 refused, 2 timeouts at 120 s in the prover: the sum starting at `1.0f`, and `elements[it][i]` read in the
exponential; `tests/test_production_torch_softmax.py` does not run the first, which the prover takes about 5 minutes
to give up on), **4 SURVIVED**, 28 declared equivalent in mutants.json (proved, not counted), exit 1. Before the last merge, the run listed
28 survivors of its own generated mutants (158 run, 130 killed); each is now a curated entry that `mutants.json`
declares by its id and reason (`"equivalent": true`), except the 3 of group 3 below, which do not compute the same
on the GPU, and the curated `exp-not-shifted`: those 4 are the 4 that SURVIVED, on purpose. The same set of survivors
was found before and after three merges that widened the reader (loops by `stepped`, early returns, lambdas, int
`max`/`min`). `mutate.py --only-curated` prints "6/10 mutants killed (6 refused), kill rate 60.0%; 4 SURVIVED" and
"declared equivalent in mutants.json, not counted: 28 proved, 0 not proved". The 28 survivors fall in three groups.

1. Same program at this shape (17): the butterfly offsets +1
   (17, 9, 5, 3, 2 are independent over GF(2): every lane still meets every lane once); `a <= b ? b : a` and
   `m >= e ? m : e` for the maximum, and `r(b, sum[i])` (max is commutative); `batch_size = 17` (the grid covers 16);
   `local_batches = batch_size + first_batch` and the deleted clamp `local_batches = WARP_BATCH` (it is at least 2 for every
   warp, and only compared with `i` in {0, 1}); `i > local_batches` (for `i >= local_batches`) twice; `element_index =
   local_idx - it * WARP_SIZE` and `local_idx + it / WARP_SIZE` and `element_index <= ...` (always below 64); `it <=
   WARP_ITERATIONS` in the store loop (the third iteration breaks at once); `max_value[i] = elements[i][1]` (the loop
   still reads both).
2. An arm that is never taken (8): the `-infinity` padding (`int:111:58`, the deleted store, `elements[it][i]`) and the
   NaN store of the guard (the deleted store, `it*element_count + i*WARP_SIZE`, `i/element_count`, `- it*WARP_SIZE`,
   `it/WARP_SIZE`). The reader does not read an arm that its decided condition does not take: every warp here has two
   complete rows and every lane is below 64 (over the reals, `sum > 0`). Nothing is lost: an arm that IS taken is read,
   and `tests/test_production_torch_softmax.py` shows that changing what the live arm stores, or which arm is live,
   is refused or not proven.
3. **Shift invariance over the reals (3, and the curated `exp-not-shifted`): not the same program on the GPU, left undeclared.**
   `elements[i][it] = exp(elements[i][it] + max_value[i])`, `for (it = 0; it >= WARP_ITERATIONS; ...)` in the maximum
   loop (each lane's maximum is its first element, so the row's "maximum" is the largest first element) and the deleted
   `max_value[i] = ...` store: softmax does not change when every element of a row is shifted by the same number, so the
   prover proves `exp(x - m) / sum exp(x - m)` equal to the spec for any `m` that is one number per row, the maximum
   or not. What the maximum buys is that fp32 `exp` does not overflow (to `inf`, then `inf / inf = NaN`), which Lemma
   does not model (floats are reals: `docs/verification-boundaries.md`). A port that computes a wrong maximum is therefore
   proved here. This is the model (and the stock prover), not something the new readings add.
   Reviewer: decide whether this needs a numerical-range check; I have not added one.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/torch-softmax/kernel.cu` says ok under `--std=c++14`.
Scaffolding changes only (no statement of the kernel or the inlined helpers was touched):

- Removed the host includes `<cfloat>`, `<limits>`, `<stdint.h>` (no fixed-width integer or FLT_* is used in the text).
  Kept `<cuda_fp16.h>` as upstream has it.
- Added `#include <cuda/std/limits>` and `namespace std { using namespace ::cuda::std; using ::exp; }`, so
  `std::numeric_limits<float>` is libcudacxx's and `std::exp(float)` is CUDA's own float overload of `exp`
  (`using ::exp` re-exports the global device overloads; upstream gets `std::exp` from `<cmath>`).
