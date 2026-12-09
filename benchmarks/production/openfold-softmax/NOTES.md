# openfold-softmax

OpenFold `attn_softmax_inplace_forward_`: softmax over the last dimension of a contiguous tensor viewed as
`rows x cols`, written back **in place**. One warp per row (4 rows per 128-thread block); lane `y` owns the
contiguous columns `[y * cols_per_thread, y * cols_per_thread + cols_this_thread)`, holds them in a register
array `buf[32]`, and the row max and row sum are warp all-reductions by `__shfl_xor_sync` butterflies.

## Provenance

Commit `be2ec1841f16c966c65ae0e7599ebbadc725757d` of aqlaboratory/openfold (Apache-2.0):

- `openfold/utils/kernel/csrc/softmax_cuda_kernel.cu`
  - lines 33-45: `WarpAllReduceMax`, `WarpAllReduceSum` (copied verbatim)
  - lines 48-104: `attn_softmax_inplace_<T>` (the kernel)
  - lines 107-129: host launcher `attn_softmax_inplace_forward_` (grid `(rows + 3) / 4`, block `dim3(128)`,
    no dynamic shared memory; dispatch: `float` if dtype is fp32, else `at::BFloat16`)
- `softmax_cuda.cpp` (pybind `forward_`), `compat.h` (only TORCH_CHECK / DATA_PTR macros, host-only, unused here).
Raw copies are in the scratchpad, not the repo.

The backward kernel `attn_softmax_inplace_grad_` (lines 132-207) in the same file is a separate op and is not
part of this benchmark entry.

## Instantiation and shapes

- `T = float` (the fp32 branch the host launcher dispatches; the other is `at::BFloat16`).
- `rows = 6`, `cols = 33`. Preconditions: `cols <= 1024` (`buf[32]`, `cols_per_thread <= 32`), contiguous input.
  These are the smallest shapes that exercise every role:
  - grid `(6 + 3) / 4 = 2` blocks: more than one block, and the second block has 2 live warps and 2 warps that
    fail `row_offset < rows`;
  - `cols_per_thread = (33 + 31) / 32 = 2`, `last_y = 33 / 2 = 16`: lanes 0-15 take 2 columns (the full case),
    lane 16 takes `33 - 32 = 1` (the `threadidx_y == last_y` branch), lanes 17-31 take 0 (the `> last_y` branch)
    and contribute `-inf` / `0` to the warp reductions;
  - `cols_per_thread > 1`, so the per-thread `buf` loops run more than once.

## Flattening changes (all of them)

1. Template `template<typename T>` dropped, `T` -> `float` throughout (kernel signature, `T *row_input`,
   `T *row_output`, `static_cast<T>(...)` -> `static_cast<float>(...)`). `static_cast<float>(row_input[idx])`
   kept as written (now float -> float).
2. Scalar parameters `long long rows, int cols` removed from the parameter list and declared at the top of the
   body as `const long long rows = 6;` and `const int cols = 33;` (same names, same types). Every use is verbatim.
3. Parameter `T *input` kept with its upstream name `input` (it is also the spec's input name), as `float *input`.
4. Helpers `WarpAllReduceMax` / `WarpAllReduceSum` copied verbatim from lines 33-45 (they are in the same file).
5. `#include <math_constants.h>` (CUDA toolkit header, provides `CUDART_INF_F`) replaced by the single macro the
   kernel uses, copied from the toolkit header: `#define CUDART_INF_F __int_as_float(0x7f800000U)`.
   The use `-1 * CUDART_INF_F` is unchanged. (This is the only declaration added for an external header.)
6. Removed host code and host-only includes: `<torch/extension.h>`, `<c10/cuda/CUDAGuard.h>`, `<iostream>`,
   `ATen/ATen.h`, `ATen/cuda/CUDAContext.h`, `compat.h`, `CHECK_*` macros, `attn_softmax_inplace_forward_`,
   and the backward kernel/launcher (different op).
7. Added `// lemma:` lines: `shape input 6 33`, `shape ret 6 33`, `update ret input` (the spec returns `ret`,
   the kernel writes it into `input`'s memory), `launch attn_softmax_inplace_ grid 2 block 128`.

No change to arithmetic, loops, bounds, `#pragma unroll`, indexing, `long long` row offsets, the `row_offset <
rows` guard, `__expf`, `__fdividef`, `max`, the shuffles, or the in-place store through `row_output = row_input`.

## Spec

`spec.py`: `attn_softmax_inplace(input) = F.softmax(input, -1)` at `input [6, 33]`, written from the op's
definition (OpenFold uses the kernel as a drop-in for `torch.softmax(x, -1)`; PyTorch's reference decomposition
is `exp(a - amax(a)) / sum(exp(a - amax(a)))`). Spec gaps:
- In place: Lemma's spec is functional, so the in-place overwrite is modeled as an output `ret` plus
  `// lemma: update ret input`; Lemma's update form today covers only a row replaced at a data position
  (`F.put_row`) by a launch that does not read the buffer, not a whole tensor rewritten from its own old value.
- `__expf` / `__fdividef` are fast approximate intrinsics (reduced accuracy, `__fdividef` returns 0 for
  huge denominators); over the reals they are `exp` and `/`, so the spec uses exact softmax.
- bf16 instantiation (not chosen) would add float<->bf16 rounding, which is read as reals.

## Numeric check

The lifter never got past the front end, so the lifted candidate could not be evaluated. A numpy emulation of the
flattened kernel (warp-by-warp, lane ownership, butterfly reductions, in-place stores; scratch, not in the repo)
agrees with the exact softmax on a random 6 x 33 input (max abs diff 1.5e-8, float32).

## Baseline verdict

`python benchmarks/production/run.py openfold-softmax -v --timeout 300`:

    refused  0.2s  front-end
    candidate rejected by the front-end: the name '__int_as_float' is reserved

(Before change 5, with the `#include <math_constants.h>` kept, the first refusal was
`the only preprocessor directive is an object-like #define NAME value`.)

## Blockers (whole kernel)

Found by reading the kernel and by probing scratch copies (each probe removed one blocker only to expose the
next; none of those edits is in kernel.cu):

1. `#include <math_constants.h>` / `CUDART_INF_F` = `__int_as_float(0x7f800000U)`: the reader takes no includes
   but cuda_fp16/cuda_bf16, and `__int_as_float` (bit reinterpretation) is reserved. Needs: the toolkit's
   math constants (at least `CUDART_INF_F` as +inf) and an extended-real `-inf` as the identity of `max`
   (the spec's max starts at the first element, the kernel's at `-inf`; lanes 17-31 own no columns and
   reduce `-inf`).
2. `__inline__ __device__` on the helpers: `__inline__` is reserved. Needs: accept `__inline__` (and
   `__forceinline__`) as a no-op qualifier.
3. Warp all-reduce by `__shfl_xor_sync(0xffffffff, val, mask)` in a loop `mask = 1, 2, 4, 8, 16`
   (`WarpAllReduceMax`, `WarpAllReduceSum`): a butterfly, after which every lane holds the full max / sum.
   Needs: lifting xor shuffles across the 32 lanes of a warp and the proof that the butterfly equals the
   row reduction (a tree reassociation for the sum, idempotent max).
4. `max(float, float)` (CUDA overload, not `fmaxf`): clang reports `use of undeclared identifier 'max'`.
   Needs: the device `max`/`min` float overloads in the prelude.
5. `__expf` and `__fdividef` (fast-math intrinsics) are reserved names. Needs: read them as `exp` and `/` over
   the reals (as `expf`), noting they round differently.
6. `long long` locals (`const long long rows`, `long long row_offset`, `(long long)(...)` cast,
   pointer offset `row_offset * cols`): `unsupported type 'const long long'`. Needs: 64-bit integer index type.
7. Thread-dependent trip counts: `cols_this_thread` is `cols_per_thread`, `cols - cols_per_thread * last_y`
   or `0` depending on `threadidx_y == last_y` / `> last_y`, and every `buf` loop runs `i < cols_this_thread`.
   Refused as `a condition on the thread compares one index with a constant`. Needs: case-splitting the lane
   on comparisons with a constant and loops whose bound depends on the lane (ragged per-lane chunks).
8. Row guard `if (row_offset < rows)` with `row_offset = blockIdx.x * 4 + threadIdx.x / 32` (mixes block and
   lane into a position) compared with a constant (rows = 6 is not a multiple of 4).
9. Register array `float buf[32]` read and rewritten in place (`buf[i] = __expf(buf[i] - warp_max)`) inside a
   loop with a lane-dependent bound, and the loaded values carried across the two shuffle reductions.
10. In-place read-modify-write: `row_output = row_input` (a non-const `float*` alias of `input` with a
    row offset); each thread reads its columns and later stores to the same addresses. Lemma's
    `// lemma: update` forbids the launch from reading the buffer it updates. Needs: an update form where an
    output is "the input's memory after the launch" with each element read and written by the same thread only.
11. Column index `lane_id * cols_per_thread + i` with `cols_per_thread` a computed value (`(cols + 31) / 32`)
    and the store split per lane into contiguous ragged chunks; proving the stores cover `ret` one-to-one
    needs the lane split of item 7.
12. Two-pass softmax: max via reduction, exp and partial sums in registers, divide by the
    warp-reduced sum - the softmax structure itself is in the rules, but only after items 3, 7, 9 are handled.
