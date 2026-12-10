# torch-cumsum: PyTorch cumsum along the innermost dimension (Sklansky block scan)

## Provenance

- Kernel: `aten/src/ATen/native/cuda/ScanUtils.cuh` @ `7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962`.
  The pinned range L279-L399 holds two kernels:
  - lines 279-309 `tensor_kernel_scan_outer_dim` (scan along a non-last dim: one thread per inner column,
    a carried accumulator), launched by `scan_outer_dim` (lines 1985-2026) when `dim != ndim - 1`;
  - lines 311-375 `tensor_kernel_scan_innermost_dim_impl` and 377-399 `tensor_kernel_scan_innermost_dim`
    (scan along the last dim: a shared-memory Sklansky scan per tile of 2 * num_threads_x columns, rows on
    threadIdx.y), launched by `scan_innermost_dim` (lines 2028-2065) when `dim == ndim - 1`.
  One `torch.cumsum` call launches exactly one of them. This entry ports the innermost-dim kernel (lines
  311-399): it is the path of the default `cumsum(x, -1)` on a batch of rows and carries the structure the
  README lists (dynamic shared memory, block scan, in-place read-modify-write of shared memory). The outer-dim
  kernel (279-309) is not launched at this instantiation and is not in kernel.cu; it would make a separate,
  much simpler entry (`cumsum(x, 0)`).
- Host side, same commit: `launch_cumsum_cuda_kernel` (`aten/src/ATen/native/cuda/CumsumKernel.cu`
  lines 10-23: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(Half, BFloat16, ...)`, `scalar_t init = 0`,
  `scan_dim<scalar_t>(self, result, dim, init, std::plus<scalar_t>())`); `scan_dim` (ScanUtils.cuh
  2067-2101); `scan_innermost_dim` (2028-2065); `get_log_num_threads_x_inner_scan` (28-49);
  `ceil_div` (23-26); `cumsum_cuda_kernel` (`ScanKernels.cpp` 91-97).
- Upstream copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/torch-cumsum/` (ScanUtils.cuh,
  CumsumKernel.cu, ScanKernels.cpp, ScanKernels.h).
- License: BSD-3-Clause (PyTorch).

## Instantiation and shapes

`tensor_kernel_scan_innermost_dim<T = float, BinaryFunction = std::plus<float>>`, which calls
`tensor_kernel_scan_innermost_dim_impl<float, index_t = uint32_t, std::plus<float>>`: fp32 cumsum (float is in
AT_DISPATCH_ALL_TYPES), CUDA build (not USE_ROCM, so `inner_scan::launch` is not taken).

Dispatch in `scan_dim` for x [33, 33], dim = 1: `self.numel() (1089) != self.size(dim) (33)`, so not the
1-D CUB path (`cuda::cub::inclusive_scan`); `dim == ndim - 1`, so `scan_innermost_dim`.

Shapes: x [33, 33] -> ret [33, 33]. `scan_innermost_dim`: row_size = 33, num_rows = 33, num_threads = 512;
`get_log_num_threads_x_inner_scan(33, 33)`: log x = log y = 6, (9 + 0) / 2 = 4, clamp to [4, 9] = 4; so
num_threads_x = 16, num_threads_y = 32, threads = dim3(16, 32), grid = min(maxGridSize[0], ceil_div(33, 32)) = 2,
dynamic shared memory = 512 * 2 * sizeof(float) = 4096 bytes. In the kernel, `num_rows * (size_t) row_size =
1089 <= UINT_MAX`, so index_t = uint32_t.

Why these shapes: they are the smallest that exercise the kernel's real structure.
- num_threads_x is at least 16 (the clamp), so a tile is at least 32 columns; row_size = 33 gives two column
  tiles per row, so the cross-tile carry `block_total` is used, and the second tile has one live column (both
  `col1 < row_size` / `col2 < row_size` branches, and the `init` padding, are taken).
- num_threads_x stays 16 only while num_rows >= row_size roughly (log x <= log y), and blockDim.y = 32 rows
  per block, so num_rows = 33 gives 2 blocks, the second with one live row: `row_exists` is false for 31 of its
  32 y-lanes (they still run the barriers). The grid-stride loop over `block_row` runs once per block
  (gridDim.x * blockDim.y = 64 >= 33).
- Smaller combinations either drop the second tile (row_size <= 32) or the second block (num_rows <= 32), or,
  with fewer rows, raise num_threads_x so that two tiles need far more than 33 * 33 elements.

## Spec

`ret[r, j] = sum over k < j + 1 of x[r, k]` (torch.cumsum's definition, `y_i = x_1 + ... + x_i`), traced as
`def ret[v0:33, v1:33] = sum[v2:v1 + 1](x[v0, v2])`. Checked against `np.cumsum(x, 1)` on random inputs with the
Lemma interpreter (max abs difference 0).

Spec gap: Lemma's PyTorch-style surface (`lemma.Tensor`, `lemma.nn.functional`) has no `cumsum` / prefix-scan op
that returns one tensor (only `sum_upto` for a single data-dependent row, and the loop reader, which returns the
rows as a tuple along the scanned axis, i.e. transposed for a last-dim scan). spec.py therefore builds the tensor
from Lemma's own core calculus (`lemma.tensor.build`, `core.Sum` with the index-dependent length `j + 1`, the same
construct `sum_upto` and the loop reader emit), reaching into `Tensor._v` / `_real`. A public `cumsum(x, dim)`
in `lemma.nn.functional` (or on Tensor) would remove this.

## Flattening changes (check against upstream lines 311-399)

1. Templates instantiated: `template<typename T, typename index_t, class BinaryFunction>` (impl) and
   `template <typename T, class BinaryFunction>` (kernel) headers dropped; `T` -> `float`, `index_t` ->
   `uint32_t`, `BinaryFunction` -> `std::plus<float>` everywhere (including `static_cast<index_t>` ->
   `static_cast<uint32_t>`, `(index_t)` casts -> `(uint32_t)`, `reinterpret_cast<T*>` -> `reinterpret_cast<float*>`).
   The explicit template arguments of the call `tensor_kernel_scan_innermost_dim_impl<T, uint32_t>(...)` are
   dropped (the function is no longer a template).
2. The runtime-constant branch `if (num_rows * (size_t) row_size <= UINT_MAX) {...} else {...}` keeps its
   condition and its taken (uint32_t) call; the `else` branch (the `index_t = size_t` instantiation) is removed
   (rule 5: 1089 <= UINT_MAX, it cannot run).
3. Kernel parameters renamed (rule 3): `tgt_` -> `ret` (spec output), `src_` -> `x` (spec input), including their
   one use each in the call to the impl. The impl's own parameters keep upstream names.
4. Scalar runtime parameters removed from the kernel's parameter list and declared as const locals at the top of the
   body with the values the launch passes: `num_rows = 33`, `row_size = 33`, `log_num_threads_x = 4` (all
   `const uint32_t`, as upstream), `init = 0` (`const float`; upstream param `T init`, host value
   `scalar_t init = 0`), and the functor `binary_op` as `const std::plus<float> binary_op = std::plus<float>();`
   (the host passes `std::plus<scalar_t>()`; it is an empty object, not a scalar, the closest rule-3 analogue).
5. Added for clang only: `#include <stdint.h>` (uint32_t), `<stddef.h>` (size_t), `<limits.h>` (UINT_MAX) --
   upstream gets these transitively from ATen/c10 headers -- and a minimal declaration of `std::plus` (a class
   template with a declared, bodiless `__device__ operator()`; the real one is libstdc++'s `<functional>`,
   used on device through PyTorch's `--expt-relaxed-constexpr`). Its body is not copied: it is not from this repo.
6. `// lemma:` lines: shapes of x and ret, and `launch tensor_kernel_scan_innermost_dim grid 2 block 512`.
   Upstream's block is dim3(16, 32) with 4096 bytes of dynamic shared memory; the launch line can express
   neither (it is 1-D and has no shared-memory size), so the 512 threads are written as a 1-D block and the
   4096 bytes are only in the comment. Read literally, the 1-D launch has threadIdx.y = 0 and blockDim.y = 1,
   which is NOT upstream's launch (see blockers).
7. Host code (`scan_innermost_dim`, `scan_dim`, dispatch) not copied. Comments kept verbatim.

Nothing else changed: arithmetic, loops and bounds, indexing (including the `>>`/`<<`/`|` Sklansky index),
barriers, shared-memory layout and the dynamic `extern __shared__ char sbuf[]` with `alignas(sizeof(double))`
and `reinterpret_cast`, are as upstream. `diff -w` of kernel.cu's two functions against lines 311-399 shows only
the changes above.

## Baseline verdict

`python benchmarks/production/run.py torch-cumsum -v --timeout 300`: **refused, 0.2 s, stage front-end**.
First failure:

    candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value`

(the `#include <stdint.h>` / `<stddef.h>` / `<limits.h>` lines).

Further failures, found on throw-away probe copies in the scratch directory (never in kernel.cu), each probe
removing only the previous obstacle: `__SIZE_TYPE__` / `__x` reserved names (in a hand-written std::plus
stand-in); `typedef` at top level; `namespace std` (the std::plus declaration); `bool` local `row_exists`;
operator `|`; `extern __shared__ char sbuf[]` declaration; type `unsigned long` (the `(size_t)` cast); integer
literal 4294967295 (UINT_MAX) past INT_MAX; then "a loop with __syncthreads() inside is at the top level of the
kernel, where every thread runs it" (the barrier loops inside the device function, inside the grid-stride loop),
which remains even with the grid-stride loop collapsed. The probes stop there: what follows needs structural
support, listed below.

Numerical check: the reader does not get past the front end, so the lifted candidate could not be evaluated. An
independent Python emulation of upstream's kernel at this launch (dim3(16, 32), grid 2, 2 tiles, Sklansky steps
m = 0..4 with the `ti` / `si` indices as written) matches `np.cumsum(x, 1)` to 7e-15 on random inputs, which
confirms the launch, shapes and instantiation; the spec matches `np.cumsum` exactly.

## Blockers (whole kernel)

1. Preprocessor / declarations (front-end): `#include` of standard headers (stdint.h, stddef.h, limits.h);
   `size_t` / `(size_t)` casts and `unsigned long`; `UINT_MAX` (a literal past INT_MAX); a `namespace std`
   class template `std::plus<float>` passed by value as `binary_op` and called as `binary_op(a, b)`: Lemma
   would have to know the standard functors (`std::plus` = `+`, `std::multiplies` = `*`) or accept their
   libstdc++ definitions. Also (unprobed, possibly) `auto` locals and `static_cast` / `reinterpret_cast`.
2. 2-D thread blocks: `threads = dim3(16, 32)`; the kernel uses `threadIdx.y`, `blockDim.y` (rows of a block)
   besides `threadIdx.x`. Lemma's launch line is 1-D only.
3. Dynamic shared memory: `alignas(sizeof(double)) extern __shared__ char sbuf[]` (4096 bytes from the launch),
   reinterpreted as float (`reinterpret_cast<float*>(sbuf)`) and split per y-lane by pointer arithmetic
   (`row_buf = sbuf2 + num_threads_x * 2 * threadIdx.y`), then passed as a `float*` into a device function.
   Lemma needs a smem-size field on the launch line, char->float reinterpretation, and a shared pointer argument.
4. Barriers inside loops inside a device function: the grid-stride loop over `block_row`
   (`block_row += blockDim.y * gridDim.x`, bound `num_rows`), inside it the tile loop over `block_col` (step
   `2 * num_threads_x`), whose body has two `__syncthreads()` and the Sklansky loop `for (int m = 0; m <=
   log_num_threads_x; ++m)` with a `__syncthreads()` in every iteration. Lemma reads only one top-level barrier
   loop per kernel, between constants, with no barrier loop nested in another and none inside a device function.
   Barriers are also reached by threads whose `row_exists` is false (correct: the guard is inside, not around).
5. In-place read-modify-write of shared memory across barrier phases: each Sklansky step does
   `row_buf[ti] = binary_op(row_buf[ti], row_buf[si])` on the same buffer it reads (a phase that reads and writes
   the same buffer; disjoint per step since `ti` is in the upper and `si` in the lower half of each 2s-block),
   and `row_buf[0] = binary_op(row_buf[0], block_total)` on thread 0 before the barrier after the loads.
   Lemma refuses a phase that reads and writes the same stretch of a buffer; it would need per-step versions
   of row_buf (one per m) to read this.
6. Bitwise index arithmetic: `a = ((threadIdx.x >> m) << (m + 1)) | s` with `s = 1 << m` and m a loop counter
   (shifts by a variable amount, `|`), `ti = a + (threadIdx.x % s)`, `si = a - 1`; also
   `num_threads_x = 1 << log_num_threads_x`. Lemma needs `|` (here equal to `+`, since `s` is below the low
   zero bits) and shift by a loop counter, plus the interval/bound proof that `ti, si < 2 * num_threads_x`.
7. A float carried across tile iterations through shared memory: `block_total = row_buf[2 * num_threads_x - 1]`
   at the end of each tile (read by every x-lane), then added by lane 0 into the next tile. Lemma's carried
   floats are loops around stores between constants without barriers; here the carry is inside a barrier loop.
8. Bounds-guarded loads and padding: `col1/col2 < row_size` choose between `row_src[col]` and `init`;
   `row_exists` (a `bool` local) guards loads, the scan and stores; stores to `ret` happen inside the tile loop,
   twice per thread per tile (`row_tgt[col1]`, `row_tgt[col2]`), through pointers `row_src = src_ + row *
   row_size`, `row_tgt = tgt_ + row * row_size` that are formed even for rows past `num_rows` (not dereferenced).
   The one-writer-per-element check has to see (block, y-lane, tile, x-lane, half) -> (row, col) as injective.
9. Prover: even once read, the claim is that a log-depth Sklansky tree of `+` over 32-element tiles, seeded by a
   carried tile total, equals `sum[k:j + 1] x[r, k]`. That needs associativity-based regrouping of prefix sums
   (a scan lemma: the Sklansky step invariant "row_buf[i] after step m = sum of the 2^(m+1)-aligned block prefix
   up to i"), plus the split of a prefix sum at tile boundaries (`sum[k:j+1] = sum over earlier tiles + sum
   within tile`), and the padding with `init = 0` being neutral.
10. Spec front-end: no public cumsum / scan op (see Spec above).
11. Dead branch for this size: the `index_t = size_t` impl (rows * row_size > UINT_MAX) is removed; reading it
    would need 64-bit indices.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/torch-cumsum/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(19): catastrophic error: cannot open source file "stdint.h"` (the port's own includes). Behind that, the
port's `namespace std { template <class _Tp> struct plus { __device__ _Tp operator()(...) const; }; }` was a
declaration of a standard-library class with no body, so a kernel calling `binary_op(a, b)` would have called
nothing. Scaffolding changes, nothing else:

- `#include <stdint.h>`, `<stddef.h>`, `<limits.h>` removed (host headers). Added `typedef unsigned int
  uint32_t;` (`size_t` is NVRTC's own) and `#include <cuda/std/climits>` for `UINT_MAX` (used in the kernel's
  `num_rows * (size_t) row_size <= UINT_MAX`).
- The stub `namespace std { template <class _Tp> struct plus ... }` deleted and replaced by
  `#include <cuda/std/functional>` with `namespace std { using namespace ::cuda::std; }`, so `std::plus<float>`
  is the real libcudacxx functor, as upstream's `std::plus<scalar_t>()` is the real one from `<functional>`.
  In the PTX the call of `binary_op` is a plain `add.f32` (no call instruction).

The kernel functions are untouched: `tensor_kernel_scan_innermost_dim_impl` and the kernel differ from upstream
only by the instantiation recorded above. `alignas(sizeof(double)) extern __shared__ char sbuf[]` is accepted as
written.
