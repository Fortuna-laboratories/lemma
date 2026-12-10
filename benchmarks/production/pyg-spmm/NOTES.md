# pyg-spmm

## Provenance

- Kernel: pytorch_sparse `csrc/cuda/spmm_cuda.cu` @ ef897d8a019771c0d93d6de2e4d3dda52e8faf62,
  lines 13-90 (`spmm_kernel<scalar_t, REDUCE, HAS_VALUE>`), the pinned range.
- Helpers inlined, same commit:
  - `#define THREADS 256`, `#define FULL_MASK 0xffffffff`: `csrc/cuda/spmm_cuda.cu` lines 8-9 (kept as defines).
  - `SHFL_SYNC`: `csrc/cuda/utils.cuh` lines 47-51, the `#else` (non-`USE_ROCM`) branch
    `#define SHFL_SYNC __shfl_sync`.
  - `Reducer<float, SUM>::init / update / write`: `csrc/cuda/reducer.cuh` lines 42-84.
- Host launcher: `spmm_cuda`, same file lines 92-155: `M = rowptr.numel() - 1`, `N = mat.size(-2)`,
  `K = mat.size(-1)`, `B = mat.numel() / (N * K)`,
  `BLOCKS = dim3((32 * B * M + THREADS - 1) / THREADS, (K + 31) / 32)`, `THREADS = 256`, no dynamic
  shared memory; `AT_DISPATCH_ALL_TYPES_AND(Half, ...)` x `AT_DISPATCH_REDUCTION_TYPES(reduce, ...)`,
  `HAS_VALUE = optional_value.has_value()`; `arg_out_data = nullptr` unless reduce is min/max.
- Reference semantics: torch_sparse `matmul(src: SparseTensor, other, reduce="sum")` ->
  `spmm_sum`: `out[m, k] = sum_{e in [rowptr[m], rowptr[m+1])} value[e] * mat[col[e], k]`
  (also the CPU kernel `csrc/cpu/spmm_cpu.cpp`).
- License: MIT (Copyright (c) 2020 Matthias Fey).
- Raw upstream copies (not in the repo): scratchpad `upstream/pyg-spmm/` (spmm_cuda.cu, reducer.cuh,
  utils.cuh, atomics.cuh).

## Instantiation

- `scalar_t = float` (fp32 arm of `AT_DISPATCH_ALL_TYPES_AND(Half, ...)`).
- `REDUCE = SUM` (reduce = "sum", the default of torch_sparse `matmul` / PyG message passing with
  `aggr="add"`).
- `HAS_VALUE = true` (weighted adjacency, e.g. GCN-normalised `adj_t`). The unweighted variant is the
  same kernel with the `value_data` lines dead.
- `arg_out_data` is `nullptr` for SUM (host code); after inlining SUM's `Reducer` arms it is never
  dereferenced. It is kept as a kernel parameter (see blockers).

## Shapes

B = 1, M = 9 sparse rows, N = 8 rows of mat, K = 24 features, nnz = 40.
`32 * B * M = 288` threads > 256: grid.x = 2 (second block holds one live warp, row 8; rows 9..15
fail `batch_idx < B`). Row 0 holds 34 nonzeros, so its warp runs the `c` loop twice and the second pass
has lanes with `col_idx >= row_end` (the `-1` sentinel). Rows 3, 5, 7 are empty (loop runs zero
times, result 0 written). K = 24 < 32, so lanes 24..31 are masked by `lane_idx < leftover`.

K <= 32 was chosen so that grid.y = (K + 31) / 32 = 1: Lemma's launch line has only a 1-D grid,
and with grid.y = 1 the line `grid 2 block 256` is exactly the upstream launch (blockIdx.y = 0).
With K > 32 (the common production case, K = 64..256) the y-split of columns into 32-wide blocks would
be exercised, but no faithful launch line can be written today (blocker 10). To switch later:
K = 40, `launch ... grid dim3(2, 2)`, leftover = 8 in the second y-block.

## Spec

Written from the definition, not from the kernel:
`ret[m, k] = sum_{e < rowptr[m+1]} [rowptr[m] <= e] * value[e] * mat[col[e], k]`, with the indicator
`[rowptr[m] <= e]` written as `sum_{t < e + 1} delta(t, rowptr[m])` (Lemma's index expressions have no
subtraction or comparison). This is the segment sum over `[rowptr[m], rowptr[m+1])` for EVERY rowptr,
monotone or not: when `rowptr[m] > rowptr[m+1]` the range is empty and the value is 0, which is exactly
what the kernel writes (its `c` loop runs zero times and `result = 0` is stored). So kernel == spec
holds without any CSR monotonicity precondition; only the bounds `rowptr <= nnz` and `col < N`
(carried by Lemma index tensors as bounds) are needed.

Review fix (adversarial review): the first version of this spec used the prefix difference
`sum_{e < rowptr[m+1]} - sum_{e < rowptr[m]}`, which disagrees with the kernel for a decreasing rowptr
(negative sum vs 0), so a sound verifier could never prove it. Checked against upstream lines 41-45
(`for (int c = row_start; c < row_end; c += 32)` with row_start/row_end read from rowptr): the review is
right, and the spec was replaced by the indicator form above. Re-checked in scratchpad
`upstream/pyg-spmm/check2/chk.py`: the traced spec matches a direct CSR loop (with empty range for
`rowptr[m] >= rowptr[m+1]`) to 2e-6 on the spec.py rowptr, a random sorted rowptr, and a NON-monotone
rowptr `[0,10,5,20,20,40,30,35,38,40]`.

Earlier numerical check of the first spec version (scratchpad `check_spmm.py`): the traced spec (Lemma's reference evaluation), a
direct loop over the CSR definition, and a Python simulation of the kernel (per warp: the `c` loop,
the sentinel, the 32 broadcasts, `lane_idx < leftover`, `batch_idx < B`) agree to 2e-6 on 5 random
inputs, including the 34-nonzero row-0 pattern of spec.py and random row-length distributions.

## Changes made while flattening (check against upstream lines 13-90)

1. `template <typename scalar_t, ReductionType REDUCE, bool HAS_VALUE>` dropped; `scalar_t` -> `float`
   everywhere (`const scalar_t *` params, `scalar_t val, vals[...]`, `scalar_t result`, `(scalar_t)0`).
2. `vals[HAS_VALUE ? 32 : 1]` -> `vals[32]`; the three `if (HAS_VALUE)` guards (constant true) resolved:
   their statements kept unconditionally (`val = __ldg(value_data + col_idx);`, `val = (float)0;`,
   `vals[i] = __shfl_sync(FULL_MASK, val, i);`, `val = vals[i] * val;`).
3. `SHFL_SYNC(...)` -> `__shfl_sync(...)` (macro expansion, non-ROCm branch of utils.cuh).
4. `Reducer<float, SUM>::init()` -> `(float)0` (its final `else` arm, `(scalar_t)0`).
5. `Reducer<float, SUM>::update(&result, val, &arg, c + i);` -> `result = result + val;`
   (SUM arm `*val = *val + new_val;` with `val := &result`, `new_val := val`; `*&result` written as
   `result`). Dead MUL/DIV/MIN/MAX arms dropped; `arg` and `c + i` were only used by them.
6. `Reducer<float, SUM>::write(out_data + out_idx, result, arg_out_data + out_idx, arg, row_end - row_start);`
   -> `*(ret + out_idx) = result;` (SUM arm `*address = val;`). Dead MEAN/MIN/MAX arms dropped.
7. Kernel parameters `int B, int M, int N, int K` removed and declared as
   `const int B = 1; const int M = 9; const int N = 8; const int K = 24;` at the top of the body.
8. `out_data` renamed `ret` (the spec output). `rowptr_data`, `col_data`, `value_data`, `mat_data`,
   `arg_out_data` keep their names.
9. `int64_t arg;` kept as written (now unused).
10. Declarations added for clang, not upstream code: `typedef long long int64_t;` (note: on Linux/CUDA
    `int64_t` is `long`, not `long long`; same width and harmless for the reals reading, but not the
    exact type upstream compiles with; the front-end rejects both the typedef and `const long long *`) and prototypes of the
    CUDA builtins `__ldg(const int64_t*)`, `__ldg(const float*)`, `__shfl_sync(unsigned, int, int)`,
    `__shfl_sync(unsigned, float, int)`.
11. Lemma header lines added (shapes, launch); host code and the backward kernel
    (`spmm_value_bw_kernel`, lines 157-237) not included. Comments of my own contain no quote characters
    (Lemma's screen refuses `"` and `'` anywhere in the text).

No arithmetic, loop, index, synchronisation, memory-space or type change; `#pragma unroll` kept.

## Baseline verdict

`python benchmarks/production/run.py pyg-spmm -v --timeout 300`: **refused, front-end, 0.1 s** (re-run after the spec fix; unchanged, the
kernel is refused before the spec is consulted).

First failure: `candidate rejected by the front-end: the name '__ldg' is reserved`

Probing on scratch copies only (never the benchmark file), each step removing the previous refusal:
`__shfl_sync` reserved -> `TypedefDecl int64_t` not allowed at top level -> `unsupported type
`const long long *`` -> `unsupported operator &` (`thread_idx & (32 - 1)`) -> `unsupported type `int[32]``.
The later stages (data-dependent loop, prover) were not reached.

## Blockers (whole kernel)

1. `__ldg(...)` (4 uses, int64 and float): read-only-cache load intrinsic; the reader reserves the name.
   Needs: read `__ldg(p)` as `*p`. (lifter)
2. `__shfl_sync(FULL_MASK, mat_row, i)` / `__shfl_sync(FULL_MASK, val, i)` in a 32-iteration unrolled
   loop: each lane broadcasts its gathered column offset and value to the whole warp. Needs a warp model
   (the value of lane i of the same warp, with full mask), int and float. (lifter)
3. 64-bit integer buffers: `const int64_t *rowptr_data`, `const int64_t *col_data`, `int64_t *arg_out_data`,
   `int64_t arg`; plus the `typedef` clang needs. Needs int64 index buffers (read as naturals, with the
   int truncation `int row_start = __ldg(rowptr_data + ...)` justified by bounds). (lifter)
4. Bitwise integer ops on thread indices: `thread_idx >> 5`, `thread_idx & (32 - 1)`, `blockIdx.y << 5`.
   `>>`/`<<` are listed as supported; `&` is not. (lifter)
5. Thread-private int / float arrays `int mat_rows[32]`, `float vals[32]` written by the shuffle loop and
   read at the counter of a second loop. (lifter)
6. Data-dependent loop bounds: `for (int c = row_start; c < row_end; c += 32)` with start and stop read
   from `rowptr_data`, step 32, and carried integers (`col_idx += 32`, `mat_row`) and floats (`result`,
   `val`) across iterations; the trip count differs per warp. Lemma's loops run between constants or
   thread-position bounds. Needs a loop with data bounds whose sum is a range sum
   `sum_{e in [rowptr[m], rowptr[m+1])}` split into 32-wide chunks of a strided warp. (lifter + prover)
7. Data-dependent addresses: `mat_data + batch_idx * N * K + mat_rows[i] + mat_col_idx` where
   `mat_rows[i] = col_data[...] * K` arrived via a shuffle; bounds need `col < N` and
   `rowptr <= nnz` (data invariants Lemma's index tensors carry as bounds). (lifter)
8. Data-dependent sentinel and conditions: `mat_row = -1` (a negative integer; Lemma's integers are
   naturals), `mat_rows[i] != -1`, `col_idx < row_end`. (lifter)
9. Conditions on derived indices: `batch_idx < B` with `batch_idx = row / M`, `lane_idx < leftover` with
   `leftover = K - (blockIdx.y << 5)` (integer subtraction that must be shown non-negative). (lifter)
10. 2-D grid / `blockIdx.y` (upstream grid.y = (K + 31) / 32): only a 1-D launch line exists. At the
    chosen K = 24 grid.y = 1, but the reader must still accept `blockIdx.y` (= 0). (lifter / launch grammar)
11. Unused pointer parameter `arg_out_data` (nullptr from the host for SUM) and the unused uninitialised
    `int64_t arg;`: the launcher has no buffer to bind; needs a way to accept an unbound, never-dereferenced
    pointer parameter. The uninitialised `int64_t arg;` is passed by address to `Reducer::update/write`
    upstream; after SUM inlining it is dead, but the reader must still accept an unused, uninitialised
    int64 local. (lifter)
12. Proof: equate a per-warp chunked range sum (chunk c, lane i, sentinel lanes contributing nothing,
    zero trips when row_start >= row_end) to the spec's indicator-weighted prefix sum
    `sum_{e < rowptr[m+1]} [rowptr[m] <= e] * ...`. No CSR monotonicity precondition is needed (both sides
    are 0 for a decreasing rowptr); only the index bounds `rowptr <= nnz`, `col < N`. (prover / claim)

## Spec gaps

- No range-sum over `[a, b)` with data bounds and no index comparison: written as
  `sum_{e<b} [a <= e] * ...` with the indicator encoded as `sum_{t < e+1} delta(t, a)` (exact, but an
  O(nnz^2) encoding a prover has to collapse).
- int64 index tensors are int32 in Lemma.
- reduce = mean (count -> real conversion with max(count, 1)), min/max (arg_out integer output,
  empty-row zero) are not expressible; only sum is specified.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/pyg-spmm/kernel.cu`: **ok** with `--std=c++14`
(no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(91): error: more than one instance of overloaded function "__shfl_sync" matches the argument list`: the
port declared `__shfl_sync(unsigned, int, int)` and `__shfl_sync(unsigned, float, int)` (no `width` parameter), which
every call matched together with NVRTC's own `__shfl_sync(unsigned, T, int, int width = warpSize)`. This supersedes
the declarations of the change list above. Scaffolding change, nothing else: the four declarations (`__ldg(const
int64_t*)`, `__ldg(const float*)`, the two `__shfl_sync`) deleted, since they are NVRTC builtins. `typedef long long
int64_t;` stays (NVRTC has no host headers). No statement of the kernel was touched.
