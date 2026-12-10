# tcnn-fused-mlp

## Provenance

All code comes from NVlabs/tiny-cuda-nn @ 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38 (BSD-3-Clause). Raw copies
are in the session scratchpad (`upstream/tcnn-fused-mlp/`), not in the repo. kernel.cu was assembled by a
script (scratchpad `tcnn-build/build.py`) that slices the upstream files and applies exact, counted string
replacements, listed below. Each `// --- file lines a-b` marker in kernel.cu names the source of the code under it.

- Kernel: `src/fully_fused_mlp.cu` lines 499-557, `kernel_mlp_fused` (the pinned range).
- Device helpers from the same file:
  - lines 47-129: `threadblock_layer`
  - lines 131-148: `threadblock_load_input_static`
  - lines 421-476: `threadblock_last_layer_forward`
- Helpers from `include/tiny-cuda-nn/common_device.h`:
  - lines 47-49: `logistic`
  - lines 93-206: `relu`, `relu<half>`, `K_ACT`, and the ten `warp_activation` overloads plus the runtime dispatcher
- From `include/tiny-cuda-nn/common.h`:
  - lines 133-144: `enum class Activation`
  - lines 53-59: `TCNN_PRAGMA_UNROLL`, expanded
- Host launcher: `mlp_fused_forward` (fully_fused_mlp.cu lines 572-633), called by
  `FullyFusedMLP<T, WIDTH>::inference_mixed_precision_impl` (lines 681-704). The constructor (lines 635-678) and
  `set_params_impl` (lines 907-916) fix the weight layout.
  - Instantiated widths: `template class FullyFusedMLP<network_precision_t, {128, 64, 32, 16}>` (lines 946-949).
  - `network_precision_t = __half`: common.h line 123, the default build.

## What it computes

An MLP with no biases. The weights are one contiguous fp16 buffer of row-major matrices:

- W0: n_neurons x input_width
- (n_hidden_layers - 1) matrices W_k: n_neurons x n_neurons
- W_out: padded_output_width x n_neurons

The output is `out = act_out(W_out · act(... act(W0 · x)))`, applied per sample. Each thread block takes
16 * N_ITERS samples and keeps their activations in shared memory with a skew of 8 halves per row. The
matrix products are WMMA 16x16x16 fp16 tensor-core ops with fp16 accumulators (OUT_T = __half). Warp `wi`
computes output columns 16*wi .. 16*wi+15 of every layer. In the last layer the warps split the 16-row
chunks of the batch instead.

## Instantiation

`kernel_mlp_fused<WIDTH 32, N_ITERS 8, OUT_T __half, ACTIVATION ReLU, INFERENCE true>`, compiled for sm80.
`FullyFusedMLP<__half, 32>::inference_mixed_precision_impl` launches it for a network with:

- input_width 32, output_width 16, n_neurons 32, n_hidden_layers 2 (so m_n_hidden_matmuls = 1)
- activation ReLU, output_activation None
- input and output GPUMatrixDynamic in tcnn's default column-major (CM) layout. The host passes these to the
  kernel as `mem_row_major` ("The kernels operate with transposed layouts").

Why these choices:

- fp16: the only supported precision. The `T != __half` overload of mlp_fused_forward throws.
- WIDTH 32: the smallest width with more than one warp per block (WIDTH 16 has one warp). Two warps exercise
  the cross-warp column split and the warp-strided last-layer loop (`idx = wi; idx < N_ITERS; idx += N_BLOCKS`).
  N_ITERS = 8 because WIDTH < 256.
- INFERENCE true: the inference path, the kernel's main use. With output_width <= 16, `inference_tmp` is
  `GPUMatrix<T>{nullptr, ...}`, so `out_intermediate` is nullptr.
- in_width == WIDTH with CM input: this takes the static first-layer path
  (threadblock_load_input_static + threadblock_layer) and the plain shared-memory size.
- output_width 16: the fused last layer, with padded_output_width = 16 (no padding rows).
- n_hidden_layers 2: the hidden-layer loop runs once. With 1 it would not run at all.
- ReLU / None: tcnn's default hidden and output activations. sm80: the `relu<half>` specialisation takes the
  `__CUDA_ARCH__ >= 800` branch (`__hmax`).

## Shapes

- `input`: [256, 32] (CM 32 x 256 in tcnn: sample-major memory).
- `weights`: [2560] = 32*32 + 32*32 + 16*32.
- `ret`: [256, 16] (CM 16 x 256).

batch_size must be a multiple of 16 * N_ITERS = 128. 256 is the smallest batch that gives more than one
block (grid 2).

Launch: upstream uses `blocks = dim3(2, 1, 1)`, `threads = dim3(32, 2, 1)` and dynamic shared memory
`sizeof(__half) * (16 + 16 * 8) * (32 + 8) = 11520` bytes. The lemma launch line has only one-dimensional
blocks and no dynamic-shared-memory field, so it says `grid 2 block 64`, and a comment gives the real
geometry. Caution: Lemma reads `threadIdx.y` as 0 under a one-dimensional block (a probe confirmed this). So
`block 64` is NOT the upstream launch, and the reading is not faithful until Lemma can state `block 32x2`
(see blockers).

## Changes made while flattening (check against upstream)

1. **Minimal declarations, not upstream code (rule 2).** These are blockers.
   - `#define __host__ __attribute__((host))`, which Lemma's prelude lacks.
   - `#include <cstdint>` (uint32_t) and `<type_traits>` (std::enable_if_t). Upstream gets these through common.h.
   - CUDA built-ins: the `int4` vector type, and `max(float, float)`, `sinf` and `tanhf`.
   - `nvcuda::wmma` from the toolkit's mma.h, declared without bodies:
     - layout tags `row_major` / `col_major`, uses `matrix_a` / `matrix_b` / `accumulator`, and `enum layout_t`
     - `__frag_base<T, size>` (with `x[]` and `num_elements`, as in mma.h)
     - the three `fragment` specialisations used: matrix_a/row_major and matrix_b/col_major with 16 halves per
       thread, and the half accumulator with 8
     - `fill_fragment`, `load_matrix_sync` (two overloads), `store_matrix_sync` and `mma_sync`
2. **Namespace:** the code sits in `namespace tcnn` upstream. Here it is at the top level (no tcnn names collide).
3. **Macro expanded (rule 2):** `TCNN_PRAGMA_UNROLL` became `#pragma unroll`. That is the device-side expansion
   `_Pragma("unroll")` in directive form: the 9 in common_device.h, 5 in threadblock_layer, 1 in
   threadblock_load_input_static and 2 in threadblock_last_layer_forward.
4. **`#if` resolved for sm80 (rule 1):** in `relu<half>`, `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`
   keeps `return __hmax(val, (half)0.0f);` and drops the `#else` branch.
5. **Helpers instantiated (rule 1).** The `template<...>` header was dropped from each of these. At the top of
   the body are constants with the template parameters' names, so every use stays verbatim.
   - `threadblock_layer`: `WIDTH = 32`, `N_ITERS = 8`, `using OUT_T = __half`, BACKWARD = false. The
     `OUT_T*` parameters became `__half*`, and the `= nullptr` default stays. Under BACKWARD = false:
     - `using weights_layout_t = std::conditional_t<BACKWARD, wmma::row_major, wmma::col_major>;` became
       `using weights_layout_t = wmma::col_major;`
     - the two `if (BACKWARD) {...} else {...}` statements keep only their else-bodies. Those are the
       col-major weight load `weights_this_layer + 16 * i + weights_col * WIDTH`, and
       `warp_activation<__half>(activation, ...)`. The dead branches held the transposed load and
       `warp_activation_backward`.
   - `threadblock_load_input_static`: `WIDTH = 32`, `N_ITERS = 8`.
   - `threadblock_last_layer_forward`: `WIDTH = 32`, `N_ITERS = 8`, `using OUT_T = __half`. The `OUT_T* out`
     parameter became `__half* out`. Its runtime `if (output_layout == wmma::mem_row_major) ... else ...` is kept
     verbatim. Both branches are present, and the parameter is mem_row_major.
   - The activation helpers stay templates, verbatim: the `relu<T>` template, its `relu<half>` specialisation,
     and the ten `warp_activation<T, fragment_t, activation>` overloads chosen by `enable_if`. They form an
     overload set on a non-type template parameter, and instantiating them would mean renaming them. The
     runtime dispatcher `warp_activation<T, fragment_t>(Activation, ...)` keeps its full `switch` over all ten
     activations. Only ReLU (hidden) and None (output) are reached.
6. **Kernel instantiated (rules 1, 3).**
   - The template header was dropped. The body starts with `constexpr uint32_t WIDTH = 32; N_ITERS = 8;`,
     `using OUT_T = __half;`, `constexpr Activation ACTIVATION = Activation::ReLU;` and
     `constexpr bool INFERENCE = true;`.
   - The scalar runtime parameters became const locals with the same names and the host's values:
     `output_activation = Activation::None`, `output_stride = 16` (output->stride() of a CM 16 x 256 matrix),
     `batch_size = 256`, `in_width = 32`, `out_width = 16` (output->rows()), `n_hidden_matmuls = 1`,
     `input_layout = output_layout = nvcuda::wmma::mem_row_major`.
   - The pointer parameter `out_intermediate` is nullptr in this launch. It became the local
     `OUT_T* __restrict__ out_intermediate = nullptr;`. It appears only inside `!INFERENCE ? (...) : nullptr`.
   - `OUT_T* out` was renamed `ret` (the spec output) and typed `__half*`. Its uses became `ret`.
     `input` and `weights` keep their names, which the spec uses.
7. **Dead runtime branches removed (rule 5).** With in_width == WIDTH and input_layout == mem_row_major:
   - `if (input_layout == mem_col_major || in_width != WIDTH) { dynamic input layer (row-major and col-major
     instantiations) } else { ... }` became the else-body. That is the two comment lines,
     `threadblock_load_input_static(...)` and `threadblock_layer(...)`.
   - With out_width == 16, `if (out_width > 16) { if (INFERENCE) threadblock_write_output_static(...); }`
     was removed, and `else if (out)` became `if (ret)`. The null test itself is kept.
   - With output_layout == mem_row_major, the call site's `if (output_layout == mem_row_major) {...} else {...}`
     became its first branch.
   - So `threadblock_input_layer_forward_dynamic` and `threadblock_write_output_static` are not copied.
8. **Template arguments dropped at call sites** of the now non-template helpers:
   `threadblock_load_input_static<WIDTH, N_ITERS>(`, `threadblock_layer<WIDTH, N_ITERS, OUT_T>(` (x2) and
   `threadblock_last_layer_forward<WIDTH, N_ITERS, OUT_T>(`. The arguments are unchanged.
9. **Lemma lines (rule 4):** shape lines for input / weights / ret, and `// lemma: launch kernel_mlp_fused grid 2
   block 64`, with comments giving the upstream 2-D block and 11520 bytes of dynamic shared memory.

Nothing else changed. Comments, `__restrict__`, `__syncthreads()`, the int4 copies, the skewed indexing, the
WMMA calls, the loop structure and `extern __shared__ __half shmem[]` are verbatim. The file parses with
clang 18 plus Lemma's prelude under both -std=c++14 and -std=c++17, with no diagnostics.

## Spec

`spec.py` is written from the network's definition (see its docstring). The flat `weights` input is
narrowed and unflattened into W0 [32, 32], W1 [32, 32] and W2 [16, 32]. Then
`ret = relu(relu(input W0^T) W1^T) W2^T`, written with einsum. This is the same as
`nn.Sequential(Linear(32, 32, bias=False), ReLU(), Linear(32, 32, bias=False), ReLU(), Linear(32, 16, bias=False))`.

Spec gaps: none for the mathematics. Lemma reads fp16 as reals, so the kernel's fp16 accumulation in the
tensor cores (OUT_T = __half accumulators) and fp16 storage are not modelled. That is a rounding question,
out of scope.

Numerical check: the front end refuses the kernel, so the lifted candidate could not be evaluated. As a check
on my reading of the layouts, I wrote a numpy model (scratchpad `tcnn-build/sim.py`). It follows the flattened
text exactly:

- the per-lane int4 copies, with lane_offset / row
- the skewed shared-memory layout
- the WMMA loads with the matrix_a row-major and matrix_b col-major conventions, the 16x16x16 products, and
  the row-major stores
- the per-warp `weights_col` split
- the last-layer weight staging into shared memory, and the warp-strided chunk loop

On random inputs it matches the spec to 1.7e-13, and every output element is written.

## Baseline verdict

`python benchmarks/production/run.py tcnn-fused-mlp -v --timeout 300`: **refused, 0.1-0.2 s, stage front-end**:

    candidate rejected by the front-end: no string literals

The cause is the `"` in upstream comments: `// index in warp ("lane index")` in each helper.

Probes, on scratch copies only (never this kernel.cu). Each step removed one construct and reran:

1. Comments removed: `` `#define __host__` redefines a reserved name ``.
2. `__host__`, `#include`, `#pragma unroll` and `__restrict__` removed, and `uint32_t` typedef'd:
   `the name '__attribute__' is reserved` (the int4 alignment). Then `__frag_base` is reserved.
3. Those renamed: clang reports `use of undeclared identifier 'std'`, because there are no standard headers
   without `#include`.
4. With a local std::enable_if: `only function definitions may appear at the top level, found TypedefDecl`.
   The reader takes only free functions at the top level. The enum class, the wmma namespace / types /
   templates and the activation templates all stop here.

Micro-probes, each a separate tiny kernel:

- `extern __shared__ __half shmem[]`: `unsupported declaration of shmem`.
- `*(int4*)&s[0] = *(int4*)&input[0]`: int4 is unknown to the prelude.
- `__half* p = nullptr; if (ret) ...`: `unsupported type std::nullptr_t`.
- `threadIdx.y` under `block 64`: accepted and read as 0. A 1-D launch line therefore silently describes a
  different thread geometry from upstream's (32, 2, 1).

## Blockers (whole kernel)

1. **Tensor cores (WMMA)**: all three layers' products use `nvcuda::wmma` fragments.
   - `load_matrix_sync` reads matrix_a row-major from shared memory, and matrix_b col-major from global
     memory (hidden layers) or shared memory (last layer).
   - `mma_sync` is the 16x16x16 fp16 product with fp16 accumulation. `fill_fragment` zeroes the accumulator.
   - `store_matrix_sync` stores row-major to shared memory, or `mem_row_major` with `output_stride` to `ret`.
   - The activation is applied elementwise to `frag.x[t]` over `num_elements`. That is the per-lane fragment
     storage, whose element-to-(row, col) map is opaque (unspecified by CUDA). It is sound only because the
     map is applied elementwise.

   Lemma would need warp-collective semantics: each call is a 16x16 tile operation by the whole warp, with
   ldm strides.
2. **Dynamic shared memory**: `extern __shared__ __half shmem[]` (11520 bytes).
   - `act_shmem` holds 128 rows x (32 + 8 skew).
   - `weights_shmem = act_shmem + N_ITERS * 16 * (WIDTH + SKEW)` holds the 16 x 40 last-layer weights.
   - The launch line has no size for it, and the reader refuses the declaration.
3. **Two-dimensional thread block**: `threadIdx.y` is the warp index (`wi`), and the block is dim3(32, 2, 1).
   Lemma's launch lines are 1-D and read threadIdx.y as 0. It needs `block 32x2` or similar.
4. **Vector reinterpretation (int4)**: `*(int4*)&dst[...] = *(int4*)&src[...]` copies 8 halves at once in
   `threadblock_load_input_static` and in the last-layer weight staging. The two `threadblock_layer`
   write-backs are under a null test that is false here. These are type-punned 16-byte copies of fp16 data
   through an int vector type. Lemma knows float4 reads of `const float*` only. It would need an "8 x half
   through int4" copy, plus the alignment fact that lane_offset is a multiple of 8.
5. **Null pointers and pointer tests**:
   - `out_intermediate = nullptr`, and `!INFERENCE ? (out_intermediate + ...) : nullptr` passed as a pointer
     argument
   - `if (out_intermediate_threadblock_this_layer != nullptr)` inside threadblock_layer, false here, which
     guards a `__syncthreads()` and int4 stores
   - `if (ret)`
   - the `activation_aux = nullptr` default argument

   Lemma has no nullptr type, and no pointer-valued function arguments or comparisons.
6. **Barriers inside device functions and under data-dependent (pointer) conditions**: `__syncthreads()` is
   called inside helpers, including inside `if (... != nullptr)`. The barrier-phase rules require top-level
   barriers.
7. **Loop with barriers that is not a tile loop**: `for (k = 0; k < n_hidden_matmuls; ++k) threadblock_layer(...)`.
   The body contains two or three barriers inside a call. Each iteration reads and then overwrites the same
   `act_shmem` stretch (an in-place layer update, separated by barriers). Lemma refuses a phase that reads and
   writes the same stretch. Here the order is: all warps read act_shmem into fragments, barrier, then all warps
   store the new activations into the same memory.
8. **In-place read-modify-write of shared memory across layers**: act_shmem is reused as input and output of
   every layer, and the last layer's weights_shmem lives in the same dynamic buffer.
9. **Warp-strided loop over chunks**: `for (idx = wi; idx < N_ITERS; idx += N_BLOCKS)` in the last layer. The
   start is the warp index, the step the warp count, and the stores are WMMA tile stores.
10. **C++ front end**:
    - namespaces (`nvcuda::wmma`, `std`), `enum class Activation`, class templates and specialisations
      (fragment, __frag_base)
    - function templates with explicit and `enable_if` non-type template arguments (warp_activation, relu<half>
      specialisation), `using` type aliases, `constexpr` locals, the runtime `switch` dispatcher
    - fragment arrays as locals (`weights_frag[N_BLOCKS]`, `result_frag[N_ITERS]`), references to fragments,
      struct member access `frag.x[t]` / `result.num_elements`, `result = frag` (struct copy, None activation)
    - `#include`, `#pragma unroll`, `__restrict__`, `__host__`, `__attribute__`
    - string literals in comments (the first refusal)
    - every non-function top-level declaration
11. **Activation dispatch through a runtime switch on an enum**: the reachable cases are `relu` via `__hmax`
    (ReLU, maps to fmaxf) and the struct copy (None). The other eight cases reference `logistic`/`expf`,
    `sinf`, `sqrtf`, `logf`, `tanhf` and `K_ACT`. Lemma must fold a switch on a constant enum.
12. **fp16 accumulation (OUT_T = __half accumulators)**: read as reals. A rounding question, not a
    real-arithmetic one.

## Faithfulness concerns

- The launch line `block 64` is not upstream's dim3(32, 2, 1), and Lemma reads threadIdx.y as 0 under it. Any
  proof against this file as written would be about a different thread geometry. Lemma needs 2-D blocks.
  Dynamic shared memory (11520 bytes) is only in a comment.
- The nvcuda::wmma declarations are minimal mocks from the mma.h interface. The fragment element counts
  (16 / 16 / 8 halves per thread) follow the toolkit header, but the fragment layouts (which lane holds which
  element) are unspecified by CUDA and not modelled.
- The activation templates are kept as templates (overload set chosen by enable_if), not instantiated.
- Kernel-level dead runtime branches (dynamic input layer, out_width > 16, col-major output) were removed under
  rule 5. The helper-level `output_layout` branch and the `!= nullptr` test in threadblock_layer were kept.
- `out_intermediate` was a kernel pointer parameter (nullptr for this launch). It is now a local initialised
  to nullptr, which is slightly beyond rule 3's "scalar" wording.
- The `tcnn` namespace was flattened away.

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the gate's include directories, not on the kernel text.
Scaffolding applied (no statement or declaration of upstream code was edited):

- Removed the port's `#define __host__ __attribute__((host))`, `#include <cstdint>` / `<type_traits>`, the
  `int4` struct and the `max` / `sinf` / `tanhf` declarations (NVRTC has them). `typedef unsigned int uint32_t;`
  is the only fixed-width integer named.
- The bodiless `nvcuda::wmma` declarations of "Minimal declarations" above are replaced by the real
  `#include <mma.h>` (WMMA fragments are compiler builtins, a stub has no body and would fail in ptxas).
  `std::enable_if_t` comes from `<cuda/std/type_traits>` with `namespace std { using namespace ::cuda::std; }`.

Remaining error with the gate as it is: `mma.h(55): catastrophic error: cannot open source file "crt/mma.h"`.
The pip package `nvidia-cuda-runtime-cu12` ships `mma.h` but not the `crt/` directory it includes; that comes
with `nvidia-cuda-nvcc-cu12` (`nvidia/cuda_nvcc/include/crt/mma.hpp` and 23 more files). With
`-I <site-packages>/nvidia/cuda_nvcc/include` added, this text is accepted (c++14, sm_90; probed by
`nvrtc_check` with an extra include dir). Proposed gate change (not done here, the gate is not in this lane):
add `("nvidia", "cuda_nvcc", "include")` to `include_dirs()` in `benchmarks/production/nvrtc_check.py`.
