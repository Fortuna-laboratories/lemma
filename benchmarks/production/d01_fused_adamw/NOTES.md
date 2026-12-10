# d01_fused_adamw: PyTorch fused AdamW (`torch._fused_adamw_`, FusedAdamMathFunctor via multi_tensor_apply)

## Provenance

All files at pytorch/pytorch @ `7ae3cf1096b3714a72aba1faaaadda1f24dd4c90`
(raw copies in `/tmp/claude-0/s/887521186631/scratchpad/upstream/d01_fused_adamw/`):

- `aten/src/ATen/native/cuda/fused_adam_utils.cuh`
  - lines 79-83: `kParamIdx` ... `kMaxExpAvgSqIdx`;
  - lines 85-163: `adam_math` (pinned range starts at 91, the `C10_DEVICE inline void adam_math(` line);
  - lines 165-278: `FusedAdamMathFunctor` (with the note on conditional gradient stores);
  - lines 280-553: `FusedAdamMathFunctorMP` (mixed precision; NOT ported, see instantiation);
  - lines 555-658: host launcher `_fused_adam_cuda_impl_common<mode, amsgrad>` (dispatch).
- `aten/src/ATen/native/cuda/fused_adamw_impl.cu`: `_fused_adamw_cuda_impl_` (double-lr overload passes
  `lr_ptr = nullptr`; the Tensor-lr overload passes `lr.const_data_ptr<float>()` and `lr = 1.0`).
- `aten/src/ATen/native/cuda/FusedAdamWKernel.cu`: `_fused_adamw_kernel_cuda_` (amsgrad dispatch).
- `aten/src/ATen/native/cuda/MultiTensorApply.cuh`: `kILP/kChunkSize/kBlockSize` (20-22), the
  CUDART_VERSION < 13000 tables and `block_index_t` (50-59), `is_aligned` (61-65), `load_store` (67-75),
  `FusedOptimizerTensorListMetadata` (125-143), `multi_tensor_apply_kernel` (145-154),
  `multi_tensor_piece_size` (splitting decision), `multi_tensor_apply_entries` (grid = blocks, block =
  kBlockSize, no dynamic shared memory), `multi_tensor_apply_for_fused_optimizer`.
- `aten/src/ATen/native/cuda/ForeachFunctors.cuh`: `init_args` for FusedOptimizerTensorListMetadata
  (61-78), `load_args<depth, T>` (108-125), `store_args<T>` (164-177).
- `aten/src/ATen/native/cuda/MemoryAccess.cuh` 209-213: `aligned_vector`.
- `aten/src/ATen/native/cuda/Pow.cuh` 40-43: `pow_` (the non-MSVC / non-libc++ arm: `::pow(base, exp)`).
- `torch/headeronly/macros/Macros.h` 270 (`C10_DEVICE`), 287-292 (`CUDA_MAX_THREADS_PER_BLOCK`,
  `CUDA_THREADS_PER_BLOCK_FALLBACK`), 303-305 / 316-317 (`C10_MAX_THREADS_PER_BLOCK`, `C10_LAUNCH_BOUNDS_1`).
- `torch/optim/adam.py`: `_single_tensor_adam` (the reference the spec is written from) and `_fused_adam`
  (increments the step tensors with `_foreach_add_` before calling `torch._fused_adamw_`).
- License: BSD-3-Clause.

## Instantiation and shapes

Call: `torch.optim.AdamW(nn.Linear(64, 64).parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
weight_decay=1e-2, fused=True).step()` with fp32 parameters/grads/states, no GradScaler, step = 3 (the
value the kernel sees, after the Python-side increment).

Dispatch: `_fused_adamw_kernel_cuda_` (amsgrad = False) -> `_fused_adamw_cuda_impl_` (lr is a Python
float: `lr_ptr = nullptr`) -> `_fused_adam_cuda_impl_common<ADAM_MODE::ADAMW, false>`; params and
exp_avgs share the dtype, so the non-MP branch `AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, ...)`
with `scalar_t = float` -> `multi_tensor_apply_for_fused_optimizer<4>(tensor_lists, state_steps,
FusedAdamMathFunctor<float, 4, ADAMW, false>(), lr_ptr, lr, beta1, beta2, weight_decay, eps, maximize,
grad_scale_ptr = nullptr, found_inf_ptr = nullptr)`. fp32 was chosen because the kernel supports it
(the task's preference). `opmath_t = at::opmath_type<float> = float`.

Launch: tensor list of 2 (weight 4096 elements, bias 64). `multi_tensor_piece_size`: chunks = 2 <
target blocks, `unsplit_passes = ceil(min(4096, 65536) / 2048) = 2 <= 2` -> `kChunkSize` (no
splitting). One chunk per tensor, so 2 blocks: `block_to_tensor = {0, 1}`, `block_to_chunk = {0, 0}`,
`numel_for_tensor = {4096, 64}`; `multi_tensor_apply_kernel<<<2, kBlockSize = 512, 0>>>`. CUDA 12.x
build (CUDART_VERSION < 13000) tables: 36 tensors / 320 blocks per launch at depth 4,
`block_index_t = unsigned char`.

Why these shapes: two tensors are the smallest list that exercises the multi-tensor table (block ->
tensor). numel 4096 is the largest that is not split into pieces, and gives the weight's block two
passes of the block-stride loop (every one of the 512 lanes does two float4 groups), while the bias'
block has only 16 active lanes (the loop bound cuts lanes). Both numels are multiples of 4 and PyTorch
allocations are 16-byte aligned, so the vectorized (`load_store`) path is the one taken; the unaligned
fallback path stays in the kernel (it is a runtime branch on `n % kILP` and pointer alignment).

## Spec

`spec.py` is written from `torch/optim/adam.py::_single_tensor_adam` with `decoupled_weight_decay=True`:
`p *= 1 - lr wd; m = m.lerp(g, 1 - b1); v = v b2 + (1 - b2) g^2; bc1 = 1 - b1^t; bc2 = 1 - b2^t;
denom = sqrt(v) / sqrt(bc2) + eps; p -= (lr / bc1) m / denom`, applied to each of the two tensors.
It returns `(param0, param1, exp_avg0, exp_avg1, exp_avg_sq0, exp_avg_sq1)` = ret0..ret5, each declared
`// lemma: update` of its input (the op updates them in place). Grads are inputs only (they are stored
back only under a GradScaler).

Numerical check: the spec evaluated by Lemma's interpreter (random fp32 inputs, steps 3 and 7) agrees
with a scratch numpy simulation of the flattened kernel's exact thread/loop structure in fp32 (grid 2 x
512 threads, float4 groups, two passes) to fp32 rounding (max relative difference 4.5e-5 on elements
near zero, 1e-7..1e-6 typical). Script: `/tmp/claude-0/s/887521186631/scratchpad/probe-d01/check.py`.

Spec gaps:
- No power with a tensor exponent: `beta ** step` (step is a device tensor) is written
  `exp(step * log(beta))`, its value for beta > 0. The kernel calls `::pow(float, float)`.
- Lemma rounds every Python float constant to fp32. The kernel casts the double hyperparameters to
  float (`static_cast<opmath_t>`), which matches for lr, betas, wd, eps; but the reference forms compound
  constants in double (`1 - lr * weight_decay`, `1 - beta1`, `1 - beta2`), which rounded to fp32 would be
  different reals from what the kernel computes from the fp32 hyperparameters. The spec therefore builds
  these from one-element constant tensors (`lm.ones(1) * c`) so the arithmetic stays in the reals.
- Steps are `[1]` tensors (0-dim upstream).

## Changes made while flattening (check against upstream)

1. Template instantiation (rule 1):
   - `adam_math<float, float, 4, ADAM_MODE::ADAMW, false>`: template header and `static_assert(depth ==
     4 || depth == 5)` dropped; `scalar_type`/`opmath_t` -> `float`, `depth` -> `4`; `if constexpr (amsgrad)`
     blocks (load and store of `max_exp_avg_sq`, `std::max`, the amsgrad `denom`) dropped, the `else` arm's
     `denom = ...` kept; `if constexpr (adam_mode == ADAM_MODE::ORIGINAL) {grad += ...} else if constexpr
     (adam_mode == ADAMW) {param -= ...}` resolved to the ADAMW body inside `if (weight_decay != 0)`. The
     declaration `float max_exp_avg_sq;` (outside the constexpr ifs upstream) is kept, unused.
   - `FusedAdamMathFunctor<float, 4, ADAMW, false>` -> `struct FusedAdamMathFunctor_float_4_ADAMW_false`;
     its `static_assert` dropped; `using opmath_t = at::opmath_type<scalar_type>` -> `using opmath_t = float`;
     `scalar_type` -> `float`, `depth` -> `4`, `FusedOptimizerTensorListMetadata<depth>` ->
     `FusedOptimizerTensorListMetadata_4`.
   - Calls with explicit template arguments lose them: `init_args<depth>(...)` -> `init_args(...)`,
     `load_args<depth>(...)` -> `load_args(...)`, `adam_math<scalar_type, opmath_t, depth, adam_mode,
     amsgrad>(...)` -> `adam_math(...)`; `at::native::pow_(...)` -> `pow_(...)` (namespace dropped).
   - `FusedOptimizerTensorListMetadata<4>` -> `struct FusedOptimizerTensorListMetadata_4` (`n - 1` ->
     `4 - 1`). The CUDART_VERSION < 13000 branch of the tables is taken (CUDA 12.x build); only the two
     tables used (`depth_to_max_blocks`, `depth_to_max_tensors_fused`) and `block_index_t` are copied.
   - `aligned_vector<float, 4>` -> `struct alignas(sizeof(float) * 4) aligned_vector_float_4`; `load_store<float>`,
     `is_aligned<float>`, `init_args<4, float>` (FusedOptimizerTensorListMetadata overload),
     `load_args<4, float>`, `store_args<float>` (the `T*, T*` overload, the one overload resolution picks for
     `float*, float*`), `pow_<float, float>` (`static inline __host__ __device__ float pow_(float, float)`).
   - `multi_tensor_apply_kernel<T, U, ArgTypes...>` instantiated (see 3); the call `callable(kChunkSize,
     tensorListMeta, args...)` has the pack expanded to the named locals.
2. Macros expanded (rule 2): `C10_DEVICE` -> `__device__`; `C10_LAUNCH_BOUNDS_1(kBlockSize)` ->
   `__launch_bounds__(((kBlockSize) <= CUDA_MAX_THREADS_PER_BLOCK) ? (kBlockSize) :
   CUDA_THREADS_PER_BLOCK_FALLBACK)` (the `C10_MAX_THREADS_PER_BLOCK` expansion; the constexprs copied
   from Macros.h). `#pragma unroll` kept as written. `#include <cstdint>`, `<cmath>`, `<utility>` added
   for `int64_t`/`uint*_t`, `::pow`/`std::fma`/`std::sqrt`, `std::pair` (upstream gets them through
   ATen headers; `<utility>` is included by fused_adam_utils.cuh itself).
3. Kernel arguments (rules 3/5; same judgment call as torch-index-add-scatter-add): upstream passes the
   metadata struct `tensorListMeta`, the empty functor `callable` and `args...` by value. Lemma binds
   buffers by parameter name, so the kernel takes the ten buffers (`param0, param1, grad0, grad1,
   exp_avg0, exp_avg1, exp_avg_sq0, exp_avg_sq1, step0, step1`) and builds, at the top of the body,
   - `FusedOptimizerTensorListMetadata_4 tensorListMeta = {addresses {{param0, param1}, {grad0, grad1},
     {exp_avg0, exp_avg1}, {exp_avg_sq0, exp_avg_sq1}}, numel {4096, 64}, state_steps {step0, step1},
     block_to_tensor {0, 1}, block_to_chunk {0, 0}}` (the values multi_tensor_apply_entries fills in;
     upstream the remaining entries and `start_tensor_this_launch` are left uninitialized and never read,
     here aggregate initialization zeroes them);
   - `FusedAdamMathFunctor_float_4_ADAMW_false callable;`
   - the pack `args...` as locals named after the functor's parameters: `const float* lr_ptr = nullptr;
     const double lr = 0.001; beta1 = 0.9; beta2 = 0.999; weight_decay = 0.01; eps = 1e-08;
     const bool maximize = false; const float* grad_scale_ptr = nullptr; const float* found_inf_ptr =
     nullptr;` (upstream: kernel arguments of these types and values).
   Every use inside the functor and helpers is verbatim. Grads and steps are `const float*` kernel
   parameters (they are only read in this instantiation; upstream the metadata holds `const void*` for all
   lists and the functor casts to `float*`).
4. Lemma lines: shapes, six `update` lines (ret0..ret5 are param0, param1, exp_avg0, exp_avg1,
   exp_avg_sq0, exp_avg_sq1 updated in place), `launch multi_tensor_apply_kernel grid 2 block 512`.
5. Removed (rule 5): host code (launcher, piece sizing, dispatch, `validate_mixed_precision_dtypes`), the
   unused tables (`depth_to_max_tensors`, `..._scalarlist`, the CUDA 13 branch), `TensorListMetadata`,
   `TensorListScalarListMetadata`, `FusedAdamMathFunctorMP` (not dispatched: params and states share
   the dtype).

Not changed: arithmetic (`std::fma`, `std::sqrt`, `pow_`, compound assignments), the two loop structures
and their bounds, the alignment test, vector `load_store`, the guards in `load_args`/`store_args`, the
`grad_scale_ptr` / `found_inf_ptr` / `lr_ptr` / `maximize` / `weight_decay != 0` branches.

## Baseline verdict

`python benchmarks/production/run.py d01_fused_adamw -v --timeout 300`:
**refused, stage front-end, 0.2 s**. First failure:

    candidate rejected by the front-end: no string literals

(the screen runs over comments too: upstream's comment `"canonical fallback"` copied from Macros.h.)

Scratch probes (copies in `/tmp/claude-0/s/887521186631/scratchpad/probe-d01/`, kernel.cu unchanged):
- comments stripped -> `the only preprocessor directive is an object-like #define NAME value` (includes,
  `#pragma unroll`);
- those removed -> `the name '__host__' is reserved` (pow_), then `__launch_bounds__` likewise;
- those removed and integer typedefs / std declarations supplied -> `only function definitions may
  appear at the top level, found TypedefDecl` (any non-function top-level declaration is refused:
  constexpr globals, `using`, structs).
- A hand-desugared kernel (NOT a port; to locate later blockers): two kernels, no structs, scalar loads,
  `pow` written as `expf(step * logf(b))`, in-place stores -> `the launch that stores a row of param0
  reads nothing from it`; made out of place -> reaches `prove` in ~4 s and Bend refuses `eq_ret0` (the
  equation is right over the reals: `p - lr*wd*p` vs `p*(1 - lr*wd)`, the nested fmas vs lerp, with the
  spec's ret2/ret4 taken as given while the candidate inlines them), "too many output elements for a
  finite proof".

## Blockers (whole kernel)

1. Text screen: `"` (and `'`, e.g. "it's" in the metadata comment) inside comments are refused as string /
   character literals. Needs: screen after stripping comments. (front-end)
2. Preprocessor: `#include <cstdint>`, `<cmath>`, `<utility>`; `#pragma unroll` (four places). Needs: allow
   the standard headers the reader declares itself and ignore `#pragma unroll` (it does not change
   semantics). (front-end)
3. Reserved names: `__host__` (`pow_`), `__launch_bounds__(...)` on the kernel. Needs: accept and ignore.
4. Top-level declarations other than functions: `constexpr`/`static constexpr` globals (kILP, kChunkSize,
   kBlockSize, tables, CUDA_* limits, kParamIdx...), `using block_index_t = unsigned char`, struct
   definitions (`aligned_vector_float_4` with `alignas`, `FusedOptimizerTensorListMetadata_4` with static
   constexpr members and 2-D pointer arrays, the functor with `using opmath_t` and `operator()`).
   Needs: constant globals folded; structs with array members, aggregate initialization of a local, member
   access, a functor call `callable(...)`.
5. Types and C++ features: `int64_t` / `uint64_t` / `int32_t` / `uint8_t` / `unsigned char` scalars and
   loop counters (`for (int64_t i_start ...)`), `auto` locals, `double` arguments, `const double&` /
   `const float&` / `const bool&` reference parameters, `bool` values, `std::pair`, a structured binding
   (`const auto [bias_correction1, bias_correction2_sqrt] = ...`) of an immediately invoked lambda with `[&]`
   capture (C++17 under the reader's `-std=c++14`), `static_cast`, `reinterpret_cast<const float*>`.
6. Data-dependent addresses (README's blocker): every buffer is reached through the metadata table:
   `tensor_loc = tl.block_to_tensor[blockIdx.x]`, `args[i] = (float*)tl.addresses[i][tensor_loc]`,
   `args[i] += chunk_idx * chunk_size`, `*reinterpret_cast<const float*>(tl.state_steps_addresses[tensor_loc])`.
   Upstream the table is a kernel argument (launch constant), so the reader would need to fold it per block
   (block 0 -> param0/grad0/..., block 1 -> param1/...) and bind a local pointer array `float* args[4]` /
   `const void*` casts to buffers. (lifter)
7. Loop bounds read from the table: `n = tl.numel_for_tensor[tensor_loc] - chunk_idx * chunk_size`, then
   `for (int64_t i_start = threadIdx.x; i_start * kILP < n && i_start * kILP < chunk_size; i_start +=
   blockDim.x)` (a block-stride store loop whose bound differs per block, compound `&&` condition, counter
   multiplied by 4); the fallback `for (i_start = 0; i_start < n && i_start < chunk_size; i_start +=
   blockDim.x * kILP)`. (lifter)
8. Runtime alignment branch: `is_aligned` casts a pointer to `uint64_t` and tests `% 16`; `if ((n % kILP ==
   0) && (chunk_size % kILP == 0) && all_aligned)` chooses the vector or the scalar path. Needs: the
   buffer-alignment fact (every buffer starts at a 16-byte boundary, which the reader already assumes for
   float4) applied to pointer-to-integer casts, or reading both paths. (lifter)
9. Vector memory access through a struct type: `((LT*)dst)[dst_offset] = ((LT*)src)[src_offset]` with
   `LT = aligned_vector_float_4`: 16-byte struct copies global -> thread-local row `r_args[i]` (load) and
   thread-local row -> global (store). Lemma reads only `float4` loads from `const float*` parameters. Needs:
   aligned_vector loads AND stores, into and out of a thread-local array. (lifter)
10. Thread-local 2-D array `float r_args[4][kILP]` passed to device functions as `float r_args[][kILP]` /
    `float r_args[4][kILP]` and modified by them (adam_math writes it back, load_args fills it); local
    pointer array `float* args[4]` passed as `float**` and written by `init_args`. (lifter)
11. In-place read-modify-write of three buffers per tensor (six outputs): each element is loaded, updated
    and stored by the same thread. `// lemma: update` admits only one stored row at `position[0]` and a
    launch that reads nothing from the buffer (probe: `the launch that stores a row of param0 reads nothing
    from it`). Needs: an elementwise in-place update form (sound when every element is read and then written
    only by its own thread). (claim/semantics)
12. Uniform runtime flags and null pointers: `lr_ptr ? *lr_ptr : lr`, `if (found_inf_ptr && *found_inf_ptr
    == 1) return;` (an early return in the middle of the functor, after other statements), `if
    (grad_scale_ptr)` (twice in adam_math), `if (maximize)`, `if (weight_decay != 0)` (a float compared with
    an int constant), `if (i != kGradIdx || grad_scale_ptr)` inside the store loop. Needs: constant folding of
    nullptr / bool / const locals, so the conditionals are "the same for every thread". (front-end/lifter)
13. Guarded fallback path: `load_args` (`r_args[r][ii] = 0; if (i < n && i < chunk_size) r_args[r][ii] =
    args[r][i];`) and `store_args` (`if (i < n && i < chunk_size) dst[i] = src[ii];`) with
    `i = i_start + threadIdx.x + ii * blockDim.x` in int64. Not taken at these shapes, but in the text.
14. Math: `pow_(beta, step_count)` = `::pow(float, float)` with a data exponent (not in the prelude; needs a
    real reading `exp(y * log(x))` for x > 0 and the matching law), `std::fma` (the prelude has `fmaf`
    only), `std::sqrt` (prelude `sqrtf`); casts double -> float of the hyperparameters
    (`static_cast<opmath_t>(beta1)`): read as the same real, the double literal `0.9` would be the real
    0.9 while the spec's constant is fp32(0.9), a constant-rounding mismatch the claim would have to settle
    (rounding at a double -> float conversion). (front-end + claim)
15. Prover (seen on the hand-desugared probe): the equation needs distributivity `p - c p = p (1 - c)`,
    `fma(-b, g, g) = (1 - b) g` vs `m + (1 - b)(g - m)` (lerp), `sqrt(v) / sqrt(bc2)` kept as is, and the
    candidate's inlined moments matched against the spec's named outputs ret2/ret4; Bend refused `eq_ret0`
    with the stock prover. (prover)

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`). Scaffolding
changes only; no statement of upstream code was touched:

- `#include <cstdint>`, `<cmath>`, `<utility>` removed (host headers). Added `typedef`s for `uint8_t`,
  `int32_t`, `uint32_t`, `int64_t`, `uint64_t` at the top.
- Added `#include <cuda/std/utility>` (`std::pair`) and `<cuda/std/cmath>`, with
  `namespace std { using namespace ::cuda::std; using ::fma; }`. libcudacxx does not expose `std::fma`
  under NVRTC, so the CUDA global `::fma` overloads are brought into `std`; `std::sqrt` comes from libcudacxx.
- `meta.json`: `"std": "c++17"`. The functor's `const auto [bias_correction1, bias_correction2_sqrt] = ...`
  is a C++17 structured binding upstream; NVRTC rejects it under c++14 (`expected an identifier`).
- Not changed: every declaration NVRTC accepts as written (constexpr tables, structs, `pow_` with
  `__host__ __device__`, `__launch_bounds__`).
