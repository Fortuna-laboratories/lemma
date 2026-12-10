# torch-depthwise

## Provenance

- Kernel: PyTorch `aten/src/ATen/native/cuda/DepthwiseConv2d.cu` @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
  lines 32-138 (`at::native::<anon>::conv_depthwise2d_forward_kernel_generic<scalar_t, index_t>`).
- Host launcher: same file, lines 360-451 (`conv_depthwise2d_forward_out`): one thread per output element,
  `n = output.numel()` (int32_t, so `index_t = int`), `grid = GET_BLOCKS(n)`, `block = CUDA_NUM_THREADS`, no
  dynamic shared memory; dispatch `AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, ...)`; the templated
  `conv_depthwise2d_forward_kernel<kSize>` is used for 5x5, 3x3 and 1x1 kernels, the generic kernel for every
  other kernel size. Caller chain: `conv_depthwise2d_cuda_out` (lines 650-679; kernel_size/stride/padding/
  dilation passed as `[1], [0]` = (W, H)) <- `at::_conv_depthwise2d` <- `aten/src/ATen/native/Convolution.cpp`
  `ConvBackend::CudaDepthwise2d`, chosen when `is_depthwise` (CUDA, 4-D, groups == in_channels > 1,
  out_channels % in_channels == 0) and not `use_cudnn_depthwise` (which, for contiguous fp32 input, is false:
  cuDNN depthwise is only chosen for fp16 or channels-last).
- Helpers / macros inlined from the same commit:
  - `CUDA_KERNEL_LOOP_TYPE` from `aten/src/ATen/cuda/detail/KernelUtils.h` (lines 15-18), `CUDA_NUM_THREADS =
    1024`, `GET_BLOCKS` (host, used for the launch line only).
  - `C10_LAUNCH_BOUNDS_1` / `C10_MAX_THREADS_PER_BLOCK` / `C10_HOST_DEVICE` from
    `torch/headeronly/macros/Macros.h` (lines 269, 288-317; `CUDA_MAX_THREADS_PER_BLOCK = 1024`,
    `CUDA_THREADS_PER_BLOCK_FALLBACK = 256`).
  - `at::PackedTensorAccessor32` = `torch::headeronly::detail::GenericPackedTensorAccessor` /
    `GenericPackedTensorAccessorBase` from `aten/src/ATen/core/TensorAccessor.h` (lines 39-56) and
    `torch/headeronly/core/TensorAccessor.h` (lines 18-21, 166-380).
  - `at::acc_type<float, true>` = `float` from `torch/headeronly/core/AccumulateType.h` (line 143,
    `TORCH_HEADERONLY_CUDA_ACC_TYPE(float, float)`).
- License: BSD-3-Clause (PyTorch).

## Instantiation

`conv_depthwise2d_forward_kernel_generic<float, int>`: fp32 (the native fp32 path; acc_t = float), index_t = int.
Convolution: depthwise multiplier 1 (in = out = groups = 2 channels), kernel 2 x 3 (kH = 2, kW = 3; non-square and
not 1/3/5, so the launcher takes the generic `else` branch), stride 1, padding 0, dilation 1, bias present
(`has_bias = true`).

Padding 0 is chosen because Lemma's spec side cannot express zero padding (see Spec gaps). Consequence: the
"Top" and "Left" clipping branches (`h_in_min < 0`, `w_in_min < 0`) are never taken at these shapes, the
"Bottom"/"Right" branches are taken for the last output row/column but give the full range; so every thread's
window bounds evaluate to [0, kH) x [0, kW). With padding > 0 (the production case, e.g. ConvNeXt 7x7 pad 3)
the window bounds differ per thread; that is the real difficulty of this kernel and is not exercised here.

## Shapes

input [2, 2, 3, 4] (N = 2, C = 2, H = 3, W = 4), weight [2, 1, 2, 3], bias [2], output [2, 2, 2, 2]
(OH = 3 - 2 + 1 = 2, OW = 4 - 3 + 1 = 2). totalElements = 16. Launch: `grid 1 block 1024`
(`GET_BLOCKS(16) = (16 - 1) / 1024 + 1 = 1`, `CUDA_NUM_THREADS = 1024`). N = 2 and C = 2 make the n and c index
decompositions non-trivial; H != W and kH != kW catch any H/W swap. More than one block would need more than
1024 outputs (block size is fixed at 1024 by the launcher); the grid-stride loop runs one iteration per active
thread at these shapes.

## Changes made while flattening (check against upstream)

1. Template instantiated: `scalar_t` -> `float`, `index_t` -> `int`; `template <...>` header dropped;
   `namespace at::native { namespace { ... } }` dropped (kernel at top level).
   `using acc_t = at::acc_type<scalar_t, true>;` -> `using acc_t = float;` (kept as a using declaration).
   `static_cast<scalar_t>(value)` -> `static_cast<float>(value)`; `const index_t offset0`/`offset` -> `const int`.
2. `#if !defined(USE_ROCM) C10_LAUNCH_BOUNDS_1(at::cuda::detail::CUDA_NUM_THREADS) #endif` resolved for CUDA
   and the macro expanded with its constants:
   `__launch_bounds__((((1024) <= 1024) ? (1024) : 256))` (C10_MAX_THREADS_PER_BLOCK(1024) with
   CUDA_MAX_THREADS_PER_BLOCK = 1024, CUDA_THREADS_PER_BLOCK_FALLBACK = 256).
3. `CUDA_KERNEL_LOOP_TYPE(linearIndex, totalElements, index_t)` expanded verbatim (index_type -> int):
   `int64_t _i_n_d_e_x = ((int64_t) blockIdx.x) * blockDim.x + threadIdx.x;`
   `for (int linearIndex=_i_n_d_e_x; _i_n_d_e_x < (totalElements); _i_n_d_e_x+=blockDim.x * gridDim.x, linearIndex=_i_n_d_e_x) {`
4. `PackedTensorAccessor32<const float, 4>`, `PackedTensorAccessor32<float, 4>`, `PackedTensorAccessor32<const float, 1>`
   instantiated as concrete classes: for each, `GenericPackedTensorAccessorBase<..., T, N, DefaultPtrTraits, int>`
   as `GenericPackedTensorAccessorBase_<T>_<N>_int` with its device-callable members verbatim (`using PtrType`,
   `stride`, `size`, both `data()` overloads, protected `data_`, `sizes_[N]`, `strides_[N]`;
   `C10_HOST_DEVICE` -> `__host__ __device__`), and `GenericPackedTensorAccessor<...>` as
   `PackedTensorAccessor32_<T>_<N>` deriving from it with `using PtrType`. Dropped (rule 5 / unused): the
   `C10_HOST` constructors (host only, std::copy), `bounds_check_` and `transpose` (host only, unused), and the
   `C10_DEVICE operator[]` overloads (never called by this kernel; the N-D one returns a `TensorAccessor`,
   another class hierarchy). `DefaultPtrTraits<T>::PtrType` resolved to `T*`. `IndexBoundsCheck` dropped
   (only used by the dropped host `bounds_check_`). The kernel still takes the accessors by value and calls
   `.data()` exactly as upstream.
5. All ATen includes dropped. `int64_t` (used by the expanded `CUDA_KERNEL_LOOP_TYPE`), which upstream gets
   through its include chain, is named by `typedef long long int64_t;` at the top of the file. (The port first
   kept `#include <cstdint>` for it; NVRTC has no host headers, see NVRTC below.)
6. Parameters renamed: `output` -> `ret` (spec output); `input`, `weight`, `bias` kept. Kernel name kept.
7. Scalar parameters removed and declared as const locals at the top of the body, with the values the launcher
   passes at these shapes: `biasEnabled = true` (bool), `totalElements = 16` (index_t = int),
   `outputChannels = 2`, `depthwiseMultiplier = 1`, `inputWidth = 4, inputHeight = 3`,
   `outputWidth = 2, outputHeight = 2`, `kernelWidth = 3, kernelHeight = 2`, `strideWidth = 1, strideHeight = 1`,
   `padWidth = 0, padHeight = 0`, `dilationWidth = 1, dilationHeight = 1` (all `const int`, grouped in pairs as
   in the upstream parameter list).
8. `// lemma: shape` lines for input, weight, bias, ret and `// lemma: launch conv_depthwise2d_forward_kernel_generic
   grid 1 block 1024` added. Host code (launcher, dummy_packed_accessor32, other kernels) dropped.
No other change: the n/c/h/w decomposition, the `depthwiseMultiplier != 1` branch, the four clipping blocks with
`/`, `%`, `++`, `--`, the conditional bias, the nested window loops with their computed bounds, the
accumulation order and the store are verbatim, comments included.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/torch-depthwise/kernel.cu`:
**ok** with `--std=c++14` (no `"std"` key needed in `meta.json`). Before this change NVRTC rejected
the text with one error: `kernel.cu(17): catastrophic error: cannot open source file "cstdint"`
(the port's own `#include <cstdint>`, not an upstream line of this file).

Scaffolding changes, nothing else:

1. `#include <cstdint>` removed and replaced by `typedef long long int64_t;` at the same place (after
   the `// lemma:` lines), with a two-line comment saying so. The only use of `int64_t` is the
   expanded `CUDA_KERNEL_LOOP_TYPE` (`int64_t _i_n_d_e_x = ((int64_t) blockIdx.x) * blockDim.x +
   threadIdx.x;`), which is left as upstream wrote it. Upstream gets `int64_t` from `<cstdint>`
   through the ATen headers (`torch/headeronly/core/TensorAccessor.h` includes it), which NVRTC
   does not have. `long long` is 64 bits on every NVRTC target. Including `<cuda/std/cstdint>`
   with `using ::cuda::std::int64_t;` instead gives the same PTX (checked in a scratch copy); the
   typedef is used because it needs no header.

Nothing else needed changing. The port declares nothing NVRTC already has and stubs no library
class: the three accessor classes are upstream's `GenericPackedTensorAccessorBase` /
`GenericPackedTensorAccessor` instantiated (change 4 above), and `__host__ __device__` and
`__launch_bounds__` are NVRTC's own. No statement of a function body was touched: the body still
differs from upstream lines 55-138 only by the instantiation recorded above (`index_t` -> `int`
twice, `scalar_t` -> `float`, `output` -> `ret`), checked by diff against the file at the pinned
commit.

The PTX NVRTC makes of the text has the expected shape: `.maxntid 1024, 1, 1` (the launch bounds),
four by-value struct parameters (40, 40, 40 and 16 bytes) whose first 8 bytes are loaded as the
data pointers, a 64-bit `mul.wide.u32` for `((int64_t) blockIdx.x) * blockDim.x`, one
`ld.global.f32` of the bias, the window products as `fma.rn.f32` (NVRTC contracts
`value += w * x` into a fused multiply-add, as it does by default), one `st.global.f32`.

`python benchmarks/production/run.py torch-depthwise`: `refused, front-end, nvrtc:ok`. The stage
is the baseline's; the message is now that of blocker 2 below (`the name '__host__' is reserved`),
because blocker 1 (the `#include`) is gone from the text. For the reader this changes one thing in
blocker 4: `int64_t` now reaches the text as a top-level `typedef`.

## Spec

`spec.py` writes depthwise conv2d from its definition (torch.nn.Conv2d docs, cross-correlation):
`out[n, c, oh, ow] = bias[c] + sum_{kh, kw} weight[c, 0, kh, kw] * input[n, c, oh + kh, ow + kw]`.
Lemma has no conv / unfold / sliding-window primitive and no zero padding, so:
- the window sum is a Python double loop over (kh, kw) adding `input[:, :, kh:kh+OH, kw:kw+OW] * weight[:, :, kh, kw]`
  (6 shifted slices; the traced spec is an unrolled sum of 6 terms, not a `sum[...]`);
- padding is fixed at 0. A padded spec was tried with 0/1 selection matrices built by `lm.tensor(...)` inside the
  function, but Lemma turns such constants into extra spec inputs (`const0`, `const1`) that the kernel does not
  take, so that route is not usable.

Numerical check (scratch only): a Python emulation of the flattened kernel (C integer division/modulo, all 1024
threads, the grid-stride loop, fp32 accumulation in the kernel order) agrees with the traced spec run by Lemma's
interpreter to 4.8e-7 on random normal inputs (3 trials), and the spec agrees exactly with an independent
direct-loop definition. The reader did not get past the front end on the real kernel; on the most-simplified
scratch probe (below) the lifted candidate is
`ret[v0,v1,v2,v3] = bias[v1] + sum[v4:2](sum[v5:3](weight[v1,0,v4,v5] * input[v0,v1,v2+v4,v3+v5]))`, which is the
definition.

## Verdict now

`python benchmarks/production/run.py torch-depthwise`: **proved**, about 2 s, `nvrtc:ok`. No statement of
`kernel.cu`, no line of `spec.py` and no scaffolding was changed for it: the reader learned what the
text uses (tests/test_clipped_windows.py, tests/test_production_torch_depthwise.py):

- `__host__`, `__launch_bounds__(N)` (read as nothing; a launch of more than N threads is refused),
- the three accessor classes by value (the buffer pointer is the parameter, `.data()` is that pointer;
  `size()`, `stride()`, fields and copies are refused; NVRTC is also given a `static_assert` of each
  class's size and alignment), `typedef long long int64_t`, `using acc_t = float`, `const bool`,
- CUDA's grid-stride loop (`t += s, i = t`) as `if (t < n)` since `s >= n` (one iteration at most),
- signed integers that are only added, compared and used by branches, `x - (x / w) * w` as `x % w`,
  and the clipping branches (`if (h_in_max >= 0) { kHmax = ... }`), run for every thread with C's signed
  arithmetic: at this launch every `kHmin`, `kHmax`, `kWmin`, `kWmax` is the same constant in all 16 threads,
- the sum over the window is read as the six products added one after another (`lift(unroll=True)`, tried
  by `verify.prove_text` when the prover cannot follow the nested sum): the spec is six unrolled terms.

Not done: the launcher (`gpu.py`) does not pass a tensor accessor (a struct by value) yet, so on a GPU
this kernel is proved but not run by Lemma's launcher (it reports "could not build"); the struct would be
the buffer address, then sizes and strides as int32. Padding is 0 (spec gap above), so the window clipping
branches are exercised only as no-ops.

Mutants (`python benchmarks/production/mutate.py torch-depthwise`): 97 of 138 refused, 24 not run (same
PTX as the kernel), 41 proved. Every one of the 41 computes the same function at this launch, so none is a
false positive: (a) the grid is 1, so `blockIdx.x` and `blockIdx.y` are 0, `blockIdx.x / blockDim.x` and
`blockIdx.x * gridDim.x` are 0 (lines 133); (b) the stride `blockDim.x * gridDim.x` of the grid-stride
loop is 1024, and `blockDim.x / gridDim.x`, `blockDim.x * blockDim.x` and `blockDim.x * gridDim.y` are
1024 or more, all at least the 16 elements (line 134); (c) padding 0 and dilation 1 make `h_in_min` and
`w_in_min` the output row and column, never negative, so the "Top" and "Left" blocks (lines 170-172,
188-190) never run, and `<= 0` or `< 1` only adds the case 0, where `-0 / 1` and `-0 % 1` are 0 and
`kHmin` stays 0; (d) `h_in_max` is `h - 1` and `w_in_max` is `w - 1`, so the "Bottom" and "Right" blocks run
only at 0, where `0 / 1` and `0 % 1` are 0 and `kHmax = 2 - 0`, `2 + 0`, `2 - 0 % 1` or no assignment at
all are all 2 (kWmax likewise 3); a changed offset in `h_in_max` or `w_in_max` (`- 1`, `- 2` for `- 1`,
`+ 0`, `-` for `+`) makes it negative for every thread, so the block never runs and the bounds stay 2
and 3, again the same.

## Baseline verdict (before this work)

`python benchmarks/production/run.py torch-depthwise -v --timeout 300`: **refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: the only preprocessor directive is an object-like #define NAME value`
(the `#include <cstdint>`).

## Blockers (whole kernel)

Found by reading the kernel and by scratch-only probes (copies in the scratchpad, never this kernel.cu), each
probe removing the previous refusal:

1. `#include <cstdint>` (preprocessor; first failure). Front-end. No longer in the text: replaced by a
   `typedef` (see NVRTC above), so the first failure is now blocker 2.
2. `__host__ __device__` on the accessor member functions: `the name '__host__' is reserved`. Front-end.
3. `__launch_bounds__(...)` on the kernel: `the name '__launch_bounds__' is reserved`. Front-end.
4. `int64_t` (typedef at top level refused: `only function definitions may appear at the top level, found
   TypedefDecl int64_t`; as `long long`: `unsupported type long long`). Comes from CUDA_KERNEL_LOOP_TYPE. Front-end.
5. Kernel parameters are `PackedTensorAccessor32` classes passed by value, data reached through `.data()` member
   calls: `only function definitions may appear at the top level, found UnsupportedCLASS_DECL ...`. The lifter
   would need to read a by-value struct whose `data_` field is the buffer pointer (and bind the parameter name to
   the buffer), and inline member functions. Front-end.
6. `const bool biasEnabled` and the `biasEnabled ? static_cast<acc_t>(bias.data()[c]) : acc_t(0)` conditional:
   `unsupported type for biasEnabled`. Front-end.
7. `using acc_t = float;` inside the kernel: `unsupported declaration UnsupportedTYPE_ALIAS_DECL`; also the
   functional cast `acc_t(0)`. Front-end.
8. The grid-stride loop of CUDA_KERNEL_LOOP_TYPE: an int64 counter `_i_n_d_e_x` separate from the int loop
   variable, the condition on `_i_n_d_e_x`, the comma-operator increment `_i_n_d_e_x += blockDim.x * gridDim.x,
   linearIndex = _i_n_d_e_x`: `unsupported statement BinaryOperator`. The lifter would need to recognise the
   grid-stride idiom (and that grid*block >= totalElements means one iteration). Front-end.
9. Signed integer arithmetic that can go negative: `-padHeight + h * strideHeight`, `h_in_min < 0`,
   `-h_in_min / dilationHeight`, `(-h_in_min) % dilationHeight` (C truncating division/modulo of negatives),
   `h_in_min + (kernelHeight - 1) * dilationHeight - inputHeight + 1`, `kernelHeight - h_in_max / dilationHeight`,
   and the `w = linearIndex - indtmp1 * outputWidth` style decomposition: `a subtraction may go below zero`.
   Lemma's indices are naturals. Front-end.
10. Window loop bounds computed per thread from h/w through branches and `++`/`--` (`for (kH = kHmin; kH < kHmax;
    ...)`): data-independent but thread-dependent; the lifter must case-split the thread position (here they
    fold to [0, 2) x [0, 3); with padding > 0 they would differ by thread and the spec side would need zero
    padding). `kHmin++` / `kHmax--` and `inputChannel /= depthwiseMultiplier` compound updates in dead or
    constant branches were removed in the probes, so their support is untested. Front-end / lifter.
11. Prover: with all of the above removed in a scratch probe (accessors -> raw pointers, `%`-based index
    decomposition, constant window bounds, one-iteration `if` instead of the grid-stride loop), the reader
    lifts the candidate above but Bend refuses `eq_ret` (0.9 s): the spec's window sum is six unrolled terms
    (Lemma cannot write it as a `sum`), the kernel's is a nested `sum[v4:2](sum[v5:3](...))` loop. The prover
    would need to expand a constant-bound loop sum into its terms (or the spec side would need an unfold /
    conv primitive so the spec carries a real sum). Prover / spec front-end.
12. Spec gaps (spec front-end): no zero padding / concatenation / index-conditional select, so padding > 0 (the
    production depthwise case) cannot be specified; no unfold / conv / sliding-window sum, so the window sum is
    unrolled. Constants built with `lm.tensor` inside a compiled function become spec inputs, so 0/1 selection
    matrices cannot stand in for padding.

## Review of the reader work behind this kernel

The review found three false positives and one soundness risk, all fixed, each with a regression in
`tests/test_clipped_windows.py`:

- a branch run for every thread (`enumerated`) took floats for integers (`(float)(t + 1) / (float)(t + 2) > 0`);
- `__launch_bounds__(010)` was read as 10 (it is octal 8);
- a `__launch_bounds__` before a macro for the kernel's name was never checked against the launch;
- `long` compared with `unsigned` is right only where `long` is 64 bits: NVRTC now confirms it by `static_assert`.

Still open from that review (test gaps, no wrong reading known):

- no pair of a faithful kernel and mutants for: the comma statement outside a `for` increment, initialised
  `bool` locals, unary minus on an int, `-=` and `*=` on an int that may be negative, and a negative int passed
  to or returned from a `__device__` function;
- no test of `gpu.py` refusing to launch a kernel that takes a tensor accessor;
- reading a short loop iteration by iteration (`lift(unroll=True)`) is a second trusted reading. PLAN.md
  item P1 wanted that in the prover, where Bend would check it. It is recorded in
  `docs/verification-boundaries.md`.
