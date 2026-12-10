# q12_trtllm_weight_only_gemv

## Provenance

- Kernel: TensorRT-LLM `cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv/kernel.h` @
  748dc201e891f71017d3a6ba942eb47631d55f9b, pinned range lines 29-133 (`weight_only::kernel<Details, CtaM, CtaN,
  Threads, GroupSize, EnableActScale, EnableZero, EnableBias, ApplyAlphaInAdvance, TypeA>`). One launch per call.
- Host launcher: `kernel.h` lines 135-159 (`exec_kernel`: `grid(m / CtaM, n / (CtaN * kInterleave))`,
  `block(Threads)`, no dynamic shared memory), `kernelDispatcher.h` lines 32-188 (`dispatcher` ->
  `DISPATCHER_FOR_M(target_m, CtaM = m, CtaN = 4 if EnableZero else 8, Threads = 128)`, `check_alpha`,
  `check_pointer`, `select_gs`), `kernelLauncher.h` lines 228-297 (`kernel_launcher(arch, params, s)`, the arch /
  layout / converter table).
- Helpers copied verbatim from the same commit: `details.h` 27-32 (`FP16DetailsA`), 41-44 (`Int8DetailsW`), 51-70
  (`ColumnMajor`), 128-145 (`KernelDetails`); `converter.h` 30-31 (`I2FConverter` primary declaration), 57-79
  (`I2FConverter<AType, WElemBits, false>`); `utility.h` 29-36 (`ConverterWrapper`), 38-63 (`MathWrapper`,
  `MathWrapper<FP16DetailsA>`), 102-331 (`apply_scale`, `dequantize`, `pack_to_vec2`, `mma`, `warp_reduce_sum`,
  `epilogue`, `fill`, `GMemIterator`). Checked with `diff` against the upstream files: identical.
- Semantics / how upstream uses it: `cpp/tests/unit_tests/kernels/weightOnly/weightOnlyKernelTest.cpp`
  (`benchmark_and_verify`: for per-channel kernels `act_scale = zeros = bias = nullptr`, `alpha = 1.f`, m <= 16,
  checks the result against the CUTLASS fpA_intB GEMM, i.e. `out = act @ dequant(W)`).
- Raw upstream copies: scratchpad `upstream/q12_trtllm_weight_only_gemv/` (kernel.h, details.h, utility.h,
  converter.h, common.h, kernelDispatcher.h, kernelLauncher.h, weightOnlyKernelTest.cpp, ...), not in the repo.
- License: Apache-2.0.

## Instantiation

`kernel_launcher` with an SM100-family arch, `params.type = KernelType::FP16Int8PerChannel` (kernelLauncher.h line
290): `KernelDetails<FP16DetailsA, Int8DetailsW, ColumnMajor, UseInterleavedConverter = false, TileSizeK = 64>`.
`isGroupwise = false` -> `groupsize == 0` -> `check_pointer<Details, 0>` -> `check_alpha<Details, 0, false, false,
false>` -> `apply_alpha_in_advance = false` -> `dispatcher<Details, 0, false, false, false, false>`; EnableZero is
false so `DISPATCHER_FOR_M(2, 2, 8, 128)`:

`kernel<Details, CtaM = 2, CtaN = 8, Threads = 128, GroupSize = 0, EnableActScale = false, EnableZero = false,
EnableBias = false, ApplyAlphaInAdvance = false, TypeA = half>`.

Why: the kernel has no fp32 instantiation (fp16 / bf16 activations only); FP16 is native. Int8 per-channel is
the simplest real dispatch (the one the unit test runs first): no zeros, no act_scale, no bias, no group scales.
The ColumnMajor layout (the SM100 dispatch) has `kInterleave = 1`, an identity `Mapper` and a plain column-major
weight; the sm75-sm90 dispatches use `ColumnMajorInterleaved` / `ColumnMajorInterleavedForHopper` with the
interleaved, biased CUTLASS converter (`FastInterleavedAndBiasedNumericArrayConverter`) and pre-permuted
weights, which is the same arithmetic over a permuted layout. Derived constants: kStepK = 8, CtaK = 1024,
kAccessNumA = 1 (one float4 = 8 halves), kAccessNumW = 2 (two ints = 8 int8), kThreadsPerInterleavedTile = 8,
kElemsPerByteW = 1, `scale_zero_ldg128 = true` (scales read as one float4 = 8 halves).

## Shapes

m = 2, n = 16, k = 2048. act `[2, 2048]` fp16, weight `[k, n]` int8 column-major = 16 rows of 2048 bytes
(`weight[n_idx * k + k_idx]`), scales `[1, 16]` fp16, ret (upstream `out`) `[2, 16]` fp16. Grid (1, 2), block 128.
Why: k must be a multiple of 8 (16-byte act loads and 8-byte weight loads at `tid * 8`); k >= CtaK = 1024 gives
every one of the 128 threads (4 warps, all lanes) work, and k = 2048 gives each thread two iterations of the
`idx_k` loop (upstream's tests use k = 4096, i.e. 4 iterations), so the `iter * step_` addressing is exercised.
n must be a multiple of CtaN = 8; n = 16 gives two blocks (blockIdx.y = 0, 1). m = 2 (CtaM = m by dispatch, so
grid.x is always 1) exercises the CtaM loops in the main loop and in the epilogue (`ii < CtaM * CtaN = 16`
threads write the output). Not exercised: nothing reachable in this instantiation is skipped.

## Changes made while flattening (check against upstream kernel.h 29-133 and the helper ranges above)

1. Template header of `kernel` dropped. Its parameters became local aliases / constants at the top of the body,
   so every use stays verbatim: `using Details = KernelDetails<FP16DetailsA, Int8DetailsW, ColumnMajor, false,
   64>;`, `static constexpr int CtaM = 2, CtaN = 8, Threads = 128, GroupSize = 0` (one declaration each),
   `static constexpr bool EnableActScale = false, EnableZero = false, EnableBias = false,
   ApplyAlphaInAdvance = false`, `using TypeA = half;`. In the parameter list `TypeA*` -> `half*`.
2. `if constexpr (GroupSize != 0) { static_assert(...); }` dropped (GroupSize = 0).
3. `if constexpr (scale_zero_ldg128) { ... } else { ... }` resolved to the true branch (kInterleave == 1 and
   CtaN == 8); its braces kept, the else branch (the per-column scalar loads) dropped.
4. `if constexpr (EnableBias) { bias += ...; }` dropped (EnableBias = false).
5. Kernel parameters: `out` renamed to `ret` (the spec output; two uses: `ret += ...` and the `epilogue(ret, ...)`
   call). `act`, `weight`, `scales` keep their names (spec inputs chosen to match). The three pointer parameters
   `act_scale`, `zeros`, `bias` (nullptr for this instantiation, as check_pointer / the unit test pass them) are
   removed from the list and declared as `TypeA* name = nullptr;` locals; the scalar parameters `alpha, m, n, k`
   are removed and declared as `const float alpha = 1.f; const int m = 2; const int n = 16; const int k = 2048;`
   (rule 3; the nullptr pointers are a stretch of rule 3, they are runtime pointer values fixed by the dispatch).
6. Helper templates (`KernelDetails`, `ColumnMajor`, `I2FConverter<.., false>`, `ConverterWrapper`,
   `MathWrapper`, `apply_scale`, `dequantize`, `pack_to_vec2`, `mma`, `warp_reduce_sum`, `epilogue`, `fill`,
   `GMemIterator`) kept as templates, verbatim, so that every call site stays verbatim (precedent: q07, q09);
   their `if constexpr` branches are left to the template instantiation. Unreachable pieces of the same headers
   not copied: `BF16DetailsA`, `Int4DetailsW`, `ColumnMajorInterleaved*`, `MathWrapper<BF16DetailsA>`,
   `I2FConverter<.., true>`, `Params`, `KernelType` (host side), `exec_kernel`, dispatchers. The
   `TRTLLM_NAMESPACE_BEGIN` / `kernels::weight_only` namespaces are not reproduced (definitions at file scope).
7. Minimal declarations added (not upstream code; each a blocker): `__half2` / `half2` struct, `__half2half2`,
   `__hfma2`, `__hmul2` (cuda_fp16.h), `__shfl_xor_sync` (CUDA intrinsic); CUTLASS: `cutlass::half_t` (as
   `__half`), `cutlass::bfloat16_t`, `cutlass::int4b_t` (only named in a `std::conditional_t`),
   `cutlass::Array<T, N>`, `cutlass::FloatRoundStyle`, `cutlass::NumericArrayConverter<T, S, N, Round>` with
   `result_type`, `source_type` and a declared (bodiless) `static convert`. `#include <cstdint>` (uint8_t, int8_t)
   and `#include <type_traits>` (std::conditional_t, std::is_same_v) added in place of the upstream includes
   (common.h includes cstdint and the CUDA headers; converter.h relies on <type_traits> via CUTLASS).
8. `// lemma:` shape and launch lines added. The launch line says `grid 1` (the x extent); the y extent 2
   (`tile_id_n = blockIdx.y`) is not expressible in the 1-D launch grammar (blocker).
9. Nothing else: the `// clang-format` comment block, `#pragma unroll`, every `reinterpret_cast`, the
   `GMemIterator` loads, loop bounds and the warp-shuffle / shared-memory epilogue are as upstream.

## Spec (spec.py)

`ret[m, n] = alpha * sum_k act[m, k] * (weight[n, k] * scales[n])`, alpha = 1 (so the traced spec has no
multiply), with `weight` the int8 values of the column-major `[k, n]` matrix as memory holds them (`[n, k]`).
Written from the operation's definition (weight-only quantized GEMM, per-channel scale), via two `lm.einsum`s.

Numerical check: Lemma's reader does not get past the front end, so the lifted candidate could not be evaluated.
Instead a scratch numpy emulation of the kernel as written (per block, per thread, `idx_k` iterations,
`GMemIterator` addressing, `pack_to_vec2` interleave, `mma` half2 pair order, per-pair `local_acc` times scale,
warp sum, the 4-warp shared-memory sum, `alpha * val`; in float64, rounding not modelled) agrees with the spec
on random inputs (random bytes reinterpreted as int8): max abs difference 3e-12 on outputs of magnitude ~3e3.

Spec gaps:
- No int8 tensors and no integer-to-real conversion in Lemma: the weight is a real tensor holding the integers
  -128..127 in the spec, while the kernel's buffer is `uint8_t` bytes that CUTLASS's
  `NumericArrayConverter<half_t, int8_t, 4>` reinterprets as two's-complement int8 and converts to half. The
  verifier would need to treat a byte buffer as the int8 reals it encodes (signed reinterpretation of uint8).
- fp16 rounding is not modelled: the dequantized weight (int8 -> half is exact), every `__hfma2` step of the
  per-thread half2 accumulation (`local_acc`, then `* scale + acc`), the float warp / block sums and the final
  `static_cast<half>` store are rounded on the GPU; the spec is over reals.

## Baseline verdict

`python benchmarks/production/run.py q12_trtllm_weight_only_gemv -v --timeout 300`:
**refused, 0.1 s, stage front-end**:
`candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value``
(the `#include <cstdint>` / `#include <type_traits>` lines; `#pragma unroll` would be next).

## Blockers (whole kernel)

Found by reading the kernel and by probing a scratch copy (outside the repo) with clang diagnostics and with
successive pieces renamed / stubbed:

1. Preprocessor: `#include <cstdint>`, `#include <type_traits>` and `#pragma unroll` (about 15 occurrences, in
   the kernel and every helper) are refused; only `#include <cuda_fp16.h>` / `<cuda_bf16.h>` and object-like
   `#define` are accepted (first failure). [front-end]
2. C++ dialect: the reader runs clang with `-std=c++14`; upstream is C++17: `std::is_same_v` (an error in
   C++14), `if constexpr` (in `apply_scale`, `dequantize`, `mma`, `epilogue`, `GMemIterator::load`),
   `static_assert` without message, `[[maybe_unused]]`. With `-std=c++17` clang still reports one error,
   `Converter::convert<K>(...)` in `dequantize` lacks the `template` keyword before a dependent template name
   (nvcc accepts it; clang does not), so the reader would need to tolerate that or parse as nvcc does. [front-end]
3. Reserved names: `__half2`, `__half2half2`, `__hfma2`, `__hmul2`, `__shfl_xor_sync` are refused by the screen
   (only the scalar half intrinsics `__hadd`, `__hmul`, `__hfma`, ... are known). The reader needs half2 as a
   pair of reals: `__half2half2(a)` = (a, a), `__hfma2` / `__hmul2` lane-wise. [front-end / lifter]
4. Top-level declarations: structs and class templates (`FP16DetailsA`, `ColumnMajor`, `KernelDetails`,
   `I2FConverter`, `ConverterWrapper`, `MathWrapper` with static member functions, `GMemIterator` with a
   constructor, private members and a member function `load`, `__half2`, the CUTLASS stubs) are refused: "only
   function definitions may appear at the top level, found CXXRecordDecl". The reader would need to instantiate
   templates, resolve type aliases / static constexpr members, call member functions and keep per-object state
   (`addr_`, `step_`, `stride_`). Function templates (`dequantize<...>`, `mma<...>`, `epilogue<...>`, ...) with
   template arguments that are local constexpr values are likewise outside the subset. [front-end / lifter]
5. Type punning through `void*`: every helper takes `void*` and reinterprets it (`reinterpret_cast<Type2*>(w)`,
   `reinterpret_cast<TVec*>(dst)[jj] = reinterpret_cast<TVec*>(addr_ + ...)[jj]`): float4 loads of 8 halves
   into a thread-local `half tile_a[8]`, `float4` load of 8 half scales, two `int` loads of 8 weight bytes into a
   local `uint8_t tile_w_quantized[8]`, half arrays read as half2 arrays (`tile_w_pack2`, `tile_acc`,
   `vec_scale`). Local arrays of `half`, `uint8_t`, `half2` (only `float[n]` is accepted), arrays indexed through
   pointers (`vec_scale + i`, `tile_acc + i * CtaN`), and pointer arithmetic on a parameter (`ret += ...`).
   [front-end / lifter]
6. CUTLASS library call: `cutlass::NumericArrayConverter<half_t, int8_t, 4>::convert(Array<int8_t, 4>)` (via
   `I2FConverter::convert<8>`) stays an opaque call; the reader needs its meaning (each int8 element to the same
   real), and the int8 reinterpretation of the uint8 buffer (spec gap above). [front-end / spec gap]
7. Bitwise integer ops: `pack_to_vec2` computes `n0 = n & ~0x1, n1 = n & 0x1` (`&` and `~` are not in the
   reader's integer operators; equal to `n - n % 2` and `n % 2`). [lifter]
8. Warp shuffles: `warp_reduce_sum` is five `__shfl_xor_sync(~0, val, 16/8/4/2/1)` butterfly steps (the `if
   (Interleave != 2 && Interleave != 4)` conditions are constant-true here); the reader needs a model of
   `__shfl_xor_sync` (a read of another lane's register) to see the butterfly as a sum over the 32 lanes,
   valid in lane 0. [lifter]
9. Two-variable `for` loop with a thread-dependent start: `for (int idx_k = tid * StepK, iter = 0; idx_k <
   interleaved_k; idx_k += CtaK, ++iter)` (the trip count is the same for every thread at these shapes, but the
   loop has two counters and `iter` drives the addresses). Not one of the reader's six loop kinds. [lifter]
10. 2-D grid: `tile_id_n = blockIdx.y`; the launch grammar has a 1-D grid. [front-end]
11. Reduction strategy for the prover: the sum over k is split as (thread tid: 128) x (iteration: 2) x (8
    consecutive elements), each thread accumulates `local_acc` per pair of columns, then multiplies by the
    per-column scale (`local_acc * scale + acc`, the scale hoisted out of the 8-term sum and re-applied per
    iteration), then a 32-lane butterfly, then a 4-warp shared-memory sum, then `alpha * val`. The prover would
    need distributivity of the per-channel scale over the partial sums and the k = (iter * 128 + tid) * 8 + j
    decomposition. [prover]
12. Uninitialized / unused state: `vec_zero`, `vec_act_scale` are declared, loaded by disabled iterators (no-op
    `load`) and passed to helpers that do not read them for this instantiation; `Type2 local_acc{}`
    (value-initialized half2, an InitListExpr) and `__shared__ float shmem[...]` declared inside a device
    function. [front-end]
13. Rounding (fp16 accumulation, see spec gaps). [claim/semantics]

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked (a CUTLASS library class, not the kernel text). As written the
file failed with `cannot open source file "cstdint"`. Scaffolding applied (no statement or declaration of upstream
code was edited):

- Host includes `<cstdint>` / `<type_traits>` removed; `typedef`s for `int8_t` and `uint8_t`; the port's own
  `struct __half2`, `typedef half2`, `__half2half2`, `__hfma2`, `__hmul2` and `__shfl_xor_sync` declarations
  deleted (the real ones are in `<cuda_fp16.h>` and NVRTC); `#include <cuda_bf16.h>` for `__nv_bfloat16`
  (named in `I2FConverter`); `std::is_same_v` / `std::conditional_t` from `<cuda/std/type_traits>` with
  `namespace std { using namespace ::cuda::std; }`.
- `meta.json`: `"std": "c++17"`. Upstream uses `std::is_same_v`, `if constexpr` and `[[maybe_unused]]`.

What remains: `ptxas fatal : Unresolved extern function '..cutlass..NumericArrayConverter<__half, signed char,
4>..convert..'`. `I2FConverter::convert` calls `cutlass::NumericArrayConverter<half_t, int8_t, 4>::convert`, which
this port declares without a body (`namespace cutlass` block above: `half_t`, `Array`, `FloatRoundStyle`,
`NumericArrayConverter`). The real class needs CUTLASS headers (`cutlass/numeric_conversion.h`, `array.h`,
`half.h`): they are not on the gate's include path, and TensorRT-LLM @ 748dc201 takes them from its
`3rdparty/cutlass` submodule, whose commit this session could not read.
