# mamba-selective-scan-fwd

## Provenance

All files from state-spaces/mamba @ e9594ce1c732d97440f0332fdc43170a2294dbfa (Apache-2.0).

- Kernel: `csrc/selective_scan/selective_scan_fwd_kernel.cuh` lines 72-308 (`selective_scan_fwd_kernel`), its
  traits struct lines 24-70 (`Selective_Scan_fwd_kernel_traits`).
- Host launcher: same file lines 310-348 (`selective_scan_fwd_launch`: `BOOL_SWITCH`es, grid, block, dynamic
  shared memory) and 350-376 (`selective_scan_fwd_cuda`: the seqlen -> `<kNThreads, kNItems>` table);
  `csrc/selective_scan/selective_scan_fwd_fp32.cu` (the `<float, float>` and `<float, complex_t>`
  instantiations); `csrc/selective_scan/selective_scan.cpp` (`set_ssm_params_fwd`, `selective_scan_fwd`:
  dtype dispatch, shape checks, strides, `n_chunks = (seqlen + 2048 - 1) / 2048`); `static_switch.h`
  (`BOOL_SWITCH`).
- Helpers inlined: `csrc/selective_scan/selective_scan_common.h` lines 18-26 (`custom_max`, `constexpr_min`,
  CUDA branch), 41 (`MAX_DSTATE`), 88-94 (`Converter`), 138-145 (`SSMScanOp<float>`), 160-174
  (`SSMScanPrefixCallbackOp`), 178-197 (`load_input`), 199-235 (`load_weight`), 237-255 (`store_output`);
  `csrc/selective_scan/selective_scan.h` lines 7-50 (`SSMParamsBase`).
- Reference used for the spec: `mamba_ssm/ops/selective_scan_interface.py` lines 127-193
  (`selective_scan_ref`).
- Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/mamba-selective-scan-fwd/` (scratch, not in the repo).

## What it computes

One block per (batch, channel) pair, one warp of 32 threads, each thread holding 4 consecutive time steps.
For each state n (loop over `dstate`), the thread forms pairs `(exp2(delta' * A * log2e), B * delta' * u)` and a
CUB `BlockScan::InclusiveScan` with the associative operator `SSMScanOp` (`(a0, b0) . (a1, b1) =
(a1 * a0, a1 * b0 + b1)`) and a running-prefix callback (carrying the state across chunks) turns them into
the states `h[l]`; `out += h[l] * C[l]`. Then `out = D * u + sum_n h * C` is stored, multiplied by
`silu(z)` and stored again as `out_z`. Thread 0 stores the final running prefix (`(prod exp(delta' A), h[L])`
as a float2) to `x` for the backward pass. `delta' = softplus(delta + delta_bias)` (threshold 20).

## Instantiation

- `input_t = float`, `weight_t = float` (`selective_scan_fwd_fp32.cu`; fp32 is supported and preferred; real
  A, not complex).
- `selective_scan_fwd_cuda` CUDA branch: seqlen 128 <= 128 -> `selective_scan_fwd_launch<32, 4>`:
  `kNThreads = 32`, `kNItems = 4`, `kNRows = 1` (hard-coded in the launcher).
- `kIsEvenLen = true` (128 % (32 * 4) == 0), `kIsVariableB = kIsVariableC = true` (B, C are 4-D
  `[batch, n_groups, dstate, seqlen]`: the Mamba-1 call, `selective_scan_fn` rearranges 3-D B/C to
  `b 1 n l`), `kHasZ = true` (z given). D and delta_bias given, `delta_softplus = True`: the call
  `mamba_simple.Mamba` makes (`selective_scan_fn(x, dt, A, B, C, self.D.float(), z=z,
  delta_bias=self.dt_proj.bias.float(), delta_softplus=True)`).
- Derived: `kMinBlocks = 5`, `kNBytes = 4`, `kNElts = 4`, `kNLoads = 1`, `kIsComplex = false`,
  `kDirectIO = true` (so the vector loads/stores are `BLOCK_LOAD_DIRECT` / `BLOCK_STORE_DIRECT` and the
  `if constexpr (!kDirectIO)` barriers vanish), `vec_t = uint4` (`BytesToType<16>`), `scan_t = float2`.

## Shapes

batch 2, dim 2, seqlen 128, dstate 2, n_groups 1 (dim_ngroups_ratio 2), n_chunks 1.
u, delta, z `[2, 2, 128]`; A `[2, 2]`; B, C `[2, 1, 2, 128]`; D, delta_bias `[2]`; outputs in upstream
order (`result = {out, x, out_z}` in selective_scan.cpp): ret0 = out `[2, 2, 128]`, ret1 = x `[2, 2, 1, 2, 2]`
(upstream's `[2, 2, n_chunks 1, 2 * dstate 4]` floats, same memory, written as `[b, d, chunk, n, (.x, .y)]`),
ret2 = out_z `[2, 2, 128]`.

- seqlen 128 is the smallest length that fills the warp (32 lanes x 4 items) and takes the even-length,
  direct-IO path; any seqlen <= 124 leaves lanes empty and switches to the `!kIsEvenLen` warp-transpose
  loads with the `(1, 0)` padding branch.
- batch 2 and dim 2: more than one block along each grid axis. dstate 2: the state loop runs twice (the
  scan shared memory is reused between states). Mamba uses dstate 16; 2 is the smallest that exercises the loop.
- n_chunks = 1: a second chunk needs seqlen > 2048 (the host's chunk size is 2048, and the kernel's
  `kChunkSize = kNThreads * kNItems` only reaches 2048 for `<128, 16>`, seqlen > 1024). So the chunk loop runs
  once and the `chunk > 0` running-prefix read from shared memory is never taken at these shapes.
- One warp: with kNThreads = 32 the `BlockScan<float2, 32, WARP_SCANS>` has a single warp, so CUB's
  cross-warp combine (warp aggregates through shared memory, the prefix callback called by warp 0 with the
  block aggregate) is not exercised. Multi-warp scans need seqlen > 128 (`<64, 4>` / `<64, 8>` / `<64, 16>`
  for 129..1024, `<128, 16>` above). This is inside CUB, not kernel text, but these shapes do not cover it.

Upstream launch: `grid dim3(params.batch, params.dim / kNRows) = dim3(2, 2)`, block 32, dynamic shared memory
`kSmemSize = Ktraits::kSmemSize + kNRows * MAX_DSTATE * sizeof(float2)`. `Ktraits::kSmemSize` depends on CUB
TempStorage sizes, which are not upstream code (CUB ships with the CUDA toolkit, version not pinned). With
the sizes declared in kernel.cu (warp-transpose BlockLoad/BlockStore of 32 x 4 floats = 512 bytes, direct
= 1 byte, `BlockScan<float2, 32, WARP_SCANS>` = 24 bytes) it is 1024 + 24 + 2048 = 3096 bytes. Lemma's launch
line is 1-D and has no shared-memory field: written `grid 4 block 32`, the dynamic shared memory and the
2-D grid are in comments.

## Changes made while flattening (check against upstream)

1. Templates instantiated for the configuration above. `Selective_Scan_fwd_kernel_traits<...>` became a
   concrete `struct Ktraits` (the kernel template parameter was named `Ktraits`, so every `Ktraits::...` use in
   the kernel and helpers stays verbatim). In its body the template parameters were replaced by their values
   (`kNThreads_` -> 32, `kNItems_` -> 4 including `static_assert(kNItems_ % 4 == 0)` ->
   `static_assert(4 % 4 == 0)`, `kNRows_` -> 1, `kIsEvenLen_`, `kIsVariableB_`, `kIsVariableC_`, `kHasZ_` ->
   true, `input_t_`, `weight_t_` -> float); `kIsComplex = std::is_same_v<weight_t, complex_t>` -> `false`;
   `vec_t = typename BytesToType<kNBytes * kNElts>::Type` -> `uint4`;
   `scan_t = std::conditional_t<!kIsComplex, float2, float4>` -> `float2`. Every other member verbatim
   (including `kSmemIOSize` / `kSmemSize` computed from CUB `sizeof`s through `custom_max`).
2. Kernel: `template<typename Ktraits>` dropped. `load_input<Ktraits>(...)`, `load_weight<Ktraits>(...)`,
   `store_output<Ktraits>(...)` calls -> `load_input(...)` etc. (the helpers are now non-template functions of
   the concrete `Ktraits`).
3. `if constexpr` resolved in the kernel, dead branches dropped, live bodies kept in place:
   - `if constexpr (!kDirectIO)` (4 places: barriers around the two `load_input`s and before `store_output`):
     false, dropped.
   - `if constexpr (!kIsComplex) { A_val[r] *= kLog2e; } else { A_val[r].real_ *= kLog2e; }` -> `A_val[r] *= kLog2e;`.
   - `if constexpr (kIsVariableB) {...}` and `if constexpr (kIsVariableC) {...}`: bodies kept (the two
     `load_weight` calls and `auto &smem_load_weight_C = ...`); their inner `if constexpr (!kIsVariableC)` /
     `if constexpr (!kIsVariableB)` (BC_val loads) and `if constexpr (!kIsVariableB && !kIsVariableC)` dropped.
     `weight_t BC_val[kNRows];` stays declared (unused, as upstream in this configuration).
   - thread_data: `if constexpr (!kIsComplex)` body kept, its `if constexpr (!Ktraits::kIsEvenLen)` padding
     dropped, the complex `else` (cexp2f, make_float4) dropped.
   - running_prefix: float2 branch kept, float4 branch dropped.
   - `out_vals[r][i] += thread_data[i].y * C_val;` kept, complex branch dropped.
   - `if constexpr (kHasZ) { ... }` -> a plain block `{ ... }` with the body verbatim.
   Ternaries on constants (`!kIsVariableB ? ... : ...`, `!kIsComplex ? 1 : 2`, `smem_load_weight_C`) are
   ordinary expressions and stay verbatim.
4. Kernel parameter `SSMParamsBase params` replaced by the buffers `const float* u_ptr, delta_ptr, A_ptr,
   B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, float* ret0, float* ret1, float* ret2`, and a local
   `SSMParamsBase params = {};` filled at the top of the body with what `set_ssm_params_fwd` sets for these
   shapes (the `= {}` stands for its `memset(&params, 0, sizeof(params))`; `B_d_stride`, `C_d_stride` stay 0
   as upstream for variable B/C). Pointer fields are set from the parameters (`const_cast<float *>` for the
   inputs, since the fields are `void *`). So every `params.X` use in the body stays verbatim (rule 3, as in
   flashinfer-decode). The buffer parameters are named after the struct fields (`u_ptr`, ...) because the
   body keeps locals named `u`, `delta`, `A`, `B`, `C`, `x`; the outputs, in upstream's result order, are
   `ret0` (`out_ptr`, out), `ret1` (`x_ptr`, x) and `ret2` (`out_z_ptr`, out_z).
   Note: this setup block (a mutable local struct written field by field, `const_cast<float *>` from const
   buffer parameters into `void *__restrict__` fields) goes beyond rule 3's const scalar locals; it is the
   closest form that keeps every `params.X` use verbatim, and is listed as blocker 5a.
5. Helpers inlined from the same commit as non-template functions/structs, bodies verbatim:
   - `load_input`, `load_weight`, `store_output`: `template<typename Ktraits>` dropped; `if constexpr
     (Ktraits::kIsEvenLen)` / `(!Ktraits::kIsComplex)` resolved to their true branches (the `else`
     warp-transpose and complex paths dropped); the `#ifdef USE_ROCM` argument in `load_input` dropped
     (CUDA build). The surviving lines keep their upstream indentation.
   - `Converter<scalar_t, N>`: declared as a template and defined only as the explicit specialization
     `Converter<float, 4>` with the primary template body (`dst[i] = src[i]`) instantiated, so the call
     `Converter<typename Ktraits::input_t, kNItems>::to_float(...)` stays verbatim. The `at::Half` /
     `at::BFloat16` specializations are not used and dropped.
   - `SSMScanOp<float>`: the upstream explicit specialization, verbatim (with the primary declaration).
     `SSMScanOp<complex_t>` dropped.
   - `SSMScanPrefixCallbackOp<scalar_t>`: declared as a template and defined only as `<float>`, with
     `scan_t = std::conditional_t<std::is_same_v<scalar_t, float>, float2, float4>` -> `float2` and
     `SSMScanOp<scalar_t>()` -> `SSMScanOp<float>()`; otherwise verbatim (comments included).
   - `custom_max` verbatim (CUDA branch); `constexpr_min` instantiated for `int`
     (`template<typename T> constexpr T constexpr_min(T a, T b)` -> `constexpr int constexpr_min(int a, int b)`).
   - `#define MAX_DSTATE 256` verbatim. `SSMParamsBase` verbatim (SSMParamsBwd dropped: not used).
   - Not used in this instantiation, not copied: `complex_t`, `cexp2f`, `cexpf`, `operator+` on float2/3/4,
     `BytesToType` (resolved to uint4).
6. Includes: upstream's `<c10/util/BFloat16.h>`, `<c10/util/Half.h>`, `<c10/cuda/CUDAException.h>` (host
   checks and fp16/bf16 types), `<cub/block/...>`, `"selective_scan.h"`, `"selective_scan_common.h"`,
   `"static_switch.h"`, `<cuda_bf16.h>`, `<cuda_fp16.h>`, `<c10/util/complex.h>` dropped (inlined or replaced
   by the declarations below). Added `#include <cstdint>`, `<cstddef>`, `<algorithm>`, `<initializer_list>`
   for `uint64_t`, `size_t`, `std::max`/`std::min` and `std::initializer_list` (upstream gets them
   transitively).
7. Minimal declarations added (not upstream code, each a blocker): CUDA toolkit names nvcc provides
   implicitly (`float2`, `uint4` written with `alignas` since `__align__` is not a CUDA word Lemma knows,
   `make_float2`, `exp2f`, `log1pf`, and `#define M_LOG2E` with math.h's value); CUB `BlockLoad`,
   `BlockStore`, `BlockScan` classes with the algorithm enums, `TempStorage` structs (sizes assumed, see
   Shapes), constructors and the `Load`, `Store`, `InclusiveScan(input, output, scan_op, prefix_callback)`
   members used.
8. `// lemma:` lines: shapes of every buffer, `launch selective_scan_fwd_kernel grid 4 block 32` (upstream
   dim3(2, 2) grid; the launch line is 1-D).
9. Host code (launcher, BOOL_SWITCH dispatch, cudaFuncSetAttribute, launch checks) removed.

Nothing else changed: arithmetic, loops, indexing, barriers, shared-memory layout, vector types and CUB
calls are as upstream. The only text differences in the kernel body are items 2-4 (see
`diff` of lines 72-308 against the kernel in kernel.cu: template header, signature + params setup,
`<Ktraits>` on helper calls, resolved `if constexpr`s, and two lines whose trailing whitespace is kept).

## Spec

`spec.py` follows `selective_scan_ref` (the library's reference): softplus(delta + delta_bias), deltaA =
exp(delta' A), deltaB_u = delta' B u, the recurrence `x = deltaA * x + deltaB_u` from 0, y = sum_n x C,
out = y + u D, out_z = out * silu(z). It returns (out, x, out_z) as ret0, ret1, ret2, the op's results in
upstream order. x (n_chunks = 1) is the final running prefix of the chunk, as float2 pairs:
`x[b, d, 0, n, 0] = prod_{l<L} exp(delta'[b,d,l] A[d,n])` (written as a `core.Scan` with base 1 and step
`deltaA * prev`) and `x[b, d, 0, n, 1] = h[L][b, d, n]` (the state the library returns as `last_state =
x[:, :, -1, 1::2]`), selected on the last index with `core.Select`. (Review fix: the first port left x as
private memory, so any write to it would have been accepted; x is a result of the op and saved for backward.)

Spec gaps:

- The recurrence is the reference's Python loop over time. Lemma's loop reader would make the loop's rows
  the function's result (`[L, B, D]`), while the op returns `[B, D, L]` after `torch.stack(ys, dim=2)`, and
  there is no `stack`. So the state tensor is written directly in Lemma's core calculus as a recurrence
  (`core.Scan`, base 0, step `deltaA[b, d, t, n] * prev + deltaB_u[b, d, t, n]`), the same form the loop
  reader produces, and y reads its rows 1..L.
- softplus with torch's threshold is written with `step`: `s * x + (1 - s) * log(1 + exp(x))`,
  `s = step(x - 20)` (1 exactly when x > 20, as the kernel's `x <= 20.f ? log1pf(expf(x)) : x`). Lemma has no
  `log1p` (`log(1 + .)` is the same real) and no comparison-select on floats beyond step/max/min/relu.
- x's `.x` half (the product of exp(delta' A)) is not computed by `selective_scan_ref`; it is specified
  from the kernel's documented meaning of x (the running prefix of `SSMScanOp`, `(prod a, h)`), which the
  backward kernel consumes. Not a Lemma gap.
- The kernel computes `exp2f(delta * (A * (float)M_LOG2E))`; the spec says `exp(delta * A)`. These are equal
  only if the float constant 1.44269502f is read as log2(e): over the reals they differ (by a relative
  ~2e-8 in the exponent). Lemma would need `exp2` and a law `exp2(x * log2e) = exp(x)` with M_LOG2E
  recognized as the symbol log2(e) (a rounding-of-constants question, not a kernel bug).
- Inputs are traced at `lm.rand` (A positive), where the recurrence overflows float32 at L = 128 (a
  harmless RuntimeWarning while tracing); real Mamba has A = -exp(A_log) < 0. The spec is symbolic, so this
  does not affect the proof.

After the x fix, the spec was checked again (scratch `chk.py`) against a NumPy float64 loop computing
out, (prod, h[L]) and out_z: max abs error 1.8e-6 / 8.7e-7 / 5.8e-7 (float32).

Numerical check (scratch, `/tmp/claude-0/s/887521186631/scratchpad/numcheck.py`): the traced spec, run with
Lemma's interpreter (`core.run`) on random inputs (A < 0, one delta above the threshold), against a NumPy
emulation of the kernel (per-block sequential application of `SSMScanOp` from prefix (1, 0),
`exp2(delta' * A * float32(log2e))`, `log1p(exp)` softplus, `D * u` start, silu gate): max abs error 2.4e-6
(out, magnitude 11) and 7e-7 (out_z), float32 rounding. The reader did not lift the kernel, so the lifted
candidate itself could not be evaluated.

## Verdict (baseline, Lemma main 2fbbc46)

`python benchmarks/production/run.py mamba-selective-scan-fwd -v --timeout 300`:
**refused, front-end, 0.2 s** (re-run after the x fix: refused, front-end, 0.1 s, same message). First failure:

    candidate rejected by the front-end: no character literals

(the apostrophes in the upstream comments `// There's a syncthreads in the scan op, so we don't need to sync
here.` and `// Unless there's only 1 warp, but then it's the same thread (0) reading and writing.`, kept
verbatim).

Probing a scratch copy only (never this kernel.cu), each refusal patched in turn: apostrophes ->
`the only preprocessor directive is an object-like #define NAME value` (the `#include`s; also `#pragma
unroll` is allowed) -> `the name '__restrict__' is reserved` (SSMParamsBase pointer fields; `__launch_bounds__`
is next) -> `only function definitions may appear at the top level, found TypedefDecl uint64_t`. Probing
stopped there: everything else in the file (namespaces, classes, structs, templates) is a top-level
non-function declaration.

## Blockers (whole kernel, not only the first failure)

1. Character literals: apostrophes in upstream comments (screen). [front end]
2. `#include`s (`<cstdint>`, `<cstddef>`, `<algorithm>`, `<initializer_list>`) and CUDA toolkit names
   (`float2`, `uint4`, `make_float2`, `exp2f`, `log1pf`, `M_LOG2E`) not in Lemma prelude. [front end]
3. Reserved CUDA words: `__launch_bounds__(Ktraits::kNThreads, Ktraits::kMinBlocks)`, `__restrict__` on the
   `void *` struct fields. [front end]
4. Top-level non-function declarations: `namespace cub`, enums, class templates, `struct SSMParamsBase`,
   `struct Ktraits` with `using` aliases, `static constexpr` members and `static_assert`s, constexpr functions
   (`custom_max` with `std::initializer_list` / `std::max`, `constexpr_min`), explicit template
   specializations (`Converter<float, 4>`, `SSMScanOp<float>`, `SSMScanPrefixCallbackOp<float>`) with
   member operators and a constructor. [front end]
5. Parameter struct: a local `SSMParamsBase params` whose fields (sizes, uint64_t strides, `void *` pointers)
   are read everywhere (`params.seqlen`, `params.u_batch_stride`, `reinterpret_cast<input_t *>(params.u_ptr)`).
   The reader would need to fold struct fields that hold constants and pointers. 64-bit unsigned index
   arithmetic (`index_t = uint64_t`). [lifter]
5a. The added parameter setup (not upstream text): a mutable local `SSMParamsBase params = {}` written
   field by field, with `const_cast<float *>` from the const buffer parameters into `void *__restrict__`
   fields, read back through `reinterpret_cast<input_t *>(params.u_ptr)`. The reader needs const_cast and
   pointers stored in and loaded from struct fields. [lifter]
6. Pointer locals derived by `reinterpret_cast` from `void *` and advanced in the chunk loop (`u +=
   kChunkSize; delta += kChunkSize; Bvar += ...; Cvar += ...`), pointer arithmetic passed to helpers
   (`u + r * params.u_d_stride`). [lifter]
7. Dynamic shared memory: `extern __shared__ char smem_[]` carved into typed regions by `reinterpret_cast`
   to CUB `TempStorage&` (aliased: `smem_load`, `smem_load_weight`, `smem_store` all start at `smem_`;
   `smem_load_weight1` after one TempStorage; `smem_scan` at `kSmemIOSize`) and `float2 *smem_running_prefix`
   at `kSmemSize`, with offsets computed from CUB `sizeof`s. Needs a launch line with a shared-memory size and
   typed views of a byte array. [lifter]
8. CUB block-wide collectives (library calls kept as calls): `cub::BlockLoad<uint4, 32, 1, BLOCK_LOAD_DIRECT>
   ::Load` (vector load of 4 floats per thread through `reinterpret_cast<uint4*>` / `reinterpret_cast<uint4(&)[1]>`
   of a `float[4]` array; 5 call sites: u, delta, B, C, z), `cub::BlockStore<uint4, 32, 1, BLOCK_STORE_DIRECT>
   ::Store` (2 sites: out, out_z), and above all `cub::BlockScan<float2, 32, BLOCK_SCAN_WARP_SCANS>
   ::InclusiveScan(thread_data, thread_data, SSMScanOp<float>(), prefix_op)`: a block-wide inclusive scan
   (warp shuffles inside CUB) of 128 float2 pairs under a user associative operator, seeded by a stateful
   callback functor that lane 0 of each warp calls with the block aggregate and that updates
   `prefix_op.running_prefix`. Lemma would need trusted models of these three CUB members (DIRECT load/store
   = each thread reads/writes its 4 consecutive elements; InclusiveScan = output[i] = prefix (op) in[0] (op)
   ... (op) in[i] in blocked order, callback called once with the block total), or to read CUB itself.
   [lifter]
9. Scan as a recurrence of pairs: the spec is a 1-D recurrence `h = a * h + b`; the kernel is a parallel
   prefix over pairs with the associative operator `(a0, b0) . (a1, b1) = (a1 a0, a1 b0 + b1)`. Proving the
   kernel needs the prover to know that a prefix of this monoid at position l has `.y = h[l + 1]` (the
   linear-recurrence/affine-composition law) and that the CUB scan is a fold in order of that monoid.
   [prover / claim]
10. `float2` values: `make_float2`, `.x` / `.y` fields, float2 arrays (`scan_t thread_data[4]`), float2 stores
    to global memory (`x[...] = prefix_op.running_prefix`: one float2 store that the reader must split into
    two scalar stores along the last axis of ret1 `[2, 2, 1, 2, 2]`) and to shared memory. Only float4
    loads from const pointers are read today. [lifter]
11. Struct values with member functions: `SSMScanPrefixCallbackOp<float> prefix_op(running_prefix)` (a
    constructor, a mutable field read after the scan), `SSMScanOp<float>()` functor object, references
    (`auto &smem_load_weight_C = !kIsVariableB ? smem_load_weight : smem_load_weight1`, `auto&` locals). [lifter]
12. Thread arrays of two dimensions (`input_t u_vals[kNRows][kNItems]`, `float delta_vals[1][4]`, ...), passed
    by reference to helpers (`float (&)[4]`) and reinterpreted as `uint4 (&)[1]`; array initializers
    `float D_val[kNRows] = {0};`. [lifter]
13. Data-dependent float select: `delta_vals[r][i] <= 20.f ? log1pf(expf(delta_vals[r][i])) : delta_vals[r][i]`
    (a threshold branch, not one of max/min/relu/step), and `log1pf` itself (read as `log(1 + x)`). Also the
    runtime conditions `if (params.delta_softplus)`, `if (params.D_ptr != nullptr)`, `if
    (params.delta_bias_ptr != nullptr)` on struct fields (constant at these shapes). [lifter]
14. `exp2f` and the constant `M_LOG2E` (a double macro narrowed to `constexpr float kLog2e`), `A_val[r] *=
    kLog2e`: the spec's `exp(delta A)` equals `exp2f(delta * A * kLog2e)` only if kLog2e is log2(e) exactly
    (see Spec gaps). Rounding of constants. [claim / spec]
15. Loops whose bounds are runtime struct fields (`chunk < params.n_chunks`, `state_idx < params.dstate`),
    with `__syncthreads()` inside the state loop's inner `r` loop (`if (r > 0) { __syncthreads(); }`, dead for
    kNRows = 1) and in the chunk loop body (top, before the state loop, before store, around the z load), and
    barriers inside CUB. The chunk loop is not a "loop over tiles" (it carries `out_vals`, pointers, and the
    running prefix through shared memory). [lifter]
16. Lane-0 conditional reads and writes: `running_prefix = chunk > 0 && threadIdx.x % 32 == 0 ?
    smem_running_prefix[...] : make_float2(1.f, 0.f)` (a select on an index condition between a shared read
    and a float2 constant), `if (threadIdx.x == 0) { smem_running_prefix[...] = ...; x[...] = ...; }`. [lifter]
17. Accumulation into a thread array across the state loop (`out_vals[r][i] += thread_data[i].y * C_val`) then
    multiplied in place by the z gate (`out_vals[r][i] *= ...`) and stored twice (out, then out_z): in-place
    updates of a thread array after it is stored. [lifter]
18. 2-D grid: `blockIdx.y` (dim_id); launch lines are 1-D. [lifter / launch syntax]
19. Mixed int / uint64 index arithmetic (`batch_id * params.u_batch_stride`), `int(kIsVariableB)` casts, and
    `size_t` in `custom_max`. [lifter]

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`, `"std": "c++17"` in
`meta.json`). Before this change NVRTC rejected the text with
`kernel.cu(38): catastrophic error: cannot open source file "cstdint"`. This supersedes changes 6 and 7 above (the
host includes and the minimal declarations). Scaffolding changes, nothing else:

- `#include <cstdint>`, `<cstddef>`, `<algorithm>`, `<initializer_list>` removed (host headers). Added
  `typedef unsigned long long uint64_t;` (`size_t` is NVRTC's own), `#include <cuda/std/__algorithm/max.h>`,
  `<cuda/std/__algorithm/min.h>`, `<cuda/std/initializer_list>` and `namespace std { using namespace ::cuda::std; }`,
  so `std::max(ilist)`, `std::min(a, b)` and `std::initializer_list` are libcudacxx's. (CCCL 12.9 has no public
  `<cuda/std/algorithm>`; the two `__algorithm` headers are the ones that define `cuda::std::min` / `max`.)
- The "minimal declarations" deleted: `struct alignas(8) float2`, `struct alignas(16) uint4`, `make_float2`, `exp2f`,
  `log1pf` are NVRTC's own (`float2` and `uint4` are NVRTC vector types). `#define M_LOG2E 1.44269504088896340736`
  stays (math.h's value; NVRTC defines no `M_LOG2E`).
- The stub `namespace cub { ... BlockLoad ... BlockStore ... BlockScan ... }`, whose constructors, `Load`, `Store` and
  `InclusiveScan` had no bodies and whose `TempStorage` sizes were guesses, deleted and replaced by the real
  `#include <cub/block/block_load.cuh>`, `<cub/block/block_store.cuh>`, `<cub/block/block_scan.cuh>`, the headers
  upstream includes. `Ktraits::kSmemIOSize` and `kSmemSize` are now computed from the real `TempStorage` sizes: 1024
  and 1056 bytes (read off a scratch compile), so the upstream dynamic shared memory is 1056 + 2048 = 3104 bytes, not
  the 3096 of the stub; the header comment of kernel.cu says so.
- `meta.json`: `"std": "c++17"`. Upstream needs C++17: the one-argument `static_assert(4 % 4 == 0);`,
  `static_assert(kNBytes == 2 || kNBytes == 4);`, `static_assert(kNItems % kNElts == 0);` in `Ktraits` (under c++14
  NVRTC says `the one-argument version of static_assert is not enabled in this mode`). Not edited.
- `__device__` added to the declarations of the two unannotated `constexpr` helpers `custom_max(std::initializer_list<size_t>)`
  and `constexpr_min(int, int)` (bodies unchanged), with a comment. Upstream leaves them unannotated and mamba builds
  with nvcc `--expt-relaxed-constexpr`; NVRTC refuses an unannotated function (`A function without execution space
  annotations ... is considered a host function, and host functions are not allowed in JIT mode`). They are used only in
  constant expressions in `Ktraits` (`kNElts`, `kSmemIOSize`), which NVRTC accepts with `__device__ constexpr`.
