# vllm-rmsnorm

## Provenance

- Kernel: vLLM `csrc/layernorm_kernels.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 14-101
  (`vllm::rms_norm_kernel<scalar_t, VEC_SIZE, NUM_DIMS, HasWeight>`).
- Host launcher: same file, lines 222-290 (`rms_norm(out, input, weight, epsilon)`): grid = num_tokens,
  `calculated_vec_size = gcd(16 / sizeof(scalar_t), hidden_size)`,
  `block = min(hidden_size / calculated_vec_size, max_block_size)` (max_block_size = 1024 for < 256
  tokens), no dynamic shared memory; dispatch through `VLLM_STABLE_DISPATCH_RANK234`,
  `VLLM_STABLE_DISPATCH_FLOATING_TYPES`, `VLLM_STABLE_DISPATCH_VEC_SIZE` (csrc/dispatch_utils.h).
- Helpers inlined (same commit): `vec_n_t` from `csrc/quantization/vectorization.cuh` (lines 13-16),
  `vectorize_read_with_alignment` (VecOp/ScaOp overload) from `csrc/quantization/vectorization_utils.cuh`
  (lines 129-182), `CubAddOp` from `csrc/cub_helpers.h` (CUB_VERSION >= 200800 branch).
- Reference semantics: `vllm/ir/ops/layernorm.py` `rms_norm` (native impl) at the same commit.
- License: Apache-2.0.

## Instantiation

`rms_norm_kernel<float, 4, 2, true>`: fp32 (dispatched by VLLM_STABLE_DISPATCH_FLOATING_TYPES), 2-D input
(`[num_tokens, hidden]`, the ordinary RMSNorm layer case), 1-D weight (RMSNorm.weight; `weight_stride = 0`),
VEC_SIZE = gcd(16 / 4, 8) = 4. epsilon = 1e-6 (RMSNorm default `eps=1e-6`).

## Shapes

input [2, 8], weight [8], out [2, 8]: num_tokens = 2 (two blocks), hidden_size = 8 (multiple of
VEC_SIZE = 4 so vec size 4 is chosen and the read is the aligned fast path; block = 8 / 4 = 2 threads,
so the CUB block reduction combines two lanes). Launch `grid 2 block 2`.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `VEC_SIZE` -> `4`, `NUM_DIMS` -> 2, `HasWeight` -> true.
   `if constexpr (NUM_DIMS == 2)` kept its body (2 statements) and lost the `NUM_DIMS == 3/4` branches;
   the two `if constexpr (HasWeight)` resolved to their then-branches (`src2 = v_w[i];` and the weighted
   `dst.val[j] = static_cast<float>(x * s_variance * w);`), the `else` branch dropped.
   `template <...>` header dropped; `namespace vllm { }` dropped (the kernel and helpers are at top level),
   so `vllm::vectorize_read_with_alignment<VEC_SIZE>(...)` became `vectorize_read_with_alignment(...)`.
2. `vec_n_t<float, 4>` instantiated as `struct __align__(4 * sizeof(float)) vec_n_t_float_4 { float val[4]; }`
   and every `vec_n_t<scalar_t, VEC_SIZE>` replaced by `vec_n_t_float_4`.
3. `vectorize_read_with_alignment<VEC_SIZE=4, InT=float, VecOp, ScaOp>` inlined as a device function
   template over `VecOp, ScaOp` only (the kernel passes lambdas, whose types cannot be named), with
   `VEC_SIZE` -> 4, `InT` -> float (`sizeof(InT)` -> `sizeof(float)`, `vec_n_t<InT, VEC_SIZE>` ->
   `vec_n_t_float_4`). Its `static_assert(VEC_SIZE > 0 && ...)` dropped (rule 5, compile-time check).
   Body otherwise verbatim, both the aligned fast path and the prefix/vector/tail path (which path runs
   is decided at run time from the pointer address, so both are kept).
4. `CubAddOp` = `cuda::std::plus<>` (CUB_VERSION >= 200800 branch of cub_helpers.h; the CUDA 12.8+/13
   toolchains vLLM builds with). Minimal declarations added for `cuda::std::plus<void>` and
   `cub::BlockReduce<T, BLOCK_DIM_X>` (TempStorage, constructor, `Reduce(T, Op, int)`), no bodies:
   the CUB call stays a call.
5. `#include <cstdint>` kept as the only include (upstream gets `int64_t`/`uintptr_t` through its
   include chain); all other includes dropped (torch / dispatch / host headers).
6. Kernel renamed `rms_norm_kernel` -> `rms_norm` (spec function); parameter `out` -> `ret` (spec
   output); `input`, `weight` kept.
7. Scalar parameters removed and declared as const locals at the top of the body with the values the
   launcher passes at these shapes: `input_stride_d2 = 8`, `input_stride_d3 = 0`, `input_stride_d4 = 0`,
   `input_shape_d2 = 0`, `input_shape_d3 = 0` (int64_t), `weight_stride = 0` (int64_t), `epsilon = 1e-06f`
   (float; the host passes double 1e-6 converted to float), `num_tokens = 2`, `hidden_size = 8` (int).
8. `// lemma: shape` and `// lemma: launch rms_norm grid 2 block 2` lines added; host code dropped.
No other change: lambdas, `#pragma unroll`, block-stride loops, `reinterpret_cast` to vector structs,
`uintptr_t` alignment test, `min`, CUB BlockReduce, `rsqrtf`, `__shared__ float s_variance`,
`__syncthreads()`, int64_t token index are as upstream.

## Spec

`spec.py` follows vLLM's native `rms_norm`: `variance = mean(x^2, -1)`, `x * rsqrt(variance + eps)`,
times weight. Lemma has no `rsqrt`, so it is written `1.0 / sqrt(...)`. No other spec gap (fp32 casts
are identities). A numpy emulation of the flattened kernel (scratch only) agrees with the reference to
1.2e-7 on random inputs; the reader did not get far enough for an interpreter check.

## Verdict

`python benchmarks/production/run.py vllm-rmsnorm`: **proved**, `nvrtc:ok`, a few seconds. `kernel.cu` and
`spec.py` are as ported: the reader was taught the constructs, the kernel was not bent to it. The proof is
the stock Tier 1 prover's (no prover change was needed): the claim is `sum` over the block's lanes of the
per-lane sums of squares, scaled and written as vectors.

## What the reader does with each construct that used to refuse it (blockers 1-10 of the first pass)

All of it is Tier 2 (reader, lifter, launcher); each accepted form has a faithful-kernel test that proves
end to end, at least three wrong or foreign variants, and one-token mutants that assert stage and message
(`tests/test_vllm_rmsnorm_reader.py`, `tests/test_production_vllm_rmsnorm.py`).

- **Lambdas passed to a function template (I4).** `auto vec_op = [&variance](const vec_n_t_float_4& v) {...}`
  becomes a closure; `vectorize_read_with_alignment` is read as the instance clang makes for exactly those
  closures. A float captured by reference is a one-cell array both the lambda and the function write; a float
  captured by value is an extra argument. Refused: default captures, `mutable`, init-captures, an int or a
  pointer captured, a closure copied or stored, a template with no closure parameter.
- **Addresses (I11, `reinterpret_cast<uintptr_t>`).** An address is read only through `a & m`, m a constant of
  at most 15, as the remainder of four times the element offset by m + 1: the launcher puts every buffer on
  16 bytes. `can_vec` is then a constant, the aligned branch is taken, and the code after its `return` is not
  read (no thread runs it). The plan carries `Plan.alignment = 16` and asserts `sizeof(void*) == 8` and
  `sizeof(unsigned long long) == 8`; `gpu.GpuProgram` refuses to launch such a plan unless every pointer it is
  passed is on 16 bytes, and refuses a plan that needs more. Refused: any other use of an address, a mask over
  15, an address that differs by thread or block, several GPUs, shared or thread-own memory.
- **Lane-strided loops, `min`/`max` of ints, `constexpr` and `bool` locals, `__shared__ float s`,
  `const float&`, `rsqrtf`, `__align__`, `sizeof`, early `return` in a branch every thread takes**: small
  readings, each with its refusals pinned in the tests.
- **A callee that writes the caller's own array, called from a loop of the kernel** (`put(acc, v)` with
  `a[0] += v` in a `for`): read as the writes of the callee in the iteration that calls it, as for a call in
  straight-line code. Refused where the loop has barriers (a tile loop), as before. Pinned, for a loop that
  unrolls and for a lane-strided one, with a faithful `+=` (four shapes) against `=`, `-=` and another factor,
  which are not proved, and the barrier forms refused. `kernels.__doc__` says so.
- **CUB `BlockReduce<float, 1024>(storage).Reduce(v, cuda::std::plus<>{}, blockDim.x)` (I13).** Below.

## The CUB model and what it assumes

Read against the headers on disk (`python benchmarks/production/nvrtc_check.py --where`; CCCL, `CUB_VERSION`
200802) and the PTX NVRTC makes of the call. Modelled only as the real library does for these template
arguments, and nothing else of CUB or libcu++ is read:

- `T = float`, the operator `cuda::std::plus<void>`, the default `BLOCK_REDUCE_WARP_REDUCTIONS`, `BLOCK_DIM_Y =
  BLOCK_DIM_Z = 1`, `LEGACY_PTX_ARCH = 0`. N a multiple of 32 in [32, 1024], the launch's block no larger than N.
- `num_valid` a constant equal to the launch's block. (For `num_valid >= N` the library takes `Reduce<true>`
  and for fewer `Reduce<false>`; both are the sum of the valid lanes; the PTX shows the second one folding each
  warp with `shfl.sync.down` clamped at the last valid lane.) Real addition is associative, so the order of
  the folds does not matter to the claim.
- The call is reached by every thread of the block, at the top level of the kernel (it holds a
  `__syncthreads`), with a `TempStorage` that is used once.
- The result is **defined in thread 0 only**. The reader keeps it as `warp.Reduced` and lets it be read where
  the thread is the first of its block (`if (threadIdx.x == 0) { ... = f(variance); }`). Anywhere another
  thread could read it (arithmetic everyone does, `fmaxf`, a struct field, a helper's return, a branch on the
  second thread, a condition) it is refused with "read by the first thread of the block only".
- The headers' macros: with either header included, an identifier `_[A-Z]...`, one of the 459 macro names of
  the headers' include closure (`lemma/library_macros.py`, frozen for CUB_VERSION 200802) and any `#define`
  are refused, so the text cannot reach a macro the model does not know. `Plan.assumes` asserts the version
  so NVRTC refuses the text against another CUB.

Doubts (not provable from the text): (1) blocks under 32 threads (here 2) rely on the lanes that do not exist
taking no part in `shfl.sync` with the full mask, as for exited threads. That is what CUB relies on for every
block that is not a multiple of 32, but NVIDIA documents it only as "exited threads"; (2) the launcher's
alignment check and the CUB include paths of the cupy launch path were not run (no GPU here): only
`gpu._guaranteed` is unit-tested; (3) a function template that takes a closure is exempt from the
`sizeof(&f)` NVRTC name probe (a hidden NVRTC overload with the name of a user template is assumed absent);
(4) corrected: the text screen on `sizeof`/`alignof`/`alignas`/`__align__` is unconditional now (it was only beside a
library header, and `long double` is 8 bytes to libclang's nvptx64 model and 16 to NVRTC, so a bound
`32 / sizeof(long double)` proved at the wrong size). Only `sizeof`/`alignof` of `float`, `int` and `unsigned` written
out are read, `alignas` takes a number or such sizes, and `long double`, a float literal with the suffix `L`,
`__int128` and the wide character types are refused. `lemma verify` writes `agreed.cu` (the text plus `Plan.assumes`)
and `run.py` compiles it under NVRTC, so a struct size the reader misjudged is not "proved". Tests:
`tests/test_target_layout.py`.

## Mutation testing

`python benchmarks/production/mutate.py benchmarks/production/vllm-rmsnorm`: 150 generated, 7 rejected by NVRTC, 21 compile to the PTX of `kernel.cu` (not run), 122 run: **81 killed, 41
SURVIVED** (the 81 are refused at the front-end or by Bend, none proved).

Every survivor is a change that leaves what the kernel computes alone on the launcher's inputs:

- Lines 54-80 (the path of a misaligned row, after the `return` of the aligned branch) and line 115 (the body
  of `scalar_op`, called only from that path): the launcher aligns every buffer and the plan asserts it, so no
  thread runs them. The tests pin this on purpose (`UNREAD` in `tests/test_production_vllm_rmsnorm.py`): a
  change there proves, and the same text compiles under NVRTC. They are what the real kernel does on a
  misaligned pointer, which a plan with `alignment == 16` refuses to launch.
- Lines 36 and 40 (`WIDTH = 4 / sizeof(float)`, `&&` for `||`): `can_vec` is still true on aligned rows (a
  mask of 0, or an or of two true tests), so the aligned branch is taken, as in the unmutated kernel.
- `gridDim.x` for `blockDim.x` (lines 118, 122, 134): this launch is `grid 2 block 2`, so they are equal. The
  same mutation at another launch is a different program, and the lift reads the grid from the launch line.

## Refused (`refused_constructs`)

Besides what the sections above refuse: `sizeof` and `alignof` of anything but `float`, `int` and `unsigned`
written out (not of a library class, whose size in the real headers is not the model's, nor of a pointer, a
double, an expression or a name for a type). In a text that includes a library header this is checked on the
text, wherever the `sizeof` stands: clang folds `sizeof(store)` or `sizeof(BlockReduce)` in an array bound, a
template argument or a class of the reduction against the model (an empty struct is 1), NVRTC against the real
class, so `clang.screen` refuses any `sizeof`/`alignof` there that is not `float`, `int` or `unsigned` written
out (probed before the fix: an array bound and a class of the reduction both proved); an address in any use but `a & m` with m a constant of at most 15
(`uintptr_t a = reinterpret_cast<uintptr_t>(p);` is the one way to hold it); a block reduction or a
lane-strided loop in a launch whose block has more than one dimension (`block dim3(4, 1)` is one). A 64-bit
unsigned number (`unsigned long long`) is read as `unsigned int` is, the natural numbers up to INT_MAX.

## Not read, as in the first pass

In-place read-modify-write does not apply (`fused_add_rms_norm_kernel` is not ported here). The reader reads
exactly this form: `cub::BlockReduce<float, N>` with the default algorithm, `Reduce` with `plus<>` and a
constant count; another reduction (`Sum`, `Max`, a partial count, a `ThreadLoad`) is refused as
`refused_constructs`. The lambdas are the closure forms above; a lambda stored in a struct, returned,
or generic (`auto` parameters) is refused.

## Proposed changes

None to `spec.py` or to an upstream statement of `kernel.cu`.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-rmsnorm/kernel.cu` says ok (c++14).
Scaffolding changes only, no statement of the kernel or the inlined helpers touched:

- `#include <cstdint>` removed; `typedef long long int64_t;` and `typedef unsigned long long uintptr_t;` added.
- Port-written stubs of `cuda::std::plus` and `cub::BlockReduce` deleted; `#include <cuda/std/functional>`
  (as upstream cub_helpers.h does) and `#include <cub/block/block_reduce.cuh>` added, so the call is the real CUB one.
- `min`, `rsqrtf`, `__align__` come from NVRTC already; nothing declared for them.
