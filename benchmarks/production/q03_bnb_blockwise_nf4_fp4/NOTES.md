# q03_bnb_blockwise_nf4_fp4

## Provenance

- Kernel: bitsandbytes `csrc/kernels.cu` @ 003a9ca6fd6f5b350aac40bd456f3a68d5cbd083. The pinned range
  (lines 59-518) holds the FP4/NF4 helpers (`dDequantizeFP4Tree`, `dQuantizeFP4`, `dDequantizeNF4`,
  `dQuantizeNF4`), the 8-bit helpers (`sgn`, `dQuantize<STOCHASTIC>`, `quantize_2D<SIGNED>`) and three
  kernels: `kQuantizeBlockwise`, `kQuantizeBlockwiseSmall` and `kDequantizeBlockwise`.
  Ported: **`kQuantizeBlockwise` (lines 268-389)** with its helper **`dQuantizeNF4` (lines 111-155)**.
  One host operation (`quantize_4bit`) launches exactly one kernel, so kernel.cu holds one.
- Host launcher: `csrc/ops.cu` lines 42-81 (`quantizeBlockwise<T, STOCHASTIC, DATA_TYPE>`):
  `num_blocks = (n + blocksize - 1) / blocksize`; for blocksize 128
  `kQuantizeBlockwise<T, 128, 2, 0, DATA_TYPE><<<num_blocks, 64>>>`, no dynamic shared memory.
  C entry points `cquantize_blockwise_fp32_nf4` (`csrc/pythonInterface.cpp` line 174) call
  `quantizeBlockwise<float, 0, NF4>(nullptr, A, absmax, out, nullptr, 0, blocksize, n)`:
  `code` and `rand` are null and `rand_offset` is 0 on this path.
- Python: `bitsandbytes/backends/cuda/ops.py` lines 397-433 (`bitsandbytes::quantize_4bit` CUDA kernel:
  `absmax` float32 `[blocks]`, `out` uint8 `[(n + 1) // 2, 1]`, returns `(out, absmax)`);
  `bitsandbytes/functional.py` `quantize_4bit` (lines ~888-965) and `get_4bit_type("nf4")` (the 16 NF4
  levels, lines 774-805).
- Enum values: `csrc/common.h` lines 3-7 (`General8bit = 0, FP4 = 1, NF4 = 2`).
- Warp size / CUB alias / max op: `csrc/common.cuh` (BNB_WARP_SIZE 32 on CUDA), `csrc/compat_device.cuh`
  (`bnb_cub = cub`, `BNB_MAX_OP`).
- Raw upstream copies: scratchpad `upstream/q03_bnb_blockwise_nf4_fp4/` (not in the repo).
- License: MIT.

## Instantiation

`kQuantizeBlockwise<float, BLOCK_SIZE = 128, NUM_PER_TH = 2, STOCHASTIC = 0, DATA_TYPE = NF4>`:
fp32 in (the kernel supports fp32; the instantiation is listed in `MAKE_kQuantizeBlockwise(float, 128, 2, 0, NF4)`
and dispatched by `quantizeBlockwise<float, 0, NF4>` for blocksize 128). NF4 rather than FP4 because NF4 is
the QLoRA default; the FP4 path differs only in `dQuantizeFP4` (sign bit + fabsf + a different tree).
CUDA path: `BNB_HIP = 0`, `BNB_WARP_SIZE = 32`, `bnb_cub = cub`, and the CCCL >= 2.8.2 branch of
`BNB_MAX_OP` (`cuda::maximum<> {}`; CUDA 12.9+/13 toolkits).

Why blocksize 128 and not the default 64: for 4-bit types and blocksize 64 (the quantize_4bit default) and 32,
the CUDA launcher dispatches the other kernel, `kQuantizeBlockwiseSmall` (one warp, logical-warp
`cub::WarpReduce`). Blocksize 128 is the smallest blocksize that dispatches the main `kQuantizeBlockwise`
for NF4, which is also the kernel that carries the generic block-load/reduce/store structure (and, in
its 8-bit stochastic instantiation, the random numbers). `kQuantizeBlockwiseSmall` and
`kDequantizeBlockwise` (a different op, dequantize_4bit) are in the pinned range but not ported here.

## Shapes

A `[256]` fp32 (the op flattens A; n = 256), ret0 (packed uint8 `out`) `[128, 1]`, ret1 (`absmax`) `[2]`.
n = 256 = two quantization blocks of 128 -> grid 2 (more than one block, as upstream would use several),
block 64 = THREADS = BLOCK_SIZE / NUM_PER_TH: two full warps, so `THREADS >= BNB_WARP_SIZE` and the
WARP_TRANSPOSE load/store algorithms are selected as for every realistic size; every thread holds two
values and produces one packed byte. n is a multiple of 128, so `valid_items = 128` in both blocks
(the tail path `min(128, n - i)` is still in the code). The grid-stride loop runs once per block
(`n_full = gridDim.x * 128 = 256`), as it does upstream (grid = num_blocks).
Launch `grid 2 block 64`, no dynamic shared memory.

## Changes made while flattening (check against upstream)

1. Template parameters substituted by their values: `T` -> `float`, `BLOCK_SIZE` -> `128`,
   `NUM_PER_TH` -> `2`, `DATA_TYPE` -> `2` (NF4) in the surviving expressions (e.g.
   `qvals[(DATA_TYPE > 0) ? NUM_PER_TH / 2 : NUM_PER_TH]` -> `qvals[(2 > 0) ? 2 / 2 : 2]`,
   `#pragma unroll NUM_PER_TH` -> `#pragma unroll 2`, `(T)0.0f` -> `(float)0.0f`, `(float)vals[j]` kept);
   `template <...>` header dropped. The commented-out `//__launch_bounds__(TH, 4)` line kept.
2. `bnb_cub::` -> `cub::` (compat_device.cuh CUDA branch); `BNB_WARP_SIZE` -> `32` (common.cuh, CUDA);
   `BNB_MAX_OP` -> `cuda::maximum<> {}` (compat_device.cuh, CCCL >= 2.8.2 branch).
3. Dead branches for this instantiation removed (rules 1/5):
   - `if (DATA_TYPE == General8bit) for (...) smem_code[i] = code[i];` (General8bit only);
   - `if (STOCHASTIC) { local_rand_idx = ...; LoadFloat(loadf).Load(&rand[...], ...); }` (STOCHASTIC = 0);
   - `switch (DATA_TYPE)` resolved to its `case NF4:` body (the `General8bit` and `FP4` cases and the
     `switch`/`break` wrapper dropped; the NF4 body, with its `#pragma unroll`, verbatim).
   Declarations that are executed in this instantiation but only used by the dead branches are kept
   verbatim: `float rand_vals[2]`, `int local_rand_idx = 0`, the `LoadFloat` typedef and its
   `__shared__ loadf`, `__shared__ float smem_code[256]`.
4. Parameters: `code` and `rand` (pointers that are `nullptr` on this path and used only in the dead
   branches of 3) and `rand_offset` (0, used only in the dead STOCHASTIC branch) removed. This is the one
   change outside the letter of rule 3 (they are not scalars given a value; they simply have no use left).
   `n` (scalar) removed and declared `const int64_t n = 256;` at the top of the body.
5. Kernel renamed `kQuantizeBlockwise` -> `quantize_4bit_nf4` (spec function); parameters renamed to spec
   buffers: `A` kept (input), `absmax` -> `ret1`, `out` -> `ret0` (the op returns `(out, absmax)`).
   Upstream order kept after dropping `code`: `(float* __restrict__ const A, float* ret1, unsigned char* ret0)`.
   Note: CUB's `Reduce(..., num_valid)` counts threads; upstream passes `valid_items` (128 here) for 64
   threads, so every thread's partial counts (kept as is).
6. `dQuantizeNF4` (lines 111-155) copied verbatim, comments included; no other helper is used.
7. Includes: upstream's (`common.cuh`, `compat_device.cuh`, `kernels.cuh` and their CUB/CUDA headers)
   dropped; `<cstdint>` (int64_t) and `<float.h>` (FLT_MAX, which upstream gets from kernels.cuh) added.
8. Minimal declarations added for the external libraries (no bodies, not upstream code): `cuda::maximum<void>`,
   `cub::BlockLoadAlgorithm`, `cub::BlockStoreAlgorithm`, `cub::BlockLoad<T, D, I, ALG>` (TempStorage,
   constructor, `Load(it, items, valid_items, oob_default)`), `cub::BlockStore<T, D, I, ALG>` (TempStorage,
   constructor, `Store(it, items, valid_items)`), `cub::BlockReduce<T, D>` (TempStorage, constructor,
   `Reduce(T, Op, int)`). The CUB calls stay calls.
9. Host code, `BNB_CHECK_RETURN`, the other kernels and helpers not used by this instantiation not copied.

Nothing in the arithmetic, loops, bounds, indexing, barriers, memory spaces, data types or the CUB calls
was changed.

## Spec (spec.py)

Written from the definition (QLoRA NF4; `quantize_4bit` + `get_4bit_type("nf4")`): per block of 128,
`absmax = max |A|`; `x = A / absmax`; the code is the index of the nearest NF4 level, i.e. the number of
midpoints `(nf4[k] + nf4[k+1]) / 2` that x exceeds (written as a sum of 15 `step(x - m_k)`); two codes per
byte, even element in the high nibble: `ret0[j] = 16 * code[2j] + code[2j+1]`.

Threshold constants. The kernel's thresholds are `f`-suffixed literals, i.e. float32 constants. The
midpoints computed in Python float64 from the NF4 table equal the *decimal text* of those literals
(checked for all 15), but as float64 numbers they are not the float32 values (e.g. -0.8480964004993439
vs fp32 -0.8480963706970215). spec.py therefore rounds each midpoint to float32 explicitly
(`_fp32(m) = struct.unpack('f', struct.pack('f', m))[0]`), which is also the faithful definition:
`get_4bit_type("nf4")` builds a float32 tensor. (Post-review change, see below.)

Numerical check (pre-review): the traced spec, evaluated by Lemma's interpreter on 20 random inputs (normal, scales
1..20), agrees exactly (0 mismatches over 20 x 128 bytes and 20 x 2 absmax values) with a NumPy
transcription of the kernel's own path (fp32 `1/absmax`, product, `dQuantizeNF4` tree, `hi << 4 | lo`).
This check could not have caught a threshold-constant mismatch: random inputs essentially never land in
the ~1e-8-wide gap between a float64 midpoint and its float32 rounding (and the interpreter rounds
constants to float32 anyway, see below).

### Spec gaps
- No integer / uint8 output type and no bit operations: the packed byte is specified as the real
  `16 * hi + lo` (exactly the value the uint8 holds, since hi, lo in 0..15). A proof needs the claim layer
  to read an `unsigned char` store of `(a << 4) | b` with a, b < 16 as that real.
- The 4-bit code is a count of `step` functions (nearest-level rule, ties to the lower level), since Lemma
  has no argmin / integer-valued select on the spec side.
- No abs / max-reduction on the surface: `|A| = relu(A) + relu(-A)` and a core `Max` reduction (init |A[b*128]|;
  the kernel starts from `-FLT_MAX`, equal over reals because |A| >= 0).
- The kernel multiplies by the fp32 reciprocal `1.0f / absmax`; the spec divides. Equal over reals, but
  a threshold comparison is discontinuous, so on real fp32 hardware the two can differ at a boundary;
  the real-arithmetic claim does not see this (rounding is outside Lemma's model).
- absmax = 0 (all-zero block): upstream computes `1/0 = inf` and `0 * inf = NaN`, and the tree then
  returns code 0 for NaN; the spec divides by zero. Lemma's real semantics leaves this out.

## Review response

1. "spec thresholds are float64 midpoints, not the fp32 values the kernel compares against" - applied
   (spec.py now uses `_fp32(midpoint)`), with one correction to the reviewer's mechanism, checked in the
   code: the previous spec was not unprovable. Lemma maps *every* constant to the real it stores in
   float32 (`core.real_literal`): spec `Const`s are rounded in `core.normalize_def`
   (`Const(real_literal(x.value))`) and in `lower_claim.constant`; kernel literals are read by
   `kernels.py` as `Const(core.real_literal(float32(v)))`, whether they come in as the source text or
   as clang's 9-digit printing (`libclang_tree._nine_digits`). For all 15 thresholds
   `real_literal(float64 midpoint) == real_literal(9-digit text of the fp32 literal) == fp32 literal`
   (checked), so both sides were already the same 15 reals. The traced spec is byte-identical before and
   after the fix (same spec hash `87363cf25ad7`). The fix makes the float32 intent explicit and does not
   rely on that normalisation.
2. "NOTES claims the float64 midpoints are bit-identical to the kernel's literals" - corrected above:
   they equal the literals' decimal text, not their float32 values; the 20-input check could not detect
   such a gap (noted above).
3. Missed blocker (CUB Reduce num_valid) - accepted, added to blocker 5.
4. Missed blocker (spec constants vs fp32 literals for threshold kernels) - recorded as a spec-gap note
   (blocker 11), with the caveat that today's `real_literal` normalisation already rounds every spec
   constant to float32, so the hazard only appears for a spec constant that is *meant* as a real not
   representable in float32, or if that normalisation ever changes.

## Verdict (baseline)

`python benchmarks/production/run.py q03_bnb_blockwise_nf4_fp4 -v --timeout 300`:
**refused, 0.2 s, stage front-end**. Re-run after the review fix: **refused, 0.1 s, stage front-end**,
same first failure (spec hash unchanged, 87363cf25ad7).
First failure: `candidate rejected by the front-end: the only preprocessor directive is an object-like
`#define NAME value`` (the `#include <cstdint>` / `#include <float.h>` lines and upstream's
`#pragma unroll 2`).

Probing a scratch copy (not this file) with those removed, the next refusals are, in order:
`the name '__restrict__' is reserved`; `unknown type name 'int64_t'`; `use of undeclared identifier 'min'`;
`only function definitions may appear at the top level, found TypedefDecl` (and so on for the CUB
namespace / class templates).

## Blockers (whole kernel)

1. Front-end / preprocessor: `#include`, `#pragma unroll 2` (upstream `#pragma unroll NUM_PER_TH`), and
   `FLT_MAX` from `<float.h>` (parser/front-end).
2. Reserved CUDA qualifiers: `float* __restrict__ const A` (front-end screen).
3. 64-bit integer index arithmetic: `int64_t`, `static_cast<int64_t>(...)`, `min(static_cast<int64_t>(128), n - i)`
   (device `min` overload for long long), `int valid_items` narrowed with `static_cast<int>` (front-end).
4. Grid-stride loop with barriers inside: `for (int64_t i = base_idx; i < n_full; i += gridDim.x * 128)`
   with `__syncthreads()` in its body; start depends on `blockIdx.x`, so it is not a "loop over tiles"
   between constants (lifter). At these shapes it runs once per block.
5. CUB library calls (kept as calls; lifter would need semantics for them):
   - `cub::BlockLoad<float, 64, 2, BLOCK_LOAD_WARP_TRANSPOSE>::Load(&A[i], vals, valid_items, 0.0f)`:
     guarded load with out-of-range default, warp-transpose through `__shared__ TempStorage`, result in
     blocked arrangement (thread t gets A[i + 2t], A[i + 2t + 1]).
   - `cub::BlockReduce<float, 64>::Reduce(local_abs_max, cuda::maximum<>{}, valid_items)`: block max
     over the first `valid_items` *threads*' partials (result valid in thread 0 only) - a warp-shuffle /
     shared-memory block reduction.
     Upstream passes `num_valid = valid_items = 128` (counted in items) to a 64-thread BlockReduce;
     CUB treats `num_valid >= BLOCK_THREADS` as a full-tile reduction, and the lifter's CUB model must
     do the same (a partial-tile model reading 128 as "threads 0..127" would be out of range).
   - `cub::BlockStore<unsigned char, 64, 1, BLOCK_STORE_WARP_TRANSPOSE>::Store(&ret0[i / 2], qvals, (valid_items + 1) / 2)`:
     guarded store of uint8 through shared memory.
   - `typename X::TempStorage` `__shared__` objects, `typedef`s of class templates, `static constexpr auto`
     algorithm selection, namespaces/enums (front-end).
6. Branchy device function on floats: `dQuantizeNF4` is a 4-deep `if/else` tree of float comparisons with a
   `return` of an integer constant at each leaf (binary literals `0b1111`...). The lifter accepts only
   max/min/relu/step ternaries; it would have to read the tree as a sum of steps (or a piecewise-constant
   function) and prove it equal to the spec's step sum (lifter + prover).
7. Bitwise / narrow integers: `unsigned char qvals[1]`, `qvals[j] = dQuantizeNF4(...) << 4;`,
   `qvals[j] |= dQuantizeNF4(...)`, `unsigned char* ret0` output buffer (uint8 output). Needs uint8 stores
   read as reals plus `(a << 4) | b == 16a + b` for a, b < 16 (lifter + claim; spec gap for integer outputs).
8. Reciprocal broadcast through shared memory by one thread: `if (threadIdx.x == 0) { smem_absmax_value[0] = 1.0f / local_abs_max; ret1[i / 128] = local_abs_max; }`
   - an equality branch on the lane (rules cover `index < constant`) and an output written by one thread
   per block inside the grid-stride loop (lifter).
9. Unused but executed declarations kept from upstream: `float rand_vals[2]`, `int local_rand_idx`,
   `__shared__ float smem_code[256]`, `__shared__ LoadFloat::TempStorage loadf` (harmless; the lifter must
   tolerate them).
10. Rounding: fp32 reciprocal-then-multiply before a discontinuous threshold - real-arithmetic proof is sound
    for the real-number claim but says nothing about boundary cases under fp32 (noted, not a proof blocker).
11. Threshold constants (spec/claim layer): the kernel's thresholds are fp32 literals read as clang's 9-digit
    decimal; a discontinuous (piecewise-constant) spec must use exactly the same reals. Lemma currently
    rounds both sides' constants to float32 (`core.real_literal`), so they agree here; a spec threshold
    that is not a float32 value would otherwise be a real-arithmetic mismatch, not a rounding artifact.

Not present in this instantiation (README first-pass list): random numbers (only the
`STOCHASTIC = 1` General8bit/blocksize-4096 instantiation reads `rand`), rounding/saturation to an
integer grid (NF4 is a threshold tree), atomics (the `atomicMax` CAS helper at lines 46-57 of the range is
not used by this kernel). `kQuantizeBlockwiseSmall` (blocksize 64/32 default path) would add
`cub::WarpReduce<float, 32>` over logical warps instead of BlockReduce.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q03_bnb_blockwise_nf4_fp4/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(13): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` and `<float.h>` removed (host headers). Added `typedef long long int64_t;` and
  `#define FLT_MAX 3.40282346638528859811704183484516925e+38F`, the `<float.h>` value (NVRTC defines no `FLT_MAX`;
  `<cuda/std/cfloat>` defines nothing under NVRTC).
- The stubs `namespace cuda { ... struct maximum ... }` and `namespace cub { BlockLoad, BlockStore, BlockReduce,
  the algorithm enums }`, all declarations with no bodies (calls of nothing) and with invented `TempStorage`
  layouts, deleted and replaced by the real `#include <cub/block/block_load.cuh>`, `<cub/block/block_store.cuh>`,
  `<cub/block/block_reduce.cuh>` and `<cuda/functional>` (`cuda::maximum<>`), the headers upstream reaches through
  `csrc/compat_device.cuh`. The kernel's `cub::BlockLoad<float, THREADS, 2, LOAD_ALGO>`, `cub::BlockStore<...>`,
  `cub::BlockReduce<float, THREADS>` and `BlockReduce(reduce).Reduce(local_abs_max, cuda::maximum<> {}, valid_items)`
  now resolve to the real classes.
- Audit check of the functor: upstream picks it by a version test, and the gate's CCCL takes the `cuda::maximum<>` branch:
  bitsandbytes `csrc/compat_device.cuh` @ 003a9ca6 uses `cuda::maximum<> {}` for `CCCL_VERSION >= 2008002` (the gate's
  `cuda/std/__cccl/version.h` says 2008002) and `cub::Max()` below that.
