# q05_vllm_gptq_gemm

vLLM GPTQ 4-bit GEMM, exllama path: `out = a @ dequant(b_q_weight, b_gptq_qzeros, b_gptq_scales)`.

## Provenance (vllm-project/vllm @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, Apache-2.0)

- `csrc/quantization/gptq/q_gemm.cu`
  - L23-L32 macros (`BLOCK_KN_SIZE`, ...; only `BLOCK_KN_SIZE` is used by the kernel)
  - L55-L62 `dot22_8_f(half2 (&)[4], const half*)` (2-argument overload) -> copied verbatim
  - L126-L253 `gemm_half_q_half_gptq_4bit_kernel<first_block, m_count>` -> the kernel
  - L601-L635 `pick_gemm_half_q_half_gptq_kernel` (dispatch: `<true, m_count>` for bit 4)
  - L637-L657 `gemm_half_q_half_cuda_part` (host launcher: grid, block)
  - L1328-L1379 `gemm_half_q_half_cuda` (exllama path when `size_m <= MAX_Q_GEMM_ROWS = 50`; chunking by
    `BLOCK_M_SIZE_MAX = 8`)
  - L1455-L1486 `gptq_gemm` (torch op: `c = new_zeros(m, n)`, groups = `b_gptq_qzeros.size(0)`)
  - L1381-L1392 / L1433-L1450 / L1488-L1494 `shuffle_4bit_kernel` / `shuffle_exllama_weight` / `gptq_shuffle` (the layout the kernel expects)
- `csrc/quantization/gptq/qdq_4.cuh`: `dequant_4bit_8_prep_zero`, `dequant_4bit_8_gptq` (copied verbatim),
  `shuffle_4bit_8` (layout reference only).
- `csrc/quantization/gptq/qdq_util.cuh`: unions `half2_uint32`, `half_uint16` (copied verbatim).
- `csrc/quantization/gptq/matrix_view.cuh`: classes `MatrixView_half`, `MatrixView_half_rw`,
  `MatrixView_q4_row` (copied verbatim, whole classes, including the methods this kernel does not call).
- `csrc/quantization/gptq/compat.cuh`: half/half2 `atomicAdd` fallbacks, compiled only for
  `__CUDA_ARCH__ < 700` (half) / `< 600` (half2); not used for the chosen arch (native `atomicAdd(half2*, half2)`).
- Raw upstream copies: scratchpad `upstream/q05_vllm_gptq_gemm/` (not in the repo).

## Instantiation and why

`gemm_half_q_half_gptq_4bit_kernel<first_block = true, m_count = 2>`; `use_v2_format = false` (GPTQ v1
checkpoints, the common format: `zero_offset = 1`); CUDA path with `__CUDA_ARCH__ >= 700`.

- 4-bit is the dominant GPTQ configuration; the 4-bit kernel is the pinned range.
- fp16 is the kernel's only type (half activations, scales and output; there is no fp32 variant).
- `use_exllama = true` is how vLLM's GPTQ linear method calls `gptq_gemm` for non-act-order checkpoints
  (after `gptq_shuffle`), and `size_m = 2 <= 50` selects this kernel instead of reconstruct + cuBLAS.
- `size_m = 2 < BLOCK_M_SIZE_MAX = 8`: `max_chunks = 0`, one launch with `m_count = last_chunk_size = 2`
  and `a`, `c` not offset. `pick_gemm_half_q_half_gptq_kernel(true, 2, 4)` returns `<true, 2>`.
  `first_block` is unused in the body.

## Shapes

M = 2, K = 256, N = 512, groups = 4 (group size 64).
- a [2, 256] fp16, b_q_weight [K/8 = 32, 512] uint32, b_gptq_qzeros [4, N/8 = 64] uint32,
  b_gptq_scales [4, 512] fp16, ret = c [2, 512] fp16.
- Launch as `gemm_half_q_half_cuda_part` computes: grid (DIVIDE(512, 512) = 1, DIVIDE(2, 2) = 1,
  DIVIDE(256, 128) = 2), block 128, no dynamic shared memory.
- Why: N = 512 fills one x-block exactly (128 threads x 4 columns, every thread active; the
  `if (n >= size_n) return;` path is in the code but not taken); K = 256 gives two k-blocks (blockIdx.z),
  so the output is accumulated by two blocks through `atomicAdd` as upstream does for any K > 128;
  group size 64 (a real GPTQ group size, multiple of the 32-row step) makes every k-block start in one
  group and switch to the next at `k == nextgroup` once; M = 2 gives the `m` loops two iterations.
  Preconditions met: K % 128 == 0, K % groups == 0, group size % 32 == 0, N % 8 == 0 (qzeros packing),
  N % 4 == 0 (int4/half2 accesses).
- The `// lemma: launch` grammar has a 1-D grid; the line says `grid 1` (x extent) and the z extent 2
  is stated in a comment only (blocker 1).

## Changes made while flattening (check against upstream)

1. Template instantiated: `template <bool first_block, int m_count>` dropped; `m_count` -> `2` in
   `auto offset_m = blockIdx.y * 2;`, `__shared__ half block_a[2][BLOCK_KN_SIZE];`,
   `for (int m = 0; m < 2; ++m)` (preload), `float block_c[2][4] = {};`, `for (int m = 0; m < 2; m++)`
   (inner and store loops). `first_block` had no use.
2. Kernel parameters: `size_m, size_n, size_k, groups, use_v2_format` removed and declared at the top of
   the body as `const int size_m = 2; const int size_n = 512; const int size_k = 256; const int groups = 4;
   const bool use_v2_format = false;` (rule 3). `c` renamed `ret` (spec output); `a`, `b_q_weight`,
   `b_gptq_qzeros`, `b_gptq_scales` kept (spec inputs have these names). Kernel name kept.
3. Helpers copied verbatim above the kernel (rule 2): `half2_uint32`, `half_uint16`, `MatrixView_half`,
   `MatrixView_half_rw`, `MatrixView_q4_row`, `dequant_4bit_8_prep_zero`, `dequant_4bit_8_gptq`,
   `dot22_8_f` (2-arg). `#define BLOCK_KN_SIZE 128` kept as a macro (the other q_gemm.cu macros are unused
   by this kernel and not copied).
4. `namespace vllm { namespace gptq { ... } }` wrapper dropped (the kernel and helpers are at top level).
5. Includes: upstream's `torch_utils.h`, torch stable ops, `cuda_runtime.h`, `<cstdio>`, `compat.cuh`,
   `matrix_view.cuh`, `qdq_*.cuh` dropped (their used contents are inlined); `<cstdint>` (uint32_t,
   uint16_t) and `<cuda_fp16.h>` kept. compat.cuh contributes nothing at `__CUDA_ARCH__ >= 700`.
6. Host code, the other bit widths' kernels, reconstruct/alt/shuffle kernels and the ROCm block not copied.

Nothing in the arithmetic, loops (incl. the `while (k < end_k)`), `#pragma unroll`s, bounds, indexing,
barrier, early return, memory spaces, `int4` vector load, `half2` math, `fma`, `atomicAdd` or types was changed.

## Spec (spec.py)

Written from the definition of GPTQ (v1 format) on the exllama-shuffled layout, not from the kernel:
`W[k, n] = (q[k, n] - (z[g, n] + 1)) * scale[g, n]`, `g = k // 64`, `ret = a @ W`, with
- `q[k, n]` = nibble `p(k % 8)` of `b_q_weight[k // 8, n]`, `p(j) = j/2` for even j and `4 + j//2` for odd j
  (the permutation `shuffle_4bit_8` applies: "77775555 33331111 66664444 22220000");
- `z[g, n]` = nibble `n % 8` of `b_gptq_qzeros[g, n // 8]`.
The packed uint32 buffers are spec **index** inputs (natural numbers); a nibble is `(w // 16**p) % 16` on
indices and becomes a real through `sum_v v * select(nibble == v)` (core `Select`). This is exact.

Numerical check (scratchpad `check/check.py`): the spec evaluated by Lemma's interpreter vs a NumPy
transcription of the kernel's own path (bit-level `0x64006400` half2 construction, `0xe400 | zero` half
bit pattern, fp16 `__hfma2` dot products, fp32 `fma` with scales, fp16 rounding and fp16 atomic adds over
two k-blocks) on 3 random inputs (random 32-bit words, a in [-1,1), scales in [0, 0.02)): max relative
error 5.6e-4 (fp16 rounding only; a wrong nibble order or zero offset gives O(1) errors).

### Spec gaps
- No integer / bit semantics on the spec side: the uint32 packing is decoded with index `//`, `%` and a
  15-term `select` sum per nibble (Lemma has no index -> real conversion). Inputs are declared as index
  tensors; no bound is attached (the compiler infers none for them), whereas the values are < 2**32 and the
  GPU launcher packs index buffers as int32 (would overflow for words >= 2**31).
- fp16 rounding (half dequant, half2 `__hfma2` accumulation, `__float2half_rn` before the atomic add,
  fp16 atomic accumulation across k-blocks) is outside Lemma's real model; the spec is the exact real result.
- The output's initial zero fill (host `new_zeros`) is not part of the kernel; the spec's `ret` is the
  sum, the kernel adds into memory it assumes zero.

## Verdict (baseline)

`python benchmarks/production/run.py q05_vllm_gptq_gemm -v --timeout 300`:
**refused, 0.6 s, stage front-end**.
First failure: `candidate rejected by the front-end: the only preprocessor directive is an object-like
`#define NAME value`` (`#include <cstdint>` and the `#pragma unroll` lines).

Probing a scratch copy (never this file) past each refusal in turn: `the name '__low2half' is reserved`
(every half2 intrinsic); `the name '__restrict__' is reserved`; `unknown type name 'half2'` (no half2 in
Lemma's fp16 prelude; also `uint32_t`/`uint16_t`); `call to constructor of 'half_uint16' is ambiguous`
(Lemma's `half` prelude type converts from integers differently from CUDA's `__half`); `use of undeclared
identifier 'min'` (also `fma`, `int4`, `atomicAdd(half2*, half2)`); then `only function definitions may
appear at the top level, found FunctionDecl min` (and the unions/classes after it). Stopped there: going
further would need the classes and unions removed, i.e. a rewrite.

## Blockers (whole kernel)

1. 3-D grid: the kernel reads `blockIdx.x` (n tile), `blockIdx.y` (m chunk) and `blockIdx.z` (k slice);
   the launch grammar is 1-D (`grid 1` here, z extent 2 not expressible). [front-end / lifter]
2. Atomics: `atomicAdd(out, result01)` on `half2*` into the output, accumulating the k-slices of two blocks
   into a zero-initialised buffer (split-K by atomics): the lifter needs atomic-add-as-sum semantics over
   blocks and the host zero fill as the output's initial value. [lifter / claim]
3. Bitwise / narrow-int dequantisation: `(qa & 0x000f000f) | 0x64006400` reinterpreted as `half2` through
   `union half2_uint32` (the 1024 + q exponent trick), `half_uint16 z1(0xe400 | zero)` (half bit pattern
   -1024 - zero), `qa >>= 8`, `MatrixView_q4_row::item4` (`>> shift`, `& 0x0f`, `column & 0x07`), uint32
   index buffers holding packed nibbles. Lemma would need bit-level semantics of uint32 and of fp16 bit
   patterns (type punning through unions) and a link to the spec's index-arithmetic nibble decode. [lifter]
4. Rounding: fp16 arithmetic (`__hfma2`, `__hadd2`, `__hsub`, `__int2half_rn`, `__float2half_rn`); the
   dequant trick is exact only because the fp16 values involved are small integers (an exactness argument
   on fp16, not a real identity: `(1024 + q) - (1024 + z)` and `(16q + 1024)/16 - 64 - z`). [claim/semantics]
5. half2 vector type and intrinsics: `half2`, `__low2half`, `__high2half`, `__half2half2`, `__halves2half2`,
   `__hfma2`, `__hadd2`, `half2 result = {}`, pointer casts `(const half2*)a_ptr`, `(half2*)item_ptr(...)`,
   `*a2_ptr++`. [front-end / lifter]
6. `int4` 128-bit load of four uint32: `const int4* b_ptr4 = (int4*)b_ptr; int4 load_int4 = *b_ptr4;`
   and its `.x/.y/.z/.w` (only `float4` from `const float*` is understood). [lifter]
7. Unions and classes with constructors/methods at top level (`half2_uint32`, `half_uint16`,
   `MatrixView_*`), arrays passed by reference (`half2 (&dq)[4]`, `int (&items)[4]`, `float (&items)[4]`),
   2-D local arrays (`half2 z1z16[4][2]`, `half2 dq[4][4]`, `float block_c[2][4] = {}`). [front-end]
8. Data-dependent control: `while (k < end_k)` with `if (k == nextgroup) { group++; nextgroup += groupsize; ... }`
   (a group counter carried through the loop; the zeros/scales reloaded mid-loop), `min(offset_k + 128, size_k)`,
   `auto` locals from `blockIdx`. [lifter]
9. Pointer walking: `b_ptr += size_n; a_ptr += 8;` on a pointer into `__shared__` memory and a global
   pointer, `a_ptr + m * a_stride`, `&block_a[0][0]`, `block_a[m]` as `half*`. [lifter]
10. Early `return` (`if (n >= size_n) return;`) after the shared-memory preload and before
    `__syncthreads()` (not at the top of the kernel). [lifter]
11. Preprocessor / qualifiers: `#include <cstdint>`, `#pragma unroll`, `__restrict__`, `__forceinline__`,
    `uint32_t`/`uint16_t`, `const bool`. [front-end]
12. Spec side: packed uint32 inputs as index tensors with no bound and values beyond int32 (see spec gaps);
    the proof would have to equate a bit-level dequant with the spec's `//`/`%`/`select` decode. [spec / claim]

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q05_vllm_gptq_gemm/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(27): catastrophic error: cannot open source file "cstdint"` (the port's own `#include`, not an upstream
line of this file).

Scaffolding change, nothing else: `#include <cstdint>` removed and replaced by `typedef unsigned short uint16_t;` and
`typedef unsigned int uint32_t;` (the only two fixed-width types the file names, in the `half2_uint32` and
`half_uint16` unions and the dequantization code), with a comment saying so. `#include <cuda_fp16.h>` stays (the real
header). No statement of a function body was touched.
