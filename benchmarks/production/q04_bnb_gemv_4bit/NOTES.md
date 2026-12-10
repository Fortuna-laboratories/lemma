# q04_bnb_gemv_4bit

## Provenance

- Kernel: bitsandbytes `csrc/kernels.cu` @ 003a9ca6fd6f5b350aac40bd456f3a68d5cbd083, pinned range lines
  1444-1559 (`kgemm_4bit_inference_naive<T, THREADS, BITS>`), plus line 1442 (`#define num_values_4bit 32`)
  which the kernel uses. One host operation (`bitsandbytes::gemv_4bit`) launches exactly this one kernel.
- Host launcher: `csrc/ops.cu` lines 521-537 (`gemm_4bit_inference_naive<T, BITS>`):
  `num_blocks = (m + 3) / 4` (the `BNB_HIP` warp-64 branch is not taken on CUDA), then
  `kgemm_4bit_inference_naive<T, 128, BITS><<<num_blocks, 128, 0, stream>>>`, no dynamic shared memory.
  Explicit instantiations `ops.cu` 557-568: `<half, 16>`, `<bnb_bfloat16, 16>`, `<float, 32>`.
  C entry: `csrc/pythonInterface.cpp` 53-57 / 639-644 (`cgemm_4bit_inference_naive_fp32`).
- Python: `bitsandbytes/backends/cuda/ops.py` 510-590 (`_gemv_4bit_impl`): `m = shapeB[0]`, `n = 1`,
  `k = shapeB[1]`, `lda = m`, `ldb = (A.shape[-1] + 1) // 2`, `ldc = m`, blocksize in {32..4096}.
  Reference semantics: `bitsandbytes/backends/default/ops.py` 303-321 (`gemv_4bit` = `dequantize_4bit` then
  `F.linear(A, B_dq)`).
- Helpers / macros: `BNB_WARP_SIZE` 32 and `BNB_BF16_AVAILABLE` from `csrc/common.cuh` (CUDA branch),
  `bnb_cub = cub` from `csrc/compat_device.cuh` line 28 (CUDA branch).
- Raw upstream copies: scratchpad `upstream/q04_bnb_gemv_4bit/` (not in the repo).
- License: MIT.

## Instantiation

`kgemm_4bit_inference_naive<T = float, THREADS = 128, BITS = 32>` (fp32 activations/output; upstream
dispatches it from `A.dtype == torch.float32`). CUDA path: `BNB_HIP = 0`, `BNB_WARP_SIZE = 32`,
`BNB_BF16_AVAILABLE` true (`__CUDA_ARCH__ >= 800`, i.e. sm_80+; for T = float both `#if` branches compute
the same real products, the taken one is `quant_map[..] * local_absmax` and `(float)(local_A[k] * local_B[k])`).
Code table (`datatype`, a runtime input): NF4 values in the traced call (any 16 floats are allowed; the spec
takes it as an input).

## Shapes

`m = 8` (out features), `k = 64` (in features), `blocksize = 64` (bitsandbytes' 4-bit default), `ldb = 32`.
A `[1, 64]`, packed B `[256, 1]` uint8 (bitsandbytes stores packed weights as `[(m*k+1)//2, 1]`),
absmax `[8]`, datatype `[16]`, ret `[1, 8]`. Grid `(8 + 3) / 4 = 2`, block 128 (4 warps, one row each).
Why: k must be a multiple of 32 (int4 loads of B need `offset_B = ldb * row` a multiple of 16 bytes; of A,
8-float alignment) and a multiple of blocksize; `m = 8` gives two blocks. With `k = 64` lane 0 takes the
vectorised B path and lane 1 the byte-wise tail path (`inner_idx_halved + 16 < K/2` false), lane 1 also hits
the scalar A tail (`i = 3`), and lanes 2..31 contribute 0 to the warp reduction. Not exercised: more than one
iteration of the outer `inner_idx` loop (needs k > 1024) and the `row_B >= M` path (needs m not a multiple of 4).

## Changes made while flattening (check against upstream lines 1442-1559)

1. Template instantiated: `template <typename T, int THREADS, int BITS>` dropped; `T` -> `float`,
   `THREADS` -> `128` (in `temp_storage[THREADS / BNB_WARP_SIZE]` and `row_B = (THREADS / BNB_WARP_SIZE) * ...`).
   `T(0.0f)` -> `float(0.0f)`, `T(__ldg(...))` -> `float(__ldg(...))`, `T(local_C)` -> `float(local_C)`,
   `T local_B[...]`, `T local_A[...]`, `__shared__ T quant_map[16]`, `T local_absmax` -> `float`.
2. `#if BNB_BF16_AVAILABLE` (two places) resolved to the true branch (sm_80+), `#else` branches dropped.
3. `if (BITS == 16) { ... } else { ... }` resolved for BITS = 32 (rule 1 / rule 5: the 16-bit branch cannot run
   for this instantiation); the else-block is kept verbatim with its braces.
4. Kernel parameters: `out` renamed to `ret` (spec output). Scalar parameters `M, N, K, lda, ldb, ldc,
   blocksize` removed from the list and declared as `const int` locals at the top of the body with the values
   the shapes give (8, 1, 64, 8, 32, 8, 64). `A`, `B`, `absmax`, `datatype` keep their upstream names (the spec's
   input names were chosen to match). Kernel name `kgemm_4bit_inference_naive` kept.
5. Minimal declarations added (not upstream code; each a blocker): `int4` (CUDA vector type), `__ldg(const float*)`,
   `__clz(int)`, `cub::WarpReduce<T, 32>` with `TempStorage` and `Sum`, `namespace bnb_cub = cub` (verbatim
   from compat_device.cuh), `#define BNB_WARP_SIZE 32` (common.cuh CUDA branch).
6. `// lemma:` shape and launch lines added (grid 2, block 128, no dynamic shared memory).
7. Nothing else: comments, `#pragma unroll`, `0b01110111` literals, the reinterpret_cast loads, CUB call,
   `__ldg`, `__clz` shift and all loop bounds are as upstream.

## Spec (spec.py)

`ret[0, r] = sum_c A[0, c] * code[nibble(r*K + c)] * absmax[(r*K + c) // blocksize]`, nibble of element e =
high nibble of byte `B[e // 2]` for even e, low nibble for odd e (bitsandbytes' packing). Checked numerically
(scratch script) against a Python emulation of the kernel exactly as written (per lane, per warp, byte paths,
0x77 padding) and against `dequantize_4bit` + `A @ W.T` in numpy: max abs difference < 2e-6 on random inputs
(NF4 and random code tables).

Spec gaps:
- No integer bit operations in Lemma: `>> 4` / `& 0x0F` of the packed byte are written as `// 16` and `% 16`
  of an index tensor (equal for bytes in [0, 256)). B is an index tensor (`index[256,1] < 256`) rather than a
  uint8 tensor; the two nibble lookups go through 256-entry tables `t1[b] = datatype[b // 16]`,
  `t0[b] = datatype[b % 16]` so that every data-dependent read is a plain lookup.
- Rounding of the fp32 products / accumulation is not modelled (reals); for T = half/bf16 the dequantized weight
  would additionally be rounded to T before the multiply, which Lemma cannot express.

## Baseline verdict

`python benchmarks/production/run.py q04_bnb_gemv_4bit -v --timeout 300`:
**refused, 0.3 s, stage front-end**:
`candidate rejected by the front-end: the name '__ldg' is reserved`.

## Blockers (whole kernel)

Found by reading the kernel and by probing a scratch copy (outside the repo) with successive pieces stubbed out:
1. `__ldg(&datatype[...])`, `__ldg(&(absmax[absidx]))` - CUDA builtin not in the reader's vocabulary; any `__`
   name outside its list is refused by `screen` (first failure).
2. `__restrict__` in `T* __restrict__ const A` - refused as a reserved name (only stripped in some positions).
3. `__clz(blocksize)` in `absidx = ((2 * offset_B) + inner_idx) >> (31 - __clz(blocksize))` - builtin; the
   reader would need to fold it for the constant blocksize (log2 shift).
4. Top-level declarations (`struct int4`, `namespace cub { class WarpReduce ... }`, `namespace bnb_cub = cub`)
   are refused: "only function definitions may appear at the top level, found CXXRecordDecl int4".
5. `reinterpret_cast<int4(&)[16]>(local_B_4bit)[0] = reinterpret_cast<int4*>(B)[...]` - 16-byte vector load of
   the packed bytes into a thread-local byte array (type punning; only `float4` reads from `const float*` are
   understood). Also the parameter `B` is `unsigned char*` (not const) and the local `unsigned char[16]` array
   is refused ("unsupported type `unsigned char[16]`"; even `int[16]` is refused - only float local arrays).
6. `reinterpret_cast<int4(&)[32]>(local_A)[0/1] = reinterpret_cast<int4*>(A)[...]` - two 16-byte loads of floats
   through int4 into a local float array (with `A` non-const; making it `const float*` is a clang error since the
   cast would drop the qualifier).
7. Bitwise / narrow integer: `local_B_4bit[..] >> 4`, `local_B_4bit[..] & 0x0F`, binary literal `0b01110111`
   padding byte; `&` is not in the reader's integer operators.
8. Data-dependent addresses: `quant_map[<nibble from B>]` - a shared-memory read at an index that comes from
   data (gather through a 16-entry shared table), the core of the dequantization.
9. `typedef bnb_cub::WarpReduce<float> WarpReduce; __shared__ typename WarpReduce::TempStorage temp_storage[4];
   local_C = WarpReduce(temp_storage[warp_idx]).Sum(local_C);` - CUB warp reduction (library call over
   shuffles); the reader needs a model of `WarpReduce::Sum` (sum over the 32 lanes, result valid in lane 0).
10. Loop structure: the per-lane strided outer loop `for (inner_idx = warp_lane * 32; inner_idx < K;
    inner_idx += 1024)` (trip count depends on the lane), the sum over k split lane-chunk x i x k with byte /
    vector paths chosen by bounds conditions, and the absmax scale hoisted per 32-value chunk - the prover
    would need to recombine this into `sum[c:64]` with the per-element scale `absmax[e // 64]` (claim requires
    that a 32-value chunk never straddles a quantization block, true since blocksize >= 32 and k % 32 == 0).
11. Rounding: accumulation in float, products of reals; no rounding gap for T = float, but present for the
    fp16/bf16 instantiations (`local_B` rounded to T).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q04_bnb_gemv_4bit/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(20): error: class "int4" has already been defined`. This supersedes change 5 above (the minimal
declarations). Scaffolding changes, nothing else:

- `struct alignas(16) int4 { int x, y, z, w; };` deleted: `int4` is NVRTC's own vector type (the kernel's
  `reinterpret_cast<int4*>(B)` reads now use it).
- `__device__ float __ldg(const float* ptr);` and `__device__ int __clz(int x);` deleted: both are NVRTC builtins.
- The stub `namespace cub { template <typename T, int LOGICAL_WARP_THREADS = 32> class WarpReduce { ... }; }`,
  whose constructor and `Sum` had no bodies (the warp reduction was a call of nothing), deleted and replaced by
  the real `#include <cub/warp/warp_reduce.cuh>` (upstream gets CUB through `<cub/cub.cuh>` in
  `csrc/compat_device.cuh`; the whole of `<cub/cub.cuh>` needs the host library). `namespace bnb_cub = cub;`
  (csrc/compat_device.cuh line 28) and `#define BNB_WARP_SIZE 32` stay.

The kernel is untouched: `typedef bnb_cub::WarpReduce<float> WarpReduce;`,
`__shared__ typename WarpReduce::TempStorage temp_storage[...]` and `WarpReduce(temp_storage[warp_idx]).Sum(local_C)`
now resolve to CUB's class.
