# q06_vllm_awq_gemm: vLLM AWQ 4-bit GEMM (`gemm_forward_4bit_cuda_m16nXk32`)

## Provenance

All files from vllm-project/vllm @ `8fd55d77fceec38d4d3367dbfca98f33733f88fc` (Apache-2.0):

| upstream file | lines | used for |
|---|---|---|
| `csrc/quantization/awq/gemm_kernels.cu` | 21-349 | the kernel `vllm::awq::gemm_forward_4bit_cuda_m16nXk32<N>` (ported) |
| `csrc/quantization/awq/dequantize.cuh` | 17-99 | `dequantize_s4_to_fp16x2` (inlined verbatim as a `__device__` function) |
| `csrc/quantization/awq/gemm_kernels.cu` | 466-529 | host `awq_gemm`: shape checks, dispatch on OC, grid/block, final `torch::stable::sum` over the split axis |
| `vllm/_custom_ops.py` | 575-586 | `ops.awq_gemm` -> `torch.ops._C.awq_gemm` (CUDA path when `VLLM_USE_TRITON_AWQ` is off) |
| `vllm/model_executor/layers/quantization/auto_awq.py` | 897-909 | the caller: `ops.awq_gemm(reshaped_x, qweight, scales, qzeros, pack_factor)`, i.e. `split_k_iters = pack_factor = 8`, used when the input has < 256 rows (else dequantize + fp16 matmul) |
| `vllm/model_executor/layers/quantization/awq_triton.py` | 54-67 | reference unpacking used to write the spec: `(w >> 4 * [0,4,1,5,2,6,3,7][n % 8]) & 0xF` |

Raw copies are in the session scratchpad (`upstream/q06_vllm_awq_gemm/`), not in the repo.

## What the kernel computes

Inputs: `A` = in_feats [M, IC] fp16; `B` = qweight [IC, OC/8] int32 (8 4-bit weights per word, AWQ
interleaved order); `scaling_factors` [IC/G, OC] fp16; `zeros` = qzeros [IC/G, OC/8] int32 (same packing).
`dequantize_s4_to_fp16x2` turns a word into 8 halves in the order nibble 0, 4, 1, 5, 2, 6, 3, 7 (lop3 with
masks 0x000f000f / 0x00f000f0 on the word and on word >> 8, OR'ed with the fp16 magic 0x6400 = 1024, then
`- 1024` or `* 1/16 - 64`), which is exactly AWQ_REVERSE_ORDER. The kernel then forms
`(q - z) * s` in f16x2 (`sub.f16x2`, `fma.rn.f16x2` with addend 0), stores the dequantized 32 x 128 tile in
shared memory, loads A and B fragments with `ldmatrix` (B transposed) and accumulates with
`mma.sync.m16n8k16` into fp32 registers. Block z = blockIdx.x / (ceil(M/16) * OC/N) handles K tiles
t = _k * split_k_iters + z (32 wide), and writes its partial product (rounded to fp16) to
`ret[z, m, n]` = out_feats[split_k_iters, M, OC]; the host then sums axis 0 (`torch::stable::sum`), which is
not CUDA in this file. So the spec returns the partials:

    ret[s, m, n] = sum_{k : (k // 32) % 8 == s} A[m, k] * (q[k, n] - z[k // G, n]) * scale[k // G, n]

Checked numerically: the traced spec equals an independent numpy reference (unpack with
`(w >> shifts) & 0xF`, dequantize, per-split tile matmul) to 3e-5, and its sum over s equals A @ W.

## Instantiation and shapes

* `N = 128` (awq_gemm launches `<128>` when OC % 128 == 0, the common case; `<64>` only for OC % 128 != 0).
* `__CUDA_ARCH__ >= 800` path: `mma.sync.aligned.m16n8k16`. The `< 750` (`assert(false)`) branch and the
  `== 750` (m16n8k8) branch are dropped.
* `split_k_iters = 8` (what vLLM passes: `pack_factor`).
* `M = 16` (one full M tile: both warps' A-row roles populated; the `ld_A_flag == false` zero-fill
  branch is kept but is not taken at this M), `IC = 512` (16 K tiles: every split block runs its K loop
  twice, and the K loop crosses group boundaries), `OC = 128` (j_factors1 = 1), `G = 128` (the standard AWQ
  group size; satisfies G % 32 == 0 and OC % G == 0), so 4 groups.
* Launch: grid 8 (= ceil(16/16) * 1 * 8), block dim3(32, 2) = 64 threads, no dynamic shared memory.

## Changes made while flattening (check against upstream)

1. `template <int N>` dropped; every token `N` in lines 21-349 replaced by `128` (expressions otherwise
   unchanged, e.g. `128 / 8`, `(128 + 8)`, `128 * 16 + 128`).
2. Removed `// Only support matrix n = 64 or 128` + `assert(N == 64 || N == 128);` (lines 28-29).
3. Resolved `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750 / assert(false); / #else` (lines 30-32)
   and its `#endif` (line 348) to the `#else` branch.
4. Resolved `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 ... #else ... #endif` (lines 221-332)
   to the `#else` branch (two m16n8k16 mma asm blocks); the sm75 m16n8k8 branch (lines 221-289) dropped.
5. Scalar parameters `int G, int split_k_iters, int M, int IC, int OC` removed from the parameter list and
   declared at the top of the body as `const int G = 128; const int split_k_iters = 8; const int M = 16;
   const int IC = 512; const int OC = 128;`.
6. Parameter `C` alpha-renamed to `ret` (its one use, `C +` in `C_ptr`, becomes `ret +`). `A`, `B`,
   `scaling_factors`, `zeros` keep their upstream names (the spec's arguments are named after them).
7. `dequantize_s4_to_fp16x2` (dequantize.cuh 17-99) copied verbatim as a `__device__` function above the
   kernel, with its own `#if __CUDA_ARCH__ < 750 / assert(false) / #else` and `#endif` resolved to the
   `#else` body; the trailing `__builtin_unreachable();` is kept as written.
8. `namespace vllm { namespace awq {` wrappers dropped (both functions are at the top level).
9. Includes: the torch headers (`torch/csrc/stable/tensor.h`, `ops.h`, `torch_utils.h`; host only) and
   `#include "quantization/awq/dequantize.cuh"` (inlined, item 7) removed; `#include <cuda_fp16.h>` kept.
   `uint32_t`, `uint4`, `make_uint4` come from the CUDA toolkit headers nvcc includes implicitly; no
   declaration was added for them.
10. Host code (`awq_dequantize`, `dequantize_weights` kernel, `awq_gemm`) removed; `// lemma:` shape and
    launch lines added.

Nothing else changed: arithmetic, inline PTX, `__launch_bounds__(64)`, `__restrict__`, loops, indexing,
vector (`uint4`) loads/stores, `__syncthreads()` and comments are as upstream.

## Spec gaps

* fp16 rounding: dequantization is done in f16x2 (`fma.rn.f16x2` rounds `(q - z) * s` to fp16), the mma
  rounds nothing beyond fp32 accumulation, and the store is `__float2half`. Lemma's spec is over reals.
* Integer/bit semantics: nibble extraction is written as `(w // 16**p) % 16` on index values with a
  15-way Select to make it a real (no index -> real conversion in the calculus). B and zeros are int32
  upstream (reinterpreted as uint32_t by the kernel); the spec takes them as naturals < 2**32.
* The spec is the kernel's output (the split-K partials `[8, M, OC]`), not the user-visible `awq_gemm`
  result, because the final reduction over splits is a torch op on the host.

## Lemma launch-line limitation

`// lemma: launch` takes a 1-D grid and a 1-D block. Upstream's block is dim3(32, 2); the line says
`block 64`, which is the thread count but not the shape the kernel reads through `threadIdx.x` /
`threadIdx.y` (as with q05's 3-D grid).


## Verdict (baseline, stock prover)

`python benchmarks/production/run.py q06_vllm_awq_gemm -v --timeout 300`:

    refused       0.4s  front-end  q06_vllm_awq_gemm
      candidate rejected by the front-end: no backslashes (line continuations)

The backslashes are the `\n` inside the inline-PTX string literals. A diagnostic probe on a scratch copy
(never in the repo) that deleted all asm statements, `__launch_bounds__`, `__builtin_unreachable` and
`__restrict__` went on to fail at `unknown type name 'uint4'`, and with typedefs added at
`only function definitions may appear at the top level`.

## Blockers (whole kernel)

1. **Inline PTX, string literals** (screen): every `asm volatile("...\n" ...)` / `__asm__ __volatile__`
   string; `asm`, `__asm__`, `__volatile__` are reserved names. Lemma would need a semantic model of the
   PTX instructions used: `lop3.b32` (bitwise), `sub.f16x2`, `fma.rn.f16x2` (packed half2 arithmetic on a
   32-bit register), `cvta.to.shared.u64` + `cvt.u32.u64` (generic->shared address), `ldmatrix.sync.aligned.
   m8n8.x4[.trans].shared.b16` (warp-collective fragment load), `mma.sync.aligned.m16n8k16.row.col.f32.f16.
   f16.f32` (warp-collective tensor-core MMA).
2. **Tensor cores / warp-collective fragments**: `ldmatrix` and `mma.sync` distribute A/B/C fragments
   across the 32 lanes in the PTX-defined layout; the reader models one thread, so it would need the
   fragment layouts and a cross-lane reading of the warp.
3. **Bitwise ops / narrow ints / type punning in the dequantizer**: `i4s >> 8`, `lop3` masks
   (0x000f000f, 0x00f000f0) OR'ed with the fp16 magic 0x64006400, then reinterpreting the 32-bit word as
   two halves and subtracting 1024 (or *1/16 - 64). Needs bit-level semantics of fp16 encodings (the
   "magic number" int->float trick) — the spec side cannot express this either (spec gap: nibble via
   `//` and `%`).
4. **Reinterpreting memory through vector types**: `*(uint4*)(A_shared_ptr) = *(uint4*)(A_ptr + ...)`
   (8 halves moved as 4 uint32), `*(uint32_t*)(zeros_ptr + ...)`, `*(uint4*)(scaling_factors_ptr + ...)`
   read as four half2 words, `*(uint4*)(B_shared_ptr + ...) = B_loaded_fp16`, `make_uint4(0,0,0,0)`,
   `reinterpret_cast<uint32_t*>(&result)`, `reinterpret_cast<uint32_t const&>(source)`,
   `((unsigned*)(A_shared_warp + 0))[i]`, `((float*)(C_warp + ...))[i]`. The reader allows only float4 reads
   of `const float*`; it would need typed views of half arrays as 32/128-bit words.
5. **Types the reader refuses**: `uint32_t`, `uint4`, `half` locals and local `half` arrays
   (`A_shared_warp[8]`, `B_shared_warp[32]`), `bool ld_A_flag`, `static constexpr` locals, pointer locals
   (`half* A_ptr`, `int* B_ptr`, `B_ptr_local`, ...), a reference parameter (`uint32_t const&`),
   `static_cast<long long>`, the double literal `0.0`.
6. **2-D thread block**: `threadIdx.y` (warp id) with block dim3(32, 2); the launch grammar has a 1-D
   block (and grid).
7. **Compiler hints**: `__launch_bounds__(64)` between `void` and the name (the reader's kernel-head
   pattern does not allow it, so `__restrict__` on `half*` / `int*` params is not blanked either and is
   refused as a reserved name); `__builtin_unreachable()`.
8. **Data layout the prover would have to follow even after reading**: the K loop strides by
   `split_k_iters` (`k_0_0 = _k_0_0 * split_k_iters + blockIdx_z`), with block index decomposed into
   blockIdx_y / blockIdx_z; shared tiles with padding (`32 + 8`, `128 + 8`); split-K partials as an
   output axis; group index `k_0_0 * 32 / G`; the `ld_A_flag` guarded zero-fill and the `row_offset < M`
   guarded store.
9. **Rounding** (claim/semantics): fp16 dequantization (`fma.rn.f16x2`) and `__float2half` on store;
   Lemma proves over reals, so this is outside the model rather than a proof obligation.

## NVRTC

`nvrtc_check.py` rejected the file as written; it is now accepted (c++14, sm_90). Scaffolding only; no
statement of the upstream kernel or of the upstream `dequantize.cuh` helpers was edited.

- Before: `kernel.cu: error: identifier "uint32_t" is undefined` (the port relied on a host header for the
  fixed-width integer). Fix: `typedef unsigned int uint32_t;` ahead of `#include <cuda_fp16.h>`.
- Next error: `identifier "__asm__" is undefined` / `expected a ";"` at the kernel's
  `__asm__ __volatile__(` statements (the TVM-generated main loop, upstream text, not edited). NVRTC
  spells these keywords `asm` and `volatile`. Fix: `#define __asm__ asm` and `#define __volatile__ volatile`
  before the include; the statements stay byte-identical to upstream. Flag for review: this is a keyword
  alias, not a statement change, but it is the one scaffolding line here that is not a typedef or a header.
