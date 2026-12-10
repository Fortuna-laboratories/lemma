# q07_marlin_int4_gemm

Marlin FP16 x INT4 GEMM (IST-DASLab/marlin): `ret = A @ W`, where `W[k, n] = (q[k, n] - 8) * scale[k // 128, n]`.
`q` is a symmetric 4-bit weight stored in Marlin's packed, permuted layout. `scale` is the per-group fp16 scale,
also permuted.

## Provenance (IST-DASLab/marlin @ 1f25790bdd49fba53106164a24666dade68d7c90, Apache-2.0)

- `marlin/marlin_cuda_kernel.cu`
  - L28-L186: helpers, copied verbatim into kernel.cu (byte-identical, checked with diff). They are `ceildiv`,
    `Vec<T, n>`, `I4`, `FragA/B/C/S`, `cp_async4_pred`, `cp_async4_stream`, `cp_async_fence`, `cp_async_wait<n>`,
    `mma`, `ldsm4`, `lop3<lut>`, `dequant`, `scale`, `barrier_acquire` and `barrier_release`.
  - L189-L700: `template <...> __global__ void Marlin(...)`, the kernel itself.
  - L705-L707: host constants (`THREADS = 256`, `STAGES = 4`, `SHARED_MEM = 96 * 1024`).
  - L709-L726: the `CALL_IF` macro, which launches with `<<<blocks, THREADS, SHARED_MEM, stream>>>`.
  - L731-L819: the host launcher `marlin_cuda`. It picks the tile shape, `blocks = sms`, and the dispatch table.
- `marlin/marlin_cuda.cpp`: `mul()` (`groupsize = prob_k / s.size(0)`, workspace size check).
- `marlin/__init__.py`: `mul`, `_get_perms` and `Layer.pack`. These define the B and s layouts, so they are the
  spec's reference.
- `test.py`: `test_groups` uses (m=16, n=256, k=512, thread 128x128, groupsize 128), with
  `C_ref = A @ B_ref`.
- Raw upstream copies are in the scratchpad `upstream/q07_marlin_int4_gemm/`, not in the repo.

## Instantiation and why

`Marlin<threads=256, thread_m_blocks=1, thread_n_blocks=8, thread_k_blocks=8, stages=4, group_blocks=8>` is
`CALL_IF(1, 8, 8, 8)`.
- `prob_m = 16 <= 16`, so `marlin_cuda` picks `thread_k = thread_n = 128`, which gives `thread_k_blocks = thread_n_blocks = 8`.
  `tot_m_blocks = 1`, so the host m-loop runs once with `thread_m_blocks = 1` and `par = 1`. This is the
  small-batch (decode) configuration that Marlin is built for.
- `groupsize = 128` gives `group_blocks = 8`. This is the grouped path, the more general one: it fetches scales
  per tile and scales the dequantized weights before the MMA. Upstream `Layer` supports only -1 or 128.
- fp16 is the only type the kernel supports (half A/C/s, int4 nibbles in int32). sm80+ PTX (cp.async, mma.sync,
  ldmatrix).

## Shapes

M = 16, K = 256, N = 256, groupsize 128 (2 groups). `sms = 4` is passed explicitly (`marlin.mul(..., sms=4)`;
`mul` exposes it).
- A [16, 256] fp16. B [K/16 = 16, N*16/8 = 512] int32. s [2, 256] fp16. ret = C [16, 256] fp16.
  locks = workspace [n/128 * max_par = 2 * 16 = 32] int32, zero on entry (upstream requires that).
- Launch: grid `blocks = sms = 4`, block `THREADS = 256`, dynamic shared memory `SHARED_MEM = 98304` bytes. The
  launch line has no field for the shared memory, so it is stated in a comment.
- Why these shapes:
  - N = 256 is the smallest N that upstream `Layer` accepts (`outfeatures % 256`). It gives 2 n-tiles of 128.
  - K = 256 gives 2 k-tiles of 128, which is 2 scale groups.
  - With 4 blocks, `iters = ceildiv(2*2, 4) = 1`, already a multiple of `group_blocks / thread_k_blocks = 1`.
    Each column slice is therefore shared by 2 blocks (`slice_count = 2`), which exercises the lock-ordered
    `global_reduce` through C and the workspace locks, `barrier_acquire` and `barrier_release`.
  - Both scale groups are fetched (`s_gl_rd` starts at group `slice_row`).
  - M = 16 fills the m16 MMA tile, so every A-row predicate is true. All 8 warps run: 4 k-slices of the tile
    are reduced by `thread_block_reduce` (`red_off = 2`), and warps 0-1 write results.
  - Preconditions hold: `prob_n % 128 == 0`, `prob_k % 128 == 0`, `prob_k % group_blocks == 0`, and the workspace
    is large enough.
- The pipeline has `stages = 4` but `slice_iters = 1`, so the predicate `i < slice_iters` turns off 2 of the 3
  prologue fetches (upstream's `test_very_few_stages` covers this case).

## Changes made while flattening (check against upstream)

1. [rule 1] The `template <...>` header of `Marlin` was dropped. Each template parameter was replaced by its
   value in place, in code only (comments keep the names): `threads` -> `256`, `thread_m_blocks` -> `1`,
   `thread_n_blocks` -> `8`, `thread_k_blocks` -> `8`, `stages` -> `4`, `group_blocks` -> `8`. The expressions
   are otherwise unchanged, for example `(group_blocks / thread_k_blocks)` -> `(8 / 8)` and
   `cp_async_wait<stages - 2>()` -> `cp_async_wait<4 - 2>()`.
   The plain (non-constexpr) `if (group_blocks != -1)` / `if (group_blocks == -1 ...)` tests were kept, now
   reading `if (8 != -1)` and `if (8 == -1 ...)`. Nothing else was resolved or dropped.
2. [rule 3] Parameter `C` was renamed `ret`, in the parameter list and at its 5 uses (upstream L241 and L274
   `C += ...`, L536 `&C[...]`, L564 `C[...] = c`, L613 `C[c_gl_wr] = sh[c_sh_rd]`). `A`, `B`, `s` and `locks` keep
   their names; `locks` is private memory, with `// lemma: shape locks 32`.
3. [rule 3] `int prob_m, int prob_n, int prob_k` were removed from the parameter list and declared at the top
   of the body as `int prob_m = 16; const int prob_n = 256; const int prob_k = 256;`.
   **`prob_m` is not `const`**, because the kernel assigns it (`prob_m = 16 * thread_m_blocks;` in the
   `parallel` branch). With a `const` declaration, that branch, which is not taken at m = 16, would not compile.
4. [rule 2] Helpers L28-L186 were copied verbatim above the kernel. Following the fa2-fwd precedent, the helper
   templates `Vec<T, n>`, `cp_async_wait<n>` and `lop3<lut>` were kept as templates with their call sites
   unchanged. Every call into them uses one instantiation per template argument already written at the call
   site.
5. [rule 5] Includes: `<iostream>` was dropped (host only). `<cuda.h>`, `<cuda_fp16.h>` and `<cuda_runtime.h>`
   were kept as upstream has them. The include guard `#ifndef MARLIN_CUDA_KERNEL_CUH` / `#define` / `#endif` was
   dropped (always taken). The upstream Apache-2.0 copyright/licence header (L1-L15) is kept verbatim at the top of
   kernel.cu (Apache-2.0 §4(c)), followed by the added provenance comment. Host code was not copied:
   L703-L819, the `THREADS`/`STAGES`/`SHARED_MEM` constants, `CALL_IF`, `ERR_*` and `marlin_cuda`.
6. [rule 4] `// lemma:` shape and launch lines and the provenance comments were added.

Nothing else changed. That includes the arithmetic, the lambdas, `while (slice_iters)` with the inner
`for (pipe ...;)` and its `break`, the `#pragma unroll`s, the XOR swizzle, the inline PTX (including the `\n`
in asm strings), `extern __shared__`, the `int4` / `half2` reinterpretations, the spin-wait and the reductions.

## Spec (spec.py)

The spec is written from the definition: `Layer.pack` (marlin/__init__.py) and the test's `C_ref = A @ B_ref`,
with `B_ref = (q - 8) * s`. Inverting `pack` (16x16 tiling, then `_perm` with its interleave, then 8 nibbles per
int32 with entry e at bits 4e..4e+3, and `_scale_perm` for the scales) gives:
- `q[k, n]` = nibble `(k%2)*4 + ((n%16)//8)*2 + (k%16)//8` of `B[k//16, (n//64)*128 + ((n%8)*4 + (k%8)//2)*4 + (n//16)%4]`
- `scale[g, n]` = `s[g, (n//64)*64 + (n%8)*8 + (n%64)//8]`
- `ret = A @ ((q - 8) * scale[k // 128])`
B is an index input (naturals < 2**32). A nibble is `(w // 16**e) % 16` and becomes a real through
`sum_v v * select(nib == v)`.

Numerical check (scratchpad `work/check/check.py`): a NumPy transcription of upstream `Layer.pack` / `_get_perms`
packs random q in 0..15 and random scales. Lemma's CPU evaluation of the spec on (A, packed B, packed s) is then
compared with `A @ ((q - 8) * repeat(scales))`. Over 3 trials the max abs error is 2e-6, against outputs of
magnitude about 2.5 (fp32 only). A wrong permutation would give O(1) errors. The kernel itself cannot be run here
(no GPU). The candidate was never lifted, so spec and kernel could not be compared numerically through Lemma.

### Spec gaps
- No integer/bit semantics on the spec side: the packed int32 words are decoded with index `//`, `%` and a
  15-term select per nibble. Upstream B is **signed** int32 (`torch.int`): words with a top nibble >= 8 are
  negative. The spec takes the same bit patterns as naturals < 2**32, and Lemma's launcher would pack index
  buffers as int32. No bound is attached to the index input.
- fp16 rounding is outside the real model: `__hmul2` scale multiply, fp16 MMA inputs, fp16 partial sums written
  to C between blocks in `global_reduce`, and the final `__float2half`. The spec is the exact real result.
  Upstream's own test tolerance is a mean relative error < 1e-3.
- The `- 8` zero point is spec arithmetic. In the kernel it is folded into fp16 magic constants (`SUB =
  0x64086408`, `ADD = 0xd480d480`).

## Verdict (baseline, re-run after review fixes)

`python benchmarks/production/run.py q07_marlin_int4_gemm -v --timeout 300`:
**refused, 0.3-0.4 s, stage front-end** (unchanged after restoring the licence header).
The restored header adds more quotes inside a comment (`"License"`, `"AS IS"`), which the front-end would
also reject as string literals (see item 1 below).
First failure: `candidate rejected by the front-end: no backslashes (line continuations)`. The cause is the
`\n` inside the inline-PTX string literals.

Probing a scratch copy past each refusal (never this file):
1. `no string literals` (asm strings; the quotes inside the comments at upstream L207-L208 count too).
2. `the only preprocessor directive is an object-like #define NAME value` (`#include`, `#pragma unroll`).
3. `the name '__cvta_generic_to_shared' is reserved` (also `__restrict__`, `__hsub2`, `__hfma2`, `__hmul2`,
   `__half2half2`, `__halves2half2`).
4. `only function definitions may appear at the top level, found TypedefDecl uint32_t` / `CXXRecordDecl int4`.
5. `unknown type name 'half2'`.

Probing stopped there. Going further would mean removing `Vec` / `using` aliases / templates and every
lambda, which is a rewrite.

## Blockers (whole kernel)

1. **Inline PTX** (string-literal asm), 10 sites: `cp.async.cg.shared.global` (predicated) and
   `createpolicy` + `cp.async ... L2::cache_hint`, `cp.async.commit_group`, `cp.async.wait_group n`,
   `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `lop3.b32`,
   `ld.global.acquire.gpu.b32`, `fence.acq_rel.gpu`, and `red.relaxed.gpu.global.add.s32`. [front-end/lifter]
2. **Tensor cores**: `mma` (m16n8k16) and `ldsm4` (ldmatrix x4) work on warp-distributed fragments
   (`FragA = Vec<half2,4>`, `FragB`, `FragC = Vec<float,4>`). The lifter would need the PTX fragment layout:
   which lane holds which element of A, B and C. That layout decides where `frag_c[i][j][..]` lands in
   `write_result`. [lifter]
3. **Async copy pipeline**: 4-stage `cp.async` ring buffer with commit/wait groups (`wait_for_stage` =
   `cp_async_wait<2>` + `__syncthreads`). It also has predicated copies (`pred` false = no write, stale smem
   stays) and fetch-ahead across the main loop (`fetch_to_shared((pipe + 3) % 4, pipe, slice_iters >= 4)`).
   `global_reduce` uses cp.async as a synchronous load. The memory model of when async writes are visible
   would be needed. [lifter]
4. **Dynamic shared memory**: `extern __shared__ int4 sh[]` (98304 B from the launch) is carved by pointer
   arithmetic into `sh_a`, `sh_b` and `sh_s` stages. It is then reused for the in-block reduction
   (`thread_block_reduce`), for staging C (`global_reduce`) and as `half2*` for the output reshuffle
   (`write_result`). The launch grammar has no dynamic-smem field. [front-end/lifter]
5. **Cross-block reduction with locks / spin-wait / atomics**: blocks sharing a column slice reduce serially
   in `slice_idx` order. `barrier_acquire` spins in thread 0 (`do asm(ld.acquire) while (state != count)`),
   `__syncthreads`, `global_reduce` (read C fp16 partials, add, write C), and `barrier_release` (`red.add` on
   the lock, or `lock[0] = 0` reset by the last block). The output buffer is read and written by several
   blocks in one launch, ordered only by the lock protocol. This needs the locks to start at zero and needs
   reasoning about inter-block ordering.
   Two further assumptions sit outside any claim Lemma can state today:
   - Forward progress / co-residency: `barrier_acquire` terminates only if every block that shares a column
     slice is resident or eventually scheduled while earlier blocks spin. Upstream relies on launching
     `blocks = sms` (one resident block per SM). A verifier needs this occupancy / forward-progress
     assumption separately from the lock protocol.
   - The `locks` workspace contract: it must be zero on entry (precondition) and the last block of each
     slice resets it to zero (postcondition, so the workspace can be reused by the next call). Here it is
     modelled as private memory (`// lemma: shape locks 32`), so neither side is checked.
   [lifter/claim]
6. **Runtime-dependent control flow**:
   - `while (slice_iters)` around `for (int pipe = 0; pipe < 4;)` (no increment clause; `pipe++` inside a
     conditional) with `break`.
   - `slice_iters`, `slice_row`, `slice_col`, `slice_count` and `slice_idx` come from `blockIdx.x` and
     `gridDim.x` through `ceildiv`, `/` and `%` of the non-constant `iters` (the stripe partition).
   - `init_slice` re-runs inside the loop to move to the next column, with early `return` from a lambda, and
     a block may process several column slices.
   - Branches on `slice_count > 1`, `last` and `first`, and the `slice_col_par >= n_tiles` pointer advance.
   [lifter]
7. **Bitwise / narrow-int dequant**:
   - `lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX)`, i.e. `(q & 0x000f000f) | 0x64006400`.
   - `int` reinterpreted as `half2` (the fp16 exponent trick 1024 + q), with magic `SUB`, `MUL` and `ADD`
     half2 constants given as int bit patterns.
   - `b_quant >> 8` on signed int32 words.
   - The XOR bank swizzle `transform_a`: `a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row` in shared
     memory indices.
   - The proof would need bit-level int32 and fp16 bit-pattern semantics, linked to the spec's index decode.
   [lifter/claim]
8. **Rounding**: fp16 `__hsub2` / `__hfma2` (exact only because the operands are small integers, an fp16
   exactness argument), `__hmul2` scaling (rounds), and fp16 MMA inputs with fp32 accumulation.
   `global_reduce` rounds partials to fp16 (`__float2half`) between blocks; final `__float2half` /
   `__halves2half2`. [claim/semantics]
9. **Type punning / vector types**:
   - `int4` loads of 8 halves (A, s, C) and of 4 int32 words (B, as `I4`).
   - `reinterpret_cast` of `frag_c` to `float*` / `FragC*` / `int4*`, of `frag_s` to `int4*` / `__half*`, of
     `c_red` / `c` (`int4`) to `__half*`, and of `sh` to `half2*`.
   - `half2` and its intrinsics (`__hsub2`, `__hfma2`, `__hmul2`, `__half2half2`, `__halves2half2`), and
     `uint32_t`.
   [front-end/lifter]
10. **C++ constructs**:
    - Top-level `template` struct `Vec` with `operator[]`, `using` aliases, and template functions
      (`cp_async_wait<n>`, `lop3<lut>`).
    - `constexpr` host function `ceildiv`, used in device code and in `constexpr` locals.
    - 12 by-reference lambdas (`[&]`) that mutate captured state (`A`, `ret`, `locks`, `B_ptr[]`, `s_gl_rd`,
      `slice_*`), one with a default argument (`bool pred = true`) and one nested (`write` inside
      `write_result`).
    - `auto` locals.
    [front-end]
11. **Pointer arithmetic / pointer arrays**: `A += ...`, `ret += ...` and `locks += ...` on parameters; the
    array of pointers `const int4* B_ptr[2]`, advanced in loops (`B_ptr[i] += b_gl_rd_delta_o`,
    `-= b_gl_stride`); stage pointers `sh_a + a_sh_stage * pipe`; and `&sh_a_stage[...]` passed to asm.
    [lifter]
12. **Local arrays of structs and bools**: `bool a_sh_wr_pred[1]`, `int a_sh_rd_trans[2][1]`,
    `FragA frag_a[2][1]`, `I4 frag_b_quant[2]`, `FragC frag_c[1][4][2]`, `FragS frag_s[2][4]`, indexed by
    `k % 2` and by unrolled counters. [front-end/lifter]
13. **In-block logarithmic reduction** (`thread_block_reduce`): `for (int i = red_off; i > 0; i /= 2)` (a
    dividing loop counter), warp-group predicates `i <= red_idx && red_idx < 2 * i`, and read-add-write of
    `sh` with a barrier per step. This fixes a particular reduction order over the 4 k-sub-slices. [lifter/prover]
14. **Preprocessor / qualifiers / lexical**: `#include <cuda.h>`, `<cuda_fp16.h>`, `<cuda_runtime.h>`;
    `#pragma unroll`; `__restrict__`; string literals and `\n` escapes (asm); quotes in comments. [front-end]
15. **Spec side**: packed signed int32 weights as an unbounded natural-number index input. The proof would
    have to equate the kernel's bit-level dequant (blocker 7) with the spec's `//`/`%`/`select` decode of the
    Marlin permutation. [spec/claim]

## Review fixes

- Accepted (must-fix): kernel.cu had dropped upstream's Apache-2.0 header (L1-L15). Checked against a fresh
  fetch of the pinned file; it is now restored byte-identically at the top of kernel.cu, and change 5 above
  was corrected. No code changed; the verdict is the same front-end refusal.
- Accepted (missed blockers): the forward-progress / co-residency assumption behind the inter-block
  spin-wait, and the zero-on-exit postcondition of `locks`, were added to blocker 5.
- Not changed (reviewer's judgment call, not a must-fix): N=128 with sms=2 would be smaller, but
  marlin `Layer` requires outfeatures % 256 == 0, so N=256 with sms=4 is kept.

## NVRTC

`nvrtc_check.py` rejected the file as written (`cuda.h(56): cannot open source file "stdlib.h"`); it is now
accepted (c++14, sm_90). No statement of the kernel or of the helpers was edited.

- `#include <cuda.h>` (the driver API header, which includes host `stdlib.h`) and `#include <cuda_runtime.h>`
  removed; NVRTC supplies the runtime types itself, and `<cuda_fp16.h>` is kept.
- `typedef unsigned int uint32_t;` (the next error: `identifier "uint32_t" is undefined`; the "asm operand must
  have scalar type" errors that followed were consequences of it).
- `__device__` added to the declaration `constexpr int ceildiv(int a, int b)` (error: "A function without
  execution space annotations ... is considered a host function"); the body is unchanged. Upstream relies on
  nvcc `--expt-relaxed-constexpr` for this. Flag for review: an execution-space annotation on a helper
  declaration, not a statement change.
