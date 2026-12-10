# vllm-custom-allreduce

`ret = sum over ranks r of x[r]` on every rank: vLLM's custom one-shot all-reduce (sum) over
NVLink peer pointers, `cross_device_reduce_1stage`.

## Provenance (vllm-project/vllm @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, Apache-2.0)

- `csrc/custom_all_reduce.cuh`
  - L7-L23 `cross_device_reduce_1stage` -> the kernel
  - L238-L328 `CustomAllreduce::allreduce<T>` (host launcher: size check, `size /= d`, threads = 512,
    blocks = min(block_limit = 36, ceil(size / threads)), 1-stage vs 2-stage dispatch; world_size 2
    always takes `cross_device_reduce_1stage`)
  - L30-L77 `cross_device_reduce_2stage`: not ported (never launched for world_size 2 unless the env var
    `VLLM_CUSTOM_ALLREDUCE_ALGO=2stage` forces it; the pinned range is the 1-stage kernel).
- `csrc/custom_collective_common.cuh` (helpers, inlined): L22 `kMaxCustomCollectiveRanks`, L35 `kMaxBlocks`,
  L50 `FlagType`, L58-L70 `Signal`, `RankData`, `RankSignals`, L73-L78 `array_t`, L82-L88 `packed_t`,
  L90 `DINLINE`, L109 `assign_add(float&, float)`, L123-L130 `packed_assign_add`, L132-L144 `upcast`,
  L146-L158 `downcast`, L186-L196 `st_flag_volatile` / `ld_flag_volatile`, L202-L217 `barrier_at_start`,
  L223-L244 `barrier_at_end`, L291-L299 `packed_reduce`.
- `csrc/custom_all_reduce.cu` L66-L114 `all_reduce` (dtype dispatch: Float / Half / BFloat16).
- Reference semantics: `torch.distributed.all_reduce(op=SUM)`, which vLLM's
  `CustomAllreduce.custom_all_reduce` replaces (out-of-place: `out = sum_r inp_r`), accumulated in fp32
  in rank order 0..ngpus-1 on every rank.

## Instantiation and why

`cross_device_reduce_1stage<float, 2>`, CUDA (not `USE_ROCM`), device code for sm_80.

- fp32: dispatched by `all_reduce` (`ScalarType::Float`), preferred by the porting rules. Then
  `packed_t<float>::P = array_t<float, 4>` and `A = array_t<float, 4>`; `upcast`/`downcast` are the
  identity (`if constexpr (std::is_same<T, float>)` true branches).
- ngpus = 2: the smallest world size upstream supports (`REDUCE_CASE(2)`), and the one for which the
  host launcher always chooses the 1-stage kernel.
- `#if !defined(USE_ROCM)` -> the CUDA barriers (inline PTX flags), not the `__scoped_atomic_*` ROCm ones.
- The kernel calls `barrier_at_start<2>` and `barrier_at_end<2, true>` (final_sync); with final_sync the
  `st_flag_release` / `ld_flag_acquire` (and therefore the `__CUDA_ARCH__ >= 700` choice) are dead, only
  `st_flag_volatile` / `ld_flag_volatile` are reachable.

## Shapes

Per rank 2052 floats; spec input `x [2, 2052]` split along axis 0 over the 2 tp ranks (rank r holds
x[r]), output `ret [2052]` held by every rank. The host launcher gives size = 2052 / 4 = 513 packed
elements, threads = 512, blocks = min(36, (513 + 511) / 512) = 2, no dynamic shared memory. 513 is the
smallest size (multiple of d = 4 floats) that uses more than one block; the last block has one active
thread, so the `idx < size` guard is exercised. Lanes 0 and 1 of every block are the barrier lanes
(`threadIdx.x < ngpus`). The grid-stride loop runs once per thread (a second iteration needs
size > 36 * 512 = 18432 packed elements, i.e. 73,732 floats per rank: too large for a quick proof).

## Changes made while flattening (check against upstream)

1. Templates instantiated for T = float, ngpus = 2: `template <...>` headers dropped. `T` -> `float`.
   Inside the kernel `using P = typename packed_t<T>::P;` -> `using P = array_t_float_4;` and likewise
   `A` (the `packed_t` struct itself is not copied: only these two aliases used it).
   `namespace vllm { }` dropped (kernel and helpers at top level).
2. `array_t<float, 4>` instantiated as `struct __align__(alignof(float) * 4) array_t_float_4 { float data[4];
   using type = float; static constexpr int size = 4; };`.
3. Helpers inlined as non-template functions, bodies verbatim, instantiated:
   - `packed_assign_add<float, 4>`: `N` -> `4`, `array_t<T, N>` -> `array_t_float_4`.
   - `upcast<float, 4>`: `if constexpr` resolved to `return val;` (else branch dropped, dead).
   - `downcast<array_t<float,4>>`: `if constexpr` resolved to `return val;` (else branch dropped, dead).
     Calls `downcast<P>(tmp)` -> `downcast(tmp)`.
   - `packed_reduce<P, 2, A>`: `P`, `A` -> `array_t_float_4`, `ngpus` -> `2`. Call
     `packed_reduce<P, ngpus, A>(...)` -> `packed_reduce(...)`.
   - `barrier_at_start<2>`: `ngpus` -> `2`. Call `barrier_at_start<ngpus>(...)` -> `barrier_at_start(...)`.
   - `barrier_at_end<2, true>`: `ngpus` -> `2`; `if constexpr (!final_sync) {release/acquire} else
     {volatile}` resolved to the volatile branch; `if constexpr (!final_sync) __syncthreads();` dropped
     (false). Call `barrier_at_end<ngpus, true>(...)` -> `barrier_at_end(...)`.
   - `st_flag_volatile`, `ld_flag_volatile`, `assign_add(float&, float)`: verbatim, inline PTX unchanged.
     The half / bf16 overloads of `upcast_s`, `downcast_s`, `assign_add`, and `st_flag_release` /
     `ld_flag_acquire` are not copied (unreachable in this instantiation).
   - Constants `kMaxCustomCollectiveRanks`, `kMaxBlocks`, `using FlagType = uint32_t;`, structs `Signal`,
     `RankData`, `RankSignals`, and `#define DINLINE` copied verbatim. CUDACHECK, `defaultBlockLimit`,
     `rangeStartAddrAttr` (host only) dropped.
4. Kernel parameter `result` renamed `ret` (the spec output). `_dp` (the RankData table of peer input
   pointers), `sg`, `self_sg`, `rank` kept. Scalar parameter `size` removed from the parameter list and
   declared `const int size = 513;` at the top of the body.
5. Includes: kept `<cuda.h>`, `<cuda_runtime.h>` from custom_collective_common.cuh; replaced the C++ std
   headers (`<iostream>`, `<array>`, `<map>`, ... used only by host code) by `<cstdint>` (for `uint32_t`);
   `<cuda_bf16.h>`, `<cuda_fp16.h>` dropped (no half types in the fp32 instantiation).
6. Added `// lemma:` lines: `ranks tp 2`, `split x 0 tp`, `peers _dp x tp` (RankData `ptrs[v]` is rank v's
   input buffer), `rank rank tp`, `launch cross_device_reduce_1stage grid 2 block 512`. Host class
   `CustomAllreduce` and the IPC code dropped. Upstream comments kept, including those with apostrophes.
No change to arithmetic, loops, `#pragma unroll`, the grid-stride loop, the packed struct loads/stores,
the barriers, spin-waits or inline asm.

## Spec

`x.sum(0)` over `x [2, 2052]`: `ret[i] = sum over v < 2 of x[v, i]`, in rank order, as the kernel adds
(`tmp = x0; tmp += x1`). No spec gap for the arithmetic. What the spec cannot say: the result is
identical on every rank (the multi-GPU claim does cover every rank's copy), and nothing about the
signal/flag memory the kernel also writes (`self_sg->_flag`, peers' `start`/`end` counters).

Numerical check: a numpy emulation of the flattened kernel (grid 2 x 512, grid-stride loop, packed float4
view, `packed_reduce` order) equals `x.sum(0)` exactly on random inputs (scratch, not in the repo); Lemma
could not lift the candidate, so no interpreter check was possible. As a sanity check of the spec and of
the multi-GPU path (scratch only, NOT this kernel): a hand-written table-of-peers sum over a copy of x
made by an earlier launch is PROVED against this spec in 0.5 s; the same sum reading peers of the
input x directly is refused by the reader ("a peer pointer is a const float* ... to memory an earlier
launch wrote").

## Baseline verdict

`python benchmarks/production/run.py vllm-custom-allreduce -v --timeout 300`:
**refused, 0.1 s, stage front-end**: `candidate rejected by the front-end: no string literals`
(the inline PTX strings in `st_flag_volatile` / `ld_flag_volatile`).

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu), in order:
removing the asm statements -> `no character literals` (apostrophes in upstream comments: `it's`,
`don't`, ...); removing those -> `the only preprocessor directive is an object-like #define NAME value`
(`#include`, `#pragma unroll`); removing those -> `the name '__align__' is reserved`; replacing it by
`alignas` -> `unknown type name 'uint32_t'`; replacing that by `unsigned` -> `only function definitions may
appear at the top level, found VarDecl kMaxCustomCollectiveRanks` (constexpr globals, then `using`
aliases and structs).

## Blockers (whole kernel)

1. Inline PTX: `asm volatile("st.volatile.global.u32 [%1], %0;" ...)` and
   `asm volatile("ld.volatile.global.u32 %0, [%1];" ...)` (flag store/load to peer memory). Rejected by the
   screen (string literals, the name `asm`). Needs a reading of these exact PTX forms as volatile 32-bit
   stores/loads of a flag word.
2. Spin-waits: `while (ld_flag_volatile(self_counter_ptr) != flag);` in both barriers, waiting on a value
   another GPU writes. Needs a cross-device memory model (volatile, system scope) and a proof that the
   barrier only orders/terminates and does not change the data read (the reduction reads only `_dp` input
   buffers, which the kernel never writes, so the barriers could be read as no-ops on the data if the
   reader could prove the flag memory disjoint from the data).
3. Flag / signal memory, integer and in-place: `self_sg->_flag[blockIdx.x] + 1` (uint32 wrap-around,
   commented as intended overflow), `self_sg->_flag[blockIdx.x] = flag` (read-modify-write of state that
   persists across launches), stores into peers' `start`/`end` counters through
   `&sg.signals[threadIdx.x]->start[blockIdx.x][rank]` (writes to ANOTHER rank's memory, which
   docs/multi-gpu.md forbids: "Peer memory is read, never written"). Lemma has no buffer that is not a
   spec input/output/private, no state across calls, and no unsigned wrap-around semantics.
4. Structs and struct-typed parameters: `Signal` (alignas(128) 2-D `FlagType` arrays), `RankData`
   (`const void* ptrs[16]`), `RankSignals` (`Signal* signals[16]`) passed BY VALUE as a kernel parameter
   (`RankSignals sg`), `RankData* _dp` dereferenced into a local copy (`auto dp = *_dp;`), member access
   `->`, `.`, 2-D member arrays. The reader takes only `float*`/`int*` parameters and top-level functions.
   The peer table must be `const float* const*`; here it is `RankData*` holding `const void*` cast to
   `const P**` (`(const P**)&dp.ptrs[0]`).
5. Peers of an input: `_dp->ptrs[v]` points at rank v's (registered) INPUT buffer. Lemma's peer pointers
   must point at memory an earlier launch wrote (verified with a scratch probe). Upstream copies the input
   into a registered IPC buffer with `cudaMemcpyAsync` on the host when it is not registered, so a reading
   that treats a split input as peer-readable (or models that copy) is needed.
6. Packed struct type `array_t_float_4` (`__align__(16)`, `float data[4]`, `using type`,
   `static constexpr int size`): local values of it, passing/returning it by value and by reference
   (`array_t_float_4& packed_assign_add(array_t_float_4& a, ...)`, `float& assign_add(float& a, float b)`
   returning `a += b`), member-array access `a.data[i]`, and 16-byte struct loads/stores through casts
   `((P*)ret)[idx] = ...`, `ptrs[i][idx]` on `const P*` (address = 16 * idx bytes = 4 floats).
   Lemma reads only `float4` vector loads from `const float*`, not struct stores.
7. Front-end screen: `__align__`, `__launch_bounds__(512, 1)`, `__restrict__`, `__forceinline__` (via
   `DINLINE`) are reserved names unless whitelisted (`__align__` confirmed refused); `#include`,
   `#pragma unroll` refused; apostrophes in upstream comments refused as character literals (the screen
   does not strip comments before that check); `uint32_t` / `FlagType` not in the prelude; `using` aliases
   and `constexpr` globals at top level and inside the kernel; `auto` locals; `static` device functions.
8. Grid-stride loop `for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size; idx += gridDim.x *
   blockDim.x)` (data-independent but a loop with a thread-dependent start and a guard, single iteration at
   these shapes); `blockDim.x` / `gridDim.x` as values. Probably readable in a simpler setting; not reached.
9. Lane-role branches: `if (threadIdx.x < 2)` (barrier lanes), `if (threadIdx.x == 0)`, indexing a peer
   table by `threadIdx.x` (`sg.signals[threadIdx.x]`) and by the rank (`start[blockIdx.x][rank]`): the
   rank used as an index into flag memory; docs/multi-gpu.md refuses a branch on the rank (none here, but
   the rank picks which peer counter is written).
10. `__syncthreads()` inside an inlined helper, before/after divergent spin-loops (ordering only).

## NVRTC

`nvrtc_check.py` rejected the file as written (`cuda.h(56): cannot open source file "stdlib.h"`); it is now
accepted (c++14, sm_90). No statement was edited.

- `#include <cuda.h>` (driver API header, includes host `stdlib.h`), `<cuda_runtime.h>` and `<cstdint>` removed;
  NVRTC supplies the runtime types itself. `typedef unsigned int uint32_t;` is the only fixed-width integer
  the file names (`FlagType` and the two `flag` locals).
