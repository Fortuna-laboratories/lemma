# d06_cub_onesweep: CUB onesweep radix sort (DeviceRadixSort::SortKeys), uint8 keys, SM90 policy

## Provenance

- Pinned source: `cub/cub/agent/agent_radix_sort_onesweep.cuh` lines 159-765 (`AgentRadixSortOnesweep`) of
  NVIDIA/cccl @ `9d7c10c84e664be3d5f1cbc917375ebbbd8d3a43`.
- Other files at the same commit, all used for kernel.cu:
  - `cub/cub/device/dispatch/kernels/kernel_radix_sort.cuh` 474-500 (`DeviceRadixSortHistogramKernel`), 502-523
    (`DeviceRadixSortInitKernel`), 525-589 (`DeviceRadixSortOnesweepKernel`), 591-639 (`DeviceRadixSortExclusiveSumKernel`);
  - `cub/cub/agent/agent_radix_sort_histogram.cuh` 42-68 (histogram policy), 89-285 (`AgentRadixSortHistogram`);
  - `cub/cub/block/block_radix_rank.cuh` 52-73 (`RadixRankAlgorithm`), 151-158 (`warp_in_block_matcher_t<Bits, 0, ..>`),
    906-910 (`WarpMatchAlgorithm`), 918-1222 (`BlockRadixRankMatchEarlyCounts`);
  - `cub/cub/block/radix_rank_sort_operations.cuh` 54-66, 105-127, 132-140, 191-249, 531-571 (digit extractor, decomposer,
    bit-ordered conversion, `traits_t`, `RadixSortTwiddle`);
  - `cub/cub/detail/numeric_traits.cuh` 59-79 (`BaseTraits<UNSIGNED_INTEGER, ...>` = `Traits<unsigned char>`);
  - `cub/cub/util_ptx.cuh` 438-469, 477-481 (`warp_matcher_t<8, 32>::match_any`, `MatchAny`);
  - `cub/cub/block/block_load.cuh` 366-375, 559-573, 612-628, 667-682, 719-738, 779-796 (`LoadDirectStriped`,
    `LoadDirectWarpStriped`); `cub/cub/block/block_store.cuh` 348-364, 402-421 (`StoreDirectWarpStriped`);
  - `cub/cub/thread/thread_load.cuh` 50-59, 397-408; `cub/cub/thread/thread_store.cuh` 40-48, 324-335;
    `cub/cub/thread/thread_reduce.cuh` 418-434; `cub/cub/detail/null_type.cuh` 24-48; `cub/cub/detail/uninitialized.cuh`
    26-45; `cub/cub/detail/unit_word.cuh` (DeviceWord); `cub/cub/util_arch.cuh` 99-100, 123-132, 170-175;
  - host side: `cub/cub/device/dispatch/dispatch_radix_sort.cuh` 1730-1965 (`invoke_onesweep`) and 1967-2020 (`invoke`:
    single-tile cut-off, onesweep selection), lines 92-103 (kernel getters: `RadixSortInitBinsAndCountersKernel =
    DeviceRadixSortInitKernel<.., int, OffsetT>`, `RadixSortInitLookbackKernel = DeviceRadixSortInitKernel<.., int, int>`,
    `RadixSortOnesweepKernel = DeviceRadixSortOnesweepKernel<.., OffsetT, int, int, ..>`); policies in
    `cub/cub/device/dispatch/tuning/tuning_radix_sort.cuh` 336-360 (`make_reg_scaled_radix_sort_onesweep_policy`), 626-685
    (`get_sm90_tuning`), 1886-1889 (`__scale_num_parts`), 1936-2020 (`make_onesweep_policy`), 2096-2122 (cc dispatch);
    `cub/cub/detail/choose_offset.cuh` 37-53 (int -> `uint32_t` offsets);
  - libcudacxx `cuda/std/__cccl/cuda_capabilities.h` 79-85 (the PDL macros on SM90).
- Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/d06_cub_onesweep/`.
- License: BSD-3-Clause (CUB, per the CCCL LICENSE and the files' SPDX headers).

## What the operation computes

`cub::DeviceRadixSort::SortKeys(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items)` writes the keys in ascending
order. With radix bits 8, an 8-bit key is sorted in ONE onesweep pass: the launches are

1. `DeviceRadixSortInitKernel<int, unsigned int>`: zero `d_ctrs[1]` (block counter) and `d_bins[256]`;
2. `DeviceRadixSortHistogramKernel`: per-block shared histograms (shared `atomicAdd`), then global `atomicAdd` into `d_bins`;
3. `DeviceRadixSortExclusiveSumKernel`: `BlockScan` exclusive sum of `d_bins` in place (digit start offsets);
4. `DeviceRadixSortInitKernel<int, int>`: zero the decoupled look-back array `d_lookback[2 * 256]` (the PDL path: SM90);
5. `DeviceRadixSortOnesweepKernel`: each block takes a dynamic tile index from `atomicAdd(d_ctrs, 1)`, loads 512 x 19 keys
   warp-striped, ranks them by digit with `BlockRadixRankMatchEarlyCounts` (warp histograms with shared atomics, a
   `BlockScan`, warp match-any ballots, `__shfl_sync`), publishes its per-digit counts to `d_lookback` (partial flag),
   spins on the previous blocks' entries (decoupled look-back, volatile loads, `__ballot_sync`, break on the global flag),
   publishes inclusive sums (global flag), and scatters keys through shared memory to `keys_out[idx + global_offset[digit]]`.
   A short-circuit path (`__syncthreads_or`, `cuda::ptx::exit()`) copies a whole tile when all its keys share one digit.

## Instantiation and why

- `KeyT = unsigned char` (uint8_t), keys only (`ValueT = NullType`), `NumItemsT = int` -> `OffsetT = unsigned int`,
  `PortionOffsetT = AtomicOffsetT = int`, `DecomposerT = identity_decomposer_t`, ascending (`IsDescending = false`),
  `begin_bit = 0`, `end_bit = 8`.
- Why not fp32 (the preferred precision): a 32-bit key takes 4 onesweep passes, i.e. 4 launches of the SAME kernel with
  different scalar arguments (`current_bit` 0, 8, 16, 24; `d_bins` offset by `pass * 256`; `d_ctrs + pass`) and with the
  key buffers swapped between passes (DoubleBuffer ping-pong through a temporary `d_keys_tmp2`). Lemma's launch line has
  no per-launch arguments, and rule 3 can only turn a scalar into ONE constant per kernel, so a multi-pass sort cannot be
  written in launch form without duplicating the kernel (forbidden). The 1-byte key is a real upstream dispatch
  (DeviceRadixSort is instantiated for every arithmetic key type) where the whole sort is one launch of each kernel. The
  onesweep agent code is the same as for fp32 except `bit_ordered_type` (uint8 vs uint32), `Twiddle` (identity vs sign
  flip) and `STORE_ALGORITHM` (DIRECT in both: 1-byte keys force DIRECT, and the SM90 policy asks for DIRECT anyway).
- Device: SM90 (H100). `policy_selector` (tuning_radix_sort.cuh 2096-2122): cc >= 9.0 -> `get_sm90_tuning(key_size 1,
  value_size 0, offset_size 4)` = {512, 19} -> `make_onesweep_policy`: onesweep `scale_reg_bound(512, 19, 1)` = 512 threads
  x 19 items, `RADIX_SORT_STORE_DIRECT`, `RADIX_RANK_MATCH_EARLY_COUNTS_ANY`, `BLOCK_SCAN_RAKING_MEMOIZE`, 1 rank partition,
  8 radix bits; histogram {128 threads, 16 items, `__scale_num_parts(1, 1)` = 1 part, 8 bits}; exclusive sum {256, 8};
  single tile `scale_reg_bound(256, 19, 1)` = 256 x 19 = 4864. SM90 was chosen over SM80 because with `use_pdl`
  (num_items <= 2^24 and cc >= 9.0) the look-back array is zeroed by a kernel (`RadixSortInitLookbackKernel`) instead of a
  host `cudaMemsetAsync`, which a launch line cannot express.
- Derived constants: TILE_ITEMS = 9728, RADIX_DIGITS = 256, BINS_PER_THREAD = 1, FULL_BINS = false (threads 256..511 own
  no digit), BLOCK_WARPS = 16, PARTIAL_WARP_THREADS = 0, KEYS_ONLY = true, LOOKBACK_PARTIAL_MASK = 1 << 30,
  LOOKBACK_GLOBAL_MASK = 1 << 31.

## Shapes

`keys_in [10432]` (uint8) -> `keys_out [10432]`.
- num_items must exceed the single-tile limit 4864, otherwise `invoke` takes `DeviceRadixSortSingleTileKernel` instead.
- 10432 = 9728 + 704 gives 2 onesweep blocks: block 0 full (`full_block`, `ScatterKeysGlobalDirect<true>`), block 1
  partial (704 keys: warp 0 full with 608 = 32 x 19 keys, warp 1 partly in range (96 keys), warps 2-15 all padding with
  `DefaultKey` = 255), so both load paths and both scatter instantiations run, and block 1 actually looks back at block 0
  (the spin-wait and the `__ballot_sync` path). One portion (PORTION_SIZE = 2^28 - 1 rounded down to tiles), one pass.
- Launches (`invoke_onesweep`): init <<<1, 256>>> (max(1, 256) items); histogram <<<histo_blocks_per_sm * num_sms, 128>>>;
  exclusive sum <<<num_passes = 1, 256>>>; init look-back <<<ceil(2 * 256 / 256) = 2, 256>>>; onesweep
  <<<ceil(10432 / 9728) = 2, 512>>>; all with no dynamic shared memory. The histogram grid is device dependent
  (`MaxSmOccupancy` x SM count). It is written for an H100 SXM (132 SMs) with an ASSUMED occupancy of 16 blocks/SM
  (2048 threads/SM / 128; registers not known without compiling): 2112 blocks. Only blocks 0..5 get a tile (tile 2048);
  the rest only zero, sync and add zero counts (`count > 0` guard), so the result does not depend on this number.
- Private buffers: `d_bins [256]` (uint32), `d_ctrs [1]` (int), `d_lookback [512]` (int), `d_lookback_alias [512]` (see
  change 13).

## Spec

From the definition of sorting, not from the kernel: for integer keys in [0, 256) the sorted sequence is determined by
the counts, `keys_out[p] = #{ v in 1..255 : #{ i : keys_in[i] < v } <= p }`, traced as

    input keys_in: index[10432] < 256
    def t0[v0:256] = sum[v1:10432](delta(keys_in[v1], v0))
    def t1[v0:256] = sum[v1:v0](t0[v1])
    def ret[v0:10432] = sum[v1:255](step(sum[v2:v0](1.0) - t1[v1 + 1] + 1.0))

Checked with Lemma's interpreter against `np.sort` on random uint8 keys and on keys with only 3 distinct values (many
ties): max abs difference 0.

Spec gaps:
- Lemma has no sort / argsort / comparison primitive; the sorted output is stated through counts (`delta`, prefix sums,
  `step` on integer-valued reals), which is exact only because the keys are integers in [0, 256). A float-key sort would
  need an O(N^2) rank formulation (as in d05) and could not state the kernel's +0/-0 and NaN ordering.
- The keys are an index input (`index[10432] < 256`); the output is stated as reals. Lemma has no integer / uint8 output
  type and no 8-bit store; the kernel stores `unsigned char`.
- Keys only: the permutation (stability, which matters for SortPairs) is not observable here and not stated.

## Flattening changes (check against the upstream lines above)

1. Templates instantiated for the configuration above; every `template <...>` header dropped. Where a class template's
   parameters are used in its body, they are kept as members of the flattened struct with the instantiated value
   (`static constexpr int BlockDimX = 512;`, `using KeyT = unsigned char;`, `static constexpr bool IsDescending = false;`
   ...) so every use stays verbatim. Policy classes (`agent_radix_sort_onesweep_policy<0, 0, void, 1, ..., NoScaling<512,
   19>>`, `agent_radix_sort_histogram_policy<128, 16, 1, void, 8>`) became structs with those constants.
   `num_parts_helper<void>()` resolved to `Nominal4bNumParts` (its `if constexpr (is_void_v<ComputeT>)` branch).
   `KEYS_ONLY = is_same_v<NullType, NullType>` written as `true`. `STORE_ALGORITHM` keeps its expression.
2. Type aliases resolved to the CUDA types they name: `::cuda::std::uint32_t` / `uint32_t` -> `unsigned int`,
   `uint8_t` -> `unsigned char`, `size_t` -> `unsigned long`; the functional cast `::cuda::std::uint32_t(x)` in
   `ShiftDigitExtractor::Digit` became `(unsigned int)(x)` (a functional cast cannot name a two-word type).
   `typename` dropped where the dependent name became non-dependent.
3. Single-instantiation helpers keep their upstream names as plain structs / functions: `Traits`, `BaseDigitExtractor`,
   `ShiftDigitExtractor`, `traits_t`, `bit_ordered_*_policy_t`, `RadixSortTwiddle`, `warp_matcher_t`,
   `warp_in_block_matcher_t`, `MatchAny`, `LoadDirectStriped` (3 overloads), `LoadDirectWarpStriped` (3),
   `StoreDirectWarpStriped` (2), `ThreadReduce`. Instantiations that need distinct names got a suffix:
   `ThreadLoad<LOAD_VOLATILE>` -> `ThreadLoad_LOAD_VOLATILE`, `ThreadStore<STORE_VOLATILE>` ->
   `ThreadStore_STORE_VOLATILE` (callers changed accordingly), `ScatterKeysGlobalDirect<true/false>` ->
   `ScatterKeysGlobalDirect_true/_false` (with `constexpr bool FullTile` as the first body line),
   `DeviceRadixSortInitKernel<int, unsigned int>` / `<int, int>` -> `DeviceRadixSortInitKernel_int_uint` / `_int_int`.
   Template arguments at call sites (`LoadDirectStriped<BLOCK_THREADS>`, `traits::template digit_extractor<...>`) dropped.
4. Of each overloaded / `if constexpr` helper, only the instantiated branch is kept: `ThreadLoad` / `ThreadStore` keep the
   primitive-volatile branch, `ThreadReduce` the `length == 1` branch, `RadixSortTwiddle::In/Out` drop their
   `if constexpr (IsDescending)` blocks, `ComputeRanksItem` keeps the `WARP_MATCH_ANY` overload (tag parameter removed),
   `ComputeHistogramsWarp` drops the `if constexpr (MatchAlgorithm == WARP_MATCH_ATOMIC_OR)` and
   `if constexpr (NumParts > 1)` blocks, `ScatterKeysGlobal` drops `if constexpr (STORE_ALGORITHM ==
   RADIX_SORT_STORE_ALIGNED)`, `warp_in_block_matcher_t` is the `PartialWarpThreads = 0` specialization.
5. Code that cannot run in this instantiation removed (rule 5): the value paths of the keys-only sort (`LoadValues`,
   `ScatterValuesShared`, `ScatterValuesGlobalDirect`, `ScatterValuesGlobal`, `ComputeKeyDigits`, `GatherScatterValues`,
   the `if (!KEYS_ONLY) {...}` block of `ShortCircuitCopy` (a constant-false plain `if`), the `if constexpr (!KEYS_ONLY)`
   call in `Process`), `ScatterKeysGlobalAligned` (only reachable for 4-byte keys with STORE_ALIGNED), the other
   `RankKeys` overloads, `BlockRadixRankEmptyCallback`, host-only `to_string` / `operator<<` / `std::formatter`, the
   deprecated aliases and the deprecated `Traits` members, `RadixSortStoreAlgorithm` documentation comments,
   `identity_decomposer_t::operator()` (a member template never instantiated for a fundamental key).
6. Macros expanded: `_CCCL_DEVICE_API _CCCL_FORCEINLINE` -> `__device__ __forceinline__`, `_CCCL_HOST_DEVICE_API` ->
   `__host__ __device__`, `_CCCL_KERNEL_ATTRIBUTES` -> `__global__` (the hidden-visibility attribute dropped),
   `_CCCL_PRAGMA_UNROLL_FULL()` -> `#pragma unroll`, `_CCCL_PDL_GRID_DEPENDENCY_SYNC()` ->
   `cudaGridDependencySynchronize();` and `_CCCL_PDL_TRIGGER_NEXT_LAUNCH()` -> `cudaTriggerProgrammaticLaunchCompletion();`
   (their SM90 expansion of `NV_IF_TARGET(NV_PROVIDES_SM_90, ...)`), `__launch_bounds__(current_policy<..>()...)` ->
   `__launch_bounds__(512)` / `(128)`. `detail::warp_threads` / `log2_warp_threads` defined as upstream (32, 5).
7. Namespaces (`cub`, `cub::detail`, `cub::detail::radix`, `cub::detail::radix_sort`) dropped, and with them the
   qualifiers `_CUB::`, `detail::`, `radix::`. libcu++ names keep their `::cuda::std::` / `::cuda::ptx::` / `::cuda::`
   qualifiers.
8. Declaration order: `AgentRadixSortOnesweep::CountsCallback` is moved out of the agent to namespace scope (as
   `CountsCallback`, with `using AgentT = AgentRadixSortOnesweep;` and the two constants / alias it uses), and
   `AgentRadixSortOnesweep::Process`, the agent constructor, `BlockRadixRankMatchEarlyCounts::RankKeys` and its nested
   `BlockRadixRankMatchInternal` are defined out of line after the agent. Upstream relies on template instantiation to
   break the cycle rank -> CountsCallback -> agent -> rank; without templates the bodies must follow the types. Bodies
   are unchanged.
9. `Uninitialized<T>` (uninitialized.cuh) is kept as a template declaration with an explicit specialization for the
   onesweep `TempStorage_` (the histogram's one is written as the nested `TempStorage`, same body). `DeviceWord` resolved
   to `unsigned int` (`UnitWord` of a 4-byte-aligned type). For the onesweep storage this depends on the alignment of
   `BlockScan::TempStorage`, which is not inlined (change 11).
10. `::cuda::std::min / max` and `::cuda::ceil_div` stay calls (libcu++), with declarations.
11. Calls that stay calls, with only the declarations clang needs (blockers below): `BlockScan<int, 512,
    BLOCK_SCAN_RAKING_MEMOIZE>::ExclusiveSum` (in the rank) and `BlockScan<unsigned int, 256>::ExclusiveSum` (exclusive
    sum kernel) -- CUB's generic block scan (BlockScanRaking, WarpScanShfl with inline PTX) is not inlined; its
    `TempStorage` is declared with a placeholder member `T storage[BlockDimX]` so that `sizeof` is defined (the real
    layout differs; it only affects shared-memory size and the union layout, not values). libcu++:
    `cuda::std::countl_zero`, `popcount`, `to_address`, `min`, `max`, `plus<>`, `cuda::ceil_div`,
    `cuda::ptx::get_sreg_laneid`, `get_sreg_lanemask_le`, `exit`. CUDA runtime: `cudaGridDependencySynchronize`,
    `cudaTriggerProgrammaticLaunchCompletion` (`extern "C"`). C++: placement `operator new`. CUDA intrinsics
    (`atomicAdd`, `__shfl_sync`, `__ballot_sync`, `__syncthreads_or`, `__syncwarp`, `__threadfence_block`,
    `__syncthreads`) and the inline `asm` of `match_any` are exactly as written.
12. Kernel parameters renamed to buffer names (rule 3): histogram `d_bins_out` -> `d_bins`, `d_keys_in` -> `keys_in`;
    init (bins and counters) `d_items0` -> `d_ctrs`, `d_items1` -> `d_bins`; init (look-back) `d_items0` -> `d_lookback`;
    onesweep `d_bins_in` -> `d_bins`, `d_keys_out` -> `keys_out`, `d_keys_in` -> `keys_in` (and their uses in the
    kernel bodies). `d_lookback`, `d_ctrs`, `d_bins` (exclusive sum) keep their names.
13. The look-back init kernel is called upstream as `(d_lookback, num_lookback_items, d_lookback, size_t{0})`: the same
    buffer for both pointers. Lemma binds a parameter to the buffer of its name and C++ forbids two parameters with one
    name, so the second is named `d_lookback_alias` (declared with the same shape). It is never accessed
    (`num_items1 = 0`), so the result is the same, but the aliasing itself is not expressed.
14. Scalar runtime parameters turned into const locals with the launch's values (rule 3): histogram `num_items = 10432`,
    `start_bit = 0`, `end_bit = 8`, `decomposer = {}`; init `num_items0 = 1, num_items1 = 256` and `512, 0`; onesweep
    `num_items = 10432`, `current_bit = 0`, `num_bits = 8`, `decomposer = {}`, and the three pointer arguments the host
    passes as null: `d_bins_out = nullptr` (`portion < num_portions - 1` is false), `d_values_out = d_values_in = nullptr`
    (the keys-only DoubleBuffer<NullType> is empty). The `static constexpr RadixSort*Policy policy = current_policy<..>()`
    lines and the `static_assert(policy.radix_bits == ...histogram.radix_bits)` checks were resolved / dropped (both
    hold: 8 == 8); the `using OnesweepPolicyT` / `HistogramPolicyT` aliases now name the instantiated policy structs.
15. `// lemma:` lines: buffer shapes and the five launches in host order. Not expressible and only in comments: PDL
    (`cudaLaunchAttributeProgrammaticStreamSerialization` on every launch), the device-dependent histogram grid.
16. Host code (dispatch, temp-storage aliasing, policy selection, `DebugSyncStream`) not copied.

Nothing else changed: arithmetic, bit operations, loops and bounds, indexing, the spin-wait / break, atomics, barriers,
warp intrinsics, the inline asm, shared-memory unions and `reinterpret_cast` aliasing are as upstream. Comments kept
verbatim (some upstream comments contain quotes and apostrophes, which Lemma's screen also refuses).

A C++17 syntax check of kernel.cu with clang 18 (`-x cuda --cuda-device-only -nocudainc --cuda-gpu-arch=sm_90`, Lemma's
prelude plus declarations of the warp/atomic intrinsics) passes with only "inline function not defined" warnings for the
declared libcu++ templates. Upstream needs C++17 (`inline constexpr`, `if constexpr` in the parts not inlined); Lemma
parses with `-std=c++14`.

## Numerical check

The reader stops at the front end, so the lifted candidate could not be evaluated. An independent Python emulation of
the pipeline at this launch (init, 2112 x 128 striped histogram including the padded `DefaultKey` slots, exclusive sum,
two 512 x 19 onesweep tiles with stable per-tile ranking, look-back sums, scatter at `idx + global_offset[digit]` with the
`idx < tile_items` guard) reproduces `np.sort` exactly on random keys and on 3-valued keys. It also shows that the
histogram counts the 1856 padding keys (255) of its last partial tile into `d_bins[255]`; harmless because 255 is the
last digit and only exclusive prefixes are used.

## Baseline verdict

`python benchmarks/production/run.py d06_cub_onesweep -v --timeout 300`: **refused, 0.6 s, stage front-end**.
The spec traces. First failure:

    candidate rejected by the front-end: no backslashes (line continuations)

(the `\n` escapes inside the inline `asm` string of `warp_matcher_t::match_any`, util_ptx.cuh 453-461).

Further failures, found on throw-away probe copies in the scratch directory (never in kernel.cu), each probe removing
only the previous obstacle: `no string literals` (the asm string, `extern "C"`, and quotes in upstream comments);
`#pragma unroll` (only `#define` is allowed); reserved names (`__p`, `__host__`, `__launch_bounds__`, `__syncwarp`,
`__shfl_sync`, `__ballot_sync`, `__syncthreads_or`, `__threadfence_block`, `asm`); then
`only function definitions may appear at the top level, found FunctionDecl cudaGridDependencySynchronize`. The kernel is
built from structs with member functions, constructors, nested types, enums, unions and namespaces, so the probes stop
there: what follows needs structural support (below).

## Blockers (whole kernel, not just the first failure)

1. Front-end screen: inline PTX `asm` with string literals and `\n` (match_any's ballot loop), `extern "C"`, quotes in
   comments, `#pragma unroll`, reserved `__` names (CUDA intrinsics not in Lemma's prelude, `__launch_bounds__`, `__host__`).
2. C++ structure: only free function definitions are read. Needed: structs with member functions and constructors
   (`AgentRadixSortOnesweep`, `AgentRadixSortHistogram`, `BlockRadixRankMatchEarlyCounts`, `CountsCallback`), member
   references (`TempStorage_& s`, `int (&bins)[1]`), array-reference parameters, static constexpr members, enums, using
   aliases, namespaces, a class-template specialization (`Uninitialized`), placement new, `nullptr` pointer locals and
   `!= nullptr` tests, `bool` locals, `unsigned long` loop counters.
3. CUB library calls: `BlockScan<..>::ExclusiveSum` twice (raking block scan; the rank's digit prefix and the global digit
   offsets), not inlined.
4. Warp-level primitives: `__shfl_sync` (leader broadcast of the rank offset), `__ballot_sync` (look-back mask),
   `vote.ballot.sync` in asm (match-any over 8 digit bits), `__syncthreads_or` (short-circuit vote), `__syncwarp`,
   lane id / lane-mask registers, `countl_zero`, `popcount` (leader and in-warp rank).
5. Atomics: `atomicAdd(d_ctrs, 1)` gives each block its tile (dynamic block order), shared `atomicAdd` for warp and block
   histograms, global `atomicAdd` into `d_bins`, `atomicAdd` whose RETURN value is the rank base (`warp_offsets[bin]`).
6. Inter-block communication inside one launch: decoupled look-back through `d_lookback` with volatile loads/stores,
   `__threadfence_block`, a `do { } while (value_j == 0)` spin-wait and a backwards loop with `break`; correctness relies
   on forward progress of earlier blocks (guaranteed by the atomic tile counter).
7. Data-dependent addresses and bounds: scatter `s.keys_out[ranks[u]]`, `d_keys_out[idx + s.global_offsets[Digit(key)]]`,
   `warp_histograms[Digit(key)]`, `s.bins[pass][bin]`, `d_lookback[block_idx * 256 + bin]` with `block_idx` from an
   atomic, look-back loop bound from `block_idx`, histogram grid-stride loop, strided `for (bin = lane; ...)` loops.
8. Integer / bit semantics: uint8 keys and output stores (narrow type), shifts and masks for the digit, look-back flag bits
   (`| 1 << 30`, `& ~(3 << 30)`, `1 << 31` into the sign bit), `~0` masks, `%`, unsigned wrap-around in offsets
   (`d_bins_in[bin] - offsets[u]`).
9. Early thread exit: `cuda::ptx::exit()` in the short-circuit path (after barriers), and `return` from a device function
   after a block-wide vote.
10. In-place read-modify-write: the exclusive sum kernel scans `d_bins` in place; `s.global_offsets[bin] += ...`;
    `ComputeOffsetsWarpUpsweep` reads and overwrites `warp_offsets`; shared-memory unions alias `keys_out` with the rank
    storage and `global_offsets` with `block_idx` (`reinterpret_cast` of `Uninitialized` storage).
11. Programmatic dependent launch: `cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion`; launches
    may overlap up to those points. The launch line cannot state PDL, nor per-launch scalar arguments (forcing 1-byte keys
    instead of fp32), nor one buffer bound to two parameters, nor a device-dependent grid.
12. Spec side: no sort primitive and no integer outputs (see Spec gaps). Even once lifted, the claim needs reasoning that a
    data-dependent scatter is a permutation equal to the counting characterization (prover / claim layer).

## NVRTC

`nvrtc_check.py` rejected the file as written (`exception specification is incompatible with that of previous
function "operator new(size_t, void *)"`, then `inline specifier allowed on function declarations only`,
one-argument `static_assert`, and `ptxas fatal: Unresolved extern function` for the bodiless stubs); it is now
accepted (c++17, sm_90). No statement of the inlined CUB code was edited. `meta.json` gets `"std": "c++17"`:
the upstream code uses inline variables (`inline constexpr int warp_threads`) and `static_assert` without a
message (Lemma's launcher compiles c++14 only, so the text waits for that dialect).

"Minimal declarations for calls that stay calls" (changes 10 and 11 above) is replaced by the real library:

- `cuda::std::countl_zero`, `popcount`, `to_address`, `min`, `max`, `plus<>`, `cuda::ceil_div`,
  `cuda::ptx::get_sreg_laneid` / `get_sreg_lanemask_le`: `<cuda/std/bit>`, `<cuda/std/functional>`,
  `<cuda/std/memory>`, `<cuda/std/__algorithm/min.h>`, `<cuda/std/__algorithm/max.h>`, `<cuda/cmath>`,
  `<cuda/ptx>` (CCCL 12.9 has no public `<cuda/std/algorithm>`).
- placement `operator new(unsigned long, void*)` declaration deleted (NVRTC predeclares it, hence the
  exception-specification error).
- the `BlockScan` class and `BlockScanAlgorithm` enum declarations replaced by `#include <cub/block/block_scan.cuh>`
  and `using cub::BlockScanAlgorithm; using cub::BLOCK_SCAN_RAKING; using cub::BLOCK_SCAN_RAKING_MEMOIZE;
  using cub::BLOCK_SCAN_WARP_SCANS;` (the kernel names the enum and its values at global scope; upstream names them
  from inside namespace cub). The two class uses are spelled as upstream: `cub::BlockScan<int, BLOCK_THREADS,
  InnerScanAlgorithm>` (block_radix_rank.cuh line 948) and `cub::BlockScan<OffsetT, BLOCK_THREADS>`
  (kernel_radix_sort.cuh line 604); the audit restored them from `::BlockScan<...>` (the flattening of namespace cub
  had changed the spelling) and dropped `using cub::BlockScan;`; the PTX is byte-identical. The placeholder `TempStorage` (`T storage[BlockDimX]`) is gone:
  the real `BlockScan<int, 512, BLOCK_SCAN_RAKING_MEMOIZE>::TempStorage` and `BlockScan<unsigned int,
  256>::TempStorage` are 16-byte aligned (checked with `static_assert(alignof(...) == 16)`), not 4-byte.
  Flag for the port owner: change 9's `Uninitialized<AgentRadixSortOnesweep::TempStorage_>` specialization
  keeps `DeviceWord = unsigned int` (chosen for 4-byte alignment) with `alignas(T) storage[WORDS]`; upstream's
  `UnitWord` may pick a wider word for a 16-byte-aligned type. Only the element type of the backing array
  changes, not what the kernel computes; left as is.
- `cuda::ptx::exit()`: the gate's CCCL (12.9) has no `exit` (it is in libcu++ at the pinned commit, behind
  `__cccl_ptx_isa >= 100`). Defined in the file exactly as upstream
  (`template <typename = void> ... void exit() { asm volatile("exit;" : : :); }`, generated/exit.h @ 9d7c10c8).
- `cudaGridDependencySynchronize()` / `cudaTriggerProgrammaticLaunchCompletion()` (what
  `_CCCL_PDL_GRID_DEPENDENCY_SYNC()` / `_CCCL_PDL_TRIGGER_NEXT_LAUNCH()` expand to; the call statements are
  as before): NVRTC does not see these functions unless `<cuda_device_runtime_api.h>` is included
  (`identifier "cudaGridDependencySynchronize" is undefined`), and an `extern "C"` declaration without a body is a
  ptxas error. The toolkit defines them there (lines 450 and 466 of CUDA 12.9: `asm volatile("griddepcontrol.
  launch_dependents;":::);` and `asm volatile("griddepcontrol.wait;":::"memory");`), but that header includes
  `crt/host_defines.h`, which the gate's include directories (runtime and CCCL) do not carry. So they are defined
  here as `__device__ inline` functions with the same two asm strings (and the same `"memory"` clobber on the wait).
  Audit check: with `nvidia/cuda_nvcc/include` (the `crt/` directory) added to the include path, a copy that
  replaces the two definitions by `#include <cuda_device_runtime_api.h>` is accepted and its PTX is byte-identical
  to this file's. Flag for review: this puts inline asm in two helper bodies the port wrote, not in an upstream
  statement; if the gate ever carries `crt/`, the real header replaces them.
