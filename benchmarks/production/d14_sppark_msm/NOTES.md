# d14_sppark_msm: sppark Pippenger MSM, bucket accumulation (`accumulate`), BLS12-381 G1

## Provenance

- Pinned source: `msm/pippenger.cuh` lines 145-223 (`accumulate`) of supranational/sppark @
  `08033103c14ff3c742e710b9463dde42acc0f058`.
- Other files at the same commit used for kernel.cu (raw copies in
  `/tmp/claude-0/s/887521186631/scratchpad/upstream/d14_sppark_msm/`):
  - `msm/pippenger.cuh` 18-25 (`WARP_SZ`, `asm`), 122-142 (`LARGE_L1_CODE_CACHE`, `ACCUMULATE_NTHREADS`,
    `MSM_NSTREAMS`); host side 347-385 (msm_t ctor: `wbits`, `nwins`, `d_buckets`, `d_hist`), 448-568 (`invoke`:
    batch, stride, `d_digits`, the cooperative launch at 515-518), 730-745 (`mult_pippenger`);
  - `poc/msm-cuda/cuda/pippenger.cu` (the instantiation: `point_t = jacobian_t<fp_t>`, `bucket_t = xyzz_t<fp_t>`,
    `affine_t = bucket_t::affine_t`, `scalar_t = fr_t`, BLS12-381);
  - `ff/bls12-381.hpp` 9-34 (device constants of F_p), 62-71 (`fp_mont`, `fp_t`);
  - `ff/mont_t.cuh` 12-17, 33-1220 (`mont_t`, the members reached; list below);
  - `ff/pow.hpp` 9, 50-75, 86 (`pow_byref(T&, int)`);
  - `ec/affine_t.hpp` 17-69 (`Affine_t`, device side); `ec/xyzz_t.hpp` 14-108, 344-542 (`xyzz_t`, device side);
  - `util/vec2d_t.hpp` 15-58; `util/gpu_t.cuh` 113-135 (`launch_coop`: blockDim 0 -> maxThreadsPerBlock);
  - `msm/sort.cuh` (read only, to establish what `digits` and `histogram` hold on entry).
- License: Apache-2.0 (sppark LICENSE, SPDX headers).

## What the kernel computes

Pippenger MSM: scalars are broken into nwins signed (Booth) windows of wbits bits (`breakdown`), each window's
nonzero digits are sorted by magnitude (`sort`), leaving per window y: `digits[y][j]` = point index | sign << 31,
listed bucket after bucket, and `histogram[y][x]` = end offset (inclusive prefix count) of bucket x (digit magnitude
x + 1). `accumulate` hands out (y, x) work items with a global atomic counter (`streams[sid]`), and for each bucket
adds its points (negated where the sign bit is set) into an xyzz-coordinate bucket with `xyzz_t::add(affine,
subtract)` (EFD madd-2008-s / mdbl-2008-s-1 with infinity and subtraction twists), over F_p with p the 381-bit
BLS12-381 prime (12 x 32-bit limbs, Montgomery form, PTX carry chains). Bucket (0, 0) and empty buckets are set to
infinity with `mem_t::inf()`, which zeroes only ZZZ and ZZ: their X and Y keep what the bucket memory held before
the launch. msm_t allocates `d_buckets` once (ctor, pippenger.cuh 369-375, `cudaMallocAsync`, not zeroed) and
reuses it for every batch and every invoke, so that is the previous MSM's (or previous batch's) bucket, not zero. The start offset of a bucket comes from the previous lane via
`shfl.sync.up` (inline PTX), or from `h[-1]` on lane 0. After the loop the grid synchronizes
(`cooperative_groups::this_grid().sync()`) and thread 0 of block 0 resets the counter for the next call.

## Instantiation and why

- BLS12-381 G1 (`poc/msm-cuda/cuda/pippenger.cu`, the only concrete instantiation shipped in the repo for this
  header): `bucket_t = xyzz_t<fp_t>`, `affine_h = Affine_t<fp_t>::mem_t`, `bucket_h = xyzz_t<fp_t>::mem_t`,
  `fp_t = mont_t<381, BLS12_381_P, BLS12_381_M0, BLS12_381_RR, BLS12_381_one, BLS12_381_Px8>`, `scalar_t = fr_t`
  (255 bits). There is no fp32 option: the kernel only exists for Montgomery field elements.
- Device build for sm_80+ (`__CUDA_ARCH__ >= 800`; the chosen device is sm_86, see Shapes): `LARGE_L1_CODE_CACHE = 1`, `ACCUMULATE_NTHREADS = 384`. With
  `sizeof(xyzz_t) = 192 > 128`, the `sizeof(bucket) <= 128 || LARGE_L1_CODE_CACHE` test selects `bucket.add`; it is
  kept as written (with `uadd` inlined too).
- `MSM_NSTREAMS = 8` (default), `sid = i & 1 = 0` (batch 1).

## Shapes

- npoints = 32: msm_t ctor gives `wbits = 10` (npoints <= 192: the smallest window upstream uses),
  `nwins = (255 - 1) / 10 + 1 = 26`, row size `1 << 9 = 512` buckets; invoke gives `lg_npoints = lg2(48) = 5`,
  `batch = 1`, `stride = 32` (a multiple of WARP_SZ). So digits 26 x 32, histogram 26 x 512, buckets 26 x 512
  (13312 work items, many warps per window, multi-point buckets for 32 points), points 32.
- Launch: `launch_coop(accumulate, {sm_count, 0})` -> grid = sm_count, block = maxThreadsPerBlock = 384
  (`__launch_bounds__(384)`), no dynamic shared memory. sm_count is device-dependent. **28** is chosen: an sm_86
  part with 28 SMs (e.g. RTX 3060), which keeps `__CUDA_ARCH__ >= 800` (LARGE_L1_CODE_CACHE = 1, block 384).
  28 x 384 = 10752 threads < 13312 items, so at least 2560 items (80 warp-sized chunks) must be taken by the
  in-loop warp-level `atomicAdd(&current, warp_sz)`: the work-stealing loop really runs. (The first port chose
  an A100, 108 x 384 = 41472 > 13312: there the in-loop atomicAdd returns an item in range only through
  scheduling races, so the stealing structure was essentially not exercised. Changed after review.)
  Which thread computes which (window, bucket) is NOT fixed: the block-level `atomicAdd(&current, 384)` of each
  block (thread 0, before its `__syncthreads`) and the warp-level `atomicAdd(&current, 32)` of warps that finished
  an item interleave on the same counter in whatever order the hardware schedules them. The only invariant is
  that every increment is a multiple of 32, so every warp receives 32 consecutive, 32-aligned items, which never
  straddle a 512-bucket row (needed by the `shfl.sync.up` start-offset trick); every item in [0, 13312) is handed
  out exactly once, and the items returned past 13312 end the loop.
- Spec: points_ [32, 2] real, digits [26, 32] index, histogram [26, 512] index, buckets_in [26, 512, 4] real (old
  bucket memory), ret [26, 512, 4] real (the same memory after the launch, `// lemma: update ret buckets_in`).

## Flattening changes (check against upstream)

1. Template instantiation (rule 1): `accumulate<bucket_t, affine_h>` written as a plain `__global__` function with
   `bucket_t -> xyzz_t`, `affine_t -> Affine_t`, `bucket_h -> xyzz_t::mem_t`, `affine_h -> Affine_t::mem_t`.
   `xyzz_t<fp_t, fp_t, nullptr>` and `Affine_t<fp_t, fp_t, nullptr>` written as plain classes (`field_t`, `field_h`
   -> `fp_t`); the template parameter `a4` (nullptr) became `static constexpr const fp_t* a4 = nullptr;` so the
   `if (a4 != nullptr)` branches stay as written. Their member templates `operator=(const affine_t&)`,
   `add(const affine_t&, bool)`, `uadd(const affine_t&, bool)` instantiated for `Affine_t`.
   `Affine_t::operator point_t()` (a member template) instantiated for `point_t = xyzz_t`; because `xyzz_t` is
   defined after `Affine_t`, it is declared in the class and defined after `xyzz_t` (body verbatim).
   Friend declarations `template<class, class H, const H*> friend class xyzz_t;` -> `friend class xyzz_t;`
   (the `jacobian_t` friend dropped: jacobian_t is not used).
2. NOT instantiated (kept a template, as close as possible): `mont_t` stays the class template it is upstream, with
   upstream's own `typedef mont_t<381, ...> fp_mont;` (bls12-381.hpp 62-64). Its non-template form is not valid
   C++: the nested `wide_t` holds `mont_t s[2]` in a union while `mont_t` is still incomplete, and member functions
   use the default argument `size_t n=n`, which only nvcc's lazy template instantiation tolerates.
   `pow_byref(T&, int)` and `vec2d_t<T>` also stay templates (vec2d_t is used with two element types).
3. `#if` / `#ifdef` resolved for the device build (rule 1): `__CUDA_ARCH__` branches of affine_t.hpp, xyzz_t.hpp,
   pippenger.cuh; `__GNUC__` -> `asm` = `__asm__ __volatile__`, `inline` = `__device__ __forceinline__` in mont_t
   (`__host__ __device__ __forceinline__` in pow.hpp); `#if 1` in `accumulate` (block-level `atomicAdd` start, the
   `#else` warp-level variant dropped); `#if 1` in mont_t (`cneg(bool)` in place, `#else` variant dropped);
   `# if 1` in `mul_by_1_row` (`mi = even[0] * M0;`, the asm variant dropped); `LARGE_L1_CODE_CACHE 1` /
   `ACCUMULATE_NTHREADS 384` (`__CUDA_ARCH__ >= 800`), `MSM_NSTREAMS 8`, `WARP_SZ 32` as `#define`s.
   The `#ifndef`/`#error` guards are dropped.
4. Inlined helpers (rule 2), bodies verbatim: `mont_t` members reached by the kernel: `nbits`, `bit_length`, `degree`,
   `mem_t`, `n`, the `static_assert`, `even`, `mul_n`, `cmad_n`, `cadd_n`, the whole nested `wide_t`, the private
   `operator uint32_t*` pair, `operator[]` x2, `len`, `mont_t()`, `+=`, `+`, `<<=`, `<<`, `-=`, `-`, `cneg(bool)`,
   static `cneg`, `madc_n_rshift`, `mad_n_redc`, `operator*` (both `N%32` branches kept), `*=`, `sqr`, `^=(int)`,
   `^(int)`, `one()`, `one(int)`, `is_zero()`, `is_zero(a)`, `zero`, `czero`, `csel`, `mul_by_1_row`, `mul_by_1`,
   `final_sub`, `final_subc`. Dropped as not reached: `mont_t(const uint32_t*)`, the variadic constructor, `store`,
   `>>=`, `>>`, `operator-()`, `abs`, `^=(uint32_t)`, `^(uint32_t)`, both `operator()`, `sqr(a)`, `to`, `from`,
   `is_one`, `dot_n_redc`, `dot_product`, `shfl`, `shfl_xor`, the inversion machinery, `reciprocal`, `/`, `/=`,
   `shfl_bfly`. `pow_byref(T&, unsigned)` and `pow_byval` dropped (not reached); `assert(p >= 2)` in
   `pow_byref(T&, int)` removed (rule 5). `fp_t` verbatim (incl. its variadic constructor). `xyzz_t` members kept:
   fields, `degree`, constructors, `mem_t` (its `operator xyzz_t`, `operator=`, `inf`), `operator=(affine)`,
   device `is_inf`, `inf`, `cneg`, `add(affine)`, `uadd(affine)`; dropped: `operator=(const mem_t&)`,
   `operator affine_t` (host), `operator jacobian_t`, host `is_inf`, `prefetch`, `add(xyzz_t)`, `uadd(xyzz_t)`.
   `Affine_t` kept: fields, both constructors, device `is_inf`, `cneg`, the conversion, `mem_t`; dropped: host
   `is_inf`, the `==`/`!=` operators, `Affine_inf_t`. `vec2d_t`: the device constructor and `operator[]` (host-only
   members are not compiled for the device). F_p constants `BLS12_381_P`, `RR`, `one`, `Px8`, `M0` verbatim with
   `TO_CUDA_T`; the fr_t constants dropped.
5. Scalar parameters (rule 3): `nwins` -> `const uint32_t nwins = 26;`, `sid` -> `const uint32_t sid = 0;`,
   `wbits` -> `uint32_t wbits = 10;` NOT const, because the kernel mutates it (`1U<<--wbits`); a const local
   would not compile. Parameter `buckets_` renamed `buckets_in` (the spec input holding the old bucket memory;
   `ret` is that memory after the launch, `// lemma: update ret buckets_in`; the first port named it `ret`); `points_`, `digits`, `histogram` keep
   their names (spec inputs). `digits` and `histogram` stay `vec2d_t<uint32_t>` passed by value, as upstream.
6. `cooperative_groups::this_grid().sync()` stays a call: minimal declarations of `grid_group::sync` and
   `this_grid` added. `atomicAdd`, `__shfl_sync`, `__syncthreads`, `uint4`, `%laneid` / `shfl.sync.up` inline PTX
   and all mont_t PTX stay exactly as written (NVRTC provides the intrinsics; Lemma's prelude does not).
7. `#include <cuda.h>`, `<cooperative_groups.h>`, `<cassert>`, the util includes replaced by `<cstddef>`,
   `<cstdint>` and the declarations above; host code (msm_t, breakdown/sort/batch_addition/integrate kernels,
   explicit instantiations) removed (rule 5). `namespace bls12_381 { ... }` around the `fp_mont` / `fp_t`
   typedefs (bls12-381.hpp) was dropped, so `fp_t` is unqualified. `vec2d_t` members not compiled for the device
   (host constructors, copy/assignment, `operator void*`) and the unreached device members (the 3-argument
   constructor, `x()`, `y()`) are dropped.
8. Added `// lemma:` lines (rule 4): shapes of points_, digits, histogram, buckets_in, ret;
   `update ret buckets_in`; `launch accumulate grid 28 block 384` (grid = sm_count of the chosen sm_86 device).

The flattened file was checked to compile with clang 18 (CUDA device, sm_80) on a scratch copy where only clang's
own incompatibilities with this upstream code were patched (`%name` PTX registers -> `%%name`, `size_t n=n` ->
`size_t n=mont_t::n`): it compiles to PTX with the carry-chain arithmetic, the atomics and the barrier.

## Spec (spec.py) and spec gaps

The spec takes the old bucket memory `buckets_in` as an input. For bucket (0, 0) and every empty bucket the
output is `(old X, old Y, 0, 0)` (what `inf()` leaves); for every other bucket it is the bucket's points added in
list order (bucket x = entries
histogram[y][x-1] .. histogram[y][x] - 1, written as "histogram[y][x] > j and every earlier bucket has ended by j"),
in sppark's xyzz representation via the madd-2008-s / mdbl-2008-s-1 formulas with the library's infinity and
subtraction conventions, as a 32-step recurrence (one step per digit position). Checked numerically (float64,
LEMMA_DTYPE=float64, scratch script): for points on the real curve y^2 = x^3 + 4, X/ZZ and Y/ZZZ of every one of the
13312 buckets equal the affine chord-and-tangent sum of the bucket's signed points (including doubling and
cancellation cases with duplicated / negated points), and bucket (0, 0) and empty buckets are at infinity.
After the review fix, a second scratch check (float64) compared all 26 x 512 x 4 outputs with a direct real-number
simulation of the kernel's own control flow (bucket ranges from `h[-1]` .. `h[0]`, the first point via
`operator point_t` + `cneg`, then `xyzz_t::add` case by case, `inf()` = zero ZZZ/ZZ and keep X/Y of the old
memory): maximum difference 0.0. Under the default LEMMA_DTYPE=float32 one of the 13312 sample buckets evaluates
to a non-finite value (coordinates reach about 1e15 after 4 additions, and intermediate products of branches that
are computed and then multiplied by 0 overflow); this affects only the sample evaluation, not the trace.
The kernel itself cannot be run here (no GPU), and it works over F_p, not the reals.

Gaps (what Lemma lacks):
- **Finite-field / big-integer arithmetic.** An F_p element is 12 uint32 limbs in Montgomery form, multiplied with
  `mad.lo.cc`/`madc.hi.cc` carry chains, Montgomery reduction (`M0`), conditional final subtraction. The spec models
  an element as one real and F_p arithmetic as real arithmetic, so even the shapes differ (kernel: 48 uint32 per
  bucket; spec: 4 reals). Lemma would need a modular-integer (or abstract field) value type, limb-level
  integer semantics with carries, and a proof that the limb code implements F_p operations.
- **Projective equivalence.** The mathematical result is a group element; xyzz coordinates are not unique. The
  spec therefore fixes the representation by the library's formulas (close to the kernel by necessity). Lemma
  cannot state "equal up to (X, Y, ZZZ, ZZ) ~ (l^2 X, l^3 Y, l^3 ZZZ, l^2 ZZ)" nor an elliptic-curve group sum.
- **Equality tests on field elements.** `is_zero` is exact on F_p; the spec writes x == 0 as
  1 - step(x) - step(-x) over the reals and selects branches arithmetically.
- **Bit fields.** `digit & 0x7fffffff`, `digit >> 31` are written as `% 2^31`, `// 2^31` of an index input.
- **Read-modify-write of the bucket memory.** For empty buckets and bucket (0, 0) the kernel writes only
  ZZZ = ZZ = 0; X and Y keep what `d_buckets` held (the previous MSM's buckets, or uninitialized memory on the
  first call). The spec models this honestly: `buckets_in` is an input, X and Y pass through, and
  `// lemma: update ret buckets_in` declares ret to be that memory. Lemma's `update` form, however, only covers a
  launch that replaces ONE row at a data position and reads nothing from the buffer; here the kernel writes all
  13312 rows, two of the four components of a data-dependent subset of them only. So the claim the spec states
  is right, but the reader's update form cannot express it (recorded as a blocker).
- **Data-dependent loop.** Upstream's per-bucket `while (--len)` runs for a data-dependent count; the spec folds
  over all 32 positions with a membership mask.

## Baseline verdict

`python benchmarks/production/run.py d14_sppark_msm -v --timeout 300`: **refused, 1.5 s, stage front-end** (first port); after the review fixes (buckets_in, grid 28) again **refused, 1.7 s, stage front-end**, same first failure.
The spec traces. First failure:

    candidate rejected by the front-end: no string literals

(the inline PTX `asm("...")` strings, first in `mul_n`, and the `static_assert` message).

Further failures, found on throw-away probe copies in the scratch directory (never in kernel.cu), each probe removing
only the previous obstacle (macros expanded with `clang -E`, asm statements deleted): `the name '__constant__' is
reserved` (then `__align__`, `__host__`, `__launch_bounds__`, `__shfl_sync`, `asm`); clang's
`default argument references parameter 'n'` (upstream's `size_t n=n`); `unknown type name 'uint4'` (and
`atomicAdd`: not in Lemma's prelude); then `only function definitions may appear at the top level, found
TypedefDecl`. The kernel is built from class templates, nested classes, unions, operator overloading, namespaces
and typedefs, so the probes stop there.

## Blockers (whole kernel, not just the first failure)

1. Inline PTX everywhere: all F_p arithmetic is `asm` with carry flags (`add.cc`/`addc`, `sub.cc`/`subc`,
   `mad.lo.cc`/`madc.hi.cc`, `mul.lo`/`mul.hi`), predicate registers across separate `asm` statements
   (`{ .reg.pred %top; ...` opened in one statement, closed in another), `selp`, `@%flag mov`; `%laneid` and
   `shfl.sync.up.b32` with a predicate in `accumulate`. Lemma would need a PTX semantics (carry flag as state).
2. Integer / bit semantics: uint32 limbs, 64-bit wrap-around products, `|`, `^`, `&`, shifts, `0x7fffffff` masks,
   sign bit in bit 31, `x >> wbits`, `x &= (1U << wbits) - 1`, uint4 / uint64_t stores in `zero()`, Montgomery
   reduction modulo 2^32.
3. C++ structure: class templates with non-type template parameters (arrays, a reference), nested classes, an
   anonymous union, operator overloading (`*`, `^`, `-=`, `<<`, conversions), constructors, member templates,
   friend functions, `reinterpret_cast` of a `__constant__` array to a class, namespaces, typedefs, static
   constexpr members, macros redefined and undefined (`#define PPP P`, `#undef`), `#pragma unroll 1`.
4. Atomics and dynamic work distribution: `atomicAdd(&current, ...)` on a function-scope `static __device__`
   counter hands out (window, bucket) items; which thread computes which bucket depends on the schedule.
5. Warp shuffles: `__shfl_sync` broadcast of the next work item, `shfl.sync.up` for the bucket start offset (only
   correct because 32 consecutive items never cross a 512-bucket row except at lane 0).
6. Grid-wide synchronization: `cooperative_groups::this_grid().sync()` (cooperative launch), then a write to the
   global counter by thread 0 of block 0; the launch line cannot state a cooperative launch.
7. Data-dependent bounds and addresses: `histogram[y][x]` gives each bucket's start and length (`h[-1]`), the
   `while (--len)` loop count, `digits[y][idx]` positions, `points[digit & 0x7fffffff]` gathers.
8. While loops: the outer work-stealing `while (x < (nwins << wbits))` and the inner `while (--len)`, plus
   `do { } while` loops in `pow_byref` and `uadd` with `switch` state machines (reached only through the constant
   `sizeof(bucket) <= 128 || LARGE_L1_CODE_CACHE` test and `p == 2` in `operator^`).
9. Partial writes / in-place update: empty buckets and bucket (0, 0) get only ZZZ and ZZ written (`inf()`), X and
   Y keep the old memory. The spec takes the old memory as `buckets_in` with `// lemma: update ret buckets_in`, but
   Lemma's update form covers only one-row replacement at a data position; a whole-buffer, data-dependent partial
   write needs a general in/out (read-modify-write) semantics in the lifter and claim layer.
10. Spec side (see gaps): no F_p, no elliptic-curve group, no projective equivalence; even with a perfect reader the
    claim would need a proof that limb-level Montgomery arithmetic implements field operations and that the
    resulting xyzz coordinates match (claim/semantics layer).
11. Input preconditions that cannot be stated. The kernel is correct only if every histogram row is non-decreasing
    (an inclusive prefix count, as `sort` in msm/sort.cuh produces), `histogram[y][511] <= 32` (the digits row
    stride), and every `digit & 0x7fffffff < npoints`. On a decreasing row `len -= idx` wraps around and
    `while (--len)` runs about 2^32 times reading digits and points out of bounds. The spec's membership formula
    ("histogram[y][x] > j and every earlier bucket has ended by j") agrees with the kernel's [h[x-1], h[x]) range
    only on monotone rows. Lemma has no way to assume input preconditions (claim/semantics layer).
12. Persistent hidden device state: `static __device__ uint32_t streams[MSM_NSTREAMS]` is a function-scope global
    outside every spec buffer. The kernel is correct only if `streams[sid]` is 0 on entry (static zero
    initialization, or the previous launch's reset) and it writes 0 back after the grid barrier (thread 0 of
    block 0). It is a hidden input and output with a cross-launch invariant the launch model cannot state.
13. Montgomery representation of constants: `fp_t::one()` is R mod p (`BLS12_381_one`), not 1, and `one(int)`
    selects it with `selp`; `xyzz_t{X, Y, inf}` sets ZZZ = ZZ = one(). Even with a field-element type, the spec's
    1 corresponds to the Montgomery image, so the claim needs the to/from-Montgomery map on every coordinate.
14. Schedule-dependent work assignment: correctness needs, over every interleaving of the block-level (+384) and
    warp-level (+32) atomics, that each item in [0, 13312) is handed out exactly once and that every warp's 32
    items are 32-aligned (so lane 0 is the only lane whose `shfl.sync.up` predecessor is in another row, and it
    reads `h[-1]` instead). A reader has to prove this invariant, not just model atomics.

## Review fixes (second pass)

All four must-fix items of the adversarial review were checked against the pinned upstream and applied:
1. X/Y of infinity-only buckets: confirmed (`mem_t::inf()` = `ZZZ.zero(); ZZ.zero();`, xyzz_t.hpp 50; `d_buckets`
   allocated once in the ctor and reused by every invoke/batch). Spec now takes `buckets_in` and passes X/Y
   through; kernel parameter renamed `buckets_in`; `// lemma: update ret buckets_in` added.
2. Grid: confirmed (108 x 384 > 13312 makes the in-loop stealing race-only). Now grid 28 (sm_86, 28 SMs).
3. Shapes text about the order of atomics corrected (see Shapes).
4. Missed blockers 11-14 added; all four are real.

## NVRTC

Still rejected by `nvrtc_check.py` (status: needs-statement-change). Scaffolding applied (nothing in a
statement or declaration of upstream code was edited):

- `#include <cstddef>` / `<cstdint>` removed: `typedef unsigned int uint32_t;` (the only fixed-width integer
  named; `size_t` is built in).
- The port's bodiless `cooperative_groups::grid_group` / `this_grid()` stub replaced by the real
  `#include <cooperative_groups.h>` (`this_grid().sync()` compiles through ptxas in a probe kernel).
- `#define __asm__ asm` / `#define __volatile__ volatile` ahead of pippenger.cuh's own
  `# define asm __asm__ __volatile__` (upstream, kept): NVRTC does not know the GCC spellings of the keywords.

What NVRTC still rejects, all of it upstream text of ff/mont_t.cuh (compiled by nvcc, whose EDG front end is in
GNU mode and accepts these; NVRTC does not). Probing in a scratch copy shows these are the only blockers:

1. `size_t n=n)` in the default argument of `mul_n`, `cmad_n`, `cadd_n` and `mad_row` (kernel.cu lines 152, 161,
   173, 203): `error: a parameter is not allowed`. The default is meant to be the static member `n`;
   `size_t n=mont_t::n` is accepted.
2. `mont_t s[2];` in the anonymous union of `class wide_t` (line 185): `error: incomplete type
   "mont_t<N, MOD, M0, RR, ONE, MODx> [2]" is not allowed` (member array of the still incomplete enclosing
   class template). No scaffolding can add a definition of it.
3. `template<typename... Ts> constexpr fp_t(Ts... a)  : fp_mont{a...} {}` (line 599): `A function without
   execution space annotations ... is considered a host function, and host functions are not allowed in JIT
   mode` (upstream relies on nvcc `--expt-relaxed-constexpr`); `__device__ constexpr fp_t(...)` is accepted.

Item 2 has no declaration-only fix, so the file cannot be accepted without editing upstream text.
