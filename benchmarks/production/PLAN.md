# Lemma verifier work plan from the 57-kernel production baseline

## 0. Headline

- **All 57 kernels were refused at the front end, and none reached the lifter body.** That includes the pilot `vllm-silu-and-mul`, whose first failure is that `__ldg` is a reserved name. So every number below is an estimate from the blocker lists and NOTES.md, not from measured proof attempts.
- The first-failure causes are mostly lexical or preprocessor:
  - no comment stripping before the screen (apostrophes, quotes and non-ASCII characters in comments, and backslashes);
  - `#include`;
  - reserved names (`__restrict__`, `__host__`, `__ldg`, `__launch_bounds__`);
  - top-level non-function declarations.
  None of these is semantic, but one shared front-end wave is a precondition for everything else.
- **Estimated kernels fully provable, cumulative, if the items are done in order:**

  | After wave | Kernels | Total |
  |---|---|---|
  | 1 | silu | 1 |
  | 2 | depthwise | 2 |
  | 3 | rotary | 3 |
  | 4 | rmsnorm, openfold-softmax, torch-softmax, adamw | 7 |
  | 5 | groupnorm, layernorm, layernorm-bwd | 10 |
  | 6 | index-add, pyg-scatter-segment | 12 |
  | 7 | torchsparse, embeddingbag, pyg-spmm, reshape-and-cache, nll-bwd | 17 |
  | 8 | cumsum, causal-conv1d, q04 | 20 |
  | 9 | q01, q02, q03 (needs spec rewrites) | 23 |
  | 10 | q10, q12, paged-attention, custom-allreduce | ~27 |

- About 30 kernels stay long-term or gap-blocked: tensor cores, async copy and TMA, CuTe/CUTLASS internals, inter-block spinning, RNG and distributional claims, finite fields, sorting and selection, and data-dependent floor gathers.
- Layer key used below:
  - **T2-L**: lifter or front end (`clang.py`, `libclang_tree.py`, `kernels.py`, `ipoly.py`). Trusted, so maintainer review is required.
  - **T2-C**: claim, `verify.py`, launcher or `gpu.py`. Trusted.
  - **T1**: prover (`autoprove.py`, `algebra.py`, `sumproof.py`, `recur.py`, `Lemmas.bend`). Bend-checked and fast-tracked, and needs a `tests/false_negatives` regression.
  - **SPEC**: `lemma/nn`, `core` front end.
- **Generic mutation rule for all T2 items:** each new construct gets a pair in `tests/test_reader_soundness.py`:
  - the faithful kernel, which must prove;
  - a one-token mutant that changes what the GPU computes, which must be refused or must fail the proof.

  The mutants listed per item are the minimum set.

---

## 1. Work items, in recommended order

### Wave 1: front-end floor (on the path of all 57 kernels)

**I1. Screen comment-stripped tokens, not raw text** (T2-L, `clang.screen`)
- **What Lemma must learn:**
  - Run the character-literal, string-literal, non-ASCII and backslash checks on the token stream, after comments are removed by a real C lexer.
  - Allow string literals only in `static_assert` (fold it, and require it to be true), in `extern "C"`, and in `asm` (see I21).
  - Allow `#pragma unroll` with an integer or macro argument.
- **Soundness risk:**
  - A `//` comment that ends in a backslash swallows the next line in C. If the comment is stripped by regex, the lifter would read code that NVRTC never compiles.
  - Comment stripping must follow C translation phases: line splicing happens before comments are removed.
- **Mutation tests:**
  - `// note \` followed by `ret[i] = 0.f;`: the store must not appear in the lift.
  - A string containing `//` inside `static_assert`.
  - `/* */` around `#pragma`, as in the existing test for Francesco215/lemma#14.
- **Critical for:** first failure of about 25 kernels, for example groupnorm, layernorm, mamba, causal-conv1d, gsplat-*, q01/q02, topk-softmax, allreduce, sampling, d01, d03, d04, d05, rmsnorm/reshape (non-ASCII `≤`).
- **Dependencies:** none. **Kernels proved by itself:** 0.

**I2. Prelude and qualifier extension** (T2-L for `clang.py` PRELUDE; T2-C for launcher element types)
- **Standard headers:** accept and blank `#include <cstdint|stdint.h|cstddef|cfloat|float.h|climits|cmath|type_traits|utility|limits>`. The prelude declares the needed typedefs. Never let clang read host headers that NVRTC would not read.
- **Integer types:**
  - `int64_t`/`long long`, `uint32_t`, `uint64_t`, `size_t`, `uintptr_t`, each with its own range.
  - The current single INT_MAX check becomes a per-type maximum.
  - Narrowing from int64 to int is accepted only when proved in range.
- **int64 index buffers:** `const int64_t*`. The launcher must allocate 8-byte elements. Today gsplat-bwd would read int32 memory through an int64 pointer.
- **No-op qualifiers:**
  - `__restrict__` on any pointee and in any position, including the kernel head with `__launch_bounds__`.
  - `__inline__`, `__forceinline__`, `__host__`, `__launch_bounds__(…)`, `__align__`/`alignas`, `static`/`inline` device functions, `[[maybe_unused]]`.
- **Builtins read as existing operations:**
  - `__ldg(p)` and unary `*p` read as `p[0]`;
  - `rsqrtf` read as `1/sqrtf`;
  - `__expf`, `__logf`, `__fdividef`, `std::exp`, `std::sqrt`, `std::fma`, `::pow` (see I23);
  - `max`/`min` float overloads read as fmaxf/fminf, and int overloads as integer max/min;
  - `warpSize` = 32, `FLT_MAX`.
- **Soundness risks:**
  - `__ldg` is only valid on memory that is read-only for the whole launch. Refuse `__ldg` on any buffer the same launch stores to, or that an update line aliases.
  - `__restrict__` lets NVRTC reorder accesses, so refuse it on two parameters that may alias. This happens under `// lemma: update OUT IN` when both appear.
- **Mutation tests:**
  - `__ldg` on a buffer written earlier in the same launch must be refused.
  - An int64 product that exceeds INT32 but stays under INT64 must be accepted when typed int64 and refused when typed int.
  - `__restrict__` on both aliases of an update pair must be refused.
- **Critical for:** essentially all 57 (silu, rotary, pyg-spmm, q04 first failure `__ldg`; openfold `__int_as_float`/`__inline__`; nms `__host__`).
- **Dependencies:** I1. **Kernels proved by itself:** 0.

**I3. C++ flattening, part A: declarations and constant folding** (T2-L)
- **What Lemma must learn:**
  - Top-level `typedef`/`using`, `namespace` (qualified names), `enum`/`enum class`, `constexpr` globals and functions (evaluated), `static_cast`/functional casts, `auto`, in-body `using`.
  - Default arguments, the comma operator in `for`, chained assignment.
  - Definite-assignment analysis, for an uninitialised local assigned in both arms of an `if`.
  - Fold uniform compile-time conditions (`bool` constants, enum compares, `sizeof`, `nullptr` locals, `if constexpr`-like resolved ternaries). The dead arm is parsed but not lifted, so `__hadd2` or dead PTX in a constant-false arm does not block.
- **Soundness risk:** a branch folded on a value that is not actually constant, such as a non-const `bool` parameter. Only fold `const` locals with literal initialisers and `constexpr`.
- **Mutation tests:**
  - Make the condition a runtime `bool` parameter: it must be refused, or both arms must be lifted.
  - A dead arm that would store out of bounds must be ignored only when the fold is proved.
- **Critical for:** silu (`using`), depthwise (bool, alias), torchsparse (`isfloat`, uninitialised i/j), embeddingbag (enum class, nullptr), softmax, roi_align, d04, and most others.
- **Dependencies:** I2. **Kernels proved by itself:** 0.

**I4. C++ flattening, part B: aggregates and references** (T2-L)
- **What Lemma must learn:**
  - Scalar replacement of aggregates: struct locals, member arrays (`x.elts[j]`, `val[4]`), brace-init, whole-struct copy, structs passed and returned by value and by reference, `static constexpr` members.
  - Non-virtual member functions, `operator()`, `operator[]`, and constructors, all inlined.
  - Functor objects, including `std::plus`, `cuda::maximum<>` and user `Max_float`.
  - Lambdas with by-reference capture, inlined at the call.
  - `T&` parameters as out-parameters, and structured bindings and `std::pair` under `-std=c++17`.
  - Thread-local multi-dimensional arrays and non-float element arrays (`float r[4][4]`, `unsigned char b[16]`, `int a[32]`).
  - By-value struct kernel parameters whose fields are a buffer pointer plus launch-constant integers (PackedTensorAccessor32, TensorInfo, the FusedOptimizer metadata table), folded per block.
- **Soundness risks:**
  - Aliasing through references: a reference to an array element passed and written twice.
  - Order of evaluation.
  - Struct layout assumptions when combined with `reinterpret_cast` (leave those to I6).
- **Mutation tests:**
  - An out-parameter written in a callee and then read: swap the parameter order.
  - A lambda capturing by value versus by reference, where the result must differ.
  - A struct copy followed by a mutation of the original.
- **Critical for:** silu (PackedVec), rmsnorm (lambdas), groupnorm and layernorm (Welford struct), depthwise (accessor), index-add (TensorInfo), pyg-scatter-segment, adamw (functor, metadata), d03 (`float&` out-parameters), reshape-and-cache (functors).
- **Dependencies:** I3. **Kernels proved by itself:** 0.

**I5. Pointer values** (T2-L)
- **What Lemma must learn:**
  - Pointer locals and reassignment (`in += k`, `src += idx_offset`).
  - Pointer arguments with thread-dependent offsets passed to device functions.
  - `void*`/`char*` to element-type casts with known byte offsets.
  - Null tests: a bound buffer is non-null; a literal or `nullptr` local is null.
- **Soundness risk:** a pointer offset carried across a loop, which needs induction (the deform-conv case). Accept it only as an affine function of the loop counters.
- **Mutation test:** a pointer bumped in only one branch arm must give per-path offsets.
- **Critical for:** silu, rmsnorm, rotary, softmax, causal-conv1d, mamba, d03, adamw.
- **Dependencies:** I3. **Kernels proved by itself:** 0.

**I6. Typed vector memory moves** (T2-L)
- **What Lemma must learn:**
  - Generalise the `float4` read rule to loads and stores of `float2`, `float4`, `int4`/`uint4` and `struct alignas(N){T v[k]}` through `reinterpret_cast`, to and from global, shared and local memory.
  - Semantics are a bit-preserving copy lane by lane. An int4 of floats is 4 floats; an int4 of halves is 8 halves.
  - Obligation: the byte address is a multiple of the vector size, with each buffer base aligned to 256 bytes by the launcher.
- **Soundness risk:** wrong lane order, or a misaligned offset (the GPU faults, or silently on some paths).
- **Mutation tests:**
  - Offset `i*4+1` must be refused.
  - A store of `.y` into lane 0 must fail.
  - An int4 copy of halves read as 4 lanes must fail.
- **Critical for:** silu (ld128/st128), rmsnorm, groupnorm, layernorm, d03, adamw, q04, causal-conv1d, reshape-and-cache, d04.
- **Dependencies:** I4, I5. **Kernels proved by itself:** 0.

**P1. Constant simplification** (T1)
- **What Lemma must learn:** `x*1`, `x+0`, `x/c` = `x*(1/c)` when `1/c` is exact (`/8` against `*0.125`), `1/sqrt` written as `recip(sqrt)`, and expansion of constant-bound sums against unrolled spec terms (depthwise's 6-term window).
- **Risk:** none for soundness (Bend-checked). Negative test: `x/3` must not equal `x*0.33333334`.
- **Critical for:** silu, rmsnorm, depthwise, fbgemm.
- **Dependencies:** none.
- **Unlock: vllm-silu-and-mul proved. Total 1.**

### Wave 2

**I7. Loop and thread-split generalization** (T2-L)
- **What Lemma must learn:**
  - Grid-stride and block-stride loops with a separate counter or a comma increment, with bounds that are launch constants or runtime-constant locals (one iteration when grid*block >= n).
  - Halving and doubling counters (`offset /= 2`, `i <<= 1`) and decreasing loops, all unrolled when the trip count is constant.
  - `break`/`continue` whose condition is thread-uniform or a function of the position.
  - Thread-dependent trip counts (ragged per-lane chunks).
  - Composite position conditions (`blockIdx.x*K + threadIdx.x/W < n`, `index / c < n_k`) and lane splits inside inlined calls (rotary).
  - `a - (a/b)*b` read as `a % b`, so it is not "a subtraction that may go below zero".
- **Soundness risk:** wrong trip count when a bound is not truly constant; a split that drops threads.
- **Mutation tests:** an off-by-one bound (`<=`) must fail; a stride of `blockDim.x+1` must be refused or fail.
- **Critical for:** depthwise, softmax, openfold, rotary, embeddingbag, torchsparse, index-add, topk.
- **Dependencies:** I3.

**I8 (lite). Signed index subexpressions that fold** (T2-L, `ipoly`)
- Recognise `x - (x/w)*w` and constant padding of 0. Full signed integers are I16.
- **Unlock: torch-depthwise** at padding 0, with P1 (constant-sum expansion). **Total 2.**

### Wave 3

**I9. In-place elementwise update and piecewise outputs** (T2-C and T2-L)
- **What Lemma must learn:**
  - Generalise `// lemma: update OUT IN` to "OUT is IN's memory after the launch". Each element of IN may be read and then written only by the thread that owns it, or reads must be separated from foreign writes by a barrier.
  - Several stores whose index sets partition one output, for example rotary's x and y halves. Disjointness and coverage are discharged by `ipoly`.
- **Soundness risk:** a read-after-write race across threads.
- **Mutation tests:**
  - A thread reads `x[i+1]` before another thread writes it (no barrier): must be refused.
  - Two stores with overlapping index sets: must be refused ("repeats elements").
  - Stores whose union misses an element: refused.
- **Critical for:** rotary, openfold-softmax, adamw (6 in-place outputs).
- **Dependencies:** I5, I7.
- Rotary also needs a T1 claim match of the spec's `select(half==0, o1, o2)` cat against two stores.
- **Unlock: vllm-rotary. Total 3.**

### Wave 4: reductions and collectives

**I10. Launch geometry** (T2-L, launch grammar)
- **What Lemma must learn:** `grid dim3(x,y,z) block dim3(x,y,z) smem N`; `threadIdx.y/z`, `blockIdx.y/z`, `gridDim.*`; linear thread id = x + X*(y + Y*z); warp = linear/32; dynamic `extern __shared__` of size N, reinterpreted with byte offsets.
- **Soundness risk:** today a 2-D block written as `block 128` reads `threadIdx.y = 0`, which is a different program. Refuse any kernel that mentions `.y`/`.z` unless the launch states them.
- **Mutation tests:** swap X and Y (`dim3(4,32)`): must fail; an smem size smaller than the carve-up: must be refused.
- **Critical for:** softmax, layernorm, d03, embeddingbag, cumsum, causal-conv1d, q12, d11, fbgemm, topk, rnnt, flashinfer-decode (whose launch line already uses this form and currently falls to the legacy reader).
- **Dependencies:** I2.

**I11. Alignment dispatch and power-of-two bit ops** (T2-L and T2-C)
- **What Lemma must learn:**
  - Read `x & (2^k-1)` as `x % 2^k`, `x | y` with disjoint bit fields as `+`, and shifts by constants or counters.
  - `reinterpret_cast<uintptr_t>(p)` gives the address: base, known to be 256-byte aligned, plus a byte offset. This folds `can_vec` and `prefix_elems` to constants for the vectorize_with_alignment helpers.
- **Soundness risk:** the theorem is conditional on base alignment. The launcher must guarantee and assert it, and sub-views must never be passed.
- **Mutation test:** a shape whose row stride is not a multiple of 4 floats (hidden 6) forces the prefix and tail paths; a bug planted only in the prefix path must then be caught.
- **Critical for:** rmsnorm, reshape-and-cache, q01, q02, adamw (`% 16` alignment check), cumsum (`|`), q04 (nibbles).
- **Dependencies:** I5.

**I12. Warp collectives** (T2-L)
- **What Lemma must learn:**
  - `__shfl_xor_sync`, `__shfl_down_sync`, `__shfl_up_sync`, `__shfl_sync(v, src, width)`.
  - Semantics: the value of expression v on lane `lane ^ m`, `lane + d` (own value when out of the width segment), `lane - d`, or `src mod width`.
  - Implement this as substitution of the other lane's position into v's lifted expression. That fits the "one symbolic thread" reader.
  - Also `__syncwarp`, `__reduce_add_sync` (integers) and `__ballot_sync` (later).
- **Soundness risks:**
  - The source lane has returned or diverged: undefined.
  - Mask or width mismatch.
  - A value computed under a lane-dependent branch.
- **Mutation tests:**
  - A shuffle after an early `return` taken by some lanes: refused.
  - Butterfly offsets {16,8,8,2,1}: must fail.
  - Width 16 used as 32: must fail.
  - shfl_down from lane 31 must read its own value, not 0.
- **Critical for:** softmax, openfold, groupnorm, layernorm, d03, pyg-spmm, q10, q12, d11, flashinfer-decode, topk, rnnt, fa2.
- **Dependencies:** I7, I10.

**I13. Block collectives and barrier placement** (T2-L)
- **What Lemma must learn:**
  - A scalar `__shared__` written by lane 0 under `if (threadIdx.x==0)`, then broadcast after `__syncthreads`.
  - Outputs stored only by lane 0.
  - `__syncthreads` inside inlined device functions, under uniform branches, and inside loops with a constant trip count (unrolled into phases).
  - Trusted models:
    - CUB `BlockReduce::Reduce/Sum(x, op, num_valid)`: lane 0 gets the reduction over the first min(num_valid, threads) lanes. num_valid >= threads means a full tile.
    - CUB `WarpReduce::Sum`: lane 0 gets the warp sum.
    - `cg::this_thread_block().sync()` and the thread_index/group_index forms.
- **Soundness risks:**
  - Barrier divergence: the condition must be proved block-uniform.
  - Reading a CUB result outside lane 0.
  - TempStorage layout invented by the porter (q01 note): the model must key on the call, never on the stub's layout.
- **Mutation tests:**
  - A barrier under `if (threadIdx.x < 16)`: refused.
  - A BlockReduce result stored from lane 1: refused.
  - num_valid = 17 with 32 lanes: lanes 17..31 must not contribute.
- **Critical for:** rmsnorm, q01, q03, q04, groupnorm/layernorm (dead or live BlockReduce), d03, cumsum, causal-conv1d, d11, q12.
- **Dependencies:** I4, I12.

**I14. Minimal extended reals and unreachable float guards** (T2-C)
- **What Lemma must learn:**
  - `-inf` (CUDART_INF_F, `-numeric_limits::infinity()`, `-INFINITY`) allowed only as the identity of max and as padding.
  - `exp(-inf - m) = 0`, and `max(-inf, x) = x`.
  - A float-equality guard (`sum == 0 ? NaN : …`, `absmax == 0 ? 0 : …`) read as a select. It is accepted only if the spec has the same guard (see S3), or the guarded arm is proved unreachable (sum of exps > 0 needs a positivity fact).
- **Soundness risk:** any other arithmetic on infinities (`-inf - -inf`).
- **Mutation tests:** `-inf` used as the identity of a sum must be refused; a guard comparing with `1` instead of `0` must fail.
- **Critical for:** softmax, openfold, flashinfer-decode, d11, d02, fa2.
- **Dependencies:** I2.

**P2. Reduction trees and split reductions** (T1)
- **What Lemma must prove:**
  - A balanced xor butterfly or shfl_down tree of + or max over 32 lanes equals `sum`/`max` over lanes.
  - A two-level warp-then-shared-memory tree equals the whole sum.
  - Split index `lane*k + j` and strided `lane + 32*it` regroupings, with ragged last chunks.
  - Max with a seeded init: equal to the full max when the seed is a term, or when the seed is 0 and every term is ≥ 0 (|x| terms).
  - A scale factored out of a block sum: `sum_kb s(kb) sum_c t = sum_k s(k/B) t` (q04, q12).
- **Risk:** none for soundness. Every rule needs a negative false-negative test that a wrong tree stays unproved.
- **Critical for:** every reduction kernel.

**P3. fma, lerp and pow algebra** (T1), plus **S1 pow in the spec** (SPEC)
- fma(b, m, fma(-b, g, g)) equals the lerp `m + (1-b)(g-m)`; distributivity `p - lr*wd*p`.
- The kernel's `::pow(x, y)` is read as `exp(y*log x)` with an `x > 0` obligation from constants. The spec already writes it that way.
- **Critical for:** adamw.

**I15 (small). Double literal cast to float** (T2-L)
- `static_cast<float>(0.9)` gives the float32-rounded real, which is Lemma's constant convention. A double kernel argument folded as a const is rounded at the cast.
- **Mutation test:** a double constant used in double arithmetic must be refused, or read with double rounding. Do not silently accept it.
- **Critical for:** adamw, topk-softmax (routed_scaling_factor), flashinfer-decode (`sm_scale*log2e`).

**Wave 4 unlocks:**
- **vllm-rmsnorm**: I2–I6, I11, I13, P1, P2.
- **openfold-softmax**: I7 ragged lanes, I9, I12, I14, P2.
- **torch-softmax**: I10, I7 with break and halving, I12, I14, P2.
- **d01_fused_adamw**: I4 metadata folding, I9, I11, P3, I15.

**Total 7.**

### Wave 5

**P4. Welford and Chan identities** (T1)
- The online update `mean += (x-mean)/n; m2 += d*(x-new_mean)` over n terms equals the two-pass form `(Σx/n, Σ(x-μ)²)`.
- Chan's merge `m2a + m2b + δ²·na·nb/n` is associative and correct.
- Counts are positive integers known per lane.
- **I16a (T2-L):** track float counts that come from integer constants as constants, so the `nf == 0` and `count > 0` branches fold.
- A struct accumulator carried through a loop by function return. This is a carried-state loop over aggregate fields (I4 plus the existing `core.Scan`).
- **Unlock: torch-groupnorm, torch-layernorm, d03_layernorm_bwd.** d03 needs no Welford, but it does need I10, I12, I13, refs and P2 regrouping. **Total 10.**

### Wave 6: atomics and accumulate updates

**I17. Atomics as commutative accumulation and zero-initialised outputs** (T2-C)
- **What Lemma must learn:**
  - Float `atomicAdd(&out[e], v)` whose return value is unused gives `out_final[e] = out_init[e] + Σ_{executions hitting e} v`. This is sound over the reals under any interleaving.
  - `// lemma: zero OUT`: the host memset is part of the launch plan, and the launcher performs it.
  - The accumulate-update form `// lemma: update OUT IN`, with OUT = IN + Σ contributions.
  - The target must not be read, other than by atomics, in the same launch.
- **Soundness risk:** accepting a non-atomic `+=` with duplicate addresses, which is a race.
- **Mutation tests:**
  - Replace `atomicAdd` with `x = x + v` where indices repeat: refused.
  - Drop the zero line: refused.
  - A plain read of the target after the atomics in the same launch: refused.
- **Critical for:** torch-index-add, pyg-scatter-segment, d04 (no atomics, but needs the zero/overwrite plan, I18), q02 (atomicMax variant, later), q05, gsplat-bwd, openmm (fixed point, later).
- **Dependencies:** I4 (TensorInfo, ReduceAdd), I7.
- **Unlock: torch-index-add-scatter-add, pyg-scatter-segment.** Also needs I4 IndexToOffset constant folding over struct sizes and strides. **Total 12.**

### Wave 7: data-dependent indexing

**I18. Multi-launch last writer and scatter at data positions** (T2-C)
- **What Lemma must learn:**
  - A later launch overwrites some elements of an earlier launch's output: `ret = select(written-set, new, old)`.
  - A store at `r*C + target[r]` has a unique writer per row because rows are distinct.
  - A gather at `weight[target[r]]`.
- **Soundness risk:** two writers in the same launch.
- **Mutation test:** a store at `target[r]` alone (not `r*C + target[r]`) with repeated targets: refused.

**I19. Signed integers** (T2-L, `ipoly`)
- **What Lemma must learn:** integers with sign, C truncating `/` and `%` for negatives, negative literals, `< 0` tests on loaded values (slot -1, `ignore_index` -100, the `mat_row` sentinel -1).
- **Index-input side** (SPEC and launcher): index tensors may hold signed values, so negative entries can be traced.
- **Soundness risk:** floor versus truncation semantics.
- **Mutation tests:** `(-7)/2` must be -3; a kernel relying on floor semantics must fail.

**I20. Index-input preconditions** (SPEC, T2-C, launcher)
- **What Lemma must learn:** declarations on the spec side, `distinct(slot_mapping)`, `nondecreasing(offsets)`, `offsets[0]==0` and `x < bound`. They are checked at run time by the launcher on every call, as `as_index` bounds are today, and given to the claim as hypotheses.
- **Soundness risk:** a precondition the claim relies on but the launcher does not check. The launcher check must be part of the TCB test.
- **Mutation tests:** a duplicate slot at run time is refused; a proof that needs `distinct` fails when the declaration is removed.

**I21. Data-dependent ranges** (T2-L), with **P5** (T1) and **S2** (SPEC)
- **I21:** a loop `for (e = idx[a]; e < idx[b]; …)` is lifted as `Σ_{e ∈ [lo, hi)}`, with an empty range when lo ≥ hi.
- **S2:** a spec range-sum primitive.
- **P5:** interval sum equals the prefix difference under monotonicity, or collapses the indicator form (`Σ_{e<b} [a≤e]`) used today. CSR chunking splits it by 32.
- **Wave 7 unlocks:**
  - **torchsparse-gather-scatter**: I19, I20 distinct, I17-style scatter-update, I3 dead `__hadd2` arm.
  - **torch-embeddingbag**: I10, I19 padding -1, I21, P5; int outputs offset2bag/bag_size handled as private integer stores (I2 integer stores).
  - **pyg-spmm**: I12 broadcast, I19, I21, P5.
  - **vllm-reshape-and-cache**: I11, I19, I20 distinct, multi-row scatter over split axes, S4 to keep unused inputs.
  - **d04_nll_logsoftmax_bwd**: I18, I19, I4 std::apply on an empty tuple.
- **Total 17.**

### Wave 8: scans and staged pipelines

**I22. Barrier loops with per-step shared versions, and cross-iteration shared state** (T2-L)
- **What Lemma must learn:**
  - A loop with a constant trip count and a barrier every iteration, with in-place shared updates on disjoint halves, read as versioned shared tensors per step (Sklansky).
  - Tile loops whose shared halo crosses iterations (causal-conv1d's `smem_exchange[kNThreads-1]`).
  - Trusted CUB `BlockLoad`/`BlockStore` in DIRECT and WARP_TRANSPOSE forms: blocked arrangement; threads at or past valid_items keep their items or take the default.
- **Mutation tests:**
  - A Sklansky step that reads a slot written in the same phase: refused.
  - A halo read before the barrier: refused.

**P6. Scan lemmas** (T1): Sklansky, Hillis-Steele and Blelloch equal the prefix sum; a prefix split at tile boundaries plus the carried total; zero padding is neutral. Later: the affine monoid scan (mamba).

- **Nibble and table gathers:** byte arrays, `>>4`/`&15` (I11), and a lookup from a `__shared__` table at a data index (IRead from a local).
- **Wave 8 unlocks:** **torch-cumsum**, **causal-conv1d-fwd** (with I6 uint4), **q04_bnb_gemv_4bit** (with I13 WarpReduce and P2 scale hoisting). **Total 20.**

### Wave 9: rounding and quantization

**I23. Opaque rounding functions and a PTX table** (T2-L and T2-C), with **S3** (SPEC)
- **What Lemma must learn:**
  - Uninterpreted functions shared by the kernel and the spec: `rne_sat_s8`, `rne_sat_e4m3`, `round_half_away` (roundf), `to_half`. The proof may use only congruence, so `f(a) = f(b)` when `a = b`.
  - An exact-string table for PTX after whitespace normalisation: `cvt.rni.sat.s8.f32` maps to `rne_sat_s8`; `mul.rn.f32`/`add.rn.f32` to `*`/`+`; `ex2.approx` to exp2 (needs S5); `rcp.approx` to recip.
  - The asm constraint letters and the `reinterpret_cast<int8_t&>` of the result.
  - **S3:** spec primitives `round`, `clamp`, `.to(int8)` and `.to(float8_e4m3fn)`, plus int and uint8 outputs read as integer reals.
- **Soundness risk:** confusing rounding modes. Each mode must be its own symbol, and the only property is congruence. Never treat one as the identity.
- **Mutation tests:** `cvt.rzi` must not match `rne`; a kernel rounding `x*s` against a spec rounding `x/s'` with `s' ≠ 1/s` must fail.
- **Wave 9 unlocks:**
  - **q01**: spec must change to round().clamp().to(int8).
  - **q02**: also needs atomicMax of float bits, read as a max for values ≥ 0, plus `// lemma: zero`, I12 and I13.
  - **q03**: I18 piecewise-constant tree equal to a sum of steps (T1 P7), `(a<<4)|b = 16a+b`.
- q10 also needs a byte-blob output layout and goes to wave 10.
- **Total 23.**

### Wave 10: mid-size remaining (each needs several of the items above plus one new piece)

- **q10_llamacpp_quantize**: a struct-blob output (`block_q8_1*` from void*) bound to three spec outputs, `__reduce_add_sync`, I23.
- **q12_trtllm_gemv**:
  - `-std=c++17` and the dependent `template` keyword;
  - half2 as a lane pair;
  - a CUTLASS `NumericArrayConverter` contract (int8 becomes the same real);
  - P2 with scale distributivity.
- **d11_paged_attention**:
  - 3-D grid (I10), I12, I13, I21 for data-length reductions, I14, float4 values;
  - P: a three-way regrouping, plus the `+1e-6` denominator already in the spec.
- **vllm-custom-allreduce**:
  - PTX volatile flags (I23);
  - a trusted "flag memory is disjoint and the barriers only order" model;
  - peers of inputs;
  - by-value struct parameters.
- **Total ~27.**

---

## 2. Long-term items (no kernel lands without them)

| Item | Layer | Kernels |
|---|---|---|
| L1. Tensor-core fragment semantics (mma.sync, ldmatrix, wmma, wgmma) | T2-L | fa2-fwd, d02, tcnn-fused-mlp, q06, q07, q08, q11, deepgemm, cutlass-gemm |
| L2. Async copy groups and pipelines (cp.async commit/wait, predicated zero-fill, stale smem), TMA and mbarrier | T2-L | flashinfer-decode, fa2, d02, q07, q11, deepgemm |
| L3. CuTe/CUTLASS layout algebra, or full inlining (cutlass-gemm review must-fix) | T2-L | cutlass-gemm, q08, fa2, d02, q12 (partly) |
| L4. Inter-block ordering: spin-waits, forward progress, co-residency, cooperative grid sync, work stealing | T2-C | rnnt, q07, d06, d14, allreduce (cross-GPU) |
| L5. fp16 bit-level semantics (magic-number dequant, exact only by an fp16 small-integer argument) | T2-C | q05, q06, q07 |
| L6. Floor and real-to-index gathers, tent-sum lemma | T2-L, P | d08, d09, tcnn-hashgrid, gsplat |
| L7. Selection and sort (argmax with ties, radix select, onesweep, rank lemmas), bitmask greedy scans | T2, P | topk-softmax, d05, d06, d07 |
| L8. Distributional and RNG claims (Philox) | Claim | flashinfer-sampling, d12 |
| L9. Finite-field and Montgomery value types | Claim | d13, d14 |
| L10. Data-content preconditions (concrete inputs) | Claim | openmm-nonbonded |
| L11. Permutation-invariant postconditions | Claim | d10 (the current spec states an order the kernel does not guarantee, so a sound verifier must refuse it) |
| L12. exp2/log2 with a symbolic ln2 constant (S5) | SPEC | fa2, d02, flashinfer-decode, mamba, q11 |
| L13. Jinja/codegen: verify one rendering or the template | Process | fbgemm-tbe |

---

## 3. Per-kernel critical path (Wx = wave that completes it)

| Kernel | Wave | Items on path (beyond I1–I6) |
|---|---|---|
| vllm-silu-and-mul (pilot) | W1 | I2 (`__ldg`, float2, int4, int64), I4 PackedVec, I5, I6 int4 stores, P1 (`*1.0`, `+0.0`) |
| torch-depthwise | W2 | I4 accessor, I7 grid-stride and thread-dependent window, I8, P1 sum expansion. Padding > 0 needs S6 pad |
| vllm-rotary | W3 | I7 lane split in calls, I9 in-place and two-store partition, int64 positions, claim select/cat |
| vllm-rmsnorm | W4 | I11, I13 CUB BlockReduce and shared broadcast, I4 lambdas, P1, P2 |
| openfold-softmax | W4 | I7 ragged, I9, I12, I14 (-inf), P2 |
| torch-softmax | W4 | I10 2-D, I7 break and halving, I12, I14 (padding, NaN guard), I4 functors and 2-D arrays, P2 |
| d01_fused_adamw | W4 | I4 metadata, I9 ×3, I11, I15, P3 pow and lerp, C++17 binding |
| torch-groupnorm | W5 | I12 shfl_down on struct fields, I13 dead branch, I16a, P4 |
| torch-layernorm | W5 | I10 2-D and smem, I12, I13 tree, I6 struct store, P4 |
| d03_layernorm_bwd | W5 | I10, I12 down and bcast, I13 BlockReduceSum in device function, `float&` out-parameters, P2 |
| torch-index-add-scatter-add | W6 | I4 TensorInfo, I7 decreasing loop, I17 |
| pyg-scatter-segment | W6 | I4 TensorInfo by value plus IndexToOffset fold, I17, guarded bounds |
| torchsparse-gather-scatter | W7 | I3 dead arm and definite assignment, non-const input pointer never stored, I19, I20 distinct, scatter-add update |
| torch-embeddingbag | W7 | I10, I19, I21, P5, private int stores, mixed int widths |
| pyg-spmm (suspect) | W7 | I10 (blockIdx.y), I12 bcast, I19 sentinel, I21, P5 indicator collapse |
| vllm-reshape-and-cache | W7 | I11, I19, I20 distinct, multi-row split-axis scatter, S4 unused inputs |
| d04_nll_logsoftmax_bwd (suspect) | W7 | I18, I19, std::apply, I6 vector stores |
| torch-cumsum | W8 | I10, I13, I22 Sklansky, I11 `\|`, P6 |
| causal-conv1d-fwd | W8 | I10, I6 uint4, I22 halo plus BlockLoad/Store |
| q04_bnb_gemv_4bit | W8 | I11 nibbles, shared table gather, I13 WarpReduce, P2 scale hoist |
| q01_vllm_int8_quant (suspect) | W9 | I11, I13, I23, S3 (spec rewrite) |
| q02_vllm_fp8_quant (suspect) | W9 | I12, I13, atomicMax of float bits, zero-init, I23, S3 |
| q03_bnb_blockwise_nf4 (suspect) | W9 | I13 Load/Reduce/Store, I18 piecewise tree, uint8 pack, P7 step sums |
| q10_llamacpp_quantize_q8_1 | W10 | I12, I23, blob layout |
| q12_trtllm_weight_only_gemv | W10 | C++17, half2, CUTLASS converter contract, I12, I13, P2 |
| d11_vllm_paged_attention | W10 | I10 3-D, I12, I13, I21, I14, float4 values |
| vllm-custom-allreduce | W10 | I23, flag-memory model, peers of inputs, struct parameters |
| torch-embeddingbag MEAN/MAX modes | — | out of instantiation |
| fbgemm-tbe-fwd | L | L13, FixedDivisor magic (I11 plus a host constant), int64 shuffle, I20, I21 |
| gsplat-raster-fwd | L | I21, early-exit compositing, `__syncthreads_count`, L6-like int-to-real |
| gsplat-raster-bwd | L | I17 cross-block atomics, cg::reduce, reverse recurrence, I20 domain |
| tcnn-hashgrid-fwd | L | L6, hashing bit ops, S7 floor |
| tcnn-fused-mlp | L | L1 wmma |
| mamba-selective-scan-fwd (suspect) | L | CUB BlockScan with a callback, affine scan P6, L12 |
| torchaudio-rnnt | L | L4 spin, log1p, logaddexp (S8) |
| openmm-nonbonded | L | L10, fixed point, rotations by shfl |
| flashinfer-decode | L | L2, L12, I12, I10 |
| fa2-fwd | L | L1, L2, L3, L12 |
| d02_flash_attn2_bwd (suspect) | L | L1, L2, L3, L12, I17 |
| cutlass-gemm (suspect) | L | L3, which also needs the port itself completed |
| deepgemm-fp8 | L | L1 (wgmma), L2 (TMA), L4 |
| q05 GPTQ | L | L5, I17 half2 atomics |
| q06 AWQ | L | L1, L5 |
| q07 Marlin | L | L1, L2, L4, L5 |
| q08 w8a8 | L | L3, L1 |
| q09 mmvq | L | dp4a, struct blobs, bit fields, S9 int-to-real |
| q11 SageAttention | L | L1, L2, L12, underflow semantics |
| d05 topk radix | L | L7 |
| d06 cub onesweep | L | L7, L4 |
| d07 nms | L | L7 bitmask greedy |
| d08 roi_align (suspect) | L | L6 |
| d09 deform_conv2d | L | L6, I19, carried pointer |
| d10 moe_align | Gap | L11 (spec must change) |
| d13 NTT | Gap | L9 |
| d14 MSM (suspect) | Gap | L9, L4 |
| flashinfer-sampling (suspect) | Gap | L8 |
| d12 chain spec sampling (suspect) | Gap | L8, int outputs |
| vllm-topk-softmax (suspect) | L | L7, I12, int outputs |

---

## 4. Suspect ports (review not clean)

| Kernel | Status, from NOTES.md and the results |
|---|---|
| cutlass-gemm | **Unfaithful as a port.** The review must-fix was accepted: under rule 2, MmaPipelined, Epilogue and LinearCombination must be inlined from the pinned headers (about 25 headers, 3–6k lines). They are bodiless declarations now, so no sound verifier can prove it as is. A run-time `is_source_needed()` blocker was also added. |
| vllm-topk-softmax | Review must-fix: the spec must state every output. The response adds `indices` (pad -1 / expert / ncols) and `source_rows` as ret1/ret2, stated as reals. Check that ret2 = `k_idx*num_rows + thread_row` is really in spec.py. |
| flashinfer-sampling | Kernel faithful, spec "not correct": no spec output corresponds to any kernel output (random int and bool samples against a distribution). Gap-blocked. |
| pyg-spmm | The spec was fixed (prefix difference changed to the indicator form) to match non-monotone rowptr. Re-check the O(nnz²) encoding before the prover work. |
| mamba-selective-scan-fwd | Review fix: x is now a spec output. Remaining concern: a porter-added `SSMParamsBase params = {}` setup block with `const_cast` goes beyond rule 3 (const scalar locals only), so the port is not verbatim. |
| q01_vllm_int8_quant | TempStorage stub fixed after review. The spec stops before round/clamp/int8, so the **kernel ≠ spec** (up to 0.5 per element) and it cannot be proved until S3/I23. |
| q02_vllm_fp8_quant | No must-fix. `spec_correct=false` because of the fp8 rounding gap (the spec is the pre-cast real). The review added two blockers. |
| q03_bnb_blockwise_nf4 | Spec thresholds changed to fp32-rounded midpoints after review. Also note `BlockReduce(…, valid_items=128)` with 64 threads, which relies on CUB's full-tile semantics, and absmax = 0 behaviour. |
| d08_roi_align | Batch selector fixed to truncation toward zero, covering (-1, 0). The precondition rois[:,0] ∈ (-1, N) cannot be stated. Two blockers were added. |
| d12_chain_speculative_sampling | Kernel and spec buffer sets do not line up (no ret0/ret1/ret2 parameters; in/out int counters). Gap-blocked. |
| d02_flash_attn2_bwd | softmax_d added as ret3 after review. rng_state is private memory that is read but never written (the spec drops the unused input), which needs S4. |
| d04_nll_logsoftmax_bwd | The zero-fill launch (`grad_input.zero_()`) was missing; it was added as launch 1 after review. |
| d14_sppark_msm | Several review fixes (buckets_in update, grid 28). It depends on input preconditions that cannot be stated, and float32 evaluation overflows on 1 of 13312 buckets. |

**Other ports to watch (review_ok true, but the results note a risk):**
- d10: the spec states the golden order, which the kernel does not guarantee. The proof must fail, and that refusal is correct.
- openmm: equality holds only for particular exclusion data (not a for-all theorem).
- deepgemm: `sfb.select(0, 0)` is exact only at N < 128.
- q05: unbounded uint32 index inputs exceed the launcher's int32 packing.
- gsplat-bwd:
  - the int64 `isect_offsets` buffer is traced as int32;
  - a domain precondition is needed.
- tcnn-hashgrid: valid only for positions in [0,1]³.
- torch-groupnorm: only mean and rstd are covered (Y is not ported).
- flashinfer-decode: the 3-D launch line routes the file to the legacy reader.
- fbgemm: one Jinja rendering of a template.
- silu pilot: index logic was checked only by a numpy emulation.

---

## 5. Spec gaps (SPEC layer unless noted)

**Grouped by the primitive needed:**

- **S1 numerics:**
  - rsqrt (rmsnorm, groupnorm, layernorm, openmm), written today as 1/sqrt, which is exact;
  - abs (q01, q02, q03, q10), written today as relu(x)+relu(-x);
  - amax/max reduction (q01, q02, q03, q10, topk; written with core.Max);
  - clamp (q02);
  - pow with a tensor exponent (adamw; exp(y log x), needs x > 0);
  - log1p, softplus and logaddexp (mamba, rnnt).
- **S2 ranges and indexing:**
  - range sum over [offsets[b], offsets[b+1]) (embeddingbag, fbgemm, pyg-spmm, gsplat);
  - cumsum (torch-cumsum, which uses private `Tensor._v`);
  - cat (rotary);
  - pad and conv/unfold (depthwise padding > 0, causal-conv1d);
  - scatter, index_add, put_rows and one_hot (reshape-and-cache, torchsparse, index-add, pyg-scatter, d04, d10);
  - index-to-real and real-to-index conversion, floor (gsplat ×2, roi_align, deform-conv, hashgrid, d10, q05/q06/q09).
- **S3 types and rounding:**
  - int, uint8 and bool outputs (topk ×2, embeddingbag offset2bag/bag_size, gsplat last_ids, sampling, d12, d05 indices, d06 keys, d07 keep, d10, q03 packed byte);
  - round, saturate and int8/fp8/fp16 casts (q01, q02, q10, q11; all fp16 kernels treated as reals);
  - struct and blob outputs (q09 inputs, q10 output).
- **S4 inputs:** unused arguments are dropped from the trace (reshape-and-cache k_scale/v_scale, d02 rng_state, fbgemm cache buffers, openmm exclusions).
- **S5:** exp2/log2 with a symbolic ln2 (fa2, d02, flashinfer-decode, mamba, q11).
- **S6 preconditions** (I20):
  - distinct indices (reshape-and-cache, torchsparse);
  - monotone offsets (embeddingbag, fbgemm, pyg-spmm, gsplat, d14);
  - value ranges (index-add, pyg-scatter, roi_align, hashgrid, gsplat-bwd, paged-attn seq_len ≥ 1);
  - concrete-content preconditions (openmm).
- **S7 state and aliasing:**
  - in-place functional modelling (rotary, openfold, adamw, d13, d14);
  - host memset / zero-init (q02, q05, index-add, gsplat-bwd);
  - workspaces such as locks and counters (q07, rnnt, d14 streams).
- **S8 real-valued select:** where on a real condition (q01, q02, q10 zero guards; softmax NaN guard; topk renormalise guard; NF4 thresholds through step).
- **S9 IEEE specials:** -inf, NaN and -0 ordering (softmax, openfold, topk, d05, fa2, d02).
- **Claim-form gaps (not SPEC):** distributional equality (sampling, d12), permutation invariance (d10), finite fields (d13, d14), underflow semantics (q11 d=1.0 term).

**Per kernel (compact):**

| Kernel | Spec gaps |
|---|---|
| silu | none |
| rmsnorm | rsqrt |
| rotary | cat via select; in-place; int64 positions |
| reshape-and-cache | scatter; -1 padding; distinct slots; unused k/v_scale |
| depthwise | pad; conv/unfold (unrolled); lm.tensor constants become inputs |
| softmax | none (specials unreachable) |
| cutlass-gemm | none listed |
| deepgemm | fp8 accumulation not modelled; sfb exact only at shape |
| topk-softmax | no topk/argmax; int outputs; NaN clamp; sentinel range; tie order |
| allreduce | flag side effects not specifiable (arithmetic expressible) |
| sampling | Philox; distribution; int/bool outputs; no corresponding buffer |
| groupnorm | rsqrt; Y not covered |
| layernorm | rsqrt only |
| fa2-fwd | exp2/ln2; approximate exp/log and fp16 P; NaN guards |
| flashinfer-decode | base-2 softmax with rounded log2e |
| torchsparse | negative kmap; distinct precondition; no index_add; cuBLAS outside |
| embeddingbag | range via prefix difference; int outputs; mean/padding/max modes; preconditions |
| gsplat-fwd | last_ids int; index-to-real; step comparisons; range membership; flat views; masks; core-calculus spec |
| gsplat-bwd | step comparisons; index-to-real; domain precondition; min/recip rewriting; clamp unstated; absgrad; saved-state assumption |
| cumsum | no scan op (uses private `_v`) |
| index-add | no index_add; bound only by trace; atomic order |
| pyg-scatter | no scatter; int64 index unchecked < N |
| pyg-spmm | range by O(nnz²) indicator; int64; mean/min/max modes |
| hashgrid | floor; hash bit ops at trace time; [0,1]³ domain; max_level |
| fused-mlp | fp16 only |
| fbgemm | range prefix difference; layout hard-coded; no preconditions; mean; fp16/fp8 |
| openfold-softmax | in-place; approximate intrinsics; -inf max identity |
| openmm | content precondition; bitflags; fixed point; energy [1024] vs [1]; 1/sqrt(0); integer element types |
| mamba | scan via core.Scan; softplus via step; exp2 constant; renamed arguments |
| causal-conv1d | pad via select (workaround only) |
| rnnt | variable lengths; logaddexp; 2-D recurrence unrolled; workspaces as outputs |
| q01 | round/clamp/int8; abs; max; zero-row division |
| q02 | fp8; abs, max, clamp; zero select; memset |
| q03 | uint8 as real; NF4 via steps; abs, max; absmax = 0; threshold rounding |
| q04 | bit ops via //,%; fp16 rounding |
| q05 | bit and int-to-real; uint32 beyond int32; fp16; zero fill |
| q06 | fp16 rounding; nibble decode; split-K partials as output (host sum outside) |
| q07 | bit decode, signed int32 as naturals; fp16; zero point; locks and co-residency |
| q08 | int8 as reals; fp16 output; satfinite; per-tensor path |
| q09 | bit ops; int-to-real iota; blob layout; bytes as index tensors; upstream quantize outside |
| q10 | roundf/int8; fp16 d; zero-block select; abs, max; blob outputs |
| q11 | fp8 P / fp16 O; integrality; d=1.0 underflow; quantizers outside |
| q12 | int8 weights as reals; fp16 accumulation |
| d01 adamw | pow; fp32 constant construction; [1] step |
| d02 | exp2/ln2; rng_state; fp16; atomic order; NaN; `out_` rename |
| d03 | none |
| d04 | ignore_index negative; no one_hot; 0-dim as [1]; assert precondition |
| d05 | no topk/sort; int64 output; radix order of ±0 and NaN; sorted=False order fixed |
| d06 | no sort; uint8 as index or real; float sort infeasible; stability |
| d07 | host sort and masked_select outside; bool output; greedy Scan outside prover patterns; IoU threshold rounding |
| d08 | real-to-index truncation; dense tent; index-to-real; step; adaptive sampling |
| d09 | dense tent; index-to-real; GEMM and bias host-side |
| d10 | permutation order; int outputs; CEILDIV via step; index-to-real; quadratic scatter; invalid expert unreachable |
| d11 | +1e-6 denominator (deliberate); seq_len ≥ 1 precondition; FLT_MAX/approximations; unused block_table reads |
| d12 | random samples; int outputs and counters; random row choice; inverse CDF |
| d13 | F_p and Montgomery; in-place |
| d14 | F_p as one real; EC representation fixed; is_zero via step; bit fields; whole-buffer partial update; preconditions; 32-step recurrence; float32 overflow in evaluation |

---

## 6. Ordering rationale and dependency graph

```
I1 → I2 → I3 → {I4, I5} → I6 → P1                                    ⇒ silu (1)
I3 → I7 → I8-lite (+P1)                                              ⇒ depthwise (2)
{I5, I7} → I9 (+claim cat match)                                     ⇒ rotary (3)
I2 → I10; I5 → I11; {I7, I10} → I12 → I13 (needs I4); I14; P2; P3; I15
                                                                     ⇒ rmsnorm, openfold, softmax, adamw (7)
{I12, I13, I4} + I16a + P4                                           ⇒ groupnorm, layernorm, d03 (10)
{I4, I7} → I17                                                       ⇒ index-add, pyg-scatter (12)
I18, I19, I20, I21 + P5                                              ⇒ torchsparse, embeddingbag, pyg-spmm, reshape, d04 (17)
I13 → I22 + P6 (+ nibble/table gather)                               ⇒ cumsum, causal-conv1d, q04 (20)
I23 + S3 (+ atomicMax for q02, P7 for q03)                           ⇒ q01, q02, q03 (23)
mid-size additions                                                   ⇒ q10, q12, d11, allreduce (~27)
```

- **Front-load the trusted front-end items I1–I6.** Every kernel depends on them. They are mechanical, but they are Tier 2, so each must land with its mutation pair.
- **Run the Tier 1 prover items P1–P6 in parallel** from day one, against hand-desugared probes, as the adamw and allreduce probes already did. They are Bend-checked, carry no soundness risk, and are fast-tracked.
- **The highest-risk TCB items are I9, I12, I17, I20 and I23.** They introduce new kinds of claims (races, cross-lane values, accumulation, preconditions, uninterpreted rounding). Each needs a dedicated soundness test file and maintainer review before kernels depend on it.

No files were edited and no probes were run for this plan. Sources read: /home/user/lemma/CONTRIBUTING.md, /home/user/lemma/docs/verification-boundaries.md, /home/user/lemma/lemma/clang.py (PRELUDE and screen), /home/user/lemma/lemma/kernels.py (language doc), /home/user/lemma/benchmarks/production/vllm-silu-and-mul/NOTES.md, and the review sections of the NOTES.md files of the 13 suspect ports.