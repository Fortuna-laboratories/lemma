# Generalizing the PTX verifier: launch size, kernel size, stride and board

Branch `ptx/symbolic-generalize`, from `ptx/unified-parity` at `6e62b28` (PR #44).
All timings are CPU wall times on 2026-12-08, with Bend checks one at a time. No GPU was used.

## Result

The integer side of the cutpoint verifier no longer touches individual threads.
Integer checks and claim building take **7–16 ms at 32, 4,194,304 and 67,108,864 threads alike**.
What remains is Bend, which depends on the PTX and the claims, not on the grid.
Before this branch, 4M threads cost 0.45–2.6 s of numpy enumeration, and anything past 2^24 threads was refused.

Three CUDA-core convolutions compiled by NVRTC now prove: 3×3 stride 1 on 9×9, 5×5 stride 2 with a halo tile, and 3×3 on a 19×19 board.
Before, all three were refused at `max.u32`.
Every mutant is refused for the reason it is wrong.

Scacchi's tensor-core PTX, which reads the board at run time, proves unchanged on a 19×19 board and on a batch of two 11×11 boards.

| case (`python test_generalize.py --report`) | after: result | total s | integer checks s | Bend s | before (6e62b28) |
|---|---|---:|---:|---:|---|
| guarded `y[i] = 3 x[i]`, 4 × 8 = 32 threads | proved | 0.58 | 0.013 | 0.57 | proved, 0.59 s (0.017 integer) |
| same, 16,384 × 256 = 4,194,304 threads | proved | 0.58 | 0.007 | 0.57 | proved, 1.03 s (0.445 integer) |
| same, 65,536 × 1,024 = 67,108,864 threads | proved | 0.57 | 0.007 | 0.56 | refused: too many threads to enumerate |
| shared rotate + scratch, 2 launches of 32 threads | proved | 1.23 | 0.014 | 1.22 | proved, 1.27 s |
| same, 2 launches of 4,194,304 threads | proved | 1.30 | 0.017 | 1.28 | proved, 3.90 s (2.583 integer) |
| same, 2 launches of 67,108,864 threads | proved | 1.33 | 0.016 | 1.32 | refused: too many threads to enumerate |
| conv 3×3 stride 1, 9×9 (grid 2×2, block 10×10) | proved | 2.81 | 0.130 | 2.68 | refused: `max.u32` |
| conv 5×5 stride 2, 19×19 halo tile (grid 2×2, block 19×19) | proved | 4.38 | 1.073 | 3.31 | refused: `max.u32` |
| conv 3×3, 19×19 board (grid 3×3, block 10×10) | proved | 2.86 | 0.183 | 2.68 | refused: `max.u32` |
| tensor-core conv, 9×9 board, 2 CTAs (bounded route) | proved | 5.31 | — | — | proved (9×9 only) |
| tensor-core conv, 19×19 board, 6 CTAs (bounded route) | proved | 17.45 | — | — | no way to state it |

"Integer checks" is the total minus the time inside Bend subprocesses. It covers PTX exploration, guard boxes, bounds, shared-memory and scratch derivation, coverage, and the Python side of `prove.check` (building and normalizing claims). The convolutions pay that side twice: once for the written-out claim Bend rejects, once for the folded one (see unrolled stencils below).
Over the whole verification, comparisons are evaluated on boxes 56 times at 32 threads, 192 times at 4M and 224 times at 67M.
The large-grid tests patch every thread-by-thread fallback (`_thread_grid`, `_eval_poly`, `_enumerated`) to fail the test if called, and assert under 5 s.

## What changed

**Thread sets as boxes, decided symbolically (`threads.py`, new, 363 lines).** Path conditions are comparisons of exact integers, or and/or combinations of them. Each is decided over a box of threads from the interval `ints.Ranges` derives. The interval is a sound over-approximation and exact at a single thread.
- `decompose` splits the launch into the same canonical disjoint boxes `vc._boxes` cut an enumerated mask into. It bisects only along variables of the comparisons still undecided on the box.
- `forall` decides a property on a box or on its halves, down to single threads, within a budget of 2^14 boxes. Past the budget it refuses.
- `injective` shows that every (store site, thread) pair stores a different element. The element must be a sum of positional digits (a thread variable, or `v // c` and `v % c` of one). Each digit's weight must exceed the spread of the digits below it, over every box. By the highest-differing-digit argument, equal elements then have equal digits. Each site's offset counts as one more digit.
- `exactly_once` is `injective`, plus every element in range, plus as many (site, thread) pairs as elements.

**The cutpoint route in `vc.py` now uses these everywhere it enumerated threads:**
- guard masks (`mask_of`, `_taken`, `_boxes` → `boxes_of`)
- bounds on guarded paths (`_in_bounds_where`)
- shared-memory phases: `_derive` (one writer per element per block, the block index a parameter) and `_check_derived`
- scratch buffers: `_collect_scratch`, `_check_scratch_reads` and `_Scratch.at`
- output coverage: `_one_writer`, then `exactly_once`, then `_enumerated`
- loop iteration sets (`taken_at` over `range(trips)` → `_iterations`)

A derived shared load or scratch read is checked per box of readers (`_reads_from`), in two parts:
- The solved writer executes the store site: the interval hull of the writer variables is inside one of the site's boxes.
- The site stores exactly the element read: a polynomial identity after `_rejoin`, else intervals on halves of the box.

Uniqueness comes from `injective` on the writer side.

**Deliberately still per lane:** `verify_one_barrier` and `verify_collectives`, the bounded word-level route the stem and the tensor-core convolution use. They execute every CTA and lane concretely in the bit-exact word domain, with async shared memory, ldmatrix and MMA, and nothing in them is symbolic yet. That route's cost grows with the number of CTAs (see the table).

Enumeration remains only as a fallback for launches of at most 2^16 threads (`ENUM_CAP`). There it gives the exact refusal messages the old tests match ("duplicate writers"). The old cap was 2^24.

**Guards nvcc actually writes (`symbolic.py`, `literal.py`).** nvcc folds `iy < 11 && ix < 11` into `max.u32 m, iy, ix; setp.gt.u32 p, m, 10`. It folds `tx < 8 && ty < 8` into `(tx | ty) & 1016 != 0`, and joins guards with `or.pred`. The changes:
- `PB` is an and/or of predicates; `negate` handles both kinds.
- `IMinMax` is consumed only by a comparison: max(a, b) > c becomes a > c or b > c, and dually for min. When the intervals order the operands, the result is that operand itself.
- `IOr` is an `or` whose bits overlap. It is consumed only by `and` with a run of bits, then a comparison with 0: (a | b) & M = (a & M) | (b & M), and x | y = 0 exactly when x = 0 and y = 0. Every other consumer refuses with the old "not an addition" message.
- The operands keep their own Bend-checked bit trees.

**Constant offsets in floor division (`ints.py`).** `div`/`mod` now move the multiple of c out of a positive constant term (`_quotient`). Before, `w[8 // 3, 8 % 3]` and `(tx + 22) % 10` stayed as opaque atoms even where the box made them exact. Reducing every positive coefficient as well changed other normal forms enough to move three parity sources' first refusals, so the reduction is limited to the constant.

**Unrolled stencils (`fold_sums.fold_as`).** Lemma's prover gathers an unrolled sum back into `sum[j]` only when j appears bare, as in `x[r, j]`. It does not gather `x[8, v0 + j]`, the sliding window of every convolution. I measured this directly against the prover.

Every claim goes to Bend as written first. Only if Bend does not derive it does `fold_as` give the gate the spec's nest of sums in place of the PTX's written-out taps. It does so only if the taps' leaves, with 0.0 dropped, closed and in index normal form, are exactly the nest's instances as multisets. For such a claim, Python decides the equality and Bend's part is reflexive. This is `fold_sums.check` generalized to nested sums of any length. The report records each use as an integer check.

**Tensor-core geometry (`run_conv3x3.py`).** All the 9×9/3×3 constants are now fields of `Geometry`, with `NINE` the 9×9 board:
- board side and boards in a batch
- taps and padding of the claimed convolution
- channels, rows per CTA, K per stage, stages, threads and shared bytes

The derived quantities follow from it: rows, cells, K, K-iterations, grid, stage bytes and buffer sizes. `input_pair` now handles several boards. The CLI takes `--side` and `--boards`. The cp.async / ldmatrix / mma.sync machinery did not change: it was already geometry-free.

## Convolution suite (`test_generalize.py`)

The kernel loads its T×T output tile's input tile, halo included, into shared memory: one element per thread, `(T−1)S + K` square, guarded at the board edge. After the barrier, the first T×T threads sum the K×K taps.

The spec is `y[oy, ox] = Σ_{dy,dx<K} w[dy, dx] · x[oy·S + dy, ox·S + dx]` over the zero-padded input. Lemma has no padding construct, so padding is the input's border.

| mutant (each in all three geometries) | refused with |
|---|---|
| wrong stride (tile read at stride S + 1) | `a load of phase 1 at 2*tx + 20*ty reads an element that no single thread stored in phase 0` |
| off-by-one halo: a block one thread short | the same uninitialized read, at the halo column |
| off-by-one halo: the last input row not loaded | the same, at the halo row |
| missing `__syncthreads()` | `tile is loaded and stored in phase 0 (no barrier between a store and a load)` |
| wrong output index, shifted by one | `y: element 1 + 8*bx + 72*by + tx + 9*ty is outside [0, 81)` |
| wrong output index, transposed | `bend rejected the proof of eq_store_0` (values) |
| taps transposed: `w[dy, dx]` against `tile[.. + dx][.. + dy]` | `bend rejected` (values; `fold_as` finds the multisets differ) |

Large-grid mutants at 4M threads all refuse in under 5 s with no enumeration:

| mutant | refused with |
|---|---|
| missing barrier | loaded and stored in phase 0 |
| an unwritten shared element | no single thread stored in phase 0 |
| a duplicate shared writer | not shown to store each element at most once (no count past 2^16 threads) |
| a guard one too loose | a scratch read of an unwritten element |
| a scratch read past what was written | a scratch read of an unwritten element |

The tensor-core route proves a 19×19 board and refuses a 5×5 claim and a padding-0 claim (`mma A fragment`).

Differential tests check the symbolic machinery against enumeration:
- on 300 random small guard sets, with and/or, div and mod, `decompose` equals the enumerated `_boxes`
- `injective` never claims an injective map that enumeration finds is not one, including with `v // c` and `v % c` digit pairs and the block index as a parameter
- `_rejoin` evaluates equal to its input on 300 random sums of the three shapes it rewrites

## Trusted code

**Added:**
- `threads.py`: interval decisions, bisection, the positional-digit argument
- three laws in `symbolic.py`: min/max under comparisons, (a|b)&M distribution, x|y = 0
- `ints._quotient`
- `fold_sums.fold_as`

**Now trusted by its side conditions:** `_rejoin`'s three floor-division identities. On small readers they used to be re-checked by evaluation as well.

**Removed:** `_taken` and `_holds`, and the mask-based `_derive`, `_check_derived` and scratch checks. Enumeration is capped at 2^16 threads.

**Unchanged:** the integer bit trees are still checked in Bend. Every float claim still goes to Bend through `prove.check`. For a claim `fold_as` rewrote after Bend rejected it, Bend's part is reflexive.

## Gaps found

- **General `sub.s32`.** With the tile origin written `ix = bx·16 + tx` and `ox = bx·8 + tx`, nvcc computes `ox = ix − 8·bx`. `bitproof` certifies only the remainder form of `sub`. The general form needs ring identities in Bend (16bx + tx = 8bx + (8bx + tx)). The convolution source therefore computes `ix = ox + bx·(T·S − T)`.
- **Sliding-window sums.** These are gathered by the trusted Python multiset check (`fold_as`), not by Lemma's prover.
- **The tensor-core route is still a per-lane simulation.** It costs about 3 s per CTA (19×19: 6 CTAs, 18.5 s). Taps (3×3), stride (1) and 128 channels are compiled into the one PTX that exists, so only the board size and batch actually vary. Other K are refused, as they should be.
- **Still refused:** `selp` and predicated non-branch instructions; thread-dependent conditions before a loop; more than 64 boxes per path (`MAX_BOXES`); an element not a positional numbering once past 2^16 threads (for example `s[t % 128]`).
- **Parity corpus** (`run_parity.py`, 214 s): Bend proofs went from 35 to **37 of 146** in both modes (`tests/cuda/302d5713471e2ec2.cu`, `tests/test_kernels.py::TWO_COLUMNS`). Shipped pairs stay at 4/19, and no source that proved before stopped proving.
  - Six unproved sources changed first refusal. `or.pred`, `div.s32` and the overlapping `or` now get further, to loop invariants, a negative immediate or a `cvt.u64.u32`.
  - `astra_cumsum/call6.cu` now stops at the 2^16 enumeration cap: a 131,072-thread scratch writer whose layout the positional-digit check does not cover. Before, it failed later, in a Bend `or` law.
- **Unrelated to this branch:** run_stem takes 77 s and test_stem 280 s here, 78.7 s on the base commit. CONV3X3_REPORT's 2.9 s / 16 s come from an earlier state.

## Reproduce

```bash
cd prototypes/ptx_cfg
export PYTHONPATH=$(git rev-parse --show-toplevel):.
py=/home/sacco/github/lemma/.venv/bin/python
$py test_generalize.py                  # 12 tests, about 55 s
$py test_generalize.py --report         # the table above
$py run_conv3x3.py --mode plain --side 19
$py run_conv3x3.py --mode residual --side 11 --boards 2
```

All 12 existing PTX scripts and `test_generalize.py` pass, run in sequence from a snapshot of this tree:

| script | wall s |
|---|---:|
| run_rowsum | 1.79 |
| run_all | 16.89 |
| run_mm | 8.06 |
| run_bits | 10.19 |
| test_bitproof | 2.21 |
| test_uop | 0.12 |
| test_fold_sums | 4.05 |
| run_stem | 76.64 |
| test_stem | 279.82 |
| run_conv3x3 | 11.82 |
| test_conv3x3 | 28.73 |
| test_parity (51 tests) | 25.18 |
| test_generalize (12 tests) | 53.26 |
