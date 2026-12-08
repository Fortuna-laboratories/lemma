# Reading PTX as a jump graph (exploratory, do not merge)

Question: instead of reading CUDA and recovering structured loops, read the PTX that nvcc
writes literally, as basic blocks and jumps, and prove the graph equal to the Lemma spec
with invariants at the jump targets (Floyd-style; translation validation). The proposer
(an LLM) gives the invariants; the checks go to Bend.

Scacchi's compiled 9×9 bf16 stem now has a fixed-launch Bend verdict. The driver
checks the integer execution, the sparse-to-dense convolution, and both packed
outputs against a freshly traced Lemma tensor program. The tensor claim assumes
binary observations and real arithmetic. A separate word-level check retains
every f32/bf16 operation and rounding site. [Launch contract, results and commands](STEM_REPORT.md)

Both the stem and the tiled 3×3 convolution execute typed micro-ops from
`lower_ptx.py`. The convolution checks asynchronous shared-memory staging,
warp matrix loads and bf16 MMA for two CTAs with the residual on and off.
[Convolution contract and mutation tests](CONV3X3_REPORT.md)

For the compiled CUDA corpus, the parity harness measures whole-module parsing,
instruction lowering, concrete launches and Bend claims with both NVRTC math
modes. [Scorecard and source-reader retirement checklist](PARITY_REPORT.md)

Kernels on two GPUs that read a peer's memory, with the host synchronizing between
launches, prove with the rank as one more symbolic thread coordinate, u0 (the shard_map
reader's device variable): a Megatron row-parallel MLP half and a 2-rank all-reduce at
Llama-8B's MLP shape, with wrong peer pairings and missing partials refused by Bend.
[Directives, results and open questions](MULTI_GPU_REPORT.md)

The cutpoint verifier's integer checks are symbolic over boxes of threads: a guarded
launch with shared memory and a scratch buffer costs the same at 32 threads as at 67
million. Three CUDA-core convolutions prove (3x3 stride 1, 5x5 stride 2 with a halo,
3x3 on a 19x19 board) with nothing geometry-specific in the verifier, and the
tensor-core checker takes the board as a parameter. [Timings, convolution mutants and gaps](GENERALIZE_REPORT.md)

## Original cutpoint experiments

It works on the three shapes tried (a reduction, a running sum, a tiled product), and it removes the loop problem from the trusted reader.
Every loop becomes the same thing, a jump back to a cutpoint, so no reader rule has to
recognise loop forms. The cost moves into integer and bit arithmetic: nvcc rewrites `/`, `%`
and `+` as shifts, masks, `or` and magic multiplies, and inlines `expf` as a float bit trick.
The verifier has to prove those, and that is the harder half of what Lemma's prover already
finds hard.

### Initial measurements on CPU

| kernel (nvcc 13.5 -O3, sm_120) | result | time |
|---|---|---|
| row sum, 8 x 784 (unrolled 16x, store after the loop) | proved | 0.5 s |
| running sum, 1,000 x 256, written 8 ways (6 refused by today's reader) | all 8 proved | 1.3-3.3 s each |
| tiled product 256 x 256, tiles of 16, `__shared__`, 2 barriers per tile | proved | 6.9 s |
| running sum: stores before adding / 992 rows / adds 2x each row / wrong invariant | refused | |
| tiled product: one barrier (race) / tile of A read transposed | refused | |

"Proved" in this table means Bend derived every floating-point verification condition
through `prove.check` under `LEMMA_STRICT=1`. The initial runs used hand-written
invariants and constant sizes. Python checked loop entry, step and exit after exactly
T trips, access bounds, single-writer output coverage, and the reads and writes in
each shared-memory phase. The current cutpoint verifier also checks the integer
rewrites in Bend. The stem uses the finite-launch verifier described above.

Which PTX runs: these files come from nvcc 13.5. Lemma loads NVRTC's output today, so the
PTX text that is proved must be the PTX text that is loaded (`cuModuleLoadData`), with ptxas
the remaining compiler in between. A side observation: where a kernel reads shared memory
nothing stored, nvcc replaced the reads by NaN constants (undefined behaviour). The literal
reading sees the NaN and cannot prove anything about it.

The 8 ways of writing the running sum are: as written, index bumped, pointer bumped, while,
break, assignment under a condition, two rows at a time, and nested blocks of 8 rows. Today's
reader refuses all but the first and the condition (`refused.py`). At 1,000 rows, 5 of the 8
compile to byte-identical PTX, so one proof covers them. The other three each needed their own
4-line invariant.

The tiled product needs 6 invariants. Four registers change in the loop: the counter, two
pointers and the accumulator. The other two say what each shared array holds after the first
barrier of tile m. Each invariant is one line and mechanical (`run_mm.py`).

## Trusted base, like for like

| | lines |
|---|---|
| today: `clang.py` + `kernels.py` + `ipoly.py` + `libclang_tree.py` (+ `cuda.py`) | 3,371 (+716) |
| here: `ptx.py` (blocks and jumps, nothing else) | 143 |
| here: `sem.py` (one instruction table, used by the CPU runner and the symbolic one) | 255 |
| here: `symbolic.py` + `ints.py` + `vc.py` (bit arithmetic to integer arithmetic, VC generation, coverage, phases) | 944 |

So, like for like, about 1,340 trusted lines against about 3,400, for far fewer features (see
below). The last row is verifier, not reader. Under Francesco's rule it should become
untrusted: state the PTX semantics in Bend and let Bend check the integer conditions too.
That is the next step to probe, and the open risk: the conditions are about 32- and 64-bit
bit arithmetic, and Bend's naturals are unary. The C front end
(the preprocessor, pragmas, integer conversion, the issue #14 class of bugs) leaves the trusted
base. It is replaced by trust in ptxas (PTX to SASS) and in reading PTX's own semantics
correctly.

## What it costs

* **Bit arithmetic.** In the tiled product nvcc writes `tx / 16 * 256` as `(tx << 4) & 16128`.
  It writes `col + (I << 12)` as `or` and pointers as running 64-bit sums. `ints.py` turns
  these into `//`, `%` and `+` only where intervals prove the result is the same number. In
  this prototype that is a trusted Python rule; in Bend it needs bitvector lemmas over unary
  naturals.
* **Division by other constants** becomes `mul.hi` with a magic number (124 sites in the
  census of 116 repo kernels). It is not readable without a proved magic-division lemma.
* **`expf`** becomes `ex2.approx` plus `fma.rm`, a float-bits `shl` and magic constants (32 of
  116 kernels). Over the reals this is not exp. It needs a trusted idiom, as `expf -> exp` is
  trusted today, or `-use_fast_math` (2 instructions).
* **Unrolling and remainders.** At constant size nvcc unrolls by 8 or 16, or completely (40
  rows: no loop at all). At a run-time `n` it emits a 16x loop, 8x and 4x tails and a 1x loop
  (`k/cumsum_n.ptx`). That is 2 cutpoints and invariants over `n & 15` and `n & ~15`, and a
  trip count that depends on n, which this prototype does not decide (it enumerates m at
  constant T).
* **Proof writer.** Bend first refused the unrolled steps. The untrusted `prover_patch.py`
  (peel `sum[a+1+1+...]` repeatedly) and stating index constants as nested `+1` fixed that. The
  existing false negatives in `tests/false_negatives` (quotient composition, padded rows) are
  index-algebra proofs. PTX does not help with them; its bit tricks make them harder.
* **Not covered yet:** predicated non-branch instructions, `selp`, `max.f32` (762 in the
  census, and Lemma's `Max` reduction has no binary form), float compares, vector loads, 16-bit
  ops, conditions on the thread (`if (t < n)`), several loops, several launches, warp shuffles
  (none in the repo's kernels), atomics.

## Files

`ptx.py` reads PTX into blocks. `sem.py` holds the instruction table. `machine.py` runs a
kernel on the CPU (a reader test against numpy, not a proof: `check_machine.py`).
`symbolic.py` runs paths between cutpoints. `ints.py` holds the integer arithmetic. `vc.py`
holds the conditions and the call to the flat gate. `run_rowsum.py` runs the row sum, `run_all.py` the running sums and
`run_mm.py` the tiled product. `run_mm_wrong.sh` runs the two wrong tiled products, and
`refused.py` shows what today's reader does with the 8 running sums. Run them from this
directory with `PYTHONPATH=<repo>:.` and the repo's `.venv`.

`infer_loops.py` (untrusted) proposes the invariants those scripts write by hand: it runs
each loop one trip at a time from the registers that reach it, fits integer registers
linear in the trip, takes the trip count from the trip that leaves, fits running sums and
maxima to one body over all trips, and solves shared-memory phase contents from the one
storing thread. `vc.verify_launches` passes the proposal to `vc.verify`, which checks it as
it checks a hand-written one, except shared-memory phase invariants: `vc.verify` asks such a
callable at each element expression without checking it is one function of the element's
value (a pinned expected failure), so the automatic route drops proposals that need one.
Running maxima are proposed, but Bend does not derive their entry and step claims yet. `test_loop_infer.py` proves the row sum, the 8 running sums
and the tiled product with proposed invariants, and shows wrong kernels (store before add,
doubled, short, off by one trip, `max` for `add`, a missing barrier, a transposed tile) and
lying proposals (T ± 1, a wrong stride or counter, an extra term, a doubled or `max`
accumulator, a dropped register, swapped tiles) refused by `vc.verify` or Bend.

## Follow-up: the integer arithmetic in Bend

`vc.verify` collects the literal terms during the normal cutpoint run. For each
term with bit instructions or 32-bit wraps it checks a Bend law and joins the
law's arithmetic result to the polynomial consumed by the VC. Missing proofs,
checker failures and mismatched indices refuse the kernel. `run_bits.py` runs
the same gates and writes the checked matrix and running-sum laws to `bend/`.
The finite-launch stem uses a separate closed-word replay. [Stem verification](STEM_REPORT.md)

**How.** Each bit instruction is one more code of Lemma's opaque index operator
`io(code, a, b)`; `//` and `%` are already codes 0 and 1, so `Kernel.bend` would not change.
What the instructions do is stated as facts that are true of all naturals, one line each, as
`qr_b` and `dm_b` are today. All 21 are listed in `schemas.py`, which tests each against
Python's own operators over small ranges and the 32-bit edges (a sanity test, not a proof).
Constants above 2^14 are opaque names, because Bend counts in unary (a product near 2^16
overflows its stack). Whatever is true of their values is a fact Python checks on the
numbers, as the `sz_` facts are. Everything else is proved.

**What Bend checked.**

* 27 generated laws: every integer that an instruction of the tiled product (23) and the
  running sum (4) computes, read literally. That covers shifts, masks, `or`s, 32-bit wraps,
  signed widening and shared addresses. Each law proves a term equal to plain `+ * // %`
  arithmetic, including the bound showing that no 32-bit result wraps (`bitproof.py`,
  `literal.py`, `run_bits.py`). Each law checks alone in about 0.15 s, 3.7 s for the tiled
  product. A tampered law and a lane bound of 2^20 (the shift may then wrap) are refused.
* Hand-written: the tiled product's A index, carried on to the spec's form
  `4096 by + 256 (tx / 16) + tx % 16` (`bend/TileA.bend`).
* Magic-number division: the Granlund–Montgomery theorem, proved once (`bend/Magic.bend`):
  if M d = S + e and e A <= S, then floor(a M / S) = floor(a / d) for every a < A. It
  uses 35 lemmas on naturals (`NatLt`, `NatLe`, `NatRing`), all proved.
* Hand-written: nvcc's real `a / 196` from `image_resnet.cu` (`mul.hi.s32` with 1402438301,
  two shifts, an add) proved equal to `a / 196` for 0 <= a < 2^31, in 0.1 s
  (`bend/MagicUse.bend`). The constant premises are M·196 = 2^38 + 52 and 52·2^31 <= 2^38,
  checked in Python. A wrong divisor is refused.

**Trust boundary for the cutpoint driver**

The proof uses the instruction schemas, Python's checks of large constant
facts, and the instruction-to-term translation in `literal.py`. The lane, CTA,
iteration and pointer bounds come from the current VC. Global bases remain
variables in the laws. `symbolic.Terms` checks that the operands and result
fit the integer widths before an ordinary arithmetic operation or a narrowing
conversion can be used as an identity on its mathematical value.
The canonical polynomial join, path bounds, coverage and phase checks remain
part of this driver's trusted Python code.

**Standalone index-algebra experiment (`join_test.py`).** The bit stage turns the A index into
`(by*4096 + tx%16) + ((tx*16 // 256) % 64) * 256`. Lemma's existing index prover does not prove
that, read at `// 256` and `% 256`, it is the spec's `(16 by + tx/16, tx%16)`: Bend refuses
its proof. So the generator must also write the cancel and small-remainder steps, as
`TileA.bend` does by hand, or Lemma's proof writer must learn them.

**Still open.**

* `mul.hi` in the generator. The division above is hand-written. So are the
  negative-multiplier form that adds the dividend back (the next lines of the same resnet
  kernel) and the 16-bit forms.
* Masks above 2^14, such as `cumsum_n`'s `n & 2147483632`, which the generator refuses.
* Negative values. Run-time-`n` loops count a negated counter up to 0 (`neg.s32`), which the
  natural-number model cannot hold; it needs two's-complement facts.
* The cutpoint driver uses Python to decide loop exits (by enumerating m), coverage and shared-memory phases.
* Bend overflows its stack on a file holding all 23 tiled-product laws, though each checks
  alone. The cause is not diagnosed; `SMALL = 16384` is close to where the checker breaks.
