# Reading PTX as a jump graph (exploratory, do not merge)

Question: instead of reading CUDA and recovering structured loops, read the PTX that nvcc
writes literally, as basic blocks and jumps, and prove the graph equal to the Lemma spec
with invariants at the jump targets (Floyd-style; translation validation). The proposer
(an LLM) gives the invariants; the checks go to Bend.

## Verdict

It works on the three shapes tried (a reduction, a running sum, a tiled product), and it removes the loop problem from the trusted reader.
Every loop becomes the same thing, a jump back to a cutpoint, so no reader rule has to
recognise loop forms. The cost moves into integer and bit arithmetic: nvcc rewrites `/`, `%`
and `+` as shifts, masks, `or` and magic multiplies, and inlines `expf` as a float bit trick.
The verifier has to prove those, and that is the harder half of what Lemma's prover already
finds hard.

## What was run (CPU only, no GPU)

| kernel (nvcc 13.5 -O3, sm_120) | result | time |
|---|---|---|
| row sum, 8 x 784 (unrolled 16x, store after the loop) | proved | 0.5 s |
| running sum, 1,000 x 256, written 8 ways (6 refused by today's reader) | all 8 proved | 1.3-3.3 s each |
| tiled product 256 x 256, tiles of 16, `__shared__`, 2 barriers per tile | proved | 6.9 s |
| running sum: stores before adding / 992 rows / adds 2x each row / wrong invariant | refused | |
| tiled product: one barrier (race) / tile of A read transposed | refused | |

"Proved" means every float condition is a flat claim that Bend derived through
`prove.check` under `LEMMA_STRICT=1`. The invariants were written by hand; no LLM proposed
any. All sizes are constants; a run-time `n` was not attempted. The integer conditions are
decided in Python
(`ints.py`, `vc.py`): loop entry, step, exit after exactly T trips, in-bounds accesses,
each output element written once, each shared array either loaded or stored in a phase, and
the shared stores of a phase covering every array the next phase loads. Those would have to
move into Bend, or stay as a small trusted checker, before this counts as a Lemma proof.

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
