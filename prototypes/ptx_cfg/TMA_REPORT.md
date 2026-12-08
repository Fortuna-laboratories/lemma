# Hopper TMA and mbarrier tile transfers

**Three NVRTC-compiled `compute_90` kernels prove in Bend under `LEMMA_STRICT=1`. All 22 mutations are refused, each at the stage that should catch it.** The kernels issue Hopper bulk tensor copies (`cp.async.bulk.tensor`) and track completion with `mbarrier` phases. Kernel 1 loads one tile, computes and stores. Kernel 2 is a double-buffered GEMM whose barrier parity flips every second K step. Kernel 3 uses the 1-D form with a plain second arrival. The verifier is a new file that the parity harness does not import. [Verifier](tma.py) · [Kernels and tests](test_tma.py)

| Kernel | Result | Bend claims (derived by Bend) | Stores | CTAs | TMA transfers |
|---|---|---|---:|---:|---:|
| 1 `tma_tile`: one 8×32 box per CTA, one phase, `out = x·x + 2x` | proved | 6 (6) | 800 | 6 | 6 |
| 2 `tma_gemm`: C = AB, 16×16 tile, K = 56 in four 16-wide steps over 2 stages, `elect.sync` leader | proved | 4 (4) | 1,024 | 4 | 32 per run |
| 3 `tma_row`: 1-D box into `.shared::cta`, two arrivals, `y = 3x` | proved | 4 (4) | 200 | 4 | 4 |

There is one claim per CTA. Each is a `Def` over the CTA's output box, so the derivation covers every element of the box. "Derived" means that Bend proved the claim. No claim was accepted because the kernel's expression was the spec's equation verbatim (`Result.identical` is empty). The tests assert that `prove.check` reports `ALL PROOFS CHECK` with `Result.claim` set. A control test proposes kernel 2 untiled, which is the spec's equation verbatim. `prove.check` accepts it without a derivation, and the report counts all four claims as identical and none as derived.

- **Kernel 1.** The PTX computes `fma(v, v, v + v)`, which Bend proves equal to `x·x + 2x`. x is 20×40, so the last row and column of boxes are partly out of bounds and zero-filled. The kernel's store guard keeps those elements out of `out`.
- **Kernel 2.** The last K step's A and B boxes are half zero-filled (columns and rows 56 to 63). The executed sums therefore contain 8 products of zeros per element. The claim proves only because the descriptor model supplies those zeros: any other fill value would leave extra terms. Bend proves each CTA's `sum[t:7](sum[kk:8](A[u0, 8t + kk] · B[8t + kk, u1 + n0]))` equal to `sum[k:56](A[i,k] · B[k,j])` at the CTA's offset.
- **Kernel 3.** This exercises `cp.async.bulk.tensor.1d.shared::cta`, `mbarrier.arrive.shared.b64` (the spelling without `::cta`) and an init count of 2.

## Refused mutations

Each mutation is the kernel's CUDA text with one `#define` changed, compiled again by NVRTC. The test asserts the refusing stage and a fragment of the reason. A parse failure would not count as a refusal, and none occurs.

| Mutation | Refused at | Reason (abridged) |
|---|---|---|
| K1: no `try_wait` | protocol | `ld.shared` reads a TMA destination before its transfer completed |
| K2: no `try_wait` in the K loop | protocol | same |
| K1: `expect_tx` of half the box (512 B) | protocol | TMA bytes 1024 exceed the expect_tx bytes 512 (byte count mismatch) |
| K1: `expect_tx` of two boxes (2,048 B) | protocol | deadlock: expects 2048 transaction bytes, only 1024 transferred |
| K2: `expect_tx` one tile short (1,024 of 2,048 B) | protocol | TMA bytes 2048 exceed the expect_tx bytes 1024 |
| K2: `expect_tx` one tile extra (3,072 B) | protocol | deadlock: expects 3072 transaction bytes, only 2048 transferred |
| K1: wait on parity 1 | protocol | `try_wait.parity 1` returns before phase 0 completed (wrong parity bit) |
| K2: parity not flipped on stage 2 (always 0) | protocol | returns for phase 0, which the lane already observed: stale phase |
| K2: parity inverted | protocol | `try_wait.parity 1` returns before phase 0 completed |
| K1: no `tid == 0` guard on the issue | protocol | `arrive.expect_tx` by threads 0 and 1 in one phase (missing single-thread / elect.sync guard) |
| K1: guarded `expect_tx`, every thread issues the TMA | protocol | thread 1's TMA into the tile while thread 0's transfer into it is in flight (duplicate TMA issue) |
| K2: warp 0 issues without `elect.sync` | protocol | same, threads 0 and 1 |
| K2: `elect.sync` in every warp (no warp guard) | protocol | same, threads 0 and 32 |
| K1: box row of the neighbouring CTA (`r0 ^ 8`) | **bend** | bend rejected the proof of `eq_out_cta_0_0_0` |
| K2: A box at the wrong row (`blockIdx.x` for `blockIdx.y`) | **bend** | bend rejected the proof of `eq_C_cta_1_0_0` |
| K1 spec: `3x` instead of `2x` | **bend** | bend rejected the proof of `eq_out_cta_0_0_0` |
| K2 spec: sums 48 of 56 terms | **bend** | bend rejected the proof of `eq_C_cta_0_0_0` |
| K2: stage refilled without the `__syncthreads()` consumer release | protocol | a lane reads the refilled stage while its transfer is in flight. With lane 31 elected (`RefillOrder` test), the refill itself is refused: lanes 0 to 30 may still read the stage |
| K1: `mbarrier.init` not ordered before use (no first `__syncthreads()`) | protocol | `try_wait` before `mbarrier.init` is ordered before it |
| K1: store guard dropped | coverage | `out[1, 0]` stored twice: zero-filled columns past W land on the next row |
| K1: box coordinates swapped (`{r0, c0}`) | template | no single expression covers CTA (0, 2, 0): its boxes are partly zero-filled |
| K3: second arrival missing | protocol | deadlock: 64 lanes wait on a phase that still expects one arrival |

The two coordinate mutations that Bend rejects stay in bounds, so the executor runs them and Bend refuses the claim. The swapped coordinates read partly zero-filled boxes and are refused one stage earlier. `test_tma.py` also unit-tests the reader, the descriptor rules, the zero fill and the trusted instance check (22 tests, 128 s). If `ptxas` is on the path, it also checks that ptxas 13.5 assembles all three modules for `-arch=sm_90`. That covers the inline-asm spellings, which NVRTC copies through without validating. The pip wheel `nvidia-cuda-nvcc` provides ptxas.

## What is checked

**Reader.** Three additive hooks in `ptx.py` (18 lines):
- `::` is allowed inside an opcode token, as in `.shared::cta` and `.mbarrier::complete_tx::bytes`. No existing spelling changes.
- Operands split at commas outside both `{}` and `[]`.
- A new frozen operand `TensorRef(base, coords)` reads `[%rd, {%r1, %r2}]`.

`tma.flatten_asm_scopes` rewrites the multi-line inline-asm scopes that NVRTC prints between `// begin inline asm` and `// end inline asm` (CUTLASS's `try_wait` loop, `elect_one_sync`):
- Their local `.reg` and labels become fresh `%tmaN_*` and `$tmaN_*` names.
- A nested scope is left as is and the reader refuses it.
- A `.shared .u64` scalar (an mbarrier) is read as 8 bytes.

`tma.decode` accepts exactly these forms and refuses every other spelling of the family:
- `mbarrier.init`
- `mbarrier.arrive[.expect_tx][.release.cta]`
- `mbarrier.try_wait.parity[.acquire.cta]`, with `.shared` or `.shared::cta`
- `cp.async.bulk.tensor.{1d,2d}.{shared::cluster,shared::cta}.global[.tile].mbarrier::complete_tx::bytes`
- `elect.sync`
- `fence.mbarrier_init.release.cluster`
- `cvta.param.u64`

Refused spellings include multicast, cache hints, 3-D and above, non-tensor bulk copies, `test_wait`, `inval` and `fence.proxy.async`. `lower_ptx.lower` and `uop.Op` are unchanged. They keep refusing the family, so `vc.verify_launches` and the parity harness cannot read a TMA kernel as one without asynchronous writes (tested). `try_wait` is accepted only in the spin idiom `L: try_wait p; @!p bra L`.

**Host contract (`TensorMap`).** This models `cuTensorMapEncodeTiled`:
- Dims are listed innermost first, as `{x, y}` lists coordinates.
- Float32, rank 1 or 2.
- Box dims 1 to 256, inner box extent a multiple of 16 bytes.
- Global strides are multiples of 16 bytes and must equal the dense row-major strides of the spec input it reads.
- No interleave, swizzle or element strides.
- Out-of-bounds elements are zero (`FLOAT_OOB_FILL_NONE`).
- The parameter must be a `.param .align 64 .b8 [128]` aggregate (a `__grid_constant__ CUtensorMap`). The TMA operand must be its `cvta.param` generic address.
- `complete_tx` counts the whole box, including the zero-filled part.

**mbarrier and TMA model.** Each barrier carries `(init_count, current_phase_parity, expected_tx_bytes, arrived_tx_bytes, pending_tma_writes)` plus a phase counter and vector clocks. Every lane of every CTA runs with concrete integers. The scheduler completes the oldest in-flight transfer only when no lane can otherwise progress, and refuses a deadlock.

- A TMA reserves its destination at issue and publishes it at phase completion. A lane may read TMA data only after its own `try_wait.parity` returned for that phase.
- `try_wait.parity p` returns true iff the barrier's current phase parity differs from p. Each lane must observe a barrier's phases one at a time, in order. A stale or skipped phase is refused.
- One thread per phase announces the bytes (`arrive.expect_tx`) and issues that phase's transfers, after its own announcement. Bytes issued never exceed bytes announced, and the phase completes only when every announced byte arrived. More arrivals than the init count are refused.
- Happens-before uses vector clocks:
  - `bar.sync` joins all lanes. A phase completion carries the join of its arrivals and issues, and a successful wait acquires it. `elect.sync` adds no ordering.
  - A TMA must be ordered after every earlier read and TMA write of its words. This refuses a stage refill without a consumer release, and two unordered transfers to one word.
  - `mbarrier.init` must be ordered before any other use of the barrier.
  - A phase may complete only after every lane that observed the previous phase did so.
  - Plain `ld/st.shared` follow the same rules. A generic store into a TMA destination is refused: no proxy fence is modelled.
- Global stores are bounds- and alignment-checked and exactly-once. Inputs are read-only and outputs are never read. A CTA may not exit with a transfer in flight.
- A kernel with `elect.sync` runs once per lane in `verify(elect_lanes=...)`, lanes 0 and 31 by default. The stored values must agree. The tests run kernel 2 with each of the 32 lanes elected.

**Claims.**
1. The stores of each CTA must form a box, and the boxes must cover the output once.
2. An untrusted proposer fits one expression over the box coordinates. It fits literal indices as affine functions and writes a K sum tiled.
3. The trusted `check` instantiates the expression at every element. It compares the result with the executed term modulo associativity and commutativity of +, x + 0 = x, x·0 = 0, −0 = 0 and the expansion of a finite `sum`.
4. Bend proves each CTA's expression equal to the spec at the CTA's offset.

The proposer tiles a sum at gcd(n, tile). Here that is 7×8 rather than 3×16 + 8: Bend proves equal tiles in 0.3 s, but took about 40 s per claim to split off the ragged remainder.

## Trusted base and assumptions

Trusted Python:
- The three reader hooks and the scope flattener.
- `decode`.
- `TensorMap` (the descriptor and zero fill).
- `_Reals`: integers concrete; `add/sub/mul/fma.f32` read as real `+ − × fma`, `.rn` and `.ftz` as the same real operation, as the repository's other real-number domains do.
- `_Cta` and `_Run`: the mbarrier, TMA, happens-before and scheduler rules above.
- `canon` and `check`.
- `prove.check` and Bend.

`propose` is untrusted.

PTX semantics taken from the ISA and not otherwise checked:
- Parity polarity: `try_wait.parity` waits for completion of the phase whose parity is the operand, so it returns true when the current parity differs.
- Coordinate order: dimension 0 is innermost.
- `complete_tx` counts the full box, and out-of-bounds elements read as zero.
- `elect.sync` elects one lane per warp.
- `bar.sync` orders shared memory among the CTA's threads.

[PTX ISA: mbarrier](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier) · [cp.async.bulk.tensor](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-tensor) · [cuTensorMapEncodeTiled](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)

**Limits.**
- One fixed launch is checked: a fixed grid, block, shapes and descriptors.
- Single-CTA clusters only: no multicast, no distributed shared memory.
- No swizzle, f32 only, no TMA store (shared to global).
- No warp-specialised producer/consumer with separate "empty" barriers. Nothing refuses it in principle, but no kernel exercises it.
- Control flow must not depend on data.
- The executed PTX is NVRTC's. ptxas assembles it for `sm_90`, but ptxas and SASS are trusted, and nothing ran on a GPU.
- The claims are over the reals, like Lemma's other proofs; they say nothing about float rounding.

## Reproduce

The run used CPython 3.13.18, CuPy 14.2.0 and NVRTC 13.5 (`--gpu-architecture=compute_90`, C++17, PTX 9.5 `.target sm_90`). `bend-lang.com/install.sh` was blocked (HTTP 403) in the environment that produced these numbers. Bend 2.0.40 therefore ran from a source checkout of `github.com/bendlang/bend` at `7ac3ae5`, through bun 1.4.4: `~/.bend/bin/bend` is a two-line wrapper calling `bun <checkout>/bend2/main.ts "$@"`.

```sh
export PYTHONPATH="$PWD:$PWD/prototypes/ptx_cfg" LEMMA_STRICT=1
cd prototypes/ptx_cfg
python test_tma.py -v          # 22 tests, about 2 minutes
python test_tma.py --summary   # the two tables above
```

After the reader change, `test_uop.py`, `test_parity.py`, `test_conv3x3.py` and `test_staging.py` still pass. Of the other suites, `test_backup`, `test_bitproof`, `test_fold_sums`, `test_int_parity` and `test_wave4_vc` pass. `test_generalize` passes when run alone; its wall-clock assertions fail when nine suites run at once. Three suites fail in this container for environmental reasons:

- `test_dtypes_vec_math`: 4 cases need `cuda_fp16.h` on NVRTC's include path. They fail the same way at the base commit `af0fb32`.
- `test_loop_infer`: 34 cases need `cupy.cuda.get_cuda_path()`, which is `None` here.
- `test_stem`: 6 cases need Lean to build Bend's BendTT kernel.
