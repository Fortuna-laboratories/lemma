# N-stage `cp.async` pipelines with `ldmatrix` + `mma.sync`, proved at a loop cutpoint

Three NVRTC-compiled bf16 tensor-core GEMM pipelines are proved equal to their Lemma specs for any number of K-tiles. Each K-tile is 16 elements. The kernels are a 2-stage double buffer, a 3-stage ring and an asymmetric fa-5090-style pipeline. Every floating-point claim is derived by Bend through `vc._flat` under `LEMMA_STRICT=1`. The proof never unrolls the K loop. It takes the same number of loop-body executions (3S − 1 untrusted proposal trips, S symbolic trips and one exit trip) and the same Bend claims at 16 K-tiles as at 4,096. Kernel 3 has the buffering, group order and barriers of a flash-attention kernel. Its arithmetic is two GEMMs, `S = Q·Kᵀ` and `O = Q·Vᵀ`; there is no softmax and no P·V. All MMAs are bf16; FP16 MMA is not covered. [Verifier](pipeline.py) · [Tests](test_pipeline.py)

## Results

All runs used `LEMMA_STRICT=1`, NVRTC 13.5 and Bend 2.0.40 on 4 CPUs, with M = 64 and N = 32 (a 2 × 2 grid of 32 × 16 CTA tiles), 64 threads per CTA and K = 16 · KT. "Derived" counts claims Bend derived whose two sides differ. Each output also has a store claim, `sum[k: 16·KT]` against the spec's `sum[k: K]`. That claim is the end of the induction chain and is identical to the spec after the constant `16·KT` is written as `K`, so it is reported but not counted.

| Kernel | Stages | Target | K-tiles | Loop trips | Body runs | Bend claims derived | Verdict | Wall time |
|---|---:|---|---:|---:|---:|---:|---|---:|
| 1 `gemm2` | 2 | sm_120 | 16 | 15 | 8 | 3 / 3 (+1 store) | PROVED | 14.1 s |
| 1 `gemm2` | 2 | sm_120 | 4,096 | 4,095 | 8 | 3 / 3 (+1 store) | PROVED | 13.5 s |
| 1 `gemm2` | 2 | sm_90 | 16 | 15 | 8 | 3 / 3 (+1 store) | PROVED | 13.9 s |
| 1 `gemm2` | 2 | sm_90 | 4,096 | 4,095 | 8 | 3 / 3 (+1 store) | PROVED | 12.5 s |
| 2 `gemm3` | 3 | sm_120 | 16 | 14 | 12 | 4 / 4 (+1 store) | PROVED | 16.1 s |
| 2 `gemm3` | 3 | sm_120 | 4,096 | 4,094 | 12 | 4 / 4 (+1 store) | PROVED | 15.9 s |
| 2 `gemm3` | 3 | sm_90 | 16 | 14 | 12 | 4 / 4 (+1 store) | PROVED | 15.5 s |
| 2 `gemm3` | 3 | sm_90 | 4,096 | 4,094 | 12 | 4 / 4 (+1 store) | PROVED | 15.6 s |
| 3 `dual` | 2 (+1 single V) | sm_120 | 16 | 15 | 8 | 6 / 6 (+2 store) | PROVED | 20.8 s |
| 3 `dual` | 2 (+1 single V) | sm_120 | 4,096 | 4,095 | 8 | 6 / 6 (+2 store) | PROVED | 20.7 s |
| 3 `dual` | 2 (+1 single V) | sm_90 | 16 | 15 | 8 | 6 / 6 (+2 store) | PROVED | 22.5 s |
| 3 `dual` | 2 (+1 single V) | sm_90 | 4,096 | 4,095 | 8 | 6 / 6 (+2 store) | PROVED | 18.7 s |

Body runs are the loop-body executions of the whole proof: 3S − 1 proposer trips, S symbolic trips and one exit trip. They and the claim list are identical at KT = 16 and KT = 4,096. Wall time is dominated by Bend's claim checks; the Python side takes about 1–2 s in every row.

| Kernel | Bend claims (each derived) |
|---|---|
| Kernel 1 `gemm2` | `C:entry`, `C:step r=0`, `C:step r=1` (+ `C:store`) |
| Kernel 2 `gemm3` | `C:entry`, `C:step r=0`, `C:step r=1`, `C:step r=2` (+ `C:store`) |
| Kernel 3 `dual` | `S:entry`, `S:step r=0`, `S:step r=1`, `O:entry`, `O:step r=0`, `O:step r=1` (+ `S:store`, `O:store`) |

## Mutations

Each mutation changes the CUDA source and is recompiled by NVRTC. The cached PTX is in `k/pipeline/`.

| Mutation | Kernel | Refused by | Reason |
|---|---|---|---|
| `cp.async.wait_group` removed (read of an unretired slot) | gemm2 | async check | `shared read before completion or barrier` |
| `wait_group 2` where only 1 group may stay in flight | gemm2, gemm3 | async check | `shared read before completion or barrier` |
| `__syncthreads()` before the slot overwrite removed | gemm2 | async check | `async overwrite before completion or barrier` |
| `__syncthreads()` before the single V buffer is overwritten removed | dual | async check | `async overwrite before completion or barrier` |
| Wrong stage index `(kt + 1) % 3` instead of `kt % 3` | gemm3 | async check | `shared read before completion or barrier` (slot of tile k+1, still in flight) |
| Wrong stage index `(kt + 1) & 1` instead of `kt & 1` | gemm2 | async check | `shared read before completion or barrier` |
| B tile copied transposed (B read as `[K, N]`, N = K = 256) | gemm2 | **Bend** | `bend rejected the proof of eq_step_C_r0` and `_r1` (entry derived) |
| Wrong spec: `sum_k A[i,k] Bt[k,j]` (B transposed in the spec, N = K) | gemm2 | **Bend** | `bend rejected the proof of eq_step_C_r0` and `_r1` |
| Wrong spec: `sum_k A[i,k] Bt[j,k]^2` | gemm3 | **Bend** | `bend rejected the proof of eq_step_C_r0`, `_r1` and `_r2` |

The proposed invariant is untrusted. Four lying proposals are refused by the entry or step check: a pointer advancing 2 bytes too far per q, one `cp.async` group too few in flight, a pending slot holding the wrong tile, and an accumulator claimed to be an integer. The affine integer domain has unit tests for the bit tricks nvcc emits and for undecided values refusing.

## Pipeline model

**Asynchronous copies.** `bounded.AsyncShared` is reused unchanged. Each lane keeps a FIFO of committed `cp.async` groups, and a copy reserves its 8 destination halfwords at issue. `wait_group N` moves all but the lane's newest N groups to the retired list, and only a CTA-wide `bar.sync 0` publishes retired halfwords. Reading a reserved halfword refuses. So does a copy or store that overlaps a halfword read or written by another lane since the last barrier. `ldmatrix` reads count as foreign to every lane. Any group left at `ret` refuses.

**Ring-buffer cutpoint.** The verifier finds the single loop head, a cycle head of the PTX graph. At the head the invariant has four parts:

- Every live register, as an affine form in `q` and the CTA coordinates `bx`, `by`.
- Each lane's FIFO: the slot address of every in-flight halfword and which input element it will hold, affine in `q`.
- The reserved set.
- The reader and writer ownership left from the last barrier interval.

Published shared data is forgotten at the head, so a later read of it refuses. Float registers are cut. `Cut(tid, reg)` stands for the spec's partial reduction over the first 16·k elements of K.

**Residues.** The K-tile index is written k = S·q + r, and the body is run symbolically once per residue r. The ring slot `k mod S` is then a concrete number in every trip, while global addresses stay affine in `q`. The trip from residue r must reach the invariant for residue r + 1 (q + 1 after r = S − 1) over the box `S·q + r ≤ T − 2`. Branches must be decided over that box. The last trip (k = T − 1) runs concretely through the drain and the stores, where T = KT − S + 1. A wrong T fails one of the two runs.

**Untrusted proposal.** The proposer runs the first 3S − 1 trips concretely and fits each residue's invariant through k = r + S and r + 2S. The checker accepts nothing from it unchecked. Entry compares the prologue's state with the q = 0 instance. Each step and the exit then follow from the fitted invariant. Liveness at the head decides which registers the invariant must carry.

**Integers.** Values are bit patterns or exact affine forms over the box `(q, bx, by)`. Every rule is exact or refuses:

- **Ring operations:** `add`, `sub`, `neg`, `not`, `mul` and `shl` by a constant keep a representative modulo 2^w. A value that wraps differently at different points, such as `-1536·q` on sm_90, stays usable. Every use that needs the integer itself pins it to one wrap interval over the whole box, or refuses. These uses are comparisons, right shifts, division, conversion and address formation.
- **Masks:** `and`, `or` and `xor` with a mask below the lowest bit any variable reaches are decided. Examples are `k & 1` and `~(k << 10) & 1024` for odd and even k.
- **Floor division:** `shr`, `div` and `rem` by constants, and `mul.hi`/`mul.wide` followed by a shift by a magic constant, are exact when the carry is one number over the box. nvcc emits these for `kt % 3`: `mul.hi.u32 … -1431655765` on sm_120 and `mul.wide.u32` + `shr.u64 33` on sm_90.

**Warp collectives.** All 64 threads must reach the same `bar.sync`, `ldmatrix` or `mma` site in the same order; divergence refuses. Scalar divergence that rejoins before the next collective is allowed, such as `if (t < 32)` around the B copy. `ldmatrix` and the MMA fragment layout use `sem.ldmatrix_x4` and `sem.mma_bf16`. The MMA is read over the reals as `D[m,n] = C[m,n] + Σ_t A[m,t]·B[t,n]`, a symbolic term over the 16 decoded halfword pairs. Operands must be loaded bf16 elements, and zero-fill or an unloaded register refuses.

## What Bend proves and what Python checks

**Bend, through `vc._flat` and `prove.check`, with `res.ok and res.claim is not None`.** For each output and its spec `out[i,j] = sum_k X[i,k]·Y[j,k]`, with i = 32·by + wi and j = 16·bx + wj:

- *entry*: `0.0 = sum[k: 0](…)`
- *step r*, for each residue r and over q ∈ [0, Q_r), where Q_r counts the tiles m < KT with m mod S = r and m = S·q + r: `16 decoded MMA products + sum[k: 16·m](…) = sum[k: 16·m + 16](…)`. The products are the halfwords the fragments actually hold, generalised over the CTA tile. For Kernel 1, r = 1:
  ```text
  want: sum[v5:16 * (2 * v0 + 1) + 1 + … + 1](A[32 * v1 + v3, v5] * Bt[16 * v2 + v4, v5])
  got:  A[32 * v1 + v3, 16 * (2 * v0 + 1) + 1 + … + 1] * Bt[16 * v2 + v4, 16 * (2 * v0 + 1) + 1 + … + 1] + (…
         + sum[v5:16 * (2 * v0 + 1)](A[32 * v1 + v3, v5] * Bt[16 * v2 + v4, v5]))
  ```
  The step claim ranges over every tile m < KT. The symbolic trips cover m ≤ T − 2. The last trip and the S − 1 drain stages are Python-checked to be its instances at m = T − 1 … KT − 1.
- *store*: `sum[k: 16·KT](…)` against the spec. This is the end of the chain and is reported, not counted.

**Python, the trusted side of this prototype.**

- The PTX semantics: `sem`'s instruction table, `lower_ptx`, the ldmatrix/MMA layouts and `AsyncShared`'s ordering rules.
- The affine integer rules.
- The state comparisons at entry, step and exit.
- Generalisation of the products over the tile. The affine fit is untrusted, but the check against every lane is trusted.
- Output coverage: one 32 × 16 tile per CTA, each element stored exactly once, the grid covering the output.
- The instance checks for the drain stages.

## Kernels

All three kernels share one CUDA prelude (`pipeline.PRELUDE`), written with inline-asm `cp.async.cg.shared.global` (16 bytes), `commit_group`, `wait_group N`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. They take A[M,K] and Bt[N,K] as row-major bf16, so B is column-major. Each CTA has 2 warps; each warp computes 16 rows by 16 columns as 2 MMAs per K-tile. `#pragma unroll 1` keeps the K loop a loop.

- **Kernel 1 (`gemm2`), 2-stage double buffer.** The prologue copies tile 0. Trip k prefetches tile k+1 into slot (k+1) & 1, waits with `wait_group 1`, then `bar.sync`. It then runs `ldmatrix` + MMA on slot k & 1, followed by a second `bar.sync`, the WAR barrier before trip k+1 overwrites slot k & 1. The drain is `wait_group 0`, then `bar.sync`, then tile KT−1.
- **Kernel 2 (`gemm3`), 3-stage ring.** The prologue copies tiles 0 and 1. Trip k waits with `wait_group 1`, then `bar.sync`, then prefetches tile k+2 into slot (k+2) % 3, which was last read at trip k−1 and is ordered by this barrier. It then computes slot k % 3. The drain is `wait_group 1`, `bar.sync`, tile KT−2, then `wait_group 0`, `bar.sync`, tile KT−1.
- **Kernel 3 (`dual`), asymmetric fa-5090-style pipeline.**
  - **Structure.** The {Q, K} tiles are double-buffered and the V tile is single-buffered. Trip k issues V_k, which is in flight during the first MMA. It retires {Q,K}_k with `wait_group 1` and `bar.sync`, then runs `S += Q·Kᵀ`. It prefetches {Q,K}_{k+1}, retires V_k with `wait_group 1` and `bar.sync`, then runs `O += Q·Vᵀ` with the Q fragment still in registers. A final `bar.sync` orders the V reads before trip k+1 overwrites V.
  - **Spec.** `S = Q·Kᵀ` and `O = Q·Vᵀ`, each reduced over the pipelined dimension.
  - **What is left out.** This is the pipeline skeleton of a flash-attention kernel: buffering, group order and barriers. The softmax and the f32→bf16 cast of P before P·V are not modelled, because Lemma's IR has no bf16 rounding to state them in.

## Reproduce

```bash
curl -fsSL https://bend-lang.com/install.sh | sh && export PATH="$HOME/.bend/bin:$PATH"
pip install numpy pytest cupy-cuda13x nvidia-cuda-nvrtc nvidia-cuda-runtime   # no GPU needed
cd prototypes/ptx_cfg && export PYTHONPATH=$(git rev-parse --show-toplevel):.
LEMMA_STRICT=1 python pipeline.py --arch compute_120 --k-tiles 16     # all three kernels
LEMMA_STRICT=1 python pipeline.py --arch compute_90 --k-tiles 4096
LEMMA_STRICT=1 python -m pytest -q test_pipeline.py
```

`pipeline.compile_ptx` caches NVRTC's PTX in `k/pipeline/`, keyed by the SHA-256 of the architecture and source. The committed cache includes the three kernels on both targets and every mutant, so the tests read the exact PTX text proved. NVRTC is needed only for a changed source.

| Kernel (default launch) | sm_120 PTX | sm_90 PTX |
|---|---|---|
| gemm2 | `k/pipeline/8f25d22d002f18ae.ptx`: 177 instructions, 8 blocks | `k/pipeline/f14457904ee1a95c.ptx`: 182 instructions, 11 blocks |
| gemm3 | `k/pipeline/83a93dc837a70d6d.ptx`: 218 instructions, 10 blocks | `k/pipeline/6ca20a729be46592.ptx`: 231 instructions, 13 blocks |
| dual | `k/pipeline/a832b13ffa75c59e.ptx`: 253 instructions, 12 blocks | `k/pipeline/ee196bbbaf7ee369.ptx`: 254 instructions, 12 blocks |

## Limits

- **One k16 step per stage.** The tile is BK = 16. A step claim with 32 written-out products (BK = 32) exceeded the prover's search budget in a probe. Wider stages need the step claim split per MMA k-step.
- **Minimum K-tiles.** The proposer samples k = r + S and r + 2S, so KT ≥ 4S − 1: 7 for two stages, 11 for three. Smaller counts refuse with `the proposer needs at least …`.
- **Kernel shape.**
  - There is exactly one K loop.
  - Each accumulator accumulates onto itself (no register rotation across trips).
  - One MMA per accumulator per trip.
  - No stores inside the loop, which refuse.
  - Shared data published before the head is not carried across it. A kernel keeping a resident shared tile across trips would refuse.
- **Launch.** The CTA coordinates are symbolic, so one run covers the whole grid. Threads are concrete, 64 per CTA, and the grid is two-dimensional.
- **Semantics trusted.**
  - The MMA is read over the reals.
  - `cp.async` sources are generic addresses of global buffers, as nvcc emits them (as in [CONV3X3_REPORT.md](CONV3X3_REPORT.md)).
  - The ordering model is the existing `AsyncShared` one: a converged CTA barrier publishes retired groups.
- **bf16 only.** `sem.mma_bf16` and `lower_ptx` decode only `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`; the FP16 form is not covered.
- **No GPU run.** Nothing here executed on a GPU. Only Bend's verdicts count, and there are no numeric checks.

## Existing tests

No existing file in `prototypes/ptx_cfg` changed. This work adds only `pipeline.py`, `test_pipeline.py`, this report and the PTX cache. `vc.py`, `symbolic.py` and `bitproof.py` are imported, not edited.

`test_pipeline.py` passes 23 tests with 9 subtests. They include an unmutated N = K = 256 launch of Kernel 1, the positive control for the two Bend refusals that use that shape. The existing `test_*.py` files in this directory pass 301 tests before and after this change. 36 test IDs fail identically on the unmodified base branch (`af0fb32`) and with this branch applied. The failure lists were diffed and are equal. One test from each file was rerun alone, serially, without `LEMMA_STRICT` exported, and failed for an environmental reason:

| File | Failing IDs | Cause in this environment |
|---|---:|---|
| `test_loop_infer.py` | 28 | `cupy.cuda.get_cuda_path()` is `None`: no CUDA toolkit to build the `-I…/include` NVRTC option (`Path(None)` → `TypeError`) |
| `test_stem.py` | 6 | BendTT `--verdict` needs Lean v4.34.0; the elan download from GitHub was refused by the network |
| `test_dtypes_vec_math.py` | 2 | NVRTC cannot open `cuda_fp16.h`: no CUDA headers installed |

So the existing tests are untouched but not all green here. The 36 failures need a CUDA toolkit and Lean, which this environment did not have. The new kernels avoid both: they include no CUDA headers, and every claim goes through the flat gate, which does not use BendTT.
