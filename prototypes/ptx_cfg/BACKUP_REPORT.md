# Scacchi's binned backup kernel in PTX: first slice

**Verdict.** All three instantiations of `backup_kernel` now parse, and every instruction lowers to the canonical micro-op layer: 3,018 of 3,018 non-jump sites for K = 9. Float comparisons, `selp` and short float-guarded diamonds now have a reading over the reals. With it, small kernels built from the backup's patterns prove end to end through `vc.verify` and Bend: `>` (`selp` and a two-sided diamond), `<`, `==`, a spike `x > 0 ? 1 : 0`, and a one-sided diamond. `>=` and `!=` read correctly but are refused by a false negative of Lemma's proof writer (it cannot derive `b = 1 − (1 − b)`). Inside the real `backup_kernel<9>` PTX, one fragment is proved: the stage-2 normalisation, `w[v] = tot > 0 ? wv[v] / max(tot, FLT_MIN) : 1 / max(nv, 1)`, for all 32 lanes, from stated entry registers. **The whole kernel is not proved.** It is refused at its launch ABI, and every later stage has a named blocker (see the roadmap).

**Correction to the premise.** The kernel has zero atomics, as stated. It is not free of warp shuffles. Each entry has **45 `shfl.sync`** (25 butterfly, 15 down, 5 index), **6 `vote.sync.ballot`** and **15 `bar.warp.sync`**:

- `warp_sum` and `warp_prod` use butterfly shuffles.
- Stage 4's prefix sums use `__shfl_down_sync`.
- The lump broadcast uses `__shfl_sync`.
- The compaction of legal actions uses `__ballot_sync` + `__popc`.

The result is still deterministic (nothing depends on scheduling), but a proof needs a warp-level semantics.

## Artifact and reproduction

- **Source:** Scacchi commit `f76bfe2`. `backup.cu` has SHA-256 `14652be3…63d5` and `backup_lane.cuh` has `357da372…dbeff`. Neither file was modified.
- **Compiler:** Scacchi's wheel nvcc **13.3.73** (CL-38244171), with the flags and include paths of `STEM_REPORT.md`.
- **What was checked in:** the whole PTX module as nvcc wrote it, at `k/backup_kernel.ptx` (SHA-256 `bf599f39…e397`). It holds the three entries `backup_kernel<9>`, `<65>` and `<0>`, and the module's one `.extern .shared .align 16` declaration.
- **Assembly:** `ptxas -arch=sm_120a -v` assembles it cleanly.
  - K = 9 (what the search uses): 59 registers, no spills.
  - K = 65: 64 registers, 16 B spill.
  - K = 0 (the generic entry): 64 registers, 24 B spill.
  - No CTA barriers anywhere.

The small kernels `k/select.cu` → `k/select.ptx` (SHA-256 `02e86dd0…d418`) use the same nvcc and flags, without the XLA include paths.

```bash
cd /home/sacco/github/lemma-ptx-backup/prototypes/ptx_cfg
native=/home/sacco/github/Scacchi/scacchi/native_binned
packages=/home/sacco/github/Scacchi/.venv/lib/python3.13/site-packages
cuda="$packages/nvidia/cu13"
tmp=$(mktemp -d /tmp/lemma-backup-XXXXXX)
"$cuda/bin/nvcc" -ptx -O3 -std=c++17 -arch=compute_120a \
  -I"$native" -I"$packages/jaxlib/include" -I"$cuda/include" \
  "$native/backup.cu" -o "$tmp/backup.ptx"           # 1.4 s; XLA header warnings only
cmp "$tmp/backup.ptx" k/backup_kernel.ptx
"$cuda/bin/ptxas" -arch=sm_120a -v k/backup_kernel.ptx -o "$tmp/backup.cubin"
"$cuda/bin/nvcc" -ptx -O3 -std=c++17 -arch=compute_120a k/select.cu -o "$tmp/select.ptx"
cmp "$tmp/select.ptx" k/select.ptx

export PYTHONPATH=/home/sacco/github/lemma-ptx-backup:.
py=/home/sacco/github/lemma/.venv/bin/python
"$py" run_backup.py --inventory            # the tables below
"$py" run_backup.py                        # select kernels + stage-2 fragment at nv = 5
"$py" run_backup.py --nv 100 --A 128       # the fragment through both normalisation loops
"$py" test_backup.py -v                    # 24 tests
```

## Inventory

`ptx.read_module` reads all three entries. The table counts static instruction sites. "Back edges" counts the retreating edges of a depth-first walk from the entry, one per loop head reached.

| | K = 9 | K = 65 | K = any |
|---|---:|---:|---:|
| Instructions | 3,179 | 3,507 | 3,840 |
| Opcode forms | 86 | 85 | 86 |
| Basic blocks / CFG edges | 244 / 394 | 303 / 479 | 431 / 713 |
| Conditional branches | 151 | 177 | 283 |
| … guarded directly by a float `setp` | 11 | 7 | 7 |
| Back edges (loops) | 29 | 53 | 62 |
| Warp collectives (`shfl`, `vote`, `bar.warp.sync`) | 66 | 66 | 66 |
| Float comparisons (`setp.*.f32/f64`) | 86 | 77 | 49 |
| Selections (`selp`) | 87 | 104 | 98 |
| … chosen by a float predicate | 45 | 40 | 12 |
| Float arithmetic | 1,127 | 1,088 | 1,000 |
| Float ↔ integer conversions | 51 | 52 | 49 |
| Memory accesses | 575 | 648 | 661 |
| Atomics | 0 | 0 | 0 |

Every entry has `.maxntid 256` and seven pointer parameters. It also has two by-value aggregates, `Dims` (24 B) and `Offsets` (80 B), read with `ld.param.b32 [param+k]`. Each warp carves its region from the dynamic `extern __shared__` buffer at `smem + wid * warp_floats`.

Of the 87 `selp` sites in K = 9, 64 are `selp.b32` and 23 `selp.f32`. 60 of the `selp.b32` have the shape `selp.b32 R, 1, 0, p`, an integer 0/1 made from a predicate; 4 are `selp.b32 R, R, R, R`. 45 of the 64 `selp.b32` take a predicate defined directly by a float `setp`. In the source, 0/1 integers from float comparisons are summed into stage 3's rank and stage 5's count `cnt`; the sites were not attributed one by one.

### Opcodes (K = 9 / K = 65 / K = any)

```
add.f32 206/218/176      add.f64 6/6/6         add.s32 354/448/500     add.s64 20/22/32
and.b32 40/40/71         and.pred 15/15/15     bar.warp.sync 15/15/15  bra 151/177/283
bra.uni 9/24/19          cvt.f64.f32 6/6/6     cvt.rn.f32.f64 5/5/5    cvt.rn.f32.s32 2/2/3
cvt.rn.f32.u32 29/30/26  cvt.rzi.s32.f32 9/9/9 cvt.s64.s32 1/1/2       cvt.u64.u32 3/3/6
cvta.to.global.u64 6/6/6 div.rn.f32 87/80/69   div.rn.f64 5/5/5        div.s32 1/1/1
fma.rn.f32 330/318/306   ld.global.nc.b32 11/11/15  ld.global.nc.b8 7/7/7  ld.global.nc.f32 7/7/7
ld.param.b32 26/24/25    ld.param.b64 7/7/7    ld.shared.b32 342/388/369  ld.shared.b64 2/2/2
ld.shared.v2.b32 37/65/57  ld.shared.v4.b32 6/6/6  mad.lo.s32 22/21/19  mad.lo.s64 1/1/0
max.f32 178/159/136      max.f64 1/1/1         max.s32 0/5/1           max.u32 5/0/0
min.f32 77/69/57         min.s32 1/6/2         min.u32 5/0/0           mov.b32 136/223/287
mov.b64 16/16/16         mov.pred 7/7/7        mov.u32 5/3/3           mul.f32 56/55/78
mul.lo.s32 14/10/13      mul.lo.s64 0/0/1      mul.wide.s32 2/2/2      mul.wide.u32 9/9/10
neg.s32 1/1/3            not.b32 7/6/10        not.pred 6/6/6          or.b32 9/10/12
or.pred 19/19/20         popc.b32 11/11/11     rcp.rn.f32 2/2/3        ret 1/1/1
selp.b32 64/67/42        selp.f32 23/37/56     setp.eq.b16 5/5/5       setp.eq.b32 46/71/138
setp.eq.f32 15/15/15     setp.ge.s32 25/31/44  setp.ge.u32 3/3/3       setp.gt.f32 20/16/16
setp.gt.s32 2/6/10       setp.gt.u32 6/3/6     setp.le.f32 45/40/7     setp.le.s32 1/1/1
setp.leu.f32 1/1/6       setp.leu.f64 5/5/5    setp.lt.s32 20/27/41    setp.lt.u32 51/53/70
setp.ne.b16 2/2/2        setp.ne.b32 18/30/32  shfl.sync.bfly.b32 25/25/25  shfl.sync.down.b32 15/15/15
shfl.sync.idx.b32 5/5/5  shl.b32 107/115/153   shl.b64 0/0/4           shr.s32 4/4/4
shr.u32 13/14/22         st.global.b32 2/4/34  st.shared.b32 123/122/117  st.shared.v2.b32 3/3/13
st.shared.v4.b32 2/2/2   sub.f32 179/175/163   sub.s32 5/11/21         vote.sync.ballot.b32 6/6/6
xor.b32 2/2/2
```

There are no `expf`, `logf` or `sqrtf` calls: no `ex2`, `lg2` or `sqrt` sites in any entry. The float math is add, sub, multiply, FMA, min/max, IEEE division (`div.rn.f32`, 87 sites) and `rcp.rn.f32`. The normalisation of the policy accumulates in a wider format, and it also shows in the inventory: 28 sites per entry.

- `cvt.f64.f32`, `add.f64`, `max.f64`, `setp.leu.f64`, `div.rn.f64` and `cvt.rn.f32.f64`.
- 64-bit values cross the warp as two 32-bit shuffles: `mov.b64 {lo, hi}`, two `shfl`, then `mov.b64` back.

Like every floating type, these read as reals here (dtype-blind). The one inline-asm `rcp.approx.ftz` path is compiled out (`BACKUP_FAST_RECIP` is off).

### Data-dependent structure, by stage of `backup_lane.cuh` (FAST = false)

| Stage | Pattern in the PTX | Why it is hard |
|---|---|---|
| Kernel entry | `b >= B` return; `repaired[b]` byte → zero-fill loop | A byte-valued branch; a runtime `B` |
| `load_edges` | `a = (int)(((float)idx + 0.5f) * Kinv)`: `cvt.rn.f32.u32`, `mul.f32`, `cvt.rzi.s32.f32` (9 sites) | Integer division computed in float32 |
| Stage 0 | `__ballot_sync` + `__popc` compaction of legal actions into `vlist`, `nv`; per-action exclusive cumsum with `fmaxf(cs - x, 0)` | Integers from input bytes; runtime trip counts |
| Stage 1 | `J[q,i] = Π_v fma(t_q, h, lo)` over `nv` legal actions (unrolled by 4 + remainder) | A product of runtime length; Lemma has no product reduction |
| Stage 2 | quadrature items, `h / fmaxf(own, FLT_MIN)` (`div.rn.f32`), f64 `tot` by a 5-step butterfly of two 32-bit halves, `tot > 0 ? wv / max(tot, tiny) : 1/max(nv,1)` as a **diamond** | Warp reduction; the select (proved here as a fragment) |
| Stage 3 | rank `+= (wu > wa) | (wu == wa & u < v)` (60 `selp.b32 R,1,0,p`), store at `S.ordw[rank]` | An integer computed from float comparisons, then used as an address |
| `scale` | `warp_prod` of row sums of zero-weight actions | Butterfly product |
| Stage 4 | convolution chain over ranks, `float4` loads at `lane - g - 1`, `__shfl_down_sync` suffix sums, `__shfl_sync` broadcast of the lump | Warp scan; vector loads at negative offsets |
| Stage 5 | `cnt += S.pts[k] <= fine` gives `S.up`; two binary-search `while` loops over `S.up`; tent projection; `o[k] = r / max(Σr, FLT_MIN)` | Data-dependent loops on integers computed from floats |

## What changed in the verifier (all general, all fail-closed)

**Reader (`ptx.py`).** Two new operand forms are read: `%r|%p`, the `shfl.sync` destination pair (`Pair`, allowed only as the first operand), and the sink `_` in a vector. The sink is accepted only in a `mov` destination; every other position is refused.

**Lowering (`lower_ptx.py`, `uop.py`).** New micro-ops:

- `Op.SHFL`: `shfl.sync.{up,down,bfly,idx}.b32`, with or without `|p`.
- `Op.VOTE`: `vote.sync.ballot.b32` and `vote.sync.{all,any,uni}.pred`.
- `Op.WARP_SYNC`: `bar.warp.sync`. It is deliberately not `Op.BARRIER`, which advances CTA-wide shared phases.
- `Op.POPC`: `popc.b32` only.

Further accepted forms:

- `cvt.{rni,rzi,rmi,rpi}.<int>.{f32,f64}`, float to integer; `.ftz` forms still refuse.
- `setp.<cmp>.f64`, ordered and unordered, without `.ftz`.
- `ld`/`st` of `.b8`, through a memory-only type table: `b8` is not added to `WIDTH`, so `mov.b8` and `selp.b8` still refuse.

**Single-lane domains (`sem.py`).** `Bits`, `Words` and `Terms` all refuse the three collectives ("warp rendezvous required"). The PTX-ISA semantics of `shfl.sync` (all four modes, clamp and segment mask) and of `vote.ballot` exist as pure functions, `sem.shfl_sync` and `sem.vote_ballot`. They require a whole converged warp with mask `0xffffffff`, are unit-tested, and the warp-sum test checks them. No executor uses them yet.

**Concrete runner (`Bits`).** It now computes `popc` and float → integer conversion: rounding in the given mode, clamping to the destination range, and NaN → 0.

**Bit-exact word domain (`bounded.Words`).** It refuses three things explicitly instead of recording them under a wrong law name:

- `popc`, which has no word law;
- float → integer `cvt`, which would have been recorded without its rounding mode;
- `selp` on an undecided predicate.

`setp.*.f64` is refused too, by the inherited `Bits.setp` ("f64 comparison in the concrete runner").

The last one fixes a latent bug: `Bits.select` would have returned the first operand for a symbolic byte predicate, because a `Term` is truthy. `CollectiveGraph` only ever reached `selp` with decided predicates, so no earlier result changes.

**Real-number domain (`symbolic.Terms`).** These are the trusted changes.

- **Float comparisons are 0/1 reals built from `step(x) = [x > 0]` alone (`FP`).** `a > b` is `step(a - b)`, `a < b` is `step(b - a)`, `a ≥ b` is `1 - step(b - a)` and `a ≤ b` is `1 - step(a - b)`. `a == b` is `(1 - step(a - b))(1 - step(b - a))`, and `a != b` is one minus that.
  - Unordered forms (`leu`, …) read as the ordered ones, because no real is NaN.
  - Flush-to-zero comparisons still refuse ("a flushed float comparison has no real reading", which the parity harness still files under "Float predicates"). A flushed subnormal flips the outcome rather than perturbing a value. The pin in `test_uop.py` is unchanged.
  - Predicate `not`, `and`, `or` and `xor` are arithmetic on the indicators.
- **`selp` on a float predicate is the real `b + ind·(a − b)`.**
  - `x > 0 ? 1 : 0` is exactly `step(x)`, which is how lif's spec writes the spike.
  - An integer chosen by a float comparison refuses. This covers stage 3's rank and stage 5's `cnt`.
  - An integer predicate chooses an operand only when the ranges decide it for every thread.
  - An undecided integer equality chooses between two reals as Lemma's `Select`. Any other undecided integer relation refuses.
- **A branch on a float predicate must be a short diamond (`symbolic.diamond`).**
  - Each side is empty or exactly one block, entered only from the branch block and leaving only to the join.
  - A side may not store, synchronise, run a collective or branch.
  - Both sides run on copies of the registers. A register that differs at the join becomes the real selection. One that only one side defines, or that cannot be joined, is unavailable afterwards.
  - Float predicates never enter `path.conds`, which `vc` evaluates over thread grids. Any other shape of float-guarded branch refuses.
  - A branch on a register that holds no comparison now raises `Unknown` rather than an `AttributeError`. A constant predicate (`mov.pred %p, 0`) is decided.
- **Integer to real stays refused in `Terms`**, as `test_uop.py` pins (unchanged from `6e62b28`).
- **Exact reciprocals and constant maxima are folded into Lemma's normal form.** `rcp`/`div` by a constant whose reciprocal is exactly a number (a power of two) becomes that constant, as `core.normalize_def` folds it. The maximum of two constants becomes the constant.

**Fragment executor (`fragment.py`, new).** It runs a stretch of a real kernel for one lane. Integers are concrete bit patterns computed by `Bits`, and every integer branch is decided. A concrete integer becomes a real (`cvt.rn.f32.u32` of `nv`) only if the format holds it exactly (|n| ≤ 2²⁴ for f32); this lives in `fragment.Lane`, not in `Terms`. Floats are reals. Float branches go through `symbolic.diamond`. Shared memory is a map of concrete byte addresses, and loading an address the hypotheses do not define refuses. Global memory, parameters, collectives and CTA barriers before the stop also refuse.

## What parses, lowers and proves

| | Before (`6e62b28`) | Now |
|---|---|---|
| `read_module(backup_kernel.ptx)` | `Unreadable: operand %r1020\|%p85` | 3 entries |
| Lowering, K = 9 | (unreadable) | 3,018 / 3,018 sites; 0 refused (same for K = 65 and K = any) |
| Whole kernel, `vc.verify` | (unreadable) | Refused: `aggregate parameters and dynamic shared memory require a bounded launch ABI` |
| `k/select.cu` `select_gt` (`x > y ? a : b`, nvcc emits a two-sided diamond) | `a float comparison` | **PROVED**, 0.9 s |
| `k/select.cu` `fire` (`(s - 1 > 0) ? 1 : 0`, `setp` + `selp`) | `a float comparison` | **PROVED**, 0.6 s |
| `k/select.cu` `normalise` (`t > 0 ? sqrt(w) / max(t, FLT_MIN) : u`, one-sided diamond) | `a float comparison` | **PROVED**, 0.7 s |
| `k/select.cu` `select_lt`, `select_eq` (`setp.geu` / `setp.neu` + diamond) | `a float comparison` | **PROVED** |
| `k/select.cu` `select_ge`, `select_ne` (`setp.ltu` / `setp.eq` + diamond) | `a float comparison` | Refused: correct reading, prover false negative 4 |
| `backup_kernel<9>` stage-2 fragment, nv = 5 / 100 (A = 128) | (unreadable) | **PROVED** (fragment claim), 5 / 100 distinct Bend claims, 0.8 s / 14.4 s |
| lif (`examples/.lemma/lif-2f31af185510`, parity harness) | default and fast: `a float comparison` | default: `cycle at $L__BB0_6 without a cutpoint invariant`; fast: `setp.gt.ftz.f32: a flushed comparison has no real reading` |

The "Before" column was measured by running the same cases on a `git archive 6e62b28` copy. The `select.cu` kernels run on 2 blocks of 4 threads, one Bend claim per store. Each spec is written as the mask `c·a + (1 − c)·b`, a different spelling from the reader's `b + c·(a − b)`, so Bend has to show the two equal.

**lif advances one stage.** Its comparison now reads, as `step(s + (−1))`, which is exactly its spec. Its next blocker is the runtime-`n` recurrence loop, 16× unrolled. It needs a cutpoint invariant, which the parity harness does not supply. The fast-math build emits `setp.gt.ftz.f32`, which stays refused by choice. Reading it as the plain comparison would be consistent with how `.ftz` arithmetic is already read. **That decision is Francesco's.**

### The stage-2 fragment of `backup_kernel<9>`

**Where it runs.** The fragment starts at the entry's only `max.f64`, right after the f64 butterfly reduction of `tot`. It stops at the next `bar.warp.sync`, the `__syncwarp()` that ends `compute_policy_lane`. Both are located structurally (`fragment.locate`), not by line. Before the start, the start block's own first instruction, `setp.ge.u32 %p84, %r12, %r2285` (`lane >= nv`), runs on the entry registers.

**Hypotheses.** These are what the PTX before the fragment computes; they are not checked here.

| Register / memory | Meaning (traced in the PTX) |
|---|---|
| `%rd10` | `tot`, the warp total (a real input) |
| `%r12` | `lane = tid & 31` (0..31, all 32 run) |
| `%r2285` | `nv`, the number of legal actions |
| `%r16`, `%r17`, `%r32` | `smem + 4·(wid·warp_floats + off.{w, wv, vlist})` for warp 0, from `make_offsets(A, 9)` |
| `S.wv[v]` | `wv[v]` (a real input), for v < nv |
| `S.vlist[v]` | the legal actions in increasing order |
| `S.w[a]` | 0 for a < A |

**What is checked.**

- All 32 lanes run separately. Lanes ≥ nv skip the loop. The others run the nounroll remainder loop `$L__BB0_126` and the 4×-unrolled loop `$L__BB0_130`; the nv = 100 test asserts that both ran.
- Each `@%p96 bra` on `setp.leu.f64 tot, 0` joins as a real selection.
- No shared byte has two writers, and no lane reads a byte another lane writes, so running lanes one after another is the warp's result.
- The bytes written are exactly `S.wv[v]` and `S.w[vlist[v]]` for v < nv.
- Each stored value equals `step(tot)·(wv[v] / max(tot, FLT_MIN)) + (1 − step(tot))·(1 / max(nv, 1))`. Bend derives one claim per distinct (stored, spec) pair through Lemma's flat gate (`vc._flat`, `LEMMA_STRICT=1`).

**What it does not mean.** It says nothing about the PTX before or after the fragment. It does not check that the hypotheses are what that PTX leaves behind, and it covers only the instances that were run (nv ∈ {1, 2, 5, 33, 100}).

## Negative checks (all in `test_backup.py`)

**Spec mutations, refused by Bend.**

- `select_gt`: arms swapped; `≥` for `>`. The `≥` spec has the double-complement shape of false negative 4, so its refusal alone does not show that Bend tells `≥` from `>`; the PTX mutation `setp.leu → setp.ltu` below, checked against the correct spec, does.
- `fire`: threshold 0.5.
- `normalise`: arms swapped; `max(t, 0)` for `max(t, FLT_MIN)`.
- Fragment: arms swapped; `max(tot, 0)`; `wv[2]` stored where `wv[3]` belongs.

**PTX mutations of `k/select.ptx`, refused.** In each case the original PTX proves in the same test.

- `select_gt`: `setp.leu` → `setp.ltu` (reads as `x ≥ y`); `@%p1 bra` → `@!%p1 bra`.
- `fire`: `setp.gt` → `setp.ge`; the `selp` arms swapped; the constant `-1.0` → `-0.5`.
- `normalise`: the `FLT_MIN` constant → `0`; `sqrt.rn` → `neg`.

**PTX mutations of `backup_kernel<9>`, refused.**

- `setp.leu.f64` → `setp.lt.f64` in the remainder loop.
- `max.f64`'s `FLT_MIN` → `0`.
- `div.rn.f64` → `mul.rn.f64`.
- `@%p96` → `@!%p96`.
- `st.shared [%r87]` → `[%r87+4]`, caught as a cross-lane race: "shared byte 324 is stored by lane 0 and read by lanes [1]".

**Hypothesis mutation, refused.** A non-injective `vlist` is refused with "shared byte 196 is stored by lanes 1 and 2".

**Structural refusals.**

- A float-guarded branch whose side stores refuses: "side with an effect".
- So does a diamond whose join has a second entry, and the whole kernel at its launch ABI.
- Collectives in every single-lane domain refuse.
- `Words` refuses `popc`, float → integer `cvt`, `setp.f64` and `selp` on a symbolic byte.
- A byte load against a memory without byte support refuses.
- Parser and lowering refusals cover 12 near-miss spellings, e.g. `shfl.sync.bfly.b64`, `popc.b64`, `setp.lt.ftz.f64`, `mov.b8`, `vote.sync.ballot.pred`.

## Prover false negatives found (Lemma's untrusted proof writer, not changed here)

1. **`(1 − c)·(b − a)` against its expansion `(b − a) − c·b + c·a`.** Bend rejects the written proof; the same holds with `c = step(…)`. The equivalent `b + c·(a − b)` proves.
   - The reader therefore writes `choose(1 − x, a, b)` as `choose(x, b, a)`: the same real in another shape.
   - `eq`/`ne`/`or` indicators still contain such products. A spec or kernel that relies on them may be falsely refused.
2. **Recip of a power of two.** A claim containing `recip(2.0)` that core's normalizer has not folded crashes `prove.check` with `KeyError: 0.5` in `prove.py:252`: the constant table is built before the reciprocal is folded. The reader and the backup spec now emit the folded constant, as `core.normalize_def` does.
3. **Several claims in one program.** Several closed claims with equal bodies (`S.wv[v]` and `S.w[vlist[v]]`) in one `vc._flat` program make Bend reject the proof of the first. One program per claim, which is what `vc.verify` does, proves them. The fragment driver also proves each distinct (stored, spec) pair once.

4. **Double complement.** The proof writer does not derive `b = 1 − (1 − b)`, nor `s·b = (1 − (1 − s))·b`. A mask spec of `x >= y` or `x != y` (`c = 1 − step(…)`, then `(1 − c)·b`) has exactly that shape, so `select_ge` and `select_ne` are refused although the PTX side is the right real (printed got/want agree as polynomials). `test_backup.py` pins both as expected refusals so an improvement to the prover shows up.

`PARITY_REPORT.md` was not re-measured. Float comparisons and `selp` now get further across the corpus, so its first-blocker tables are stale; `run_parity.py --update-report` (about 15 min) refreshes them.

## Regression

All twelve PTX scripts and the two new ones ran one at a time from this worktree on 2026-12-08. Times are wall-clock seconds including process start; every exit code is 0.

| Script | s | Result |
|---|---:|---|
| `run_rowsum.py` | 1.6 | 7 integer checks, 3 derived claims |
| `run_all.py` | 15.8 | 4 running sums proved, 4 wrong cases refused |
| `run_mm.py` | 7.5 | tiled product proved |
| `run_bits.py` | 9.2 | 23/23 and 4/4 bit laws, both tensor gates |
| `test_bitproof.py` | 2.1 | pass |
| `test_uop.py` | 0.1 | 8 tests |
| `test_fold_sums.py` | 4.1 | 27 tests |
| `run_stem.py` | 76.1 | both outputs; claim SHA-256 `59f0147c…` as in STEM_REPORT |
| `test_stem.py` | 289.6 | 17 tests |
| `run_conv3x3.py` | 11.5 | both residual modes pass |
| `test_conv3x3.py` | 25.9 | 6 tests |
| `test_parity.py` | 25.8 | 51 tests |
| `test_backup.py` (new) | 41.5 | 24 tests |
| `run_backup.py` (new) | 8.1 | 3 kernels + fragment proved, 7 wrong specs refused |

A follow-up then removed the integer-to-real branch from `Terms` (restoring the `test_uop.py` pin), added the `<`, `>=`, `==`, `!=` kernels and tightened two diamond tests. On that final tree `test_uop.py`, `test_backup.py` (24 tests), `run_backup.py`, `run_rowsum.py`, `run_all.py`, `run_mm.py` and `test_parity.py` were re-run and pass (0.1 / 44.9 / 11.8 / 1.6 / 16.2 / 7.9 / 26.8 s). Before that, a hardening landed: `not.pred` of a constant predicate is decided, and of a non-predicate refuses cleanly instead of raising `AttributeError`. `test_uop.py`, `test_backup.py`, `run_rowsum.py`, `run_all.py` and `run_backup.py` were re-run on the final tree and pass (0.1 / 40.9 / 1.6 / 16.7 / 7.7 s).

## Roadmap

### Finishing `backup_kernel<9>`

The order is chosen so that each step unlocks a whole stage, and every step is a general primitive.

1. **Warp lockstep executor with real-valued registers.** Run the 32 lanes of a warp together, using `fragment.Lane` for concrete integers and real floats.
   - Divergent lanes run independently between rendezvous points.
   - `shfl`/`vote` apply `sem.shfl_sync`/`sem.vote_ballot` at a common site, refusing on divergence, like `CollectiveGraph`.
   - `bar.warp.sync` closes a race-checked epoch, the same check the fragment does.
   - 64-bit values crossing as two halves need a `Half(x, 0/1)` value: `mov.b64 {lo,hi}` splits it, shfl moves halves, and the rejoin requires both halves from one source lane.
   - This turns `warp_sum` (stage 2 `tot`), `warp_prod` (`scale`) and the stage-0 ballot compaction into symbolic results. At that point the fragment hypothesis on `%rd10` is discharged instead of assumed.
2. **Bounded instances with concrete `invalid`/`repaired` bytes.** These are the byte hypothesis of the stem route.
   - With them, `nv`, `vlist` and every trip count in stages 0–2 are concrete. Stages 0–2 become one fragment, from `load_edges` to the end of `compute_policy_lane`.
   - Its spec is `best_policy` with an unrolled product over the legal actions.
   - Without the bytes, a product reduction (or a proved log-sum rewrite) is needed in Lemma's IR.
3. **`load_edges`' float-computed quotient.** The claim is `trunc((idx + 0.5) · fl(1/K)) = idx / K` for `idx < A·K ≤ 16,512` in binary32. It is not a real-number identity; it needs IEEE reasoning.
   - Either enumerate it as closed word equations in Bend, extending `wordproof` with `cvt.rn.f32.u32`, `mul.rn.f32` and `cvt.rzi`;
   - or prove a Granlund–Montgomery-style law for the float reciprocal, as `Magic.bend` does for `mul.hi`.
4. **Integers computed from float comparisons.** These are stage 3's ranks and stage 5's `cnt`/`S.up` and its binary searches.
   - A real reading cannot give an address. The claim needs a sorting/permutation statement: under a strict total order with index ties, the ranks are a permutation, and `S.ordw[rank]` is the sorted sequence.
   - Equivalently, the spec states the order, and the verifier checks the rank formula against it per instance.
   - With a stated tie-break, a bounded instance can enumerate the comparison outcomes symbolically by case-splitting on `FP` indicators. That is exponential but proof-first; see `proof-before-speed`.
5. **Stage 4.** The convolution chain reads `float4` at `lane − g − 1` (negative offsets). Its suffix sums use `__shfl_down_sync`, with out-of-range lanes masked by `(lane + dd < 32)`.
   - Once (1) exists, these are scans over a concrete lattice of 129 cells.
   - The spec is a sequence of convolutions of lattice laws `law_cells`. Those use `fmaxf(fminf(1 − (x − c), x − c + 1), 0)`, a tent, which is relu algebra the gate already handles.
6. **Launch ABI.** The kernel needs by-value aggregates (`Dims`, `Offsets`) and the dynamic shared carve per warp in `vc.verify`. The bounded `CollectiveGraph` route already reads both; the symbolic route does not.

### `search.cu` (`step_kernel`, `fast_step_kernel`)

- **The same warp primitives.** `step_kernel` uses butterfly `warp_sum`/`warp_max`/`warp_min` and `__ballot_sync` + `__popc` counts (`n_opt`, child lookup at lines 446 and 881). It also uses `__shfl_sync` broadcasts from lane 0.
- **Argmax with a tie-break (lines 204–209, 1170–1175, 1216–1220).** Pairs `(bv, ba)` move together through `__shfl_xor_sync`, with `if (ov > bv || (ov == bv && oa < ba))`.
  - This selects a float and an integer by one float comparison, which `Terms.select` now refuses for the integer.
  - The primitive to add is a lexicographic argmax value, `(max, smallest index attaining it)`, with a Bend law that the butterfly computes it. The law: the tree of pairwise lexicographic maxima equals the maximum over all 32 lanes.
  - Over the reals the value part is Lemma's `Max`. The index part needs a new IR form (an `argmax` reduction) or a spec that states it as an index-valued `Max`.
- **`atomicAdd` (line 610, active-board compaction).** This is the kernel's one atomic. Slot order depends on scheduling, so the claim must be up to permutation: the set of active boards, and a bijection from slots to boards.
- **Gumbel tie keys (`gumbel_low`).** Integer hashing turned into floats is a float bit trick. It reads as an opaque input of the spec, or as a counter-based `Rand`, if the hash is stated as Lemma's PRNG.
