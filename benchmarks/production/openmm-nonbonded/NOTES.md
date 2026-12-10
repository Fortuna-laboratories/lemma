# openmm-nonbonded

## Provenance

- Kernel: OpenMM `platforms/cuda/src/kernels/nonbonded.cu` @ e724cf9a5d7188ed19529c9ce856001268af69d8, lines 1-524
  (`computeNonbonded` is lines 104-524; lines 1-40 are the `WARPS_PER_GROUP` define, the `real_shfl` overloads and
  `saveSingleForce`). License: the CUDA platform is LGPL-3.0; the common-platform sources used are MIT.
- The file is not a plain kernel: OpenMM assembles the program at run time. The pieces, all at the same commit:
  - `platforms/cuda/src/CudaNonbondedUtilities.cpp`
    - lines 60-80: the constructor. `numForceThreadBlocks = 4*multiprocessors`, `forceThreadBlockSize = 256`
      (cc >= 2.0).
    - lines 87-114 (`addInteraction`): renames `CUTOFF` and `CUTOFF_SQUARED`; the interaction source gets a
      trailing `"\n"`.
    - lines 161-243 (`initialize`): the exclusion tiles, sorted by `compareInt2`, and the bit flags.
    - lines 423-438 (`computeInteractions` -> `context.executeKernel(kernel, args,
      numForceThreadBlocks*forceThreadBlockSize, forceThreadBlockSize)`).
    - lines 486-498 (`setAtomBlockRange`: `startTileIndex`, `numTiles`).
    - lines 545-723 (`createInteractionKernel`): every macro replacement and every define.
  - `platforms/common/src/CommonCalcNonbondedForce.cpp`
    - lines 212 and 240-276: prefix `nonbonded0_`, `hasCoulomb`, `hasLJ`, `usePosqCharges`, and the replacements
      `HAS_COULOMB`, `HAS_LENNARD_JONES`, `USE_LJ_SWITCH`.
    - lines 585-609: `ONE_4PI_EPS0`, `CHARGE1/2 -> posq1.w/posq2.w`, `SIGMA_EPSILON1/2`, the parameter
      `nonbonded0_sigmaEpsilon` (float, 2 components), and `addInteraction(useCutoff, usePeriodic, true, ...)`.
  - `platforms/common/src/kernels/coulombLennardJones.cc` (the `COMPUTE_INTERACTION` body, lines 1-116).
  - `platforms/common/src/kernels/nonbondedParameters.cc` line 35: `sigmaEpsilon[i] = (0.5*sigma, 2*sqrt(eps))`.
    This is the meaning of the input, used in the spec.
  - `platforms/cuda/src/CudaContext.cpp`
    - lines 172 and 209-254: tile size, padding, `numThreadBlocks`, and the compilation defines `SHFL`, `RSQRT`,
      `SQRT`, `make_real*`.
    - lines 455-497 (`createModule`): the source order, which is compilation defines, typedefs `real`/`mixed`/
      `tileflags`, `common.cu`, defines, then the source.
    - lines 683-693 (`executeKernel`: grid `min(ceil(threads/block), numThreadBlocks)`).
  - `platforms/cuda/src/kernels/common.cu` lines 36-38 (`realToFixedPoint`) and `platforms/cuda/src/kernels/vectorOps.cu`
    lines 19-25 and 521-523 (`make_float2(float)`, `make_float3(float)`, `operator*=(float3&, float)`).
  - `ComputeContext::replaceStrings` (`platforms/common/src/ComputeContext.cpp` lines 129-172) does whole-symbol
    textual replacement. `doubleToString` (lines 174-182) prints with 8 digits plus `f` in single precision, so
    `ONE_4PI_EPS0` becomes `1.3893546e+02f` (`platforms/reference/include/SimTKOpenMMRealType.h` lines 74-89).
- The assembly was done mechanically by a script that applies OpenMM's own replacement rules (scratch:
  `gen_openmm.py`, `post_openmm.py`). Raw upstream copies are in scratch only (`upstream/openmm-nonbonded/`).

## Instantiation

This is the `forceEnergyKernel` (`includeForces` and `includeEnergy`) of one `NonbondedForce` (force index 0) with
these settings:

- `NonbondedMethod NoCutoff`.
- Coulomb and Lennard-Jones. Some charge is nonzero and some epsilon is nonzero, so `HAS_COULOMB = 1` and
  `HAS_LENNARD_JONES = 1`. `USE_LJ_SWITCH = 0`, because there is no cutoff.
- No Ewald.
- Charges in `posq.w`. `requestPosqCharges()` succeeds for the first force that asks for it.
- Single precision: `real = mixed = float`, `tileflags = unsigned int`, and `TILE_SIZE = 32`.
- One context: `FIRST_EXCLUSION_TILE = 0`, `LAST_EXCLUSION_TILE = NUM_TILES_WITH_EXCLUSIONS`, `startTileIndex = 0`,
  `numTileIndices = total tiles`.

`createInteractionKernel` is always called with `useExclusions = isSymmetric = true`. The defines are therefore
`USE_EXCLUSIONS`, `USE_SYMMETRIC`, `ENABLE_SHUFFLE`, `INCLUDE_FORCES` and `INCLUDE_ENERGY`. These are not defined:
`USE_CUTOFF`, `USE_PERIODIC`, `USE_NEIGHBOR_LIST` and `USE_EWALD`.

fp32 is upstream's single-precision mode. Mixed precision differs only in `mixed = double`, which here is `energy` and
the energy buffer. NoCutoff is the plainest method that upstream dispatches. The cutoff and PME methods add the
neighbour-list path, which brings `interactionCount`, `interactingAtoms`, periodic boxes and the third loop over single
pairs. The NoCutoff kernel keeps the whole tile structure: the exclusion-tile loop with its diagonal and off-diagonal
branches, and the enumerating second loop with `skipTiles`.

## Shapes

- N = 96 atoms, so `PADDED_NUM_ATOMS = 96` and `NUM_BLOCKS = 3`. This gives 6 tiles. There is no padding, because 96
  is a multiple of 32.
- The atoms form a chain. Each atom is excluded from itself, which OpenMM always does, and from its bonded neighbours
  i, i+1. Upstream these are exceptions with zero chargeProd and zero epsilon.
- The exclusions fall in 5 tiles, sorted by `compareInt2`: (0,0) (1,0) (1,1) (2,1) (2,2).
  - The diagonal branch is exercised (3 tiles), and so is the off-diagonal exclusion branch (2 tiles).
  - Tile (2,0) has no exclusion, so the second loop computes it, with `skipTiles` skipping the other 5.
  - 3 atom blocks is the smallest system where all three cases occur.
- The launch is grid 4, block 256, for a 1-SM device such as the Jetson Nano (cc 5.3):
  - `numForceThreadBlocks = 4*1 = 4`.
  - `numThreadBlocks = 6*1 = 6`.
  - `executeKernel` grid = `min(4, 6) = 4`.
  - That is 32 warps, so most warps get no tile. The work split `warp*n/totalWarps` is real.
- `energyBuffer` length: `max(numThreadBlocks*64, 4*256) = 1024`.

## Flattening changes (check against upstream)

1. Instantiation (rule 1):
   - `#if`, `#ifdef` and `#else` were resolved for the defines above, and the dead branches dropped:
     - the `USE_CUTOFF` parameters;
     - `APPLY_PERIODIC_*`;
     - the `USE_NEIGHBOR_LIST` paths, including the whole third loop over `singlePairs`;
     - the `!USE_SYMMETRIC` force updates;
     - the `if (singlePeriodicCopy) {...} else` of `USE_PERIODIC`. The `{...}` block it guards remains as a bare
       block, as the preprocessor leaves it.
   - Types were substituted: `real -> float`, `real3 -> float3`, `real4 -> float4`, `mixed -> float`,
     `tileflags -> unsigned int`, `make_real3 -> make_float3`, `make_real4 -> make_float4`.
   - The compilation defines were substituted: `RSQRT -> rsqrtf` and `SQRT -> sqrtf`. `SHFL(var, srcLane)` became
     `__shfl_sync(0xffffffff, var, srcLane);`, which is the CUDA >= 9 form, including its trailing `;`.
2. Host-spliced macros were expanded exactly as `createInteractionKernel` and `CommonCalcNonbondedForce` build them:
   - `COMPUTE_INTERACTION` is `coulombLennardJones.cc` with `HAS_COULOMB = 1`, `HAS_LENNARD_JONES = 1`,
     `USE_LJ_SWITCH = 0`, `ONE_4PI_EPS0 = 1.3893546e+02f`, `CHARGE1/2 = posq1.w/posq2.w` and
     `SIGMA_EPSILON1/2 = nonbonded0_sigmaEpsilon1/2`. Its `#if USE_EWALD` (undefined) and `#ifdef USE_CUTOFF` were
     resolved to the non-Ewald, no-cutoff branch.
   - These were expanded for the one parameter `nonbonded0_sigmaEpsilon` (float2): `PARAMETER_ARGUMENTS`,
     `LOAD_ATOM1_PARAMETERS`, `BROADCAST_WARP_DATA`, `DECLARE_LOCAL_PARAMETERS`,
     `LOAD_LOCAL_PARAMETERS_FROM_GLOBAL`, `LOAD_ATOM2_PARAMETERS`, `CLEAR_LOCAL_PARAMETERS` and `SHUFFLE_WARP_DATA`.
   - `INIT_DERIVATIVES` and `SAVE_DERIVATIVES` are empty, because there are no energy-parameter derivatives.
   - The expanded text keeps the host's own line breaks and indentation, so the spliced lines start at column 0.
3. Constant defines are kept as `#define` lines, which is how `createModule` writes them before the source. Only the
   ones the kernel reads are kept: `FIRST_EXCLUSION_TILE 0`, `LAST_EXCLUSION_TILE 5`, `NUM_ATOMS 96`,
   `NUM_BLOCKS 3`, `NUM_TILES_WITH_EXCLUSIONS 5`, `PADDED_NUM_ATOMS 96`, `THREAD_BLOCK_SIZE 256` and `TILE_SIZE 32`.
   These defines are unread and were omitted: `MAX_CUTOFF`, `CUTOFF_0`, `CUTOFF_0_SQUARED`,
   `PARAMETER_SIZE_IS_EVEN` and `SYNC_WARPS`/`BALLOT`.
4. Helpers were copied verbatim (rule 2):
   - `realToFixedPoint` (common.cu, `real -> float`);
   - `make_float2(float)`, `make_float3(float)` and `operator*=(float3&, float)` (vectorOps.cu);
   - `real_shfl(float, int)` (nonbonded.cu lines 4-6).

   They are kept as functions and their call sites are unchanged.
5. Dead code was removed (rule 5):
   - the `real_shfl(int)`, `real_shfl(double)` and `real_shfl(long long)` overloads (lines 8-28), which are not
     called in fp32. The double and long long overloads hold the file's inline PTX `asm volatile("mov.b64 ...")`;
   - `saveSingleForce` (lines 30-40), which only the neighbour-list third loop calls;
   - the rest of vectorOps.cu and common.cu: macros, typedefs and operators this kernel never uses.
6. Parameters were renamed (rule 3): `forceBuffers -> ret0`, `energyBuffer -> ret1`,
   `global_nonbonded0_sigmaEpsilon -> sigmaEpsilon`.
   - The renaming also changed these names in the kernel's doc comment.
   - Scalar parameters were removed and declared as const locals at the top of the body:
     `const unsigned int startTileIndex = 0;` and `const unsigned long long numTileIndices = 6;`.
7. `// lemma:` shape and launch lines were added (rule 4).
8. Minimal declarations that are not upstream code were added for clang. They are CUDA built-ins missing from the
   Lemma prelude: the structs `float2`, `float3` and `int2`; `make_float2/3/4`; `rsqrtf`; `floor(float)`;
   `__shfl_sync`; and `atomicAdd(unsigned long long*, unsigned long long)`.
   - Header comments were written without quote characters, because the Lemma front end refuses `"` and `'` anywhere
     in the text.
   - Upstream comments are unchanged. Two of them contain apostrophes ("wouldn't", "aren't").

Nothing else was changed: arithmetic, loops, indexing, shuffles, atomics, `volatile __shared__` and bit operations
are all as upstream.

## Spec (spec.py)

The spec is written from the NonbondedForce definition:

- Coulomb: `k q_i q_j / r`.
- Lennard-Jones: `4 eps_ij ((s_ij/r)^12 - (s_ij/r)^6)`, with Lorentz-Berthelot combining.
- The energy is summed over the non-excluded pairs i < j, and `F_i = -grad_i E`.
- The spec uses `sigmaEpsilon = (sigma/2, 2 sqrt(eps))`, which is what the kernel receives, so `s_ij = se_i.x + se_j.x`
  and `4 eps_ij = se_i.y * se_j.y`.

Outputs:

- `ret0[c, i] = 2^32 F[c, i]`, which is the fixed-point value without truncation.
- `ret1[0] = E`.

A numerical check passed. A float64 lane-by-lane emulation of this instantiated kernel decodes the exact exclusion
bit flags, does the diagonal and rotated off-diagonal walks, and computes tile (2,0) in the second loop. It agrees with
the spec's evaluation on the traced inputs:

- force: max relative error 7.8e-7;
- energy: -315.80835 (spec, float32) against -315.80847 (emulation).

### Spec gaps

- **Input-content precondition (the theorem is not "for all inputs").** The kernel reads `exclusions` and
  `exclusionTiles` as data, and the compile-time defines `NUM_TILES_WITH_EXCLUSIONS = 5` and
  `LAST_EXCLUSION_TILE = 5` are computed by the host from that same data (`CudaNonbondedUtilities.cpp` lines
  709-715: `numExclusionTiles = exclusionTiles.getSize()`, `endExclusionIndex = (contextIndex+1)*numExclusionTiles/
  numContexts`). The spec hard-codes the chain exclusion set and drops both buffers. kernel == spec therefore holds
  only when those buffers contain exactly the values built in spec.py (tiles (0,0) (1,0) (1,1) (2,1) (2,2) and the
  matching 160 flag words), consistent with the baked-in defines. With any other contents the kernel computes a
  different function. A proof needs Lemma to state or assume concrete input values (a data precondition) and to
  bind kernel parameters that have no spec counterpart; adding bit operations alone would not be enough.
- **Exclusion bit flags.** Lemma has no bitwise operations, so the spec cannot derive the exclusion set from
  `exclusions` and `exclusionTiles`. It states the chain pattern instead: i == j, |i - j| == 1. Both buffers are
  inputs of the function but are not read, so the traced spec drops them, and the kernel's buffers of those names
  have no spec counterpart. The flags are passed as natural numbers below 2^32.
- **Fixed-point forces.** `ret0` is `unsigned long long`, and `realToFixedPoint` truncates `x * 2^32` to a long long
  that `atomicAdd` sums modulo 2^64. Lemma has no integer outputs, truncation or wrap-around. The spec gives the real
  value `2^32 F`, and assumes the buffer is zero before the kernel. In OpenMM it is cleared at the start of each
  evaluation, but other forces' kernels add into it too.
- **Energy buffer.** The kernel adds per-thread partial energies into `energyBuffer[1024]`, at
  `ret1[blockIdx.x*blockDim.x+threadIdx.x] += energy`, and the host later reduces them. The physical output is their
  sum. Lemma cannot specify an output by its sum, nor an in-place `+=` on an output, so the spec's `ret1` is `[1]`
  while the kernel's is `[1024]`. A spec giving the per-thread partition would be a transliteration of the
  warp-to-tile schedule.
- **Excluded self-pairs.** The excluded self-pairs i == j evaluate `rsqrtf(0) = inf` in the kernel. The result is
  discarded by `includeInteraction ? ... : 0`. The spec uses `select` to zero the term, but in real arithmetic the
  term itself is undefined.

## Baseline verdict

- `python benchmarks/production/run.py openmm-nonbonded -v --timeout 300`: **refused** in 0.2 s at stage
  **front-end**.
- First failure: `candidate rejected by the front-end: no string literals`. This is upstream's
  `extern "C" __global__ void computeNonbonded(`.

The following were found by probing a scratch copy with the earlier refusals removed in turn. That copy is not part of
the benchmark:

1. `no character literals`: the apostrophes in upstream comments.
2. `the name '__shfl_sync' is reserved` (with `atomicAdd` also a CUDA built-in).
3. `the name '__inline__' is reserved`: `static __inline__` on `real_shfl`.
4. `the name '__restrict__' is reserved`.
5. `only function definitions may appear at the top level, found CXXRecordDecl float2`: the vector structs.

## Blockers (whole kernel)

1. Front-end text and syntax:
   - `extern "C"`;
   - apostrophes in comments;
   - `static __inline__`;
   - `__restrict__` on every pointer parameter;
   - CUDA vector types `float2`, `float3`, `float4` and `int2` as values (struct locals, member stores such as
     `posq2.x = ...`, `make_float3/4`, `int2 tileIndices = exclusionTiles[pos]`). `posq` is read as `float4`
     elements, not through the `*(const float4*)(p + i)` form;
   - an overloaded operator, `delta *= dEdR` (`operator*=(float3&, float)`);
   - the `make_float3(0)` and `make_float2(0)` helpers.
2. Warp shuffles (`__shfl_sync` through `real_shfl`):
   - broadcast from lane `j` on diagonal tiles (posq and sigmaEpsilon);
   - rotation `tgx+1` of `shflPosq`, `shflForce` and `shflnonbonded0_sigmaEpsilon` on off-diagonal and second-loop
     tiles (lane 31 reads lane 32, which `__shfl_sync` wraps to lane 0; see blocker 15). Each lane's partial force for atom j travels round the warp and is stored by the lane that ends up
     holding it.

   The lifter needs lane-permutation semantics, and the prover needs the rotation as a reindexing of the pair sum.
3. Atomics: `atomicAdd(&ret0[...], static_cast<unsigned long long>(realToFixedPoint(...)))`. Several tiles add into
   the same atom, from different warps and blocks: three atomics per tile row and three per tile column. The proof
   must read this scatter-add as a sum over all tiles that touch the atom.
4. Rounding, narrow integers and fixed point:
   - `static_cast<long long>(x * 0x100000000)` and its unsigned 64-bit wrap;
   - `(int) floor(NUM_BLOCKS+0.5f-SQRT((NUM_BLOCKS+0.5f)*(NUM_BLOCKS+0.5f)-2*pos))`, the float-to-int decoding of
     the triangular tile index, with the roundoff-correction branch `if (x < y || x >= NUM_BLOCKS)`;
   - `(int)` and `unsigned long long` casts in `pos` and `end`.
5. Bitwise operations:
   - `threadIdx.x & (TILE_SIZE-1)`;
   - `excl & 0x1` and `excl >>= 1`;
   - the rotation `excl = (excl >> tgx) | (excl << (TILE_SIZE - tgx))`, which is modular in 32 bits;
   - `tj = (tj + 1) & (TILE_SIZE - 1)`.
6. Data-dependent bounds and addresses:
   - tile coordinates `x` and `y` read from `exclusionTiles[pos]` select atom rows (`atom1 = x*TILE_SIZE + tgx`);
   - the branch `if (x == y)` on that data;
   - the exclusion flags from `exclusions[pos*TILE_SIZE+tgx]` decide `isExcluded`;
   - `skipTiles` values read back from data decide `includeTile`.
7. While loops and spin-waits:
   - `while (pos < end)` is the second loop;
   - `while (skipTiles[tbx+TILE_SIZE-1] < pos) {...}` refills the skip list;
   - `while (skipTiles[currentSkipIndex] < pos) currentSkipIndex++;`.

   Their trip counts are data-dependent and carry integers.
8. Warp-synchronous shared memory without barriers:
   - `__shared__ volatile int skipTiles[256]`, initialised to `-1` (a negative int), is written by each lane and read
     by the other lanes of its warp with no `__syncthreads`/`__syncwarp`;
   - `__shared__ int atomIndices[256]` is the same: written as `atomIndices[threadIdx.x] = j`, read as
     `atomIndices[tbx+tj]`.

   Both rely on implicit warp synchrony.
9. Thread-dependent loop bounds: the exclusion-tile loop runs `firstExclusionTile` to `lastExclusionTile`, computed
   from `warp*(LAST-FIRST)/totalWarps`, so each warp gets a different range.
10. Loop-carried state through 32-iteration inner loops: the unsigned ints `excl` and `tj`, the floats `force.*` and
    `shflForce.*`, and shuffled values. The counter `j` is declared outside the loop as `unsigned int j` and
    reassigned (`for (j = 0; ...)`).
11. Float functions and selects:
    - `rsqrtf`, which is not among Lemma's functions;
    - the selects `includeInteraction ? ... : 0` on an `unsigned int` from `!isExcluded`, whose operand is
      inf/NaN-producing for excluded self-pairs (`rsqrtf(0)`);
    - the boolean tests `atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS || !(excl & 0x1)`.
12. In-place read-modify-write: `ret1[...] += energy` on an output, and `atomicAdd` into `ret0`, assumed zero.
13. Proof structure (claim/prover): each unordered pair is computed once and its force is added to both atoms
    (Newton's third law, the `shflForce` path). The diagonal tiles count each ordered pair at half weight
    (`0.5f*tempEnergy`), off-diagonal tiles count full weight, and the second loop covers the rest. The prover would
    need these three tile families to equal the spec's `sum_{j != i}` per atom and `sum_{j < i}` energy, modulo the
    exclusions.
14. Input-content precondition: the equality holds only for the specific `exclusions`/`exclusionTiles` contents,
    which must also agree with the baked-in `NUM_TILES_WITH_EXCLUSIONS`/`LAST_EXCLUSION_TILE`. Lemma cannot state
    or assume concrete input data, and the spec cannot bind those two kernel parameters to any spec buffer.
15. Modular `srcLane` of `__shfl_sync`: the rotation is `real_shfl(v, tgx+1)`, so lane 31 asks for lane 32, which
    `__shfl_sync` reduces modulo the width 32 to lane 0. The lifter must model this wrap-around for the rotation to be
    a permutation of the warp (and the prover must use it as a cyclic reindexing).
16. Element-type and layout mapping: `const float4*`, `const float2*` and `const int2*` parameters are indexed by
    element (`posq[atom1]`, `exclusionTiles[pos]`), which is not the `*(const float4*)(p+i)` form, and must bind to
    spec inputs of shape [96,4], [96,2] and [5,2]. The element types themselves do not match the spec's real
    tensors: `ret0` is `unsigned long long*` (bound to a real output), `exclusions` is `unsigned int*` and
    `exclusionTiles` is `int2*` (integers), beyond the fixed-point rounding itself.
17. Spec gaps: the bit-flag exclusions cannot be expressed, the energy output is a per-thread partition rather than a
    total, and the fixed-point forces are truncated integers (see above).

## Review follow-up

- Must-fix (state the input-content precondition): checked against the pinned `CudaNonbondedUtilities.cpp` lines
  709-715 and accepted. Added as its own spec gap (above), its own blocker (14), and in the spec.py docstring. No code
  change: kernel.cu and the traced spec are unchanged.
- Missed blockers accepted and added: the modular `srcLane` wrap of `__shfl_sync` (blocker 15; CUDA defines srcLane
  outside [0, width-1] as taken modulo width) and the element-type/layout mapping of struct-typed and integer buffers
  (blocker 16).
- Re-run after the fix: **refused** in 0.2 s at stage **front-end**, `candidate rejected by the front-end: no string
  literals` (unchanged).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/openmm-nonbonded/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(36): error: class "float2" has already been defined`. Scaffolding change, nothing else: the port's
"Minimal declarations (NOT upstream code)" block deleted. It redefined `struct float2`, `struct float3`, `struct int2`
(NVRTC's vector types; OpenMM gets them from `cuda_runtime.h`) and declared `make_float2`, `make_float3`,
`make_float4`, `rsqrtf`, `floor`, `__shfl_sync(unsigned int, float, int)` and `atomicAdd(unsigned long long*,
unsigned long long)`, all of which NVRTC provides. No statement of the kernel or of the vectorOps.cu helpers was
touched: the helpers' `make_float2(float a)`, `make_float3(float a)` and `operator*=(float3&, float)` overload NVRTC's
own two- and three-argument `make_float*`.
