# Verifying Scacchi’s compiled 9×9 bf16 stem

Bend derives both tensor outputs from the stored PTX expressions for the one-board launch. Each of `xo` and `zo` has **10,368 checked bf16 elements and one writer per element**. The tensor theorem assumes binary observation bytes and Lemma’s real-number interpretation of floating operations. The driver also checks the ordered bf16/f32 instruction trees. Both four and six CTAs pass.

## Artifact and reproduction

The input is `scacchi/native_binned/network.cu` from Scacchi commit `f76bfe2108bed0490556839dc587815141e1153e`, SHA-256 `86aa9598b8efd409f928fe4ae450b056d7d340c04e4a66cd9a7fe1aa20a41412`. Lines 55–109 define the kernel, and lines 411–413 supply the launch. The checked file contains the compiler header and the byte-for-byte entry from the complete translation unit. All helpers were inlined. Its SHA-256 is `d2f9b44b251a31dea8a87e6be19c049701fec0d3ad7cb5c0c81cd6ce4aeaccaa`. [Compiled PTX](k/stem_kernel.ptx)

Scacchi's `_library.py` builds a shared library with C++17, `-O3 --shared -Xcompiler -fPIC -lineinfo -Xptxas -v`, the native, JAX FFI and CUDA include directories, and a device-specific `-gencode`. Its Blackwell architecture selection appends `a`. For this artifact we used Scacchi's wheel nvcc **13.3.73** (NVVM 23.0.0, CL-38244171), GCC 15.2.0, `compute_120a`, and the default floating-point flags. `NVCC_EXTRA` was unset. The PTX build omits host linking, assembler reporting and source locations. A second full compile with `-lineinfo` produced identical entry declarations, labels and instructions after removing location directives, comments and blank lines.

```bash
cd /home/sacco/github/lemma-ptx-stem
native=/home/sacco/github/Scacchi/scacchi/native_binned
packages=/home/sacco/github/Scacchi/.venv/lib/python3.13/site-packages
cuda="$packages/nvidia/cu13"
tmp=$(mktemp -d /tmp/lemma-stem-XXXXXX)
"$cuda/bin/nvcc" -ptx -O3 -std=c++17 -arch=compute_120a \
  -I"$native" -I"$packages/jaxlib/include" -I"$cuda/include" \
  "$native/network.cu" -o "$tmp/no-lines.ptx"
awk 'NR==1,/^\.address_size / { print; next }
     /^\.entry [^(]*11stem_kernel[^(]*\(/ { print ""; entry=1 }
     entry { print } entry && /^}/ { exit }' "$tmp/no-lines.ptx" > "$tmp/stem_kernel.ptx"
cmp "$tmp/stem_kernel.ptx" prototypes/ptx_cfg/k/stem_kernel.ptx
"$cuda/bin/ptxas" -arch=sm_120a -v "$tmp/stem_kernel.ptx" -o "$tmp/stem.cubin"
```

Compilation took 3.47 s (3.84 s with source locations). Standalone assembly took 0.06 s and reported 64 registers, one barrier and 18,432 bytes of shared memory. The verification input is the PTX. Scacchi's deployed shared library and the native instructions produced by ptxas are outside the claim.

## Launch contract and output claim

The parameter order is `obs, w, vec, rows, side, cells, xo, zo, zq_out, qinv, d_boards`. Bind `boards=1`, `rows=cells=81`, `side=9` and all three optional pointers to null, as in the bf16 call. The grid has `max(1, min(ceil(81/16), 4*sms))` CTAs. Six CTAs exercise the partial final block. Four CTAs exercise the row-loop backedge when the host reports one SM. Both grids pass with 256 threads and all other launch dimensions equal to one.

| Buffer | Row-major element layout | Accessible bytes | Required base alignment |
|---|---|---:|---:|
| `obs` | `u8[1,9,9,4]` | 324 | 4 |
| `w` | `bf16[128,36]` | 9,216 | 2 |
| `vec` | `f32[52,128]`, of which rows 0–3 are used | 26,624 | 4 |
| `xo`, `zo` | each `bf16[81,128]` | 20,736 each | 16 |

These are valid, nonwrapping global allocations. Inputs are immutable for the launch. Outputs have exclusive write access and are disjoint from each other and the inputs. The pointer parameter declarations advertise only one-byte alignment. The stronger alignments above are caller hypotheses. The checker uses named bases plus byte offsets, little-endian words, and whole-access alignment and bounds. Each CTA gets its own 16-byte-aligned shared tile. PTX packs the first vector register into the low bits and requires 16-byte alignment for a four-word vector access. [NVIDIA PTX data representation](https://docs.nvidia.com/cuda/archive/13.2.0/ptx-writers-guide-to-interoperability/) · [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)

For each output row and channel, start the f32 accumulator at positive zero. Visit the nine 3×3 taps in row-major order, skip off-board coordinates, then visit observation channels 0 through 3. For each nonzero byte, add the widened `w[n,4*t+c]` to the current accumulator, in that operand order. Define `round` as `cvt.rn.bf16.f32`, `wide` as `cvt.f32.bf16`, and `bf(x) = wide(round(x))`. The independent spec uses these equations with the indicated PTX f32 operations. [Executable spec](run_stem.py)

```text
v       = bf(add.f32(bf(acc), vec[0,n]))
xo[r,n] = round(v)
bn      = bf(fma.rn.f32(sub.f32(v, vec[1,n]), vec[2,n], vec[3,n]))
zo[r,n] = round(max.f32(bn, +0))
```

The **ordered-word check** covers every byte value from 0 to 255. Byte 2 contributes one copy of the weight. This check compares operation trees with a common interpretation of rounding, widening, FMA, max and their operand order.

The **Bend tensor claim** has the traced input `obs: index[81,4] < 2`. Each byte must be 0 or 1. The trace maps those indices through the two-element table `[0,1]`, zero-pads the board, forms the 36-element patches, applies a dense linear layer, adds the stem bias, and computes batch normalization and ReLU. The floating model maps bf16 conversions to the identity, FMA to real multiplication and addition, and `max.f32(x,+0)` to ReLU. IEEE exceptional values, signed-zero distinctions and bounds on numerical rounding error lie outside this tensor theorem. [Traced tensor function and store lifter](stem_claim.py)

## Static PTX inventory

PTX 9.3 targets `sm_120a` with 64-bit addresses. The single internal entry has `.maxntid 256`, eight `.u64 .ptr .align 1` parameters and three `.u32` scalars. The register declarations are `.pred %p<48>`, `.b16 %rs<178>`, `.b32 %r<692>` and `.b64 %rd<83>`. There is one `.shared .align 16 .b8 …ws[18432]` declaration and one `.pragma "nounroll"`. The 221 single-instruction inline-assembly scopes contain float conversions. Special-register read sites are `%tid.x` (13), `%ntid.x` (1), `%ctaid.x` (1) and `%nctaid.x` (3). There are no calls, local-memory instructions, atomics or warp collectives in the entry.

There are **1,070 instructions, 67 opcode forms, 24 explicit labels, 52 basic blocks and 80 CFG edges**. Counts below are static instruction sites. “Launch” counts sites in the union of blocks reached with six CTAs, including both feasible arms of observation predicates. This covers **397 sites, 59 forms and 23 blocks**.

| Opcode | Entry | Launch | Opcode | Entry | Launch |
|---|---:|---:|---|---:|---:|
| `add.f32` | 120 | 40 | `mul.lo.s16` | 6 | 2 |
| `add.s16` | 1 | 1 | `mul.lo.s32` | 4 | 1 |
| `add.s32` | 50 | 28 | `mul.wide.s32` | 8 | 2 |
| `add.s64` | 22 | 11 | `mul.wide.u16` | 1 | 1 |
| `and.b16` | 4 | 2 | `mul.wide.u32` | 5 | 5 |
| `and.b32` | 25 | 5 | `not.b32` | 3 | 1 |
| `and.b64` | 3 | 1 | `or.b16` | 2 | 0 |
| `bar.sync` | 1 | 1 | `or.b32` | 19 | 1 |
| `bra` | 29 | 14 | `or.b64` | 2 | 0 |
| `bra.uni` | 2 | 1 | `or.pred` | 9 | 3 |
| `cvt.f32.bf16` | 93 | 29 | `rem.s32` | 3 | 1 |
| `cvt.rn.bf16.f32` | 120 | 40 | `ret` | 1 | 1 |
| `cvt.rn.satfinite.e4m3x2.f32` | 8 | 0 | `setp.eq.b16` | 1 | 1 |
| `cvt.rni.u32.f32` | 8 | 0 | `setp.eq.b32` | 9 | 3 |
| `cvt.u16.u32` | 11 | 9 | `setp.eq.b64` | 2 | 1 |
| `cvt.u32.u16` | 18 | 8 | `setp.ge.s32` | 1 | 1 |
| `cvt.u64.u32` | 6 | 2 | `setp.gt.s32` | 6 | 2 |
| `cvta.to.global.u64` | 13 | 5 | `setp.lt.s32` | 10 | 4 |
| `div.s32` | 3 | 1 | `setp.lt.u32` | 4 | 2 |
| `div.u16` | 1 | 1 | `setp.ne.b32` | 4 | 2 |
| `fma.rn.f32` | 24 | 8 | `setp.ne.b64` | 1 | 1 |
| `ld.global.nc.b16` | 5 | 5 | `shl.b16` | 2 | 0 |
| `ld.global.nc.b32` | 108 | 33 | `shl.b32` | 46 | 14 |
| `ld.param.b32` | 9 | 3 | `shl.b64` | 3 | 1 |
| `ld.param.b64` | 12 | 8 | `shr.u16` | 8 | 6 |
| `ld.shared.v4.b32` | 24 | 8 | `shr.u32` | 1 | 1 |
| `mad.lo.s32` | 8 | 6 | `st.global.v2.b32` | 2 | 0 |
| `max.f32` | 24 | 8 | `st.global.v4.b32` | 4 | 2 |
| `min.u32` | 8 | 0 | `st.shared.b32` | 5 | 5 |
| `mov.b32` | 59 | 24 | `sub.f32` | 24 | 8 |
| `mov.b64` | 16 | 8 | `sub.s16` | 4 | 2 |
| `mov.u32` | 18 | 6 | `sub.s32` | 3 | 1 |
| `mul.f32` | 8 | 0 | `xor.b32` | 1 | 1 |
| `mul.hi.u16` | 5 | 5 | | | |

**Memory and packing.** All parameter loads read a whole scalar at offset zero. Global pointer parameters go through `cvta.to.global.u64`. A `mov.b32` of the shared symbol supplies its byte address. The five 16-bit noncoherent loads read weights. The 108 global 32-bit loads comprise 96 reads of `vec` (32 per mode), three packed observation sites, eight `qinv` reads and one dynamic board-count read. Each active observation component loads two consecutive `v4.b32` vectors from shared memory and adds their eight f32 lanes. In the bf16 loop the encoded byte offsets from the running shared pointer are `(-1024,-1008), (-512,-496), (0,16), (512,528)`.

The four `st.global.v4.b32` sites write eight bf16s apiece (three copies of the `xo` store and one `zo` store). Sixteen vector-source `mov.b32` sites pack bf16 pairs, eight vector-source `mov.b64` sites combine pairs of words, and eight vector-destination `mov.b64` sites split them. The two other modes form eight bytes using shifts, masks and ORs and store two b32 words as `v2.b32`. The int8 path multiplies by `qinv`, rounds to u32 and clamps to 255. The fp8 path uses eight packed saturating E4M3 conversions with a zero second lane in the packed result. The actual load/store suffixes are `.b16` and `.b32`. Counts for `selp`, `neg.s32`, `ld.global.u32`, `ld.shared.v4.f32` and `st.global.v4.u32` are all zero in this build.

### Branches and loops

All 29 conditional jumps have the form `@%pN bra target`. Both unconditional jumps are `bra.uni` to the common return. The entry uses register predicates only on branches. In the table, a numeric target denotes `$L__BB9_<number>`.

| Guards | Taken edge and effect |
|---|---|
| p1, p2 | Null `d_boards` jumps to 2 with the scalar row count. The other arm reads `*d_boards * cells`. Fewer than one row jumps to 49. |
| p3, p4, p5 | A 16-bit division and mask compute the staging remainder. Remainder 2 jumps to 6. At 5 the incremented scalar counter XOR remainder is tested against 2 for the backedge to 5. At 6 the four-way unrolled loop repeats while the next unsigned index is below 4,608. |
| p6, p7, p8 | After `bar.sync 0`, `r >= actual_rows` jumps to 49. Non-null `zq_out` jumps to 22, where null `qinv` selects 36 (fp8) and fall-through selects int8. Null `zq_out` selects the bf16 body. |
| p41 / p15 / p28 | In the bf16/int8/fp8 copies, respectively, four signed comparisons and three predicate ORs skip off-board taps to 20 / 34 / 47. |
| p42–45 / p16–19 / p29–32 | Skip a channel when its byte is zero. Low-to-high skip targets are (14,16,18,20) / (28,30,32,34) / (41,43,45,47). The first three guards mask with `0xff`, `0xff00`, `0xff0000` and compare to zero. The fourth tests the whole unsigned word against `1 << 24`. |
| p46 / p20 / p33 | Tap backedges to 11 / 25 / 38. Each processes nine taps. |
| p47 / p21 / p34 | Row backedges to 10 / 24 / 37 while the next signed row is below `actual_rows`. Exits go to 49. |

At 256 threads the staging remainder is zero. Each thread handles two scalar iterations followed by four groups of four, with `i = tid + 256*j`. Each store establishes `ws[(i % 36)*128 + i/36] = wide(w[i])`, with integer division. The read of `-7281` as u16 gives 58,255. Taking the high 16 bits of `i*58255` and shifting right 5 computes `i/36`. For `W=2^16`, `S=W*32`, the premises of the Bend division lemma are `58255*36=S+28`, `W*28<=S` and `S>0`. The theorem covers every `i<W`. The launch checker captures the register dependency and operands at each executed pair. Bend checks the theorem application, its constant premises and each observed quotient. The regression also inventories all five static sites. [Bend division law](bend/StemDiv36.bend)

The first row is `(bx << 4) | (tid >> 4)`, the channel base is `(tid << 3) & 120`, and rows advance by `16*gridDim.x`. With six CTAs, 1,296 threads handle one row/group each and 240 return after the barrier. With four CTAs, 272 threads handle a second row/group. The bf16 tap loop starts a counter at −9, narrows it to 16 bits and adds 9 to recover the tap. It advances a sentinel from 1,552 in steps of 2,048 until 19,984. The two quantized copies count from 0 to 9. All three use a 16-bit multiply by 171 followed by a right shift of 9 for `tap/3`. Across all copies there are eight static backedges (two staging loops, three row loops, three tap loops).

## Verification and negative checks

`vc.verify_one_barrier` enumerates launch coordinates, follows the parsed CFG with `sem.step` and suspends each lane at its actual barrier instruction. Every lane in the CTA must arrive at the same site. Before release, the checker verifies every shared word's symbolic value and unique writer. After release it permits shared reads, checks both bounds of every access, checks every packed output halfword, and requires complete, single-writer output coverage. Unknown observation branches may skip a single straight-line register-computing block with checked reads. The two register states join with a symbolic conditional. Registers defined on only one arm remain unavailable. Unsupported reachable opcodes, modifiers, widths, control flow and accesses refuse. Dead quantization blocks still parse into the graph. [Bounded executor](bounded.py) · [Verification conditions](vc.py)

### What Bend checks

1. **Integer execution and memory.** The recorder takes opcode, width, modifiers, bit-pattern operands and the result actually passed to the next instruction. It sends each distinct closed equation to Bend with `--verdict`. These cover truncation, wrapping, high and low products, wide products, shifts, signed comparisons, predicates and branch choices. Addresses use named allocations and byte offsets. The certificates also check displacement arithmetic, bounds, alignment, byte-to-element indices, the shared transpose, per-lane barrier locations, phase numbers and sorted write coverage. An output or shared duplicate is rejected when it occurs. For each emitted observation test, all 16 possible little-endian packed words under the binary-byte hypothesis are checked. [Word proofs](wordproof.py) · [Execution domain](bounded.py)
2. **The staging quotient.** An independently typed Bend caller requires `StemDiv36.stem_div36` at its promised type, then applies it with the emitted u16 multiplier, width and shift. The imported proof must implement that theorem. The abstract premises give floor division and the quotient/remainder laws for naturals. The three numerical premises are checked using exact U32 operations whose operands keep the products below 2³². Direct closed U32 division also checks the shift result for every observed dividend. The bounded 64-bit path embeds small nonnegative relative offsets and results in U32. This path refuses values outside that embedding. [Staging law](bend/StemDiv36.bend)
3. **From stores to a dense convolution.** The lifter starts at each actual packed halfword. It reads the conditional-add chain back to `+0`, verifies strictly ordered weights for that output channel and records the observation byte guarding each weight. A zero tag represents a skipped spatial tap. An input tag is one plus the byte offset. Bend specializes the candidate stencil IR at every one of the **81 × 36** coordinates and checks the resulting tags against the stores. A separate induction proves that the PTX skip/add fold equals Lemma’s dense sum for arbitrary weights and zero guards in the real model. The bias, normalization, FMA and ReLU expression comes from each store’s epilogue. Every output coordinate must lift to the respective output equation. [Stencil lifter](stem_claim.py) · [Fold statement](bend/StemModel.bend) · [Fold proof](bend/StemFold.bend)
4. **Tensor verdict.** Lemma’s flat compiler traces `stem(obs, w, vec)` into 14 tensor definitions with two outputs. The candidate comes from the executed graph. `prove.check` must derive both output laws (`same0` for `xo`, `same1` for `zo`) and return their regenerated `Kernel.value` claim. The VC returns success only after the tensor, stencil and integer certificates have all passed. A missing proof file, unsupported proof step, timeout, nonzero checker exit or absent derived claim refuses verification. [Final gate](vc.py)

The byte entry point `verify_claim(PTX.read_bytes())` returns the source digest, launch, digest of the traced IR, and the actual Bend claim in `verdict.result.claim`. Both grids derive the same tensor equations from their respective executions. For the PTX identified above the traced IR SHA-256 is `ac9fcd4894f71ce0b3ba10674a63300535df3f041230549f81b4a61e24f21235`, and the derived claim SHA-256 is `59f0147cfdfabe4ad087f0188cbe583128668f81f248cd594c206a339987e7ae`.

The trusted PTX side still includes the parser, instruction dispatch, completeness of the execution transcript, barrier scheduler, named-buffer and packing model, and the translation of store terms and stencil IR into obligations. Bend checks those obligations. The binary bound, shapes, alignment, aliasing and floating interpretation are caller/model hypotheses. Closed word and stencil proofs use the BendTT verdict. The parameterized division and fold proofs and Lemma’s own flat gate use Bend’s `--check-only` type checker. The installed BendTT backend reports unsupported higher-order model arguments in the existing abstract division libraries when run there with `--verdict`.

The cutpoint verifier for the older kernels also uses `bitproof.py`. It obtains bounds from the current launch and invariants, retains pointer-base variables, checks each generated bit law, and requires its arithmetic result to canonicalize to the exact polynomial used by the VC. Its path, range and coverage decisions still use `ints.py` and `vc.py`. `run_bits.py` exercises the normal integer and tensor gates and exports the laws checked on that run. [Bit-law generator](bitproof.py) · [Literal terms](literal.py)

### Reproduction and elapsed time

Run from the prototype directory with CPython 3.14.4. Times are local wall-clock seconds on 2026-12-07 including process startup. Some commands ran alongside other verification jobs. Each standalone launch starts a fresh process. The unit suite can reuse identical closed Bend modules within its process. Up to three independent proof batches run concurrently. The Bend executable SHA-256 is `983e306459db3e3a1bc6b8452f964440301d4ec4fb2d8fe4d399b14e5edc3bd4`.

```bash
cd /home/sacco/github/lemma-ptx-stem/prototypes/ptx_cfg
export PYTHONPATH=/home/sacco/github/lemma-ptx-stem:prototypes/ptx_cfg
py=/home/sacco/github/lemma/.venv/bin/python
for script in run_rowsum.py run_all.py run_mm.py run_bits.py test_bitproof.py; do
  /usr/bin/time -f 'wall=%e exit=%x' "$py" "$script" || exit 1
done
/usr/bin/time -f 'wall=%e exit=%x' "$py" run_stem.py --inventory
/usr/bin/time -f 'wall=%e exit=%x' "$py" run_stem.py
/usr/bin/time -f 'wall=%e exit=%x' "$py" run_stem.py --grid 4
/usr/bin/time -f 'wall=%e exit=%x' "$py" test_stem.py -v
/usr/bin/time -f 'wall=%e exit=%x' ~/.bend/bin/bend bend/StemDiv36.bend --check-only
/usr/bin/time -f 'wall=%e exit=%x' ~/.bend/bin/bend bend/StemFold.bend --check-only
/usr/bin/time -f 'wall=%e exit=%x' ~/.bend/bin/bend bend/Generated.bend --check-only
/usr/bin/time -f 'wall=%e exit=%x' env PTX=wrong/mm_one_barrier.ptx "$py" run_mm.py
/usr/bin/time -f 'wall=%e exit=%x' env PTX=wrong/mm_transposed_tile.ptx TRANSPOSED=1 "$py" run_mm.py
```

| Check | At `2a69bf2` (s) | Integrated (s) | Observed verdict |
|---|---:|---:|---|
| Row sum | 0.67 | 1.51 | 7 integer checks and 3 derived float claims |
| Running sums | 14.03 | 20.17 | Four correct PTXs passed and four wrong cases refused |
| Matrix product | 5.33 | 9.42 | 17 integer checks, 23 bit laws and 5 derived float claims |
| Bit-law driver | 2.79 | 11.87 | 23/23 matrix and 4/4 running-sum bit laws, with both tensor gates |
| Bitproof regression | 0.02 | 0.35 | Both generated proofs checked and both arithmetic expressions matched at every tested lane |
| Stem inventory | 0.11 | 0.14 | 1,070 instructions and 67 forms |
| Stem, six CTAs | 2.90 | 93.04 | 115,764 closed word equations, 2,916 stencil origins, both tensor outputs |
| Stem, four CTAs | 2.64 | 117.14 | 115,700 closed word equations, 2,916 stencil origins, both tensor outputs |
| Stem regressions | 14.75 | 320.32 | 17 tests passed, including the PTX, certificate and spec mutations |
| Division / sparse fold / standalone generated fixture | 0.11 / — / 0.18 | 0.18 / 0.12 / 0.22 | All three files checked |

The regression accepts an equivalent top-byte guard using `and.b32` and equality. It rejects a wrong magic shift, weight, spatial stride, byte mask, reversed guard, shared vector offset, omitted rounding, wrong batch-norm input and swapped bf16 halves. It also rejects missing or divergent barriers, a second writer, a missing final row, and a wrong four-CTA row stride. Separate cases exercise misalignment, overrun, a counted barrier, a directed rounding modifier, a partial-byte mask, null address conversion, a state-space change, register width mismatch and a store in a symbolic branch. Changing the Bend conclusion's divisor to 35 makes Bend report `SOME PROOFS FAIL`. Both legacy wrong matrix kernels still refuse (shared read/write race in 0.10 s and transposed shared-tile value in 10.42 s). [Mutation tests](test_stem.py)

The proof-path negatives use the same verifier. A malformed division derivation, a valid but unrelated reflexive theorem with the required name, a missing file and a file without a proof all refuse. Bend rejects a corrupted sparse-fold proof and a wrong word result even when the Python registers still carry the correct values. Adding one to the traced `zo` fails Bend’s `eq_ret1`. Replacing the PTX ReLU by a move and supplying a matching ordered-word witness also fails the tensor claim. Removing the right-edge padding guard from **both** tensor programs makes their equations agree with each other, but Bend rejects the stencil origins observed in the actual PTX. The cutpoint regression removes a generated bit proof and, separately, injects a false premise. Both changes make `vc.verify` refuse the kernel.

```bash
badproof=$(mktemp -d /tmp/lemma-stem-bad-XXXXXX)
sed 's/M, 35n, s/M, 34n, s/' bend/StemDiv36.bend > "$badproof/StemDiv36.bend"
/usr/bin/time -f 'wall=%e exit=%x' "$py" run_stem.py --div36 "$badproof/StemDiv36.bend"
/usr/bin/time -f 'wall=%e exit=%x' "$py" run_stem.py --div36 "$badproof/missing.bend"
/usr/bin/time -f 'wall=%e exit=%x' "$py" - <<'PY_NEG'
from run_stem import PTX, verify_claim
from stem_claim import stem
from sem import Refused
def wrong(obs, w, vec):
    x, z = stem(obs, w, vec)
    return x, z + 1
try:
    verify_claim(PTX.read_bytes(), tensor_spec=wrong)
except Refused as exc:
    raise SystemExit(str(exc))
PY_NEG
```

All three commands exited 1. The corrupted division proof took 11.13 s, the missing file 10.93 s, and the wrong traced spec 7.90 s. The two false equations produced `SOME PROOFS FAIL`.

A wrong kernel that still assembles swaps the halves of the first packed `xo` word. The driver exits 1 at `xo[0,0]` in the original 0.25 s check at `2a69bf2`. The following commands reuse the build directory and interpreter defined above.

```bash
sed 's/{%rs140, %rs145}/{%rs145, %rs140}/' k/stem_kernel.ptx > "$tmp/swapped.ptx"
"$cuda/bin/ptxas" -arch=sm_120a "$tmp/swapped.ptx" -o "$tmp/swapped.cubin"
"$py" run_stem.py "$tmp/swapped.ptx"
```

## Remaining proof work

1. **Bit-exact numerical specification.** The traced tensor theorem uses the real model documented above. A theorem about numerical bf16 outputs for arbitrary input words would require an explicit IEEE/PTX semantics for rounding, fused arithmetic, signed zero, NaNs, infinities and the accumulation order.
2. **Smaller execution trust boundary.** A checked interpreter for the PTX CFG, byte addressing, register joins and lane scheduling would let Bend establish transcript completeness itself. Symbolic word and address laws for larger launches could also reduce the cost of finite replay.
3. **Other stem launches.** The non-null `d_boards` path needs a bounded runtime row count and a valid device allocation. The `zq_out` paths need a byte-output contract, scaled integer or E4M3 conversion semantics, and `v2.b32` stores. Additional dimensions or symbolic trip counts need cutpoint invariants or explicit bounded runs at those launches.
4. **Next convolution.** For this geometry Scacchi selects `conv3x3_kernel<2,false>` with two 64-row CTAs. In the same full PTX its entry has 12- and 72-byte aggregate parameters, offset parameter loads, `.minnctapersm 2`, and an external dynamic shared allocation aligned to 128 bytes. Keep that declaration when extracting `conv3x3_kernel.ptx`. The entry has nine `cp.async.cg.shared.global` copy sites, three `commit_group`, two `wait_group`, six `bar.sync`, eight `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and sixteen `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` sites. Model predicated zero-fill and completion before a three-stage buffer is read or reused. Derive the swizzled shared indices and the PTX register-to-matrix coordinates of all 32 lanes, then state a warp-level MMA accumulation law with its precision contract. A scalar lane executing one independent FMA cannot establish that collective's output.
