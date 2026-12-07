# Scacchi’s 9×9 bf16 tensor-core convolution

Both host epilogues pass for one board, two 64-row CTAs and 256 threads per CTA. The checker follows the compiled PTX graph to every global store. It checks all 10,368 bf16 elements in Z for the plain launch, and all 10,368 elements of each of X and Z for the in-place residual launch. The result is a bounded Python proof of operand, synchronization, expression and writer coverage under the PTX instruction contracts below. [Launch checker](run_conv3x3.py)

## Reproduce the artifact

The source is Scacchi commit `f76bfe2108bed0490556839dc587815141e1153e`. SHA-256 of `network.cu` is `86aa9598b8efd409f928fe4ae450b056d7d340c04e4a66cd9a7fe1aa20a41412`, and of `conv_mma.cuh` is `d0e8ff87d0d7db9c2f7cde4c2d6d97ee3dda7b4b83e4e4c28b04c9b2924fd8e0`. The extracted PTX hashes to `be81259df94ff5fe8b268cc4be1fa550855a764c2952577275eb5bdd7ff6ba1c`. [Compiled entry](k/conv3x3_kernel.ptx)

Run in Bash. The first compile uses the native library’s flags for this translation unit, with `--keep` to retain the intermediate PTX. The second uses the location-free PTX flags from the stem report. The resulting entry matches the production-flag intermediate across all 1,991 nonblank lines after dropping comments and location directives. nvcc 13.3.73 emits PTX 9.3 for sm_120a. Standalone ptxas reported 83 registers, one hardware barrier resource, zero stack and zero spills. The production-flag build took 8.06 s, the PTX compile about 3.5 s, and standalone ptxas reported 48 ms.

```bash
root=/home/sacco/github/lemma-ptx-conv
native=/home/sacco/github/Scacchi/scacchi/native_binned
packages=/home/sacco/github/Scacchi/.venv/lib/python3.13/site-packages
cuda="$packages/nvidia/cu13"
tmp=$(mktemp -d /tmp/lemma-conv-XXXXXX)
cd "$tmp"
inc=(-I"$native" -I"$packages/jaxlib/include" -I"$cuda/include")
"$cuda/bin/nvcc" --keep -std=c++17 -O3 --shared -Xcompiler -fPIC -lineinfo -Xptxas -v \
  -gencode=arch=compute_120a,code=sm_120a "${inc[@]}" "$native/network.cu" -o network.so
"$cuda/bin/nvcc" -ptx -O3 -std=c++17 -arch=compute_120a "${inc[@]}" \
  "$native/network.cu" -o no-lines.ptx
extract() {
  awk 'NR==1,/^\.address_size / { print; next }
       /^\.extern .shared .align 128 / { print }
       /^\.visible .entry .*conv3x3_kernelILi2ELb0E/ { entry=1 }
       entry { print } entry && /^}/ { exit }' "$1"
}
extract no-lines.ptx > conv3x3_kernel.ptx
cmp conv3x3_kernel.ptx "$root/prototypes/ptx_cfg/k/conv3x3_kernel.ptx"
normalize() { extract "$1" | sed -E 's@//.*@@; /^\s*\.loc\s/d; /^\s*$/d; s/^\s+|\s+$//g'; }
diff -u <(normalize network.ptx) <(normalize no-lines.ptx)
"$cuda/bin/ptxas" -arch=sm_120a -v conv3x3_kernel.ptx -o conv.cubin
```

## Launch ABI and inventory

| Entry parameter | Declaration | Loads and binding |
|---|---|---|
| 0, 1 | Each `.u64 .ptr .align 1` | b64 at 0. Input bf16[81,128] and weights bf16[128,1152]. |
| 2 | `.align 4 .b8 [12]` | b32 at 0, 4, 8. Rows = 81, side = 9, cells = 81. |
| 3 | `.align 8 .b8 [72]` | Nine b64 pointer fields. Bias, mean, BN multiplier and beta at 0, 8, 16, 24. Residual and out_x at 32 and 40, both null or both X. Out_z at 48. Wscale and out_zq at 56 and 64 are null. |

Each CTA receives 49,152 bytes via `.extern .shared .align 128 .b8 _ZN11scacchi_net4smemE[]`. The entry declares `.maxntid 256` and `.minnctapersm 2`. The latter is a compiler occupancy directive. The host chooses grid size two independently. CTA 1 writes the final 17 rows. The caller supplies immutable input, weights and four f32[128] channel vectors. Tensor bases must be 16-byte aligned, channel-vector bases 4-byte aligned, allocations valid and nonwrapping, and writable buffers disjoint from other allocations except for the explicit residual alias. The global buffer pointers have global addresses in the generic representation used by the inline copies. Conversion of the unused null scale pointer carries an unspecified address that cannot be dereferenced.

The entry contains **1,926 instructions, 69 opcode forms, 100 blocks and 148 edges**. Register banks comprise 68 predicate, 440 b16, 1,127 b32 and 74 b64 register names. These are static counts, including the unselected FP8 output path. The inventory command below also prints each collective’s block, instruction index and operands.

| Instruction family | Static PTX line numbers |
|---|---|
| `cp.async.cg.shared.global` | 96, 106, 112 (stage 0), 122, 128, 134 (stage 1), 257, 268, 276 (loop prefetch). Each triple supplies A and the two halves of B. |
| `cp.async.commit_group` | 116, 138, 281 |
| `cp.async.wait_group` | 203 (keep one), 399 (drain) |
| `bar.sync 0` | 206 (stage handoff), 402 (shared reuse), 436 (residual staged), 3995 (X tile ready), 4021 (X copy finished), 4486 (Z tile ready) |
| `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | 293, 298, 303, 308 and 345, 350, 355, 360. Two A and two B sets per K half. |
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | 312, 316, 320, 324, 328, 332, 336, 340 and 364, 368, 372, 376, 380, 384, 388, 392 |

| Opcode | Sites | Opcode | Sites | Opcode | Sites |
|---|---:|---|---:|---|---:|
| `add.f32` | 192 | `ld.param.b32` | 3 | `selp.b32` | 2 |
| `add.s32` | 62 | `ld.param.b64` | 11 | `selp.b64` | 1 |
| `add.s64` | 29 | `ld.shared.v2.b16` | 32 | `setp.eq.b64` | 35 |
| `and.b32` | 16 | `ld.shared.v4.b32` | 3 | `setp.ge.s32` | 4 |
| `and.pred` | 8 | `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | 8 | `setp.gt.s32` | 4 |
| `bar.sync` | 6 | `mad.lo.s32` | 6 | `setp.gt.u32` | 1 |
| `bra` | 49 | `max.f32` | 32 | `setp.le.s32` | 2 |
| `bra.uni` | 4 | `min.s32` | 1 | `setp.lt.s32` | 4 |
| `cp.async.cg.shared.global` | 9 | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | 16 | `setp.lt.u32` | 4 |
| `cp.async.commit_group` | 3 | `mov.b32` | 89 | `setp.ne.b32` | 1 |
| `cp.async.wait_group` | 2 | `mov.b64` | 1 | `setp.ne.b64` | 3 |
| `cvt.f32.bf16` | 424 | `mov.u32` | 2 | `shl.b32` | 25 |
| `cvt.rn.bf16.f32` | 352 | `mul.f32` | 128 | `shl.b64` | 2 |
| `cvt.rn.bf16x2.f32` | 48 | `mul.hi.u32` | 1 | `shr.u16` | 3 |
| `cvt.rn.satfinite.e4m3x2.f32` | 4 | `mul.lo.s16` | 4 | `shr.u32` | 13 |
| `cvt.u16.u32` | 2 | `mul.lo.s32` | 6 | `st.global.v2.b32` | 1 |
| `cvt.u32.u16` | 7 | `mul.wide.s32` | 6 | `st.global.v4.b32` | 2 |
| `cvt.u64.u32` | 6 | `mul.wide.u32` | 8 | `st.shared.b32` | 48 |
| `cvta.to.global.u64` | 9 | `not.pred` | 1 | `st.shared.v4.b32` | 1 |
| `div.s32` | 1 | `or.b32` | 11 | `sub.f32` | 32 |
| `fma.rn.f32` | 32 | `or.b64` | 1 | `sub.s16` | 2 |
| `ld.global.b32` | 88 | `rem.s32` | 1 | `sub.s32` | 5 |
| `ld.global.v4.b32` | 1 | `ret` | 1 | `xor.b32` | 5 |

## From copies to a warp result

Each stage holds 64 A rows and 128 B rows of 32 bf16 elements, for 12,288 bytes. Three stages rotate over 36 K iterations. The fourth copy operand comes from the executed register value. Zero gives eight positive-zero bf16 words, and 16 gives eight successive symbolic words from an aligned, bounded global address. Zero-filled slices still participate in every MMA. The checker conservatively validates the source address even for zero fill. [NVIDIA cp.async](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async)

A copy reserves every destination halfword immediately. Commit closes the issuing lane’s current group, including an empty group. Wait completes that lane’s groups older than the retained suffix. A converged CTA barrier publishes completed writes. Reservations survive earlier barriers, and any intersecting read, copy or regular store refuses while reserved. Read and write ownership also detect shared races within each barrier interval in either simulation order. This matters when each CTA repurposes its pipeline storage for the padded [64,136] epilogue tile. A matrix instruction advances no memory epoch. Scalar divergence is allowed across a single collective-free fall-through block that rejoins the taken target. Other conditional choices and collective encounters must match throughout the CTA. [Executor and shared memory](bounded.py) · [CTA scheduling](vc.py)

For each of 32 row-supplying lanes, the checked shared byte offset within A or B is `64*r + 16*(chunk XOR ((r >> 1) & 3))`. The checker also checks the stage base and the 4,096-byte displacement of B. For warp number w, lane l, K half h and 16-row subtile t, A uses row `32*(w//4)+16*t+l%16`, chunk `2*h+l//16`. B uses row `32*(w%4)+16*t+l%8+8*(l//16)`, chunk `2*h+(l//8)%2`. The loaded register j of receiving lane l gets the two consecutive halfwords starting at column `2*(l%4)` in the row supplied by lane `8*j+l//4`. Every address and loaded value comes from the executed PTX. [NVIDIA ldmatrix](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix)

For MMA let `g=l//4`, `u=l%4`, j be the register index and b the low/high half (0/1). A[j].half[b] belongs at `A[g+8*(j%2), 2*u+b+8*(j//2)]`; B[j].half[b] belongs at `B[2*u+b+8*j, g]`. A lane’s C[j] and D[j] belong at `[g+8*(j//2), 2*u+j%2]`. The interpreter gathers all A, B and C registers before changing D. [Warp implementation](sem.py) · [NVIDIA floating-point fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float)

For each output (m,n), the trusted warp law is `D[m,n] = MMA16(C[m,n], A[m,0:16], B[0:16,n])`. MMA16 means the hardware’s bf16-input dot-product accumulation into f32, using the PTX product precision and at least single precision for intermediate accumulation. PTX leaves the accumulation order, rounding and subnormal handling unspecified. The spec uses the same operation on both sides, with the same operands, group boundaries and f32 accumulator dependency. This gives no bitwise equivalence to a chosen scalar FMA chain. [NVIDIA mma precision contract](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

The dynamic MMA ordinal proposes a row tile, column tile and K prefix. To advance the prefix, the checker compares every decoded A halfword against the padded 3×3 input coordinate and every B halfword against weight[n,tap*128+c]. It checks each incoming C against +0 or its already established (row,column,K) prefix. Only then can that output represent the next 16 products. Every warp executes 576 MMAs, or 72 chained groups per output. Incorrect hints refuse. This inductive representation bounds memory use without expanding millions of multiply nodes.

With R the f32-to-bf16 RN conversion, W the bf16-to-f32 conversion and F = W∘R, the final comparison uses the following expression in the emitted operand order. Constants denote f32 bit patterns. Each named scalar operator retains its PTX interpretation.

```text
v = F(add(bias[n], F(mul(1.0, conv_prefix[row,n,1152]))))
if residual: v = F(add(v, W(initial_X[row,n])))
X[row,n] = R(v)                         (residual launch only)
Z[row,n] = R(max(F(fma.rn(sub(v, mean[n]), scale[n], beta[n])), +0))
```

The in-place proof restricts each CTA’s X reads and X/Z writes to its own 64-row partition. X loads must see original words, and an intervening CTA barrier orders readers before overwrites. Each stored packed half must match the spec at its actual address, exactly once.

## Regression and limits

```bash
cd "$root/prototypes/ptx_cfg"
export PYTHONPATH="$root"
py=/home/sacco/github/lemma/.venv/bin/python
"$py" run_conv3x3.py --inventory
"$py" run_conv3x3.py                     # both launches
"$py" test_conv3x3.py -v
for script in run_rowsum.py run_all.py run_mm.py run_bits.py test_bitproof.py run_stem.py test_stem.py; do
  /usr/bin/time -f 'wall=%e exit=%x' "$py" "$script" || exit 1
done

sed '0,/%r144}, {%r145, %r146}/s//%r144}, {%r146, %r145}/' \
  k/conv3x3_kernel.ptx > "$tmp/swap.ptx"
"$cuda/bin/ptxas" -arch=sm_120a "$tmp/swap.ptx" -o "$tmp/swap.cubin"
"$py" run_conv3x3.py "$tmp/swap.ptx"     # exits 1 with REFUSED mma B fragment
```

Both original launches and a PTX mutation strengthening the loop wait to zero pass. Negative mutations remove the wait, commit or barrier, overwrite an outstanding copy, advance the prefetch too far, introduce divergent control, disable zero fill, alter the swizzle, swap A/B/C register positions, change the residual add or BN input, or remove the barrier before reusing the X tile. ABI, alignment, barrier-ID and unsupported transpose checks also refuse. [Mutation tests](test_conv3x3.py)

Elapsed CPU-checker wall times on 2026-12-07 include interpreter startup.

| Check | Seconds | Result |
|---|---:|---|
| Plain / residual, separately | 4.30 / 4.63 | Full output coverage |
| Convolution tests | 20.11 | All six test methods passed, including 19 negative mutations |
| Row sum / running sums | 0.64 / 14.16 | Row sum proved, four correct running sums proved, four wrong cases refused |
| Matrix product | 5.41 | 17 integer checks and five Bend claims |
| Bit laws / bitproof regression | 2.80 / 0.02 | 23 matrix and four running-sum laws checked, generated terms matched |
| Stem driver / stem tests | 2.88 / 16.01 | Both outputs matched, all ten tests passed |

**Remaining proof work.** This proof trusts the Python parser, integer interpreter, memory and fragment laws, induction step and term comparison. A Lemma/Bend convolution claim still needs certificates for the CFG execution, memory ordering, fragment coordinates and prefix-to-tensor refinement. Numerical comparison with a particular hardware rounding implementation, or with a real-valued convolution, needs a separate precision/error specification. This run covers well-formed PTX at the stated launch and allocations. FP8, other board or tile shapes, arbitrary divergent collectives, SASS correctness and device execution remain open.
