# openfold-softmax

OpenFold `attn_softmax_inplace_forward_`: softmax over the last dimension of a contiguous tensor viewed as
`rows x cols`, written back **in place**. One warp per row (4 rows per 128-thread block); lane `y` owns the
contiguous columns `[y * cols_per_thread, y * cols_per_thread + cols_this_thread)`, holds them in a register
array `buf[32]`, and the row max and row sum are warp all-reductions by `__shfl_xor_sync` butterflies.

## Provenance

Commit `be2ec1841f16c966c65ae0e7599ebbadc725757d` of aqlaboratory/openfold (Apache-2.0):

- `openfold/utils/kernel/csrc/softmax_cuda_kernel.cu`
  - lines 33-45: `WarpAllReduceMax`, `WarpAllReduceSum` (copied verbatim)
  - lines 48-104: `attn_softmax_inplace_<T>` (the kernel)
  - lines 107-129: host launcher `attn_softmax_inplace_forward_` (grid `(rows + 3) / 4`, block `dim3(128)`,
    no dynamic shared memory; dispatch: `float` if dtype is fp32, else `at::BFloat16`)
- `softmax_cuda.cpp` (pybind `forward_`), `compat.h` (only TORCH_CHECK / DATA_PTR macros, host-only, unused here).
Raw copies are in the scratchpad, not the repo.

The backward kernel `attn_softmax_inplace_grad_` (lines 132-207) in the same file is a separate op and is not
part of this benchmark entry.

## Instantiation and shapes

- `T = float` (the fp32 branch the host launcher dispatches; the other is `at::BFloat16`).
- `rows = 6`, `cols = 33`. Preconditions: `cols <= 1024` (`buf[32]`, `cols_per_thread <= 32`), contiguous input.
  These are the smallest shapes that exercise every role:
  - grid `(6 + 3) / 4 = 2` blocks: more than one block, and the second block has 2 live warps and 2 warps that
    fail `row_offset < rows`;
  - `cols_per_thread = (33 + 31) / 32 = 2`, `last_y = 33 / 2 = 16`: lanes 0-15 take 2 columns (the full case),
    lane 16 takes `33 - 32 = 1` (the `threadidx_y == last_y` branch), lanes 17-31 take 0 (the `> last_y` branch)
    and contribute `-inf` / `0` to the warp reductions;
  - `cols_per_thread > 1`, so the per-thread `buf` loops run more than once.

## Flattening changes (all of them)

1. Template `template<typename T>` dropped, `T` -> `float` throughout (kernel signature, `T *row_input`,
   `T *row_output`, `static_cast<T>(...)` -> `static_cast<float>(...)`). `static_cast<float>(row_input[idx])`
   kept as written (now float -> float).
2. Scalar parameters `long long rows, int cols` removed from the parameter list and declared at the top of the
   body as `const long long rows = 6;` and `const int cols = 33;` (same names, same types). Every use is verbatim.
3. Parameter `T *input` kept with its upstream name `input` (it is also the spec's input name), as `float *input`.
4. Helpers `WarpAllReduceMax` / `WarpAllReduceSum` copied verbatim from lines 33-45 (they are in the same file).
5. `#include <math_constants.h>` (CUDA toolkit header, provides `CUDART_INF_F`) replaced by the single macro the
   kernel uses, copied from the toolkit header: `#define CUDART_INF_F __int_as_float(0x7f800000U)`.
   The use `-1 * CUDART_INF_F` is unchanged. (This is the only declaration added for an external header.)
6. Removed host code and host-only includes: `<torch/extension.h>`, `<c10/cuda/CUDAGuard.h>`, `<iostream>`,
   `ATen/ATen.h`, `ATen/cuda/CUDAContext.h`, `compat.h`, `CHECK_*` macros, `attn_softmax_inplace_forward_`,
   and the backward kernel/launcher (different op).
7. Added `// lemma:` lines: `shape input 6 33`, `shape ret 6 33`, `update ret input` (the spec returns `ret`,
   the kernel writes it into `input`'s memory), `launch attn_softmax_inplace_ grid 2 block 128`.

No change to arithmetic, loops, bounds, `#pragma unroll`, indexing, `long long` row offsets, the `row_offset <
rows` guard, `__expf`, `__fdividef`, `max`, the shuffles, or the in-place store through `row_output = row_input`.

## Spec

`spec.py`: `attn_softmax_inplace(input) = F.softmax(input, -1)` at `input [6, 33]`, written from the op's
definition (OpenFold uses the kernel as a drop-in for `torch.softmax(x, -1)`; PyTorch's reference decomposition
is `exp(a - amax(a)) / sum(exp(a - amax(a)))`). Spec gaps:
- In place: Lemma's spec is functional, so the in-place overwrite is modeled as an output `ret` plus
  `// lemma: update ret input`. The reader takes that line for a whole tensor rewritten from its own old value
  when the kernel is read lane by lane (`kernels._Warps.in_place`, `update_whole`): every lane reads the buffer
  only at elements it stores itself, before its first store, and the stores cover the tensor once. (The other
  form, a row replaced at a data position by a launch that does not read the buffer, is unchanged.)
- `__expf` / `__fdividef` are fast approximate intrinsics (reduced accuracy, `__fdividef` returns 0 for
  huge denominators); over the reals they are `exp` and `/`, so the spec uses exact softmax.
- bf16 instantiation (not chosen) would add float<->bf16 rounding, which is read as reals.

## Numeric check

A numpy emulation of the flattened kernel (warp-by-warp, lane ownership, butterfly reductions, in-place stores;
scratch, not in the repo) agrees with the exact softmax on a random 6 x 33 input (max abs diff 1.5e-8, float32).
The lifted candidate, as `lemma verify` prints it, is the spec's own form:

    ret[v0, v1] = exp(input[v0, v1] - max[v2:33](init=input[v0, 0], input[v0, v2]))
                  / sum[v3:33](exp(input[v0, v3] - max[v4:33](init=input[v0, 0], input[v0, v4])))

## Baseline verdict

`python benchmarks/production/run.py openfold-softmax -v`:

    proved        0.6s             nvrtc:ok          openfold-softmax

Proved as it stands (kernel.cu is unchanged by the work below; spec.py is untouched), in 0.6 s.

## How each blocker was resolved

The kernel is read lane by lane (`lemma/kernels.py` `_Warps`, `lemma/warp.py`); tests are
`tests/test_production_openfold_softmax.py` (the kernel, 30 one-token or one-line mutants each refused at a stated stage
with a stated reason, 4 equivalent variants proved, everything compiled under NVRTC) and `tests/test_warp_shuffles.py`
(two small kernels, a warp row-sum butterfly and a one-thread-per-row softmax, with their own mutants).

1. `CUDART_INF_F` / `-inf`: the kernel's macro `__int_as_float(0x7f800000U)` is read as infinity, only for those bits,
   and `-CUDART_INF_F` or `-1 * CUDART_INF_F` as minus infinity, which is used only as the start of a maximum: a max
   with no element yet. The factor must be the unary minus of the literal 1 as an int, a long, a float or a double
   (cast to int, long, float or double or not): `(unsigned)-1 * CUDART_INF_F` is 4294967295 times infinity, which is
   +infinity on the GPU (`mov.u32 %r, 2139095040` in the PTX), and an earlier version read it as minus infinity and
   proved it (the review's `cp_uns.cu`, `of_uinf.cu`). `_not_minus_one` refuses it, `4294967295u`, `(bool)-1` (1) and
   every other conversion of the -1 through an unsigned or a bool type, each naming the part; the narrow types, `-1u`
   and `-1ull` are refused by the front end. Any other use (a sum, a comparison, a division, `+inf` alone, a maximum that is still empty where
   its value is needed) is refused ("infinity is read as -INF", "is used in a sum", "-infinity is the identity of
   max"). Lanes 17-31, which own no column, hold an empty maximum and meet the others' values in the butterfly.
2. `__inline__`: read as `inline`.
3. The butterflies: the 32 lanes are run side by side and meet at each `__shfl_xor_sync`, where all of them must
   arrive together, at the same shuffle of the text, reached through the same calls from the same call sites, in the
   same iteration of every loop around it, with the same constant lane mask below 32; lane l then holds what
   lane l ^ mask held. (Two shuffles that are two instructions of the compiled code are not paired: `if (lane < 16)
   v = step(v, 1); else v = step(v, 1);` meets at one shuffle of the text but at two call sites, which sm_70 and later
   pair and sm_6x does not, and a text is compiled for whichever device is present. It was proved before the call site
   was in the key (the review's `rs_site2*.cu`) and is refused now, naming "call site 1" and "call site 2". A shuffle in an
   arm of `?:` on a float comparison, which C++ runs for the lanes whose values compare that way, is refused too.)
   The butterfly loop may be spelled `m *= 2`, `m <<= 1`, `m /= 2`, `m >>= 1`, `m = m * 2`, `m -= c`, `m--`, tested by
   `<`, `<=`, `>`, `>=` or `!=` against a number on either side, with an int counter (a long or an unsigned counter is
   refused where it reaches the shuffle's int parameter: NVRTC may choose another overload for a converted argument);
   the counter's values are worked out in C's integer arithmetic (`_Kernel.stepped`), so that a wrong start, bound or
   step is a different set of lane masks, which the prover then refuses ("not proven"), and a loop that does not
   end in 64 iterations, a shift by 31 or more, a division by 0 or a counter below 0 is refused. A shuffled value that is
   not combined by `max` or `+` is read as the value the other lane held (`u = __shfl_xor_sync(m, v, 5); ret[w] = u * 0.25f`);
   whether it can be proved depends on what is stored: a lane may store a value from another lane only where the
   stores of the lanes are still one formula of the element's place in the row (`ret[w] = shfl(x[lane], 1)` from lane 0
   is `x[w, 1]`; every lane storing the value of its neighbour is a permutation of the row and is refused). The mask 0xffffffff and the width 32 are the only ones read. A lane that has returned, a
   shuffle under a condition that splits a warp, another mask or width, or a block that is not whole warps is
   refused. A float that went through shuffles is a maximum or a sum of the values the lanes held; when those are
   the values of one formula at columns 0..32 it is the row reduction `max[c:33]` or `sum[c:33]` (checked by
   substituting every column back), otherwise the explicit chain of leaves, whose equality with the spec the prover then
   decides (a wrong butterfly is stopped there). Max and the sum are exact over the reals, which is what the prover proves.
4. `max(float, float)`: `fmaxf`, for two floats passed without conversion.
5. `__expf`, `__fdividef`: read as `expf` and `/` (real functions; their lower accuracy, and `__fdividef` giving 0 for
   a huge divisor, are not part of the claim, as in every other float operation).
6. `long long` locals and the `(long long)(...)` cast: already read (nothing to do).
7. Lane-dependent trip counts: each lane is a separate run in which `cols_this_thread` is a number, so every loop
   has its own constant bound (a lane's loop of at most 64 iterations runs iteration by iteration; one of more
   iterations that stores nothing and carries floats is read as recurrences, as in any kernel, with no shuffle
   inside it; any other is refused: the review's `long.cu` is lifted as the sum of the lanes' recurrences and the
   prover does not prove it).
8. The row guard `if (row_offset < rows)` at the end of the kernel narrows the warps of the launch (`self.tail`),
   which is read when it is the kernel's last statement and has no else.
9. `float buf[32]`: a lane's own array, read at constant positions in a run that unrolls everything.
10. In place: see Spec above. A lane that reads an element it does not store, or reads one after it stored, is
    refused ("reads an element that it does not store, or reads one after it has stored").
11. The stores of the 32 lanes (2, 2, ..., 1, 0, ... columns) are merged into one store with the lane's place in the
    row as a variable (`_Warps.together`): their offsets must be exactly 0..32 and their values one formula of
    the offset; that is what makes the stores one to one with the row.
12. The two-pass structure is then ordinary softmax over a lifted maximum and sum, which the prover proves.

Tier 1: `lemma/normal.py` gathers chunked sums whose terms share a reduction (`_runs`): the denominator
`sum over c of exp(x_c - max_c')` arrives as 16 pair-terms and a tail, each with its own copy of the maximum
(`tests/false_negatives/test_chunked_sums_with_common_reduction.py`: the same sums with a dropped tail, a tail at
column 31 or a repeated column stay unproved).

## Mutation testing

`python benchmarks/production/mutate.py openfold-softmax -j 4`: 109 mutants generated; 2 rejected by NVRTC and
6 compile to the very PTX of kernel.cu (not counted); of the 101 that ran,
96 killed (all refused) and 5 survive. Every survivor computes the same function over the reals; none is a false
positive of the reading (the last one is the one that differs on the GPU, in float range):

- `shuffle:20:57:offset+1` and `shuffle:27:49:offset+1`: the butterflies shuffle by `mask + 1` = 2, 3, 5, 9, 17.
  Those five numbers are linearly independent over GF(2), so the XOR of each subset of them is a different lane
  and all 32 lanes appear once: every lane still ends holding the maximum (the sum) of the 32 lanes, each counted
  once. Same function. (`tests/test_production_openfold_softmax.py` proves them: `EQUIVALENTS`.)
- `aor:44:24:%` (`last_y = cols % cols_per_thread` = 1): lane 0 takes columns 0 and 1, lane 1 takes the 31 columns
  2..32 (its `buf` holds 31 of 32), lanes 2-31 none: every column is still read, summed and stored once.
- `ror:49:26:>=` (`threadidx_y >= last_y` in the branch that follows `threadidx_y == last_y`): the lane `last_y` was
  taken by the first branch, so nothing changes.
- `aor:78:36:+` (`__expf(buf[i] + warp_max)` for `- warp_max`): the shift by the row maximum is a numerical device only.
  Over the reals `exp(x + m) / sum(exp(x + m)) = exp(x) / sum(exp(x))` for any m that is the same in every lane,
  so it is the same function; on the GPU it would overflow for large inputs. That is a limit of every proof here,
  which is about real numbers, not about float range or rounding (the kernel with no shift at all is proved the same way).
  What is refused is a shift that differs between lanes (`thread_max`).
  (An earlier run had one undecided mutant, `-1 / CUDART_INF_F`: the reader recursed on an infinity that was not
  `-1 * INF`. It is refused now, "infinity is read as -INF", pinned by the mutant "minus one over infinity" in both
  test files.)

## Boundary of the claim: the softmax's max shift is not checked

Lemma proves equality over the real numbers, and over the reals the shift by the row maximum changes nothing:
`exp(x - m) / sum(exp(x - m))` is `exp(x) / sum(exp(x))` for any `m` that is the same in every lane. So the proof does
not tell the kernel from one that shifts by something else or by nothing, and the reader never checks the shift.
Each of these is PROVED against the softmax spec (the review's attacks, run on the 6 x 33 kernel and on small ones):

- `exp(x + warp_max)` instead of `exp(x - warp_max)` (`of_plusmax.cu`);
- no shift at all, `exp(x)` (`of_noshift.cu`);
- a maximum over 7 of the 8 columns (`sm_c8part.cu`, `sm_c8cond.cu`), a maximum of `2 * x` (`sm_c8x2.cu`) and a
  maximum of the constant 0 (`sm_c8zero.cu`), on the one-thread-per-row softmax of `tests/test_warp_shuffles.py`
  with 8 columns.

This is an overflow, not rounding, and it is a boundary of what a proof here covers, not a bug that was fixed. The shift
exists so that `exp` stays below `FLT_MAX` (ln = 88.72): with the shift every `exp` is at most 1. On the GPU the
unshifted forms overflow for large inputs, and the result is NaN where the spec is finite. In float32, one row of 33
values 45.0: the kernel as written gives `exp(0) / 33 = 0.0303`, the `+ warp_max` mutant computes `exp(90)` = inf (the
lane's `__expf` compiles with NVRTC to `mul.f32 x, 0f3FB8AA3B` (log2 e) and `ex2.approx.f32`, and 90 * log2 e = 129.8 is
past 2^128), the sum is inf and inf / inf is NaN (the float32 arithmetic was run in numpy; no GPU was available); with no shift the same
happens from x = 88.8 on. A kernel proved against `F.softmax` here is the softmax for inputs whose exponentials are in
range, and the proof is silent about inputs where they are not.

## Doubts / what is not claimed

- The survivor `aor:78:36:+` is proved and is equal only over the reals (`exp(x + max)` overflows in float where
  `exp(x - max)` does not); it is the one survivor that `EQUIVALENTS` does not pin as intended behaviour (see
  "Boundary of the claim" above: the max shift is never checked).
- The lockstep key did not contain the loop iteration at first: a kernel whose lanes 16-31 ran the butterfly one
  loop iteration behind lanes 0-15, at the one shuffle of the text, was proved before the key had it. It is refused
  now ("the lanes meet in different iterations").
- `__expf` / `__fdividef` accuracy and the rounding order of the butterflies are not modeled: the claim is over the
  reals, as everywhere in Lemma.
- The lanes are run as 32 threads of Python in lockstep (`warp.Lockstep`, one at a time, so no data races in the
  reader itself); a lane that does not arrive at a shuffle is refused, never waited for.
- The lanes' reading of a shuffle needs all 32 lanes to arrive at one shuffle of the text. Where a plain shuffled value is
  read, it is the other lane's expression exactly; but a store of such values from every lane is a permutation of the
  row, which `_Warps.together` refuses (a lane reading its neighbour's element is not one formula of its own place).
- Only `__shfl_xor_sync`, with the full mask, width 32 and a constant lane mask, is read; `__shfl_up/down/sync`,
  `__ballot_sync`, `__syncwarp`, warp-level `__reduce_*`, cooperative groups are still refused.
- `rows`, `cols` are constants (`rows = 6`, `cols = 33`); other shapes need the kernel's scalar parameters.

## Proposed changes

None: kernel.cu is the upstream text plus scaffolding, spec.py is the op's definition.
