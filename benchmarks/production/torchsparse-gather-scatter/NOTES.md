# torchsparse-gather-scatter

## Provenance

- Kernels: torchsparse `torchsparse/backend/convolution/convolution_gather_scatter_cuda.cu`
  @ 385f5ce8718fcae93540511b7f5832f4e71fd835, lines 17-40 (`gather_kernel<scalar_t>`) and 42-67
  (`scatter_kernel<scalar_t>`); macro `CONVERT_HALF2` from line 14 of the same file.
- Host launcher: same file, `conv_forward_gather_scatter_cuda_fallback`, lines 681-807 (reached from
  `conv_forward_gather_scatter_cuda`, lines 279-303, with `conv_mode == 0`, or when the global buffer
  is too small). Per kernel offset `i` with `n_active_feats = neighbor_offset[i] > 0`:
  `gather_kernel<scalar_t><<<ceil((double)(n_active_feats * n_in_channels) / 256), 256>>>(n_active_feats,
  n_in_feats, n_in_channels, in_feat, in_buffer_activated, neighbor_map + cur_offset, transpose)`, then
  `torch::mm_out(out_buffer_activated, in_buffer_activated, kernel[kmap_idx])` (cuBLAS), then
  `scatter_kernel<scalar_t><<<ceil((double)(n_active_feats * n_out_channels) / 256), 256>>>(n_active_feats,
  n_out_feats, n_out_channels, out_buffer_activated, out_feat, neighbor_map + cur_offset, transpose)`.
  No dynamic shared memory. Dispatch: `AT_DISPATCH_FLOATING_TYPES_AND_HALF` (float, double, half).
  The backward (lines 811-915) launches the same two kernels with `!transpose`.
- Reference semantics: the non-CUDA branch of `torchsparse/nn/functional/conv/func/gather_scatter.py`
  (same commit, lines 87-101, the XLA/TPU fallback loop): `cur_feat = input[in_map]; cur_feat = torch.mm(cur_feat, weight[k]);
  output[out_map] += cur_feat` with `in_map = nbmaps[st:ed, 0]`, `out_map = nbmaps[st:ed, 1]`.
- License: MIT.
- Raw upstream copies (not in the repo): scratchpad `upstream/torchsparse-gather-scatter/`.

## What is benchmarked

The two pinned kernels are the gather and the scatter of one kernel offset of the fallback sparse
convolution. The matrix product between them is `torch::mm_out` (cuBLAS), which is not CUDA source
from this repo, so it is not ported: its result `out_buffer_activated` is an input of the spec
(`out_buffer`). The single spec function returns both halves:

    ret0[r, j] = in_feat[kmap[r, 0], j]                                          (in_buffer)
    ret1[o, j] = out_feat[o, j] + sum_r [kmap[r, 1] == o] * out_buffer[r, j]     (out_feat, in place)

kernel.cu launches gather_kernel (writes ret0) and then scatter_kernel (updates out_feat in place,
declared `// lemma: update ret1 out_feat`). The two launches share only `kmap`.

## Instantiation

`scalar_t = float` (fp32, a real `AT_DISPATCH_FLOATING_TYPES_AND_HALF` arm), `transpose = false`
(forward, non-transposed conv), `cur_offset = 0` (first active kernel offset, so `kmap` is
`neighbor_map` from its first pair). Under float, `isfloat = sizeof(float) == 4` is true; the half2
arms are dead but kept (see change 4).

## Shapes

in_feat [34, 8] (n_in_feats = 34, n_in_channels = 8); out_feat [34, 16] (n_out_feats = 34 = n_in_feats,
the submanifold case; n_out_channels = 16); kmap int32 [33, 2] (n_active_feats = 33: column 0 = input
point, random with repeats; column 1 = output point, distinct, as torchsparse's neighbour map is
for one offset); out_buffer [33, 16]; ret0 [33, 8].
Launches: gather grid ceil(33 * 8 / 256) = 2, block 256 (264 live threads, so both blocks work and the
second block's tail exits at `i >= n_k`); scatter grid ceil(33 * 16 / 256) = 3, block 256 (528 live
threads over three blocks). Different channel counts on the two sides catch a swapped `c`.

## Changes made while flattening (check against upstream)

1. Templates instantiated with `scalar_t = float`: `template <typename scalar_t>` headers dropped,
   `scalar_t *` -> `float *`, `sizeof(scalar_t)` -> `sizeof(float)` (both kernels).
2. `CONVERT_HALF2(x)` (line 14) expanded verbatim at its 5 uses as
   `(reinterpret_cast<half2 *>(&(x))[0])`; the `#define` itself is not kept (Lemma's front end refuses
   function-like macros). `CONVERT_FLOAT`/`CONVERT_INT4` are not used by these kernels and not copied.
   `#include <cuda_fp16.h>` added for `half2` / `__hadd2` (upstream gets it through ATen/torch headers).
   The other upstream includes (ATen, cuBLAS, torch/extension.h, <algorithm>, <chrono>, the .h) dropped.
3. Parameters (rule 3):
   - gather_kernel: `n_k`, `n_in`, `c`, `transpose` removed from the list and declared at the top of the
     body as `const int n_k = 33; const int n_in = 34; const int c = 8; const bool transpose = false;`
     (n_in is unused in the body, as upstream). `in_feat` kept; `out_feat` -> `ret0`; `kmap` kept.
   - scatter_kernel: `n_in`, `n_out`, `c`, `transpose` -> `const int n_in = 33; const int n_out = 34;
     const int c = 16; const bool transpose = false;`. `in_feat` -> `out_buffer`; `out_feat` kept
     (spec input updated in place as ret1); `kmap` kept.
   Pointer constness unchanged (`float *in_feat`, `float *out_buffer` are non-const upstream).
4. Nothing else removed: the `else` (half2) arms of `if (isfloat)` are kept verbatim although they
   cannot run under float (rule 5 would allow dropping them; kept to stay as written).
5. Host code, the mm, and `// lemma:` lines: shapes, the in-place update, two launches as above.

## Spec

Written from torchsparse's Python reference (`input[in_map]`, `output[out_map] += x`), with
`core.Read`/`core.IRead`/`core.Select`/`core.Sum` (Lemma has no index_add / scatter). Spec gaps:

- kmap entries < 0 (both kernels skip them: `in_pos < 0`, `out_pos < 0`) cannot be traced: Lemma index
  tensors hold naturals. The `out_pos >= n_out` guard is likewise unreachable with a valid map.
- The kernel's non-atomic `+=` equals index_add only if `kmap[:, 1]` is duplicate-free (true for
  torchsparse's per-offset neighbour maps). Lemma cannot state that precondition; with duplicates
  the scatter kernel races. The spec uses the sum form (index_add), which agrees with the kernel
  under the precondition.
- The cuBLAS mm between the launches is outside the benchmark (out_buffer is an input).

Numerical check: a Python simulation of both kernels exactly as written (fp32 path, every thread of
the launched grids) matches the spec evaluated by Lemma on random inputs with distinct out_map:
max abs difference 0.0 for ret0 and ret1. A scratch probe in which only gather_kernel was kept and
its non-float/derived-bound constructs were altered (see blockers 1-4) was PROVED against the
gather half of the spec in 0.5 s, so the gather half of the spec is right.

## Baseline verdict

`python benchmarks/production/run.py torchsparse-gather-scatter -v --timeout 300`:
**refused, 0.1-0.2 s, stage front-end**. First failure (with the macro expanded):
`candidate rejected by the front-end: the name '__hadd2' is reserved`.
(With the `#define CONVERT_HALF2` kept as upstream writes it, the first failure was
`the only preprocessor directive is an object-like #define NAME value`.)

## Blockers (whole kernel)

Found by reading the kernel and by successive scratch probes (scratch copies only; kernel.cu unchanged):

1. Dead half2 arms (`if (isfloat) ... else { CONVERT_HALF2(...) = ...; __hadd2(...) }`): the front end
   refuses `__hadd2`, `half2` locals, `reinterpret_cast<half2 *>(&(x))[0]` lvalue stores, `j << 1`
   vector indexing, even in a branch that a constant condition never takes. Needs: fold
   `sizeof(float) == 4` to true and skip the untaken arm without reading it, or read half2 pairs
   (8-byte vector load/store, `__hadd2`) as two reals.
2. `bool` locals and `const bool` scalars: `bool isfloat = sizeof(float) == 4;`,
   `const bool transpose = false;` (`unsupported type for transpose` / `for isfloat`); `sizeof`;
   `bool` promoted into int arithmetic (`2 * i + transpose`, `2 * i + 1 - transpose`).
3. Locals declared without a value and assigned in both arms of an if: `int i, j; if (isfloat) { i = ...;
   j = ...; } else { ... }` -> `i is read before it has a value`.
4. Bound check on a derived index: `if (i >= n_k) return;` / `if (i >= n_in) return;` with
   `i = index / c` -> `a condition on the thread compares one index with a constant` (only the position,
   lane or block against a constant is read). 33 * 8 = 264 and 33 * 16 = 528 are exact, so
   `i >= n_k` is `index >= 264`; the reader would need to split on `index / c < n_k`.
5. Inputs through non-const pointers: `float *in_feat` (gather), `float *out_buffer` (scatter):
   `an input is read through a const pointer, unless an // lemma: update line says ...`. Needs: accept a
   non-const pointer that the kernel never stores through as an input.
6. Data-dependent addresses: gather reads `in_feat[in_pos * c + j]` with `in_pos = kmap[2 * i + transpose]`
   (works in the probe: an index read is an `IRead`); scatter stores at `out_feat[out_pos * c + j]` with
   `out_pos = kmap[2 * i + 1 - transpose]`: a scatter whose row comes from data.
7. Data-dependent early exits: `if (in_pos < 0) return;` (accepted in the probe: naturals are never < 0,
   sound only under the index-tensor model), `if (out_pos < 0 || out_pos >= n_out) return;` (signed
   compare and an upper bound on a value read from data; needs a model of padding/invalid entries).
8. In-place read-modify-write scatter: `out_feat[out_pos * c + j] += out_buffer[i * c + j];` ->
   `a store is buffer[index] = value`; written as `x = x + y` it gives
   `the launch that stores a row of out_feat reads nothing from it`. `// lemma: update` covers one row
   stored at `position[0]` and no read of the old value. Needs: a many-row scatter-add update whose
   rows come from an index buffer, each launch thread reading and writing its own element, with the
   one-writer-per-element property derived from a distinct-index precondition on `kmap[:, 1]`
   (claim/semantics, soundness-critical: duplicates are an unsynchronised race; no atomics are used).
9. Spec side: no scatter/index_add primitive and no way to state the distinct-index precondition or
   negative (skipped) entries; spec built by hand from core nodes.

The README's "atomics" blocker does not apply to these two kernels: the fallback scatter is a plain
non-atomic `+=`.
