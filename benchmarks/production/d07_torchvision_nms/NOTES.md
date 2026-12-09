# d07_torchvision_nms: torchvision `nms` (CUDA path: `nms_kernel_impl` + `gather_keep_from_mask`)

## Provenance

Pinned commit: pytorch/vision @ 4174d08e42fb04453a373a1208bb086913347adf (BSD-3-Clause).

| upstream file | lines | used for |
|---|---|---|
| torchvision/csrc/ops/cuda/nms_kernel.cu | 25 | `int const threadsPerBlock = sizeof(unsigned long long) * 8;` (copied verbatim) |
| torchvision/csrc/ops/cuda/nms_kernel.cu | 31-38 | `AccType<T>`: for T = float, `type = float` (used to resolve `acc_T`) |
| torchvision/csrc/ops/cuda/nms_kernel.cu | 40-53 | `devIoU<T>` (copied, instantiated T = float) |
| torchvision/csrc/ops/cuda/nms_kernel.cu | 55-102 | `nms_kernel_impl<T>` (copied, instantiated T = float) |
| torchvision/csrc/ops/cuda/nms_kernel.cu | 104-147 | `gather_keep_from_mask` (copied, not templated) |
| torchvision/csrc/ops/cuda/nms_kernel.cu | 152-163, 165-254 | host: `launch_nms_kernel_impl`, `nms_kernel` (launch configs, dispatch, sort, allocation) |
| torchvision/csrc/ops/cuda/cuda_helpers.h | 27-30 | `ceil_div<integer>` (copied, instantiated integer = int) |

Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/d07_torchvision_nms/` (scratch, not in the repo).

## What the operation / kernels compute

`torchvision.ops.nms(boxes, scores, iou_threshold)`: host sorts scores descending (stable),
`index_select`s the boxes into `dets_sorted`, allocates `mask` (int64, `new_empty`, i.e.
uninitialised) of N * col_blocks words (col_blocks = ceil(N / 64)), then

1. `nms_kernel_impl<scalar_t><<<dim3(col_blocks, col_blocks), 64>>>`: block (col_start = blockIdx.x,
   row_start = blockIdx.y), upper triangle only (`row_start > col_start` returns). The block stages
   its 64 column boxes in `__shared__ block_boxes`, each row thread computes IoU of its box with
   every column box (only later boxes on the diagonal block) and stores the 64-bit word
   `dev_mask[cur_box_idx * col_blocks + col_start]` with bit i set iff IoU > threshold.
2. `keep = new_zeros(N, bool)`; `gather_keep_from_mask<<<1, min(col_blocks, 64), col_blocks * 8>>>`:
   one block walks the boxes in order with a `removed` bitset in dynamic shared memory; a box whose
   bit is clear is kept (`keep[i] = true` by thread 0) and its mask row is OR-ed into `removed`
   for the column blocks >= the current one, the threads striding over the words.
3. Host: `masked_select(order_t, keep)` gives the kept original indices.

So the two kernels map sorted boxes to the greedy-NMS keep mask over the sorted order.

## Instantiation

`T = float` (THO_DISPATCH_V2 over `AT_EXPAND(AT_FLOATING_TYPES), Half` = float, double, half;
float preferred). `AccType<float>::type = float`. Runtime: `iou_threshold = 0.5` (the common
detection default, e.g. torchvision detection models use 0.5 / 0.7), `dets_num = n_boxes = 65`.

## Shapes

N = 65 boxes, the smallest N giving more than one 64-box block: col_blocks = 2, so
`nms_kernel_impl` runs a 2 x 2 grid (blocks (0,0) and (1,1) diagonal, (1,0) upper, (0,1) returns
early), the last block has row_size = col_size = 1 (partial block), and `gather_keep_from_mask`
runs with 2 threads (both strided-loop lanes populated) and walks two words. `boxes` [65, 4]
(dets_sorted), private `dev_mask` [130] (unsigned long long), output `ret` (keep) [65].
The traced boxes are random valid boxes (x1 < x2, y1 < y2, sizes 1..4 in a 10 x 10 frame,
seed 0) so that many pairs overlap: 53 of 65 kept, with suppressions across the two blocks.

Launch lines: `nms_kernel_impl grid 4 block 64` and `gather_keep_from_mask grid 1 block 2`.
Upstream's first launch is a 2-D grid dim3(2, 2) and the second has 16 bytes of dynamic shared
memory; Lemma's launch grammar has neither (1-D grid only, no dynamic smem field), so the lines
state the block / thread counts and the header comment states the real configuration (blocker).

## Flattening changes (each checkable against upstream)

1. [rule 1] `devIoU<T>`, `nms_kernel_impl<T>`: dropped `template <typename T>`; `T` -> `float`
   everywhere (`T const* const a, b`, locals `left/right/top/bottom/width/height`, `(T)0` ->
   `(float)0`, `const T* dev_boxes`, `const T* cur_box`, `__shared__ T block_boxes[...]`).
   `using acc_T = typename AccType<T>::type;` -> `using acc_T = float;` (AccType<float>).
   The call `devIoU<T>(cur_box, ...)` -> `devIoU(cur_box, ...)` (explicit template argument
   dropped with the template).
2. [rule 2] `ceil_div` from cuda_helpers.h: `template <typename integer>` dropped,
   `integer` -> `int`; `constexpr __host__ __device__ inline` and the body kept verbatim.
3. [rule 3] Renamed `dev_boxes` -> `boxes` (spec input) and `keep` -> `ret` (spec output);
   `dev_mask` keeps its name (private buffer, in both kernels).
4. [rule 3] Scalar parameters moved to const locals at the top of each kernel body with the
   same name and type: `nms_kernel_impl`: `const int n_boxes = 65; const double iou_threshold = 0.5;`
   (upstream `int n_boxes, double iou_threshold`); `gather_keep_from_mask`:
   `const int n_boxes = 65;` (upstream `const int n_boxes`). Parameter order of the remaining
   pointers is upstream's.
5. [rule 5] Dropped includes, namespaces (`vision::ops::<anon>`), `using torch::stable::Tensor`,
   the `AccType` struct templates (resolved in change 1), and all host code
   (`launch_nms_kernel_impl`, `nms_kernel`, the library registration).
6. [rule 4] Added `// lemma: shape` lines (boxes 65 4, dev_mask 130, ret 65) and the two launch
   lines (see Shapes for why they are 1-D).

Nothing else changed: the `threadsPerBlock` global, `const auto` index types (unsigned
blockIdx), the `min(...)`/`max(...)` overload calls, the bitmask arithmetic (`1ULL << i`,
`|=`, `&`), the `#pragma unroll`, the `break`, the dynamic `extern __shared__` array, the
in-branch `__syncthreads()`, the bool store and the comments are as upstream.

## Spec (spec.py)

From the definition (torchvision.ops.nms docs; CPU reference `nms_kernel.cpp`), not the kernel:
`over[j, i] = step(inter / (area_j + area_i - inter) - 0.5)` with inter the clipped overlap
(relu of min - max per axis), and the greedy decision as a `core.Scan` over the boxes:
row t of `state` [66, 65] holds the keep flags of boxes 0..t-1;
`state[t+1, k] = state[t, k] + [k == t] * (1 - max_j state[t, j] * over[j, t])`; `ret = state[65]`.
Checked against a plain Python greedy NMS on the traced boxes (identical, 53 kept).

Numerical check of kernel vs spec: no GPU, and the reader does not get past the front end, so
the lifted candidate cannot be evaluated. Instead the two kernels were transliterated into
Python (float32 IoU, the exact block / bit / removed-word logic, `mask` pre-filled with garbage
as `new_empty` leaves it) and compared with the spec's interpreter on the traced boxes and 19
more random sets of 65 boxes: identical keep masks on all 20.

### Spec gaps

- Sorting by score (host `sort`, `index_select`) and the final `masked_select` (output length
  depends on the data) are not expressible; the spec starts at the sorted boxes and returns the
  keep mask, which is exactly what the two kernels compute between them.
- Output dtype bool vs real 0/1; integer bitmask words (`unsigned long long`) have no counterpart
  in the spec (the spec uses the real 0/1 matrix `over`).
- The proof would need the Scan's `prev` read at an index other than the row's own (`prev[v2]`
  inside a max over v2, and the `select(v1 == v0, ...)`); the interpreter evaluates it, but this
  is a non-elementwise recurrence that the prover's carried-loop rules (running sums / online
  softmax) do not cover yet.
- fp32 rounding of the IoU near the threshold is not modelled (real arithmetic, as everywhere in
  Lemma); `>` is `step(x - thr)` over the reals.

## Baseline verdict

`python benchmarks/production/run.py d07_torchvision_nms -v --timeout 300`:
**refused, 0.2 s, stage front-end**. First failure:
`candidate rejected by the front-end: the name '__host__' is reserved`
(the `constexpr __host__ __device__ inline int ceil_div` helper from cuda_helpers.h).

## Blockers (whole kernel)

Items 1-8 were probed in scratch copies (never in kernel.cu), removing each refusal in turn
and recording the next one; the probe stopped at the bitwise `|` (item 8), after which the
kernel's remaining constructs were listed by reading.

1. `constexpr __host__ __device__ inline int ceil_div(int n, int m)`: `the name '__host__' is
   reserved` (first failure); `constexpr` on a function is also rejected by clang in the
   reader's dialect (`cannot combine with previous 'int' declaration specifier` when
   `__host__` alone is removed). Front-end needs `__host__ __device__` / `constexpr` helpers.
2. CUDA overloaded `max(float, float)` / `min(float, float)` in devIoU and
   `min(unsigned, int)` for `row_size`/`col_size`: `use of undeclared identifier 'max'`.
3. `using acc_T = float;` inside devIoU: `unsupported declaration UnsupportedTYPE_ALIAS_DECL`.
4. `unsigned long long* dev_mask` (and `unsigned int*` when narrowed): `unsupported type
   'unsigned long long *'`; buffers of 64-bit integer bitmask words are not a Lemma memory kind.
5. `bool* keep` output with `keep[i] = true` (bool store; the reader takes float/int buffers).
6. `const auto row_start = blockIdx.y;` / `col_start = blockIdx.x`: 2-D grid (`blockIdx.y`) with
   unsigned arithmetic `n_boxes - row_start * threadsPerBlock` passed to `min`, and
   `cur_box_idx` unsigned; the launch grammar has a 1-D grid only, so blockIdx.y has no meaning
   under `grid 4` (this alone makes the launch line unfaithful until a 2-D grid exists).
7. `devIoU(cur_box, ..., iou_threshold)` passes `const double` to a `const float` parameter:
   `pass each argument with its parameter's own type` (implicit double -> float).
8. `t |= 1ULL << i;` and `t | (1u << i)`: `unsupported assignment |=` / `unsupported operator |`.
   Bitwise integer semantics on data-derived words (bitset encoding of a boolean matrix).
9. `if (devIoU(...)) { t |= ... }`: data-dependent branch on a bool returned by a
   `__device__` function (a float comparison `>` returned as bool); would need reading as a
   step() of the IoU and the bit set as an indicator.
10. `if (row_start > col_start) return;` early return of whole blocks (upper-triangle grid),
    `row_size` / `col_size` partial blocks, and `start = threadIdx.x + 1` on the diagonal
    block: triangular loop bounds depending on lane and block.
11. `for (i = start; i < col_size; i++)` with `int i = 0` declared outside the loop and `start`
    assigned in a branch (loop counter not declared in the for).
12. `dev_mask` entries for `col_start < row_start` are never written (mask is `new_empty`) and
    are never read by the second kernel only because of `if (j >= nblock)`: the lifter must show
    the reads are of written memory (a data-independent but triangular coverage argument).
13. `extern __shared__ unsigned long long removed[];` dynamic shared memory, sized by the launch
    (16 bytes), not expressible in the launch grammar either.
14. In-place read-modify-write on shared memory: `removed[j] |= p[j];` (OR-accumulate), after
    `removed[i] = 0` initialisation in a block-strided loop `i += blockDim.x`.
15. `for (int inblock ...) { if (i >= n_boxes) break; ... }` under `#pragma unroll`: `break`.
16. `if (!(removed_val & (1ULL << inblock)))`: data-dependent branch on a bit test; the
    sequential greedy decision lives in this branch, with `__syncthreads()` inside it (a barrier
    under a condition that is uniform across the block only because removed is shared) and
    `removed_val` a loop-carried 64-bit word reloaded from shared memory after the barrier.
17. The whole second kernel is a sequential recurrence over boxes (keep[i] depends on keep[j]
    for all j < i through the OR-ed words); matching it to the spec's Scan needs a carried-state
    rule over a bitset (row of booleans) with prev read at other indices, which the prover's
    carried-loop rules (running sums / online softmax) do not cover.
18. Output `ret` (keep) relies on the host `new_zeros` fill: the kernel only stores `true` for
    kept boxes and never writes the suppressed entries; Lemma would need a way to state that an
    output starts zero-filled (no `// lemma:` line exists for it).
19. Launch configuration: 2-D grid dim3(2, 2) and dynamic shared memory 16 B are not expressible
    in `// lemma: launch` (see Shapes).
