# torch-embeddingbag: PyTorch `embedding_bag` forward (CUDA), mode = sum

## Provenance

Pinned commit: pytorch/pytorch @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962 (BSD-3-Clause).

| upstream file | lines | used for |
|---|---|---|
| aten/src/ATen/native/cuda/EmbeddingBag.cu | 111-178 | `EmbeddingBag_updateOutputKernel_sum_mean` (the kernel, copied verbatim apart from the changes below) |
| aten/src/ATen/native/cuda/EmbeddingBag.cu | 52-109 | `EmbeddingBag_updateOutputKernel_max`: inside the pinned range (L54-L178) but launched only for mode = MAX, so not in kernel.cu |
| aten/src/ATen/native/cuda/EmbeddingBag.cu | 339-436 | host launcher `_embedding_bag_cuda`: grid 1024, block dim3(32, 8) (!USE_ROCM), dispatch `AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16)` x `AT_DISPATCH_INDEX_TYPES` (int, int64_t), `mode == MAX` picks the max kernel, else sum_mean |
| aten/src/ATen/native/EmbeddingBag.h | 13-17 | `enum class EmbeddingBagMode { SUM = 0, MEAN = 1, MAX = 2 }` |
| aten/src/ATen/ceil_div.h | whole | `at::ceil_div` |

Raw copies are in the scratchpad (`upstream/torch-embeddingbag/`), not in the repo.

## What the kernel computes

One thread per (bag, feature) "chunk" element: chunks of blockDim.x = 32 features, blockDim.y = 8
chunks per block, grid-stride over all `numBags * ceil(featureSize / 32)` chunks. For its bag the
thread reads `begin = offsets[bag]` (0 for bag 0) and `end = offsets[bag + 1]` (numIndices for
the last bag), loops over `emb` in [begin, end), gathers `weight[input[emb], featureDim]`, zeroes
padding entries, accumulates (optionally scaled by per_sample_weights), counts non-padding
entries into `bag_size_`, writes `offset2bag[emb] = bag` (feature-0 threads), divides by the
count for MEAN, and stores `output[bag, featureDim]` and `bag_size[bag]`. A first loop over the
same range computes `has_invalid_index`, which only feeds a `CUDA_KERNEL_ASSERT`.

## Instantiation

`EmbeddingBag_updateOutputKernel_sum_mean<scalar_t = float, index_t = int>`, `accscalar_t =
acc_type<float, true> = float`, runtime config mode = SUM (0), per_sample_weights = None
(nullptr, stride 0), padding_idx = None (passed as -1), include_last_offset = false, 1-D input
with offsets, contiguous weight. fp32 is dispatched (AT_DISPATCH_FLOATING_TYPES_AND2) and
preferred; index_t = int is one of the two AT_DISPATCH_INDEX_TYPES branches (int64 is the
PyTorch default for indices, int32 is what e.g. TorchRec passes; chosen because Lemma's index
buffers are `const int*`). SUM rather than MEAN (PyTorch's default mode) because the spec side
cannot express MEAN (see spec gaps); the kernel text is identical for both, only the `mode`
constant differs.

## Shapes

weight [10, 40] (num_embeddings 10, embedding_dim 40); input int32 [7] = [3, 7, 0, 3, 9, 1, 5];
offsets int32 [3] = [0, 2, 5] (bags of sizes 2, 3, 2; index 3 used by two bags); output
(spec `ret`) [3, 40]; offset2bag int32 [7] and bag_size int32 [3] (kernel outputs, not
specified). featureSize = 40 gives chunksPerBag = 2 with a partial second chunk, so the
`featureDim < featureSize` guard is exercised; 3 bags cover the first-bag (begin forced to 0),
middle, and last-bag (end = numIndices) cases. numChunks = 6 < 1024 * 8, so the grid-stride
loop runs at most once per thread; upstream always launches grid 1024 regardless of size.
Launch: grid 1024, block dim3(32, 8), written as `block 256` (1-D launch grammar).

## Flattening changes (each checkable against upstream lines 111-178)

1. [rule 1] Dropped `template <typename scalar_t, typename index_t>`; `scalar_t` -> `float`,
   `index_t` -> `int` everywhere (parameter types, `index_t input_idx` x2, `scalar_t *weightFeat`,
   `scalar_t weightValue`, `static_cast<scalar_t>(0)`, `static_cast<scalar_t>(weightFeatSum)`).
2. [rule 1] `using accscalar_t = acc_type<scalar_t, true>;` -> `using accscalar_t = float;`
   (acc_type<float, true> is float). The alias declaration itself is kept.
3. [rule 2] Inlined `at::ceil_div` (ceil_div.h) as `__device__ int64_t ceil_div(int64_t a, int64_t b)`
   with its body verbatim; dropped `C10_ALWAYS_INLINE C10_HOST_DEVICE`, the template header and
   the enable_if; dropped the `at::` namespace (the call site is unqualified upstream too).
4. [rule 2] Copied `enum class EmbeddingBagMode` from EmbeddingBag.h verbatim (the kernel uses
   `EmbeddingBagMode::MEAN`). Added `#include <cstdint>` for `int64_t` (upstream gets it via
   ATen headers).
5. [rule 3] Renamed parameter `output` -> `ret` (the spec's output). `input`, `offsets`,
   `weight`, `offset2bag`, `bag_size` keep their names (`offset2bag`, `bag_size` are private
   memory: the spec cannot name integer outputs).
6. [rule 3] Scalar parameters moved to const locals with the same names and the values the
   chosen shapes give: `numIndices = 7`, `numBags = 3`, `featureSize = 40`, `weight_stride0 = 40`,
   `weight_stride1 = 1`, `mode = 0` (SUM), `per_sample_weights_stride = 0`, `padding_idx = -1`
   (type index_t = int), `numRows = 10`. `per_sample_weights` (a pointer parameter, nullptr when
   undefined, as the launcher passes) is likewise a const local `const float* per_sample_weights
   = nullptr;` so the `if (per_sample_weights)` branch stays verbatim. (Moving a null pointer
   parameter into a local is a stretch of rule 3; the alternative, deleting the dead branch, is a
   larger change.)
7. [rule 5] Removed the two `CUDA_KERNEL_ASSERT(...)` lines. The validation loop computing
   `has_invalid_index` is kept (it is reachable code; its result is now unused).
8. [rule 4] Added `// lemma: shape` lines for every buffer and
   `// lemma: launch EmbeddingBag_updateOutputKernel_sum_mean grid 1024 block 256`
   (upstream block dim3(32, 8); the grammar states only a 1-D block).

Nothing else changed: loop structure, the grid-stride chunk loop, the `featureDim < featureSize`
guard, index arithmetic, the `pad` select, the MEAN branch, the `offset2bag`/`bag_size` stores
are as upstream.

## Spec (spec.py)

From the op's definition (torch.nn.functional.embedding_bag, mode='sum'):
`output[b, f] = sum_{k in [offsets[b], offsets[b+1])} weight[input[k], f]`, last bag to the end.
Written as `rows = F.embedding(weight, input)` then, per bag, a sum over rows with
data-dependent length. Checked numerically against a NumPy embedding_bag (sum) on random
weights/indices/offsets: max abs error <= 1e-6 (fp32 rounding).

### Spec gaps
- Index expressions have no subtraction or comparison, so the sum over [begin, end) is written
  as `sum_{k < end} rows[k] - sum_{k < begin} rows[k]` (prefix-sum difference; equal over the
  reals). A direct `sum[k in begin..end)` with data-dependent start would be the natural form.
- `offset2bag` and `bag_size` are int outputs of the op (and of the kernel); Lemma specifies
  only real outputs, so they are unspecified and treated as private memory.
- mode='mean' (PyTorch's default) needs an index count as a real (`/ bag_size`, guarded by
  `bag_size != 0`); padding_idx >= 0 needs an index equality against a constant inside a sum
  with a data-dependent count; per_sample_weights is expressible but not chosen. MAX mode (the
  other kernel in the pinned range) needs a data-dependent-length max plus integer argmax output
  (`max_indices`).
- The precondition `0 <= input < numRows`, `offsets` nondecreasing with offsets[0] = 0 cannot be
  stated (Lemma infers bounds: input < 10, offsets < 8).

## Baseline verdict

`python benchmarks/production/run.py torch-embeddingbag -v --timeout 300`:
**refused, 0.2 s, stage front-end**. First failure:
`candidate rejected by the front-end: the only preprocessor directive is an object-like #define NAME value`
(the `#include <cstdint>`).

## Blockers (whole kernel)

Probed in scratch copies (never in kernel.cu) by removing each blocker in turn; each line gives
the refusal it produced.

1. `#include <cstdint>` / `int64_t` (preprocessor; first failure). Without the include:
   `unknown type name 'int64_t'`. Front-end.
2. `enum class EmbeddingBagMode` at top level and `static_cast<int64_t>(EmbeddingBagMode::MEAN)`:
   `only function definitions may appear at the top level, found ENUM_DECL`. Front-end.
3. 64-bit integers (`int64_t`/`long long`) everywhere: `ceil_div: unsupported type long long`.
   Lifter needs 64-bit index locals (they are naturals well within range here).
4. `const float* per_sample_weights = nullptr;` and `if (per_sample_weights)`: `unsupported type
   std::nullptr_t`. Lifter would need to resolve a pointer known null as a uniform condition.
5. `using accscalar_t = float;` inside the kernel: `unsupported declaration TYPE_ALIAS_DECL`.
6. `ceil_div(featureSize, (int64_t)blockDim.x)`: call with a cast unsigned->int64 argument:
   `pass each argument with its parameter's own type`.
7. `bool` locals (`has_invalid_index`, `pad`), `||` and `<`/`>=` in a value, and a loop
   carrying a bool: `unsupported type for has_invalid_index` / `for pad`. The validation loop
   is dead (assert removed) and would need dead-code elimination; `pad` needs a data-dependent
   compare of an index read (`input_idx == padding_idx`, with padding_idx = -1, a negative
   constant, while Lemma's integers are naturals) selecting between floats.
8. Writable integer buffers `int *offset2bag`, `int *bag_size`: `parameters are float* or int*
   buffers` (only `const int*` index inputs are accepted), plus integer stores
   (`offset2bag[emb] = bag`, `bag_size[bag] = bag_size_`) and integer outputs in the spec.
9. 2-D thread block: `blockIdx.x * blockDim.y + threadIdx.y`, `gridDim.x * blockDim.y`,
   `blockDim.x`; upstream block dim3(32, 8), the launch grammar is 1-D.
10. Grid-stride loop over chunks starting at a value mixing block and threadIdx.y and striding by
    `gridDim.x * blockDim.y`: `a loop around stores runs between constants, or strides from the
    thread's own index`.
11. Guard on a composite index `featureDim = (chunk % chunksPerBag) * blockDim.x + threadIdx.x;
    if (featureDim < featureSize)`: `a condition on the thread compares one index with a constant`.
12. Data-dependent integer selects `begin = bag == 0 ? 0 : offsets[bag]`,
    `end = (bag < numBags - 1) ? offsets[bag + 1] : numIndices`: `a conditional expression
    chooses between two floats` (they are ints read from data).
13. Data-dependent loop bounds `for (emb = begin; emb < end; emb++)` with begin/end read from
    `offsets` (the README's first-pass blocker): `a loop that accumulates runs between constants,
    or from a constant in steps of 1 up to a bound set by the thread`. Lemma's core has
    `sum[k: offsets[i]]` (data-dependent length from 0) but the lifter does not read such loops,
    nor ones starting at a data value; the spec then has a prefix difference, so the prover also
    needs `sum_{begin<=k<end} = sum_{k<end} - sum_{k<begin}` for data-dependent bounds.
14. Data-dependent addressing: `weightFeat[input_idx * weight_stride0]` with
    `weightFeat = weight + featureDim * weight_stride1` (gather through an index read inside the
    data-bounded loop); bounds proof needs `input < numRows` from the inferred index bound.
15. Integer counter carried through the loop (`bag_size_ += pad ? 0 : 1`): `an integer ... changed
    in the body is refused` for carried loops; plus the uniform `if (mode == MEAN)` branch with
    `if (bag_size_ != 0)` and a float division by `static_cast<float>(bag_size_)` (dead for SUM;
    reader must take `mode == 1` as a uniform false condition).
16. `static_cast<float>(...)` / `static_cast<accscalar_t>(...)` casts float->float and
    `static_cast<float>(0)` int->float literal (not yet reached in probing; likely fine or minor).
