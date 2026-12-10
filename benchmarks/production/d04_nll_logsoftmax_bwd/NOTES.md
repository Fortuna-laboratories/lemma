# d04_nll_logsoftmax_bwd: PyTorch nll_loss backward on CUDA (2-D input, mean reduction, class weights)

## Provenance

- Upstream: `aten/src/ATen/native/cuda/Loss.cu` @ `7ae3cf1096b3714a72aba1faaaadda1f24dd4c90`
  (raw copy in the scratchpad, `upstream/d04_nll_logsoftmax_bwd/Loss.cu`, not in the repo). License BSD-3-Clause.
- The pinned range L413-L478 holds the three nll_loss backward kernels:
  - 413-432 `nll_loss_backward_no_reduce_cuda_kernel` (reduction=None, 2-D input),
  - 434-451 `nll_loss_backward_reduce_cuda_kernel_1d` (1-D input, one class vector),
  - 457-485 `nll_loss_backward_reduce_cuda_kernel_2d` (2-D input, Mean or Sum; the range ends inside it).
  One backward call launches exactly one of them. This entry ports `nll_loss_backward_reduce_cuda_kernel_2d`,
  the kernel the default training path (`F.nll_loss` / `F.cross_entropy`, reduction='mean', input [N, C]) runs.
  The other two are not launched at this instantiation and are not in kernel.cu (rule 5).
- Helpers, same file: `bwd_index_type` (453-455), `CHECK_INDEX_IN_CLASS` (157-162), `nll_loss_threads` (147-149,
  host), `AT_DISPATCH_NLL_LOSS_INDEX_TYPES` (152-155, host dispatch: Byte or Long targets).
- Host launcher: `nll_loss_backward_out_cuda_template` (487-592), `else` branch 567-591:
  `<<<1, nll_loss_threads(input.size(0)), 0, stream>>>` with arguments (grad_input, grad_output, target,
  weight or nullptr, total_weight, reduction == Mean, input.size(0), input.size(1), n_classes, ignore_index).
- `TORCH_IMPL_FUNC(nll_loss_backward_out_cuda)` (612-631) first runs `grad_input.zero_()` (line 628), then the
  template. So the operation is two launches, and kernel.cu has both, in that order (review fix, see below):
  1. the zero fill. Path at the same commit: `zero_` (aten/src/ATen/native/Fill.cpp 150-157; the CPU memset branch
     does not apply on CUDA) -> `fill_(0)` -> `fill_out` (Fill.cpp 25-37: TensorIterator with one output) ->
     `fill_stub` -> `fill_kernel_cuda` (native/cuda/FillKernel.cu 21-25) -> `gpu_kernel(iter, FillFunctor<float>(0))`
     (native/cuda/Loops.cuh 114-135) -> `gpu_kernel_impl` (CUDALoops.cuh 1501-; no dynamic cast, so) ->
     `gpu_kernel_impl_nocast` (CUDALoops.cuh 1181-1202; grad_input is contiguous) -> `launch_vectorized_kernel`
     (CUDALoops.cuh 478-604) -> `vectorized_elementwise_kernel<4, FillFunctor<float>, std::array<char*, 1>>`
     (CUDALoops.cuh 289-325, the CUDA build).
  2. `nll_loss_backward_reduce_cuda_kernel_2d`, which writes one element per row.
  Raw copies of Loss.cu, FillKernel.cu, Fill.cpp, CUDALoops.cuh, Loops.cuh, MemoryAccess.cuh, OffsetCalculator.cuh,
  thread_constants.h, c10/macros/Macros.h and torch/headeronly/macros/Macros.h are in the scratchpad.
- Name: the benchmark entry says "logsoftmax", but the pinned code is only the NLL part of
  cross_entropy's backward. log_softmax's backward is a separate kernel (SoftMax.cu) and is not part of this entry.

## Instantiation and shapes

- `scalar_t = float` (fp32 input; upstream also dispatches Half, BFloat16, Double).
- `index_t = int64_t` (Long target, the standard; Byte is the other dispatched type),
  so `bwd_index_t = bwd_index_type<int64_t>::type = uint64_t`.
- weight defined (class weights given): `weights != nullptr` is true at runtime. Chosen over `weight=None` because
  upstream dispatches both, and with weights the kernel's whole store expression is live; removing the pointer
  parameter to make it `nullptr` would not be a rule-3 change.
- reduction = Mean -> `size_average = true`; ignore_index = -100 (PyTorch default).
- Shapes: input [33, 5] -> nframe = 33, ndim = n_classes = 5; target [33]; weight [5]; grad_output and
  total_weight are 0-dim in PyTorch, [1] here. Output `ret` = grad_input [33, 5].
- Fill launch (launch_vectorized_kernel, CUDA build): the functor has no inputs and returns float, so
  `calc_io_size = 0 + 4 = 4` and `tws = elems_per_thread<4>() = 8`; `num_threads() = C10_WARP_SIZE * 4 = 128`;
  `bws = 1024`; `grid = (165 + 1023) / 1024 = 1`, block 128, no dynamic smem. `vec_size = min(16 / sizeof(float) = 4,
  can_vectorize_up_to(grad_input) = 8)` = 4 (a fresh caching-allocator block is at least 32-byte aligned, and the
  sm_<9/10 clamp to 4 and the sm_107 large-N path do not change it at N = 165), so
  `vectorized_elementwise_kernel<4, ...>`, whose body takes the final `else` branch. In block 0,
  `remaining = 165 < bws = 1024`, so the unroll-policy branch runs (each of 128 threads stores elements
  `threadIdx.x + 128 * i`, i < 8, while `< 165`); the vectorized branch (`remaining >= bws`) is kept verbatim but is
  not reached at this shape (it would need N >= 1024, i.e. nframe >= 205, against the smallest-shape rule).
- nll launch: `nll_loss_threads(33) = clamp(1 << round(log2(33 / 16)), 32, 1024) = clamp(2, 32, 1024) = 32`
  -> grid 1, block 32, no dynamic shared memory. nframe = 33 is the smallest batch for which the
  `i += blockDim.x` loop runs a second iteration (thread 0 handles rows 0 and 32); nframe >= 16 also keeps
  `log2(nframe/16)` finite in the host helper.

## Spec

From the definition of nll_loss with weights and mean reduction (PyTorch docs):
`loss = sum_n w[y_n] (-x[n, y_n]) / sum_n w[y_n]`, total_weight = `sum_n w[y_n]` saved by the forward and taken by
`aten::nll_loss_backward` as an input. Hence

    def ret[v0:33, v1:5] = select(target[v0] == v1, weight[v1] * -(grad_output[0] / total_weight[0]), 0.0)

Built from core nodes (`IRead`, `Select`), as Lemma has no one_hot/scatter on its PyTorch-style surface.

Check: a Python simulation of the flattened kernel (zero fill, then 32 threads striding over 33 rows) matches
the spec evaluated by Lemma's interpreter exactly (max abs diff 0.0) on random targets/weights. torch is not
installed here, so no comparison with autograd was run.

Spec gaps:
- Lemma index tensors hold natural numbers only (`lm.tensor` refuses negatives), so a target equal to
  ignore_index = -100 cannot be fed. The spec itself is right for such rows (target == c never holds, so the
  row is all zeros, as upstream), but the traced input and the bound `target[33] < 5` exclude them.
- The CUDA precondition `0 <= t < n_classes` (CUDA_KERNEL_ASSERT) is the traced bound `target < 5`.
- grad_output / total_weight are 0-dim tensors upstream; [1] here.

## Flattening changes, launch 1 (zero fill), against the files named in kernel.cu's comments

Instantiation: `vectorized_elementwise_kernel<vec_size = 4, func_t = FillFunctor<float>, array_t = std::array<char*, 1>,
use_128b_tws = false>`, non-ROCm build. Class templates instantiated once each are renamed `Name_<args>`
(`FillFunctor_float`, `TrivialOffsetCalculator_0`, `TrivialOffsetCalculator_1`, `aligned_vector_float_4`,
`unroll_base_128` for `policies::unroll_base<128, ..., 8, 1>` = `policies::unroll<..., 8>`, `vectorized_4` for
`policies::vectorized<4, std::array<char*, 1>, 8>`, `static_unroll_unroll_load_helper_0_0`,
`static_unroll_vectorized_load_helper_0_0`); function templates keep their names (`elementwise_kernel_helper`
becomes two overloads, one per policy type it is called with). Namespaces (`at::native`, `memory`, `detail`,
`policies`) are dropped.
1. Template parameters substituted: vec_size 4, tws/elems_per_thread 8, num_threads 128 (the unroll_base template
   parameter), num_outputs 1, arity 0 (`std::tuple_size_v<std::tuple<>>`), scalar_t/return_t float,
   args_t `std::tuple<>`, index_t uint32_t, NARGS 0 / 1 (`std::max<int>(NARGS, 1)` = 1),
   data_t/array_t `std::array<char*, 1>`, reverted_idx false.
2. `if constexpr` resolved: in the kernel, `vec_size == 8 && use_128b_tws` and `vec_size == 8` are false, the two
   dead branches (with their `#if __CUDA_ARCH__` blocks and CUDA_KERNEL_ASSERTs) are removed, left as a comment;
   `elems_per_thread<4>` -> `return 8` (io_sizes == 1 false); `sum_of_sizes<std::tuple<>>` -> `return 0`;
   `if constexpr (reverted_idx)` in elementwise_kernel_helper is dead, left as a comment. `#if defined(__HIP__)`
   in elementwise_kernel_helper resolved to the `std::apply` branch; `#ifdef USE_ROCM` blocks dropped throughout.
3. Macros inlined: `C10_LAUNCH_BOUNDS_1(num_threads())` -> `__launch_bounds__((((num_threads()) <=
   CUDA_MAX_THREADS_PER_BLOCK) ? (num_threads()) : CUDA_THREADS_PER_BLOCK_FALLBACK))` (C10_MAX_THREADS_PER_BLOCK
   expanded), with the two constexprs copied (headeronly Macros.h 288, 292); `C10_WARP_SIZE` -> 32;
   `C10_HOST_DEVICE` -> `__host__ __device__`.
4. `using traits = function_traits<...>` aliases and their uses resolved (`traits::arity` = 0, result float),
   left as comments; `calc_io_size` keeps its body with `sum_of_sizes(std::tuple<>{})` (the index_sequence argument
   dropped with the template) and `sizeof(float)`.
5. `static_unroll<func, end, end>` (the empty specialization, reached because arity = 0) is instantiated for the
   argument lists its two callers pass (by value, as `Args... ` deduces them); its definitions are placed after
   the policy structs (forward declarations before them) because the policy types are parameters.
6. Member templates never instantiated for a nullary functor are not copied: `LoadWithoutCast::load`,
   `vectorized::load_single_arg`, and `vectorized_load_helper` / `unroll_load_helper` (only reached through the
   non-empty static_unroll). `StoreWithoutCast::store`, `unroll_base::load/store`, `vectorized::load/store` are
   instantiated for float.
7. Kernel parameters (rule 3): upstream `(int N, func_t f, array_t data)`. `N` becomes `const int N = 165;`.
   `f` becomes `const FillFunctor_float f(0.0f);` (zero_ -> fill_(0) -> `value.to<float>()` = 0.0f); to allow that
   the FillFunctor constructor is marked `__host__ __device__` (upstream: host only, as it is built on the host).
   `data` (host: `data[0] = (char*)iter.data_ptr(0)`, CUDALoops.cuh 1193) becomes the parameter `float* ret`
   (grad_input) and the local `const std::array<char*, 1> data = {reinterpret_cast<char*>(ret)};`. NOT a pure
   rule-3 renaming: the pointer is carried in a by-value std::array struct upstream, which Lemma's launch form
   cannot bind; this is the closest form that keeps every use of `data` verbatim.
8. In the kernel body, `constexpr auto io_size = calc_io_size(); constexpr auto tws = elems_per_thread();` are kept
   (now unused: they were the template arguments of the impl call).
9. Added `#include <array>`, `<cstdint>`, `<tuple>` (upstream gets them through ATen headers) and the
   `// lemma: launch vectorized_elementwise_kernel grid 1 block 128` line before the nll launch.
Everything else (loops, `#pragma unroll`, bounds checks, index arithmetic, the vector store through
`aligned_vector`, `std::apply`, static_asserts with their messages) is verbatim.

## Flattening changes, launch 2 (kernel.cu vs Loss.cu 457-485)

1. Template instantiated: `template <typename scalar_t, typename index_t>` dropped; `scalar_t` -> `float`,
   `index_t` -> `int64_t`.
2. `using bwd_index_t = typename bwd_index_type<index_t>::type;` removed and `bwd_index_t` substituted by its
   instantiation `uint64_t` (line 455) in the declaration of `index` and in its `static_cast`.
3. `CHECK_INDEX_IN_CLASS(t, n_classes);` inlined: `if constexpr(std::is_unsigned_v<decltype(t)>)` is false for
   `const int64_t`, so the else branch `CUDA_KERNEL_ASSERT(t >= 0 && t < n_classes)` remains, which is an assert
   and is removed (rule 5); left as a comment.
4. `if constexpr(!std::is_unsigned_v<decltype(index)>) { CUDA_KERNEL_ASSERT(index >= 0); }` is dead for
   `uint64_t` (and an assert); removed, left as a comment.
5. Parameters renamed to spec buffers: `grad_input` -> `ret`, `weights` -> `weight`; `grad_output`, `target`,
   `total_weight` keep their names.
6. Scalar parameters removed and declared as const locals with the same names at the top of the body:
   `const bool size_average = true; const int nframe = 33; const int ndim = 5;
   const int64_t n_classes = 5; const int64_t ignore_index = -100;` (n_classes is now unused since its only
   use was the removed assert).
7. `int64_t` / `uint64_t` come from the `#include <cstdint>` above (upstream: ATen headers); provenance comment
   and `// lemma:` shape and launch lines added.
Everything else (the `const auto grad` ternary, `*grad_output`, the strided loop, `t != ignore_index`, the
uint64 index arithmetic, `weights != nullptr ? ... : ...`) is verbatim.

## Review fixes (adversarial review, checked against the pinned upstream)

- "kernel.cu leaves out the grad_input.zero_() launch": ACCEPTED. Checked at the pinned commit: Loss.cu 628 runs
  `grad_input.zero_()` before the template, and on CUDA zero_ -> fill_(0) -> fill_kernel_cuda -> gpu_kernel ->
  vectorized_elementwise_kernel, all PyTorch code at the same commit. It is now ported as launch 1 (above). No rule
  permits dropping a launch the operation runs.
- "add the data-dependent gather read `weight[t]` as a separate blocker": ACCEPTED (nll blocker 7 below).

## Baseline verdict

`python benchmarks/production/run.py d04_nll_logsoftmax_bwd -v --timeout 300` (after the review fixes):
**refused, 0.1 s, stage front-end**, first failure:
`candidate rejected by the front-end: no string literals` (the static_assert messages in the fill launch's
`vectorized` policy and `vectorized_elementwise_kernel_impl`). Before the fill launch was added, the first failure
was the `#include <cstdint>` line (`the only preprocessor directive is an object-like #define NAME value`). That
is still the next screen failure (`#include`, then `#pragma unroll`).

A libclang parse of kernel.cu with `-std=c++17` and `__host__` / `__launch_bounds__` defined gives exactly one
error: `no matching function for call to 'apply'`. std::apply over `std::tuple<>` reaches the device-only
`FillFunctor::operator()` through libstdc++'s host-only `std::__invoke`; nvcc accepts this under PyTorch's
`--expt-relaxed-constexpr`. With that one call written `f()`, the file parses cleanly. So the port is valid CUDA
apart from that toolchain difference.

Deeper failures of the nll launch alone, found earlier by probing scratch copies (NOT the benchmark kernel) where
each earlier blocker was patched out in turn:
- typedefs instead of the include: `only function definitions may appear at the top level, found TypedefDecl int64_t`
- int64_t/uint64_t -> int/unsigned: `unsupported type for size_average` (bool local)
- bool -> int: `unsupported unary operator * on const float*` (`*grad_output`, `*total_weight`)
- `p[0]` instead: `unsupported type std::nullptr_t` (`weights != nullptr ? ... : ...`)
  (the `size_average ? a : b` float ternary on a uniform condition and `const auto` were accepted)
- without the nullptr test: `integers are natural numbers: no unary minus` (`ignore_index = -100`)
- with ignore_index positive or the test removed: `store to ret: the index q2 * 5 + target[q2] is not a row-major
  position of the thread and the loops around the store` (data-dependent scatter store; the fundamental one).

## Blockers (whole kernel)

Fill launch (vectorized_elementwise_kernel):
F1. String literals (static_assert messages), `#include <array>/<cstdint>/<tuple>` and `#pragma unroll` are
    rejected by the screen.
F2. C++ structs with constructors, member functions, static constexpr members, `alignas`, `using` aliases,
    member access through `this`/`*this`, by-value struct parameters and returns (`TrivialOffsetCalculator::get`
    returns a `std::array<uint32_t, 1>`; the policy object is passed by value), forward declarations and
    out-of-line member definitions. The reader accepts only `__global__`/`__device__` functions on scalars and
    pointers. It needs struct values (aggregates of scalars and pointers) read field by field.
F3. `std::array<char*, 1>` holding the output pointer, `char*` pointers and `reinterpret_cast<float *>(data[0])`:
    the buffer is reached through a pointer stored in a struct and reinterpreted from bytes. The reader needs
    pointer values in local aggregates and char*/float* reinterpretation at element granularity.
F4. `std::tuple<> args[8]` and `std::apply(f, args[i])`, which calls the functor's `operator()`: a library call
    on an empty tuple (C++17, so the reader must also accept -std=c++17) and a call through an overloaded operator.
F5. constexpr functions (`num_threads()`, `elems_per_thread()`, `calc_io_size()`, `sum_of_sizes`) and global
    `constexpr uint32_t` constants used in `__launch_bounds__` and in index arithmetic; `__launch_bounds__` itself.
F6. An uninitialized `std::array<uint32_t, 1> offsets` is returned from `TrivialOffsetCalculator_0::get` (its loop
    has zero trips) and passed to an empty function. The reader must ignore this dead data.
F7. Two policies. The vectorized one stores `aligned_vector_float_4` (a 16-byte vector store
    `to_[index] = v` through a `reinterpret_cast` to a struct pointer) under the uniform runtime condition
    `remaining >= bws`. That condition is false at this shape, but the reader must decide it from
    `N - bws * blockIdx.x`. The unroll one stores `*(reinterpret_cast<float *>(base_ptr) + offset) = value`
    (pointer arithmetic and a dereference store) when `threadIdx.x + 128 * i < remaining`, i < 8. This is a
    per-thread guarded unrolled loop, and its index `offset` comes from a struct returned by value. The reader
    needs vector stores of a local struct and pointer-dereference stores.
F8. `results[i]` is written under `if (policy.check_inbounds(i))` and read in `store` under
    `thread_idx < remaining`. The reader must match the two guards (the same condition, written differently) to
    show that no uninitialized value reaches memory.

Whole operation:
W1. The output is written by two launches. The fill writes all 165 elements; the nll launch overwrites 33 of them
    at data-dependent positions. Lemma today wants each output element defined by one store. It would need
    "launch 2 overwrites some elements of what launch 1 stored" (last-writer semantics across launches), read as
    `ret[r, c] = select(target[r] == c, v, 0)`.

nll launch:
1. `#include <cstdint>` / `int64_t`, `uint64_t` types: the reader accepts no includes but cuda_fp16/bf16, and
   index buffers only as int (or narrow types); needs 64-bit integer buffers/locals (target is `const int64_t*`).
2. `const bool size_average` local: bool type unsupported (needs bool constants, folded uniform conditions).
3. `*grad_output / *total_weight`: pointer dereference unsupported (needs `*p` read as `p[0]`).
4. `weights != nullptr ? weights[t] * grad : grad`: nullptr comparison of a buffer parameter (needs: bound
   buffers are non-null, so the condition folds to true).
5. `ignore_index = -100` and `t != ignore_index`: negative integers (natural-number integer model) and a branch on a
   value read from data; Lemma would need signed index values and data-dependent guards (the row whose target is
   ignore_index is skipped).
6. `static_cast<uint64_t>(i) * ndim + t` with `ret[index] = ...`: data-dependent store address (scatter): one
   store per row at a column read from `target`. The reader requires stores at a row-major position of the thread
   and loops; it would need a store at `row * C + target[row]` read as "ret[r, c] = select(target[r] == c, v, old)".
7. `weight[t]` with `t = target[i]`: a data-dependent gather read (address taken from the int64 target buffer),
   separate from the scatter store. The reader allows an index read from an int buffer only in the
   `// lemma: update` position form; it needs reads at `weight[target[r]]` (an IRead-indexed read) in general.
8. Signed/unsigned mixed index arithmetic (`int` * `int` + `int64_t` converted to `uint64_t`), which the reader
   would have to show cannot wrap (holds given 0 <= t < 5).
No warp shuffles, block reductions, shared memory, atomics or barriers occur in either launch (the README's
first-pass guess listed some of those; they belong to the forward 2-D reduce kernel at lines 222-280, not here).

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`, `"std": "c++17"` in
`meta.json`). Before this change NVRTC rejected the text with
`kernel.cu(31): catastrophic error: cannot open source file "array"`. Scaffolding changes, nothing else:

- `#include <array>`, `<cstdint>`, `<tuple>` removed (host headers). Added `typedef long long int64_t;`,
  `typedef unsigned int uint32_t;`, `typedef unsigned long long uint64_t;` and `#include <cuda/std/array>`,
  `#include <cuda/std/tuple>` with `namespace std { using namespace ::cuda::std; }`, so `std::array<char*, 1>`,
  `std::tuple<>` and `std::apply` are libcudacxx's.
- `meta.json`: `"std": "c++17"`. Upstream calls `std::apply(f, args[i])` in both elementwise kernel bodies, which
  is C++17 (under c++14 NVRTC says `namespace "std" has no member "apply"`). Not edited.
- `__device__` added to the declarations of the four unannotated `constexpr` helpers `num_threads()`,
  `sum_of_sizes(std::tuple<>)`, `elems_per_thread()`, `calc_io_size()` (their bodies are unchanged). Upstream
  leaves them unannotated and PyTorch builds with nvcc `--expt-relaxed-constexpr`, which lets device code call
  them; NVRTC refuses any unannotated function (`A function without execution space annotations ... is
  considered a host function, and host functions are not allowed in JIT mode`). The helpers are only used in
  constant expressions inside the kernels (`constexpr auto io_size = calc_io_size();`), so this does not change
  what runs.
