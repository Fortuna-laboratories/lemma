# causal-conv1d-fwd

## Provenance

- Kernel: Dao-AILab/causal-conv1d `csrc/causal_conv1d_fwd.cu` @ cd81f0413cad2fc1e6f17e785ac39f59aae690cd,
  lines 46-137 (`causal_conv1d_fwd_kernel<Ktraits>`, the channel-first forward kernel).
- Traits: same file, lines 23-44 (`Causal_conv1d_fwd_kernel_traits`).
- Host launcher: same file, lines 139-159 (`causal_conv1d_fwd_launch`: `BOOL_SWITCH(seqlen % kNElts == 0,
  kIsVecLoad, ...)`, `grid(batch, dim)`, block `kNThreads`, dynamic shared memory `kSmemSize`) and
  161-170 (`causal_conv1d_fwd_cuda`: kNThreads = 128 for width 2, 3, 4).
- Params struct: `csrc/causal_conv1d.h` (`ConvParamsBase`, strides are `uint32_t`).
- Helpers: `csrc/causal_conv1d_common.h` (`BytesToType<16>::Type = uint4`, `custom_max`),
  `csrc/static_switch.h` (`BOOL_SWITCH`).
- Host entry: `csrc/causal_conv1d.cpp` lines 150-258 (`causal_conv1d_fwd`, `set_conv_params_fwd` lines 74-113):
  channel-first when `x.stride(2) == 1`; dispatches input/weight types float/half/bf16.
- Reference semantics: `causal_conv1d/causal_conv1d_interface.py` `causal_conv1d_ref` (lines 129-190):
  `F.conv1d(x, weight.unsqueeze(1), bias, padding=width-1, groups=dim)[..., :seqlen]`, then `F.silu`.
- License: BSD-3-Clause.

## Instantiation

`Causal_conv1d_fwd_kernel_traits<128, 4, true, float, float>`: fp32 input and weight (the kernel supports
fp32), width 4 (Mamba's default `d_conv = 4`), kNThreads = 128 (what `causal_conv1d_fwd_cuda` passes),
kIsVecLoad = true (`seqlen % kNElts == 0`, the usual case), so kNElts = 4, vec_t = uint4, kSmemIOSize = 0,
kSmemExchangeSize = 128 * 4 * 4 = 2048 = kSmemSize. Bias present, `silu_activation = true`
(Mamba calls it with `activation="silu"`).

## Shapes

x [2, 2, 516], weight [2, 4], bias [2], out [2, 2, 516]. batch 2 and dim 2 give grid dim3(2, 2) (both grid
axes used). seqlen 516 is the smallest multiple of kNElts = 4 above one chunk (kChunkSize = 512): two
chunks, so the carry of the previous chunk's last vector through `smem_exchange[kNThreads - 1]` runs, and
the second chunk is partial (valid_items = 1 vector), so the CUB valid-items guard is exercised.
Launch: grid (2, 2), block 128, 2048 bytes dynamic shared memory. The launch line states `grid 2` only
(1-D grammar, no dynamic shared memory size): the y extent and smem size are in a comment (blocker).

## Changes made while flattening (check against upstream)

1. Template instantiated: `Ktraits` = traits<128, 4, true, float, float>. The kernel's local aliases keep
   their names with concrete values: `constexpr int kWidth = 4; kNThreads = 128; kNElts = 4;`
   `static constexpr bool kIsVecLoad = true; using input_t = float; using vec_t = uint4; using weight_t = float;`.
   `typename Ktraits::BlockLoadT` -> `cub::BlockLoad<float, 128, 4, cub::BLOCK_LOAD_WARP_TRANSPOSE>`,
   `BlockLoadVecT` -> `cub::BlockLoad<uint4, 128, 1, cub::BLOCK_LOAD_DIRECT>`, `BlockStoreT` ->
   `cub::BlockStore<float, 128, 4, cub::BLOCK_STORE_WARP_TRANSPOSE>`, `BlockStoreVecT` ->
   `cub::BlockStore<uint4, 128, 1, cub::BLOCK_STORE_DIRECT>` (in the four `reinterpret_cast<...TempStorage&>`
   lines and the two Load/Store calls). `Ktraits::kSmemIOSize` -> `0` (`smem_ + 0`). `__launch_bounds__(Ktraits::kNThreads)`
   -> `__launch_bounds__(128)`. `template<typename Ktraits>` header dropped.
2. `if constexpr(kIsVecLoad)` (load, line 89, and store, line 130) resolved to the then-branch; the else
   branches (`__syncthreads(); BlockLoadT(smem_load).Load(...)` and `BlockStoreT(smem_store).Store(...)`)
   dropped. The unused `smem_load` / `smem_store` reference declarations are kept (they run).
3. The by-value `ConvParamsBase params` argument is flattened: the four pointer fields it reads become
   kernel parameters of the struct's type `void *__restrict__`: `params.x_ptr` -> `x_ptr`,
   `params.weight_ptr` -> `weight_ptr`, `params.bias_ptr` -> `bias_ptr`, `params.out_ptr` -> `ret`
   (spec output). The scalar fields it reads become const locals at the top of the body, named after the
   field, with the values `set_conv_params_fwd` sets at these shapes: `int seqlen = 516`,
   `bool silu_activation = true`, `uint32_t x_batch_stride = 1032, x_c_stride = 516, weight_c_stride = 4,
   weight_width_stride = 1, out_batch_stride = 1032, out_c_stride = 516` (`index_t = uint32_t`). Every
   `params.f` use became `f`; otherwise the uses are verbatim. The struct's other fields are not read by
   this kernel and were dropped.
4. Minimal declarations for CUB's `BlockLoad` / `BlockStore` (TempStorage, constructor, `Load`/`Store(itr,
   items, valid_items)`, algorithm enums), no bodies: the CUB calls stay calls. `#include <cstdint>` kept
   for `uint32_t` (upstream gets it through its include chain). Other includes (c10, cub headers, the
   csrc headers) dropped.
5. `// lemma: shape` lines and `// lemma: launch causal_conv1d_fwd_kernel grid 2 block 128` added; host
   code dropped.
No other change: `extern __shared__ char smem_[]`, every `reinterpret_cast` between float arrays and
`uint4`, the `bias_ptr == nullptr` test, `#pragma unroll`, the chunk loop with its three barriers and
pointer increments `x += kChunkSize; out += kChunkSize`, the lane conditions, the comments (including
upstream's `don't`) are as upstream.

## Spec

`spec.py` follows `causal_conv1d_ref`: left zero padding by width - 1, depthwise sum over the 4 taps, plus
bias, then `F.silu` (x / (1 + exp(-x)), the kernel's form too). Lemma has no `F.pad` / `cat` / `conv1d`,
and its index arithmetic has no subtraction, so the padded input is built with `core`: positions
p < 3 are `Select`s to 0, and x is read at `(p + 513) % 516`, which equals p - 3 wherever it is used
(an in-bounds, masked-out position elsewhere). This is exact, so no real spec gap; a `pad` (or
index subtraction / an index comparison select) in Lemma would make it read more naturally.
Checks (scratch only): the traced spec agrees with a numpy `conv1d` reference to 3e-7 (float32
tracing); a numpy emulation of the flattened kernel (chunks, per-thread vectors, smem exchange,
valid-items guard) agrees with the reference exactly. The reader did not get far enough for an
interpreter check of the lifted candidate.

## Baseline verdict

`python benchmarks/production/run.py causal-conv1d-fwd -v --timeout 300`: **refused, 0.1 s, stage front-end**:
`candidate rejected by the front-end: no character literals` (the apostrophe in upstream's comment
`// Thread kNThreads - 1 don't write yet`).

Further front-end failures found with scratch-only probes (copies outside the repo, never this kernel.cu),
each fixed in the copy to see the next:
apostrophe removed -> `the only preprocessor directive is an object-like #define NAME value` (`#include <cstdint>`);
include removed, `uint32_t` -> `unsigned` -> `the name '__launch_bounds__' is reserved`;
removed -> `the name '__restrict__' is reserved`; removed -> `unknown type name 'uint4'`;
`struct uint4` declared -> `only function definitions may appear at the top level, found CXXRecordDecl uint4`
(the same holds for the CUB namespace declarations). Probing stopped there: going further would need
the CUB calls replaced, i.e. a rewrite.

## Blockers (whole kernel)

1. Front end: `'` in comments lexed as a character literal; `#include <cstdint>` / `uint32_t`;
   `__launch_bounds__`; `__restrict__`; `uint4`; top-level non-function declarations (namespace, class
   templates, enums, structs) needed for the CUB declarations.
2. CUB `BlockLoad<uint4, 128, 1, BLOCK_LOAD_DIRECT>::Load(ptr, items, valid_items)` and
   `BlockStore<uint4, 128, 1, BLOCK_STORE_DIRECT>::Store(ptr, items, valid_items)`: the lifter would need
   their semantics (thread t moves vector t of the block iff t < valid_items; items left as they were
   otherwise), including the temporary-object-constructed-from-TempStorage call form.
3. Dynamic shared memory: `extern __shared__ char smem_[]`, reinterpreted as four CUB `TempStorage&`
   references and as `uint4 *smem_exchange` (2048 bytes); the launch grammar cannot state the size.
4. Bit-level type punning of reals: float arrays moved as `uint4` (`reinterpret_cast<vec_t *>(x_vals_load)[1]`,
   `*reinterpret_cast<vec_t (*)[1]>(&x_vals_load[kNElts])`, `reinterpret_cast<vec_t *>(zeros)[0]`,
   `reinterpret_cast<vec_t (&)[1]>(out_vals_store)`, `reinterpret_cast<vec_t*>(x)`/`(out)`); Lemma would need
   to read a 16-byte integer vector as four 32-bit lanes that carry floats unchanged.
5. 2-D grid (`blockIdx.y` = channel); the launch grammar is 1-D.
6. `void*` buffer parameters cast to `float*`, `uint32_t` stride arithmetic on pointers, and
   `bias_ptr == nullptr ? 0.f : ...` (a pointer test the reader would need to decide as false).
7. The chunk loop: runtime-computed trip count `n_chunks = (seqlen + kChunkSize - 1) / kChunkSize`
   (constant here), pointers carried across iterations (`x += kChunkSize; out += kChunkSize`), three
   `__syncthreads()` inside the body that does not end with a barrier, global stores inside it, and a
   loop-carried value through shared memory (`smem_exchange[kNThreads - 1]`, written by the last lane
   after the last barrier of iteration c and read by lane 0 in iteration c + 1, and initialised by lane 0
   before the loop). Lemma's loop-over-tiles form gives each iteration its own shared memory and forbids
   reads after the loop/iteration, so this halo carry is outside it.
8. Lane-dependent shared-memory traffic: `if (tidx < kNThreads - 1)`, `if (tidx == kNThreads - 1)`,
   `if (tidx == 0)` stores, and the read index `tidx > 0 ? tidx - 1 : kNThreads - 1` (a ternary on an
   index comparison other than `==`).
9. Thread-private arrays with brace initialisers (`input_t zeros[kNElts] = {0}`,
   `input_t x_vals_load[2 * kNElts] = {0}`), written partly through vector casts, read at
   `kNElts + i - (kWidth - w - 1)`; `auto&` reference locals; functional casts `float(...)`.
10. Partial last chunk: correctness of positions beyond seqlen relies on CUB not writing items for
    t >= valid_items and on `x_vals_load` being zero there (only matters for the masked-out stores).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/causal-conv1d-fwd/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(21): catastrophic error: cannot open source file "cstdint"`. This supersedes change 4 above (the
bodiless CUB declarations). Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header); `typedef unsigned int uint32_t;` added (the kernel's stride
  locals are `const uint32_t`).
- The stub `namespace cub { enum BlockLoadAlgorithm ...; class BlockLoad ...; class BlockStore ...; }`, which
  declared `Load`/`Store` without bodies (a call of nothing), deleted and replaced by the real
  `#include <cub/block/block_load.cuh>` and `#include <cub/block/block_store.cuh>`, the headers upstream
  includes. `cub::BlockLoad<float, 128, 4, cub::BLOCK_LOAD_WARP_TRANSPOSE>`,
  `cub::BlockLoad<uint4, 128, 1, cub::BLOCK_LOAD_DIRECT>` and the two `BlockStore`s now resolve to CUB's own
  classes; in the PTX they are inlined (no `call`).

The kernel is untouched by this change (`uint4`, `__launch_bounds__`, `extern __shared__ char smem_[]` and the
`reinterpret_cast`s to `TempStorage&` are accepted as written).
