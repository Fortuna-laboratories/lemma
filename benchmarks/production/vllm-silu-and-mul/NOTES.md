# vllm-silu-and-mul

`out[t, i] = silu(input[t, i]) * input[t, d + i]` (SwiGLU gate), vLLM `silu_and_mul`.

## Provenance (vllm-project/vllm @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, Apache-2.0)

- `csrc/activation_kernels.cu`
  - L27-L55 `compute` (scalar path; dead in the chosen instantiation, not copied)
  - L57-L103 `packed_compute` (act_first branch, HAS_CLAMP = false) -> inlined
  - L106-L158 `act_and_mul_kernel` -> the kernel
  - L164-L177 `silu_kernel` (scalar, dead) / `packed_silu_kernel` -> inlined
  - L244-L297 `LAUNCH_ACTIVATION_GATE_KERNEL` (host launcher: grid, block, dispatch)
  - L299-L304 `silu_and_mul`: ACT_FIRST = true, HAS_CLAMP = false, LIMIT = 0.0f, ALPHA = 1.0f, BETA = 0.0f
- `csrc/cuda_vec_utils.cuh`: `VecTraits<false>` (ARCH_MAX_VEC_SIZE = 16), `PackedTypeConverter<float>` (float2),
  `CUDATypeConverter<float>` (float), `PackedVec`, `ld128`, `st128`, `cast_to_float2`, `cast_to_packed`.
- `csrc/core/cuda_compat.h`: `VLLM_LDG` (= `__ldg` on CUDA; only used on the dead scalar path).
- Reference semantics: vLLM `SiluAndMul.forward_native` (`F.silu(x[..., :d]) * x[..., d:]`) and
  `tests/kernels/core/test_activation.py`.

## Instantiation and why

`act_and_mul_kernel<float, float2, silu_kernel<float>, packed_silu_kernel<float2>, act_first=true,
use_vec=true, HAS_CLAMP=false, use_256b=false>`.

- fp32: dispatched by `VLLM_STABLE_DISPATCH_FLOATING_TYPES`, and preferred by the porting rules.
- use_vec = true: the launcher takes it when `d % vec_size == 0` (vec_size = 16 / 4 = 4 for fp32), the
  path every real model width takes.
- use_256b = false: the 256-bit path needs CUDA >= 12.9, cc >= 10 AND num_tokens > 128; the 128-bit
  path is what every other GPU and small batches run, and avoids the SM100-only inline PTX (`ld256`/`st256`).
- So `pvec_t = PackedVec<float, false>`: 16-byte aligned, NUM_ELTS = 16 / sizeof(float2) = 2 float2.

## Shapes

input [2, 16] (num_tokens = 2, d = 8), ret [2, 8]. Launch as the host launcher computes:
grid = num_tokens = 2, block = min(d / vec_size, 1024) = 2, no dynamic shared memory.
d = 8 is the smallest multiple of 4 that gives more than one thread per block; two tokens give two
blocks. num_vecs = d / 2 / 2 = 2, so each thread runs one iteration of the block-stride loop and one
vector of two float2 (as at every d <= 4096 upstream).

## Changes made while flattening (check against upstream)

1. Templates instantiated for the configuration above; `template<>` headers dropped.
   `if constexpr (use_vec)` resolved to its true branch, the scalar `else` fallback dropped (dead).
   `if constexpr (use_256b)` resolved to the `ld128`/`st128` branch, `ld256`/`st256` dropped.
   In `packed_compute`, `if constexpr (act_first)` resolved to the true branch and
   `if constexpr (HAS_CLAMP)` dropped (false).
2. Helpers inlined as non-template `__device__` functions with bodies copied verbatim, instantiated:
   `packed_compute` (act_first, no clamp), `packed_silu_kernel<float2>`, `cast_to_float2<float2>` and
   `cast_to_packed<float2>` (`if constexpr` chains resolved to the `float2` arm: `return float2(val);`),
   `ld128<PackedVec>` / `st128<PackedVec>` (bodies verbatim, including `__ldg` and the
   `reinterpret_cast<int4*>`; the `static_assert` on sizeof dropped). Calls to them lost their
   template argument lists (`packed_compute<...>(...)` -> `packed_compute(...)`,
   `cast_to_packed<packed_t>(...)` -> `cast_to_packed(...)`).
3. `PackedVec<float, false>` instantiated as `struct alignas(16) PackedVec_float_128 { static constexpr
   int NUM_ELTS = 2; float2 elts[NUM_ELTS]; }` (alignas(VecTraits<false>::ARCH_MAX_VEC_SIZE) = 16, NUM_ELTS
   = 16 / sizeof(float2) = 2, element type PackedTypeConverter<float>::Type = float2).
   Inside the kernel, `using cuda_t = typename CUDATypeConverter<scalar_t>::Type;` became `using cuda_t =
   float;` and `using pvec_t = PackedVec<cuda_t, use_256b>;` became `using pvec_t = PackedVec_float_128;`.
4. Kernel renamed `act_and_mul_kernel` -> `silu_and_mul` (the spec function), parameter `out` -> `ret`
   (the spec output); `input` kept. `scalar_t` -> `float`.
5. Scalar parameters `d`, `limit`, `alpha`, `beta` removed from the parameter list and declared as const
   locals at the top of the body with the values silu_and_mul passes at these shapes:
   `const int d = 8; const float limit = 0.0f; const float alpha = 1.0f; const float beta = 0.0f;`.
6. Added `// lemma: shape` and `// lemma: launch silu_and_mul grid 2 block 2` lines. Host code dropped.
No other change: loop structure, `#pragma unroll`, block-stride loop, vector loads/stores, `__ldg`,
int64_t token index and pointer arithmetic are as upstream.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-silu-and-mul/kernel.cu`:
**ok** with `--std=c++14` (no `"std"` key needed in `meta.json`). Before this change NVRTC rejected
the text with one error: `kernel.cu(72): error: identifier "int64_t" is undefined`
(`const int64_t token_idx = blockIdx.x;`, an upstream statement, left as it is).

Scaffolding changes, nothing else:

1. Added `typedef long long int64_t;` at the top of the file, after the `// lemma:` lines.
   Upstream gets `int64_t` from host headers (`<cmath>`, the torch headers), which NVRTC does not
   have. `long long` is 64 bits on every NVRTC target. Including `<cuda/std/cstdint>` with
   `using ::cuda::std::int64_t;` instead gives the same PTX (checked in a scratch copy); the
   typedef is used because it needs no header.

Nothing else needed changing. The port had no host include, and it does not declare `float2`,
`int4` or `__ldg`: they are NVRTC's own. No statement of a function body was touched. The PTX
NVRTC makes of the text has the expected shape: two `ld.global.nc.v4.s32` (the `__ldg` of an
`int4`), four `ex2.approx`/`div.rn` pairs, one `st.global.v4.f32`.

`python benchmarks/production/run.py vllm-silu-and-mul`: `refused, front-end, nvrtc:ok`, the same
verdict and message as the baseline (`the name '__ldg' is reserved`). For the reader this adds one
thing to blocker 3 below: `int64_t` now reaches the text as a top-level `typedef`.

A note for other ports: the front end's text screen refuses an apostrophe or a double quote
anywhere in the file, comments included (`no character literals`, `no string literals`), so
scaffolding comments must not contain them.

## Spec

`F.silu(input[:, :d]) * input[:, d:]` with `F.silu(x) = x / (1 + exp(-x))`. No spec gap. The kernel
computes `x / (1 + expf(-x * alpha)) * (u + beta)` with alpha = 1, beta = 0: equal over the reals
once `* 1.0f` and `+ 0.0f` are simplified. A numpy emulation of the flattened kernel's index logic
(scratch, not in the repo) agrees exactly with the reference on random inputs, so the port's indexing
is right; Lemma could not lift the candidate, so no interpreter check was possible.

## Baseline verdict

`python benchmarks/production/run.py vllm-silu-and-mul -v --timeout 300`:
**refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: the name '__ldg' is reserved`.

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu):
replacing `__ldg(p)` by `*(p)` gives `clang: 16:3: error: unknown type name 'float2'` (the prelude has
no float2/int4/int64_t); declaring those gives `only function definitions may appear at the top level,
found CXXRecordDecl float2` (no user structs).

## Blockers (whole kernel)

1. `__ldg(reinterpret_cast<const int4*>(ptr))` in `ld128`: `__ldg` is not a known CUDA word
   (reserved-name screen). Needs: read `__ldg(p)` as `*p` (read-only load hint, no semantic effect).
2. Type punning through `int4`: `*reinterpret_cast<int4*>(&val) = __ldg(reinterpret_cast<const int4*>(ptr))`
   and `*reinterpret_cast<int4*>(ptr) = *reinterpret_cast<int4*>(&val)` copy 16 bytes between a
   `PackedVec` (2 x float2) and global memory as four ints. Needs: a 16-byte vector move read as four
   float moves (bit-preserving copy, like the float4 rule, but through int4 and for stores too).
3. Vector types `float2`, `int4` and `int64_t` are not in the prelude; `float2` values are held, copied
   (`float2 gate = x`), returned from functions, and mutated by field (`activated.x *= ...`).
4. A user struct (`PackedVec_float_128`, `alignas(16)`, `static constexpr int NUM_ELTS`, array member
   `float2 elts[2]`), local struct variables `pvec_t x, y;`, `x.elts[j]` member-array access and
   assignment, `pvec_t::NUM_ELTS` as a loop bound. Lemma allows only function definitions at top level
   and members only of threadIdx/... and float4.
5. `reinterpret_cast<const pvec_t*>(x_ptr)` pointer casts from `float*` to struct pointers and indexing
   `&x_vec[i]` of struct pointers (address = 16 * i bytes = 4 floats).
6. `using` type aliases inside the kernel body (`using cuda_t = float; using pvec_t = ...`).
7. Device functions taking and returning by reference (`const float2&`, `PackedVec&` out-parameters in
   ld128/st128) and returning struct values.
8. Block-stride loop `for (int i = threadIdx.x; i < num_vecs; i += blockDim.x)` (lane-dependent start,
   blockDim step); probably readable, not reached.
9. Claim level: `-x * alpha` and `u + beta` with alpha = 1.0f, beta = 0.0f as locals must simplify to
   the spec's `-x` and `u`.
Inline PTX (README first pass) belongs only to the `use_256b` path (`ld256`/`st256`, SM100 with CUDA
12.9 and > 128 tokens), not to the 128-bit instantiation ported here; bitwise/narrow-int: only the
int4 reinterpretation (blocker 2).

## Status: proved (fp32, vector path)

`python benchmarks/production/run.py vllm-silu-and-mul` prints proved, nvrtc:ok, in under a second.
No upstream statement and no spec line was changed for it; the only scaffolding is
`typedef long long int64_t;` (NVRTC has no host headers). What the reader learned for it is general
(structs as cells of four bytes, `reinterpret_cast` between float and struct pointers, `__ldg`,
float2/int4, `typedef`/`using`, `long`): see the docstrings of lemma/clang.py and lemma/kernels.py
and tests/test_structs.py. The prover side is `_lane_moduli` in lemma/prove.py (a remainder below its
divisor, where a 16-byte store is a choice by lane) and tests/false_negatives/test_lane_select.py.

Mutation testing (benchmarks/production/mutate.py): 62 of 65 mutants refused. The 3 survivors compute
the same function and are not false positives:
- `u.x + beta` -> `u.x - beta` and `u.y + beta` -> `u.y - beta`: beta is the constant 0.0f of this
  instantiation, so both are `u`. (They differ only on the sign of a zero, which the real-number
  model, and the spec, do not distinguish.)
- `i += blockDim.x` -> `i += gridDim.x`: the launch is grid 2, block 2, so both are 2.
