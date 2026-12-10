# What a port is

Each `kernel.cu` here is a production kernel made into **one self-contained file that NVIDIA's
compiler accepts**, with the kernel's own code left as upstream wrote it. `spec.py` is the
operation's mathematical definition in Lemma. `lemma verify` proves the two equal, and a proof
counts only for a text NVRTC accepts: the text that is proved is the text that runs.

## The compile gate

    python benchmarks/production/nvrtc_check.py <name>/kernel.cu
    python benchmarks/production/nvrtc_check.py --all

NVRTC runs on a machine with no GPU (`pip install nvidia-cuda-nvrtc-cu12
nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12`). The gate compiles as Lemma's launcher does,
with `--std=c++14`, and with exactly two include directories: the CUDA toolkit headers and CCCL
(CUB, libcudacxx). A port whose code needs C++17 says `"std": "c++17"` in `meta.json`; it is
compiled that way here, and it waits for the reader and the launcher to take a dialect. **There is no host compiler and no host standard library**: this is
the environment a runtime launcher has on any machine with a GPU driver.

So a port:

- includes no host header: no `<cstdint>`, `<cmath>`, `<limits>`, `<utility>`, `<array>`, ...
- names fixed-width integers through `typedef`s at the top of the file
  (`typedef long long int64_t;`), or through `<cuda/std/cstdint>`
- reaches `std::` facilities the kernel's code uses through libcudacxx, without touching the
  code: `#include <cuda/std/limits>` and `namespace std { using namespace ::cuda::std; }`
- does not declare what NVRTC already has: `float2`/`float4`/`int4`/`uint4`, `__half2` (from
  `cuda_fp16.h`), `__shfl_*_sync`, `__ldg`, `min`/`max`, the math functions, the atomics, `size_t`
- includes the real library for a library call: `<cub/block/block_reduce.cuh>` (not all of
  `<cub/cub.cuh>`, which needs the host library), `<cooperative_groups.h>`,
  `<cooperative_groups/reduce.h>`. A stub declaration of a library class compiles to a call
  of nothing, so it is not a port.

## What may change in the kernel

Allowed, and each one recorded in the port's `NOTES.md`:

- instantiate templates for one configuration upstream really dispatches (fp32 preferred)
- inline helpers from the same pinned commit, verbatim
- rename parameters to the names of the spec's buffers
- turn a scalar parameter into a `const` local of the same name
- add `// lemma:` lines
- remove host code and dead paths
- the scaffolding above: includes, `typedef`s, `using` lines, declarations the code needs

Forbidden: any change to the kernel's arithmetic, loops, indexing, synchronisation or the
primitives it calls. A statement inside a function body that came from upstream is not edited
to make a compiler or the verifier accept it.

## What may change in the spec

Only what makes it more faithful to the operation's definition: a missing output, an exact
constant, a precondition. A spec is never rewritten to follow the kernel's order of evaluation.

## Mutation testing a proved port

`python benchmarks/production/mutate.py <kernel-dir> [--limit N] [--only-curated] [--list] [-j N] [--json out.json] [--keep DIR] [--timeout S]`
makes one-token mutants of `kernel.cu` (operator swaps, bound flips, literal changes, swapped
arguments or index terms, deleted barriers and stores, shuffle offsets, `threadIdx` to
`blockIdx`, `.x` to `.y`), drops those NVRTC rejects, and runs `lemma verify` on each as
`run.py` does. A mutant that is refused, undecided or times out is killed; one that is PROVED
is a SURVIVOR and the exit code is 1, unless it is the same program (read each one). Exit 2:
the unmutated kernel is not proved, so a kill rate means nothing. Curated mutants go in
`<kernel-dir>/mutants.json` as `[{"id", "find", "replace", "why"}]`, `find` occurring exactly
once in `kernel.cu`. Details are in the docstring of `mutate.py`. Its test is
`tests/test_production_mutate.py`.
